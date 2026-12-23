"""Repository README fetcher using GET /repos/{owner}/{repo}/readme (Phase 2, P2-04).

Uses Accept: application/vnd.github+json so each call retrieves both readme_sha
and size alongside Base64 content. Stores raw_readme completely unmodified.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from dataclasses import dataclass

from src.crawler.config import CrawlerConfig
from src.crawler.github_client import GitHubClient


@dataclass(frozen=True)
class ReadmeFetchResult:
    """Outcome of fetching one repository's root README."""

    ok: bool
    raw_readme: str | None = None
    readme_sha: str | None = None
    readme_sha256: str | None = None
    readme_name: str | None = None
    readme_size_bytes: int = 0
    skip_reason: str | None = None
    detail: str = ""


class ReadmeFetcher:
    """Fetches and decodes root README files without mutating content."""

    def __init__(self, client: GitHubClient, config: CrawlerConfig) -> None:
        self.client = client
        self.config = config

    def fetch(self, full_name: str) -> ReadmeFetchResult:
        """Fetch raw UTF-8 README text and metadata for 'owner/repo'."""
        resp = self.client.get_readme(full_name)

        if not resp.ok or resp.data is None:
            if resp.error_code == "not_found":
                return ReadmeFetchResult(
                    ok=False,
                    skip_reason="missing_readme",
                    detail=resp.message or "README not found (404).",
                )
            if resp.error_code in ("forbidden", "unavailable_legal"):
                return ReadmeFetchResult(
                    ok=False,
                    skip_reason="private_or_inaccessible",
                    detail=resp.message or f"Repository inaccessible ({resp.status_code}).",
                )
            return ReadmeFetchResult(
                ok=False,
                skip_reason="api_error",
                detail=f"{resp.error_code}: {resp.message}",
            )

        data = resp.data
        readme_name = data.get("name") if isinstance(data.get("name"), str) else None
        readme_sha = data.get("sha") if isinstance(data.get("sha"), str) else None
        size_val = data.get("size", 0)
        reported_size = int(size_val) if isinstance(size_val, int) and not isinstance(size_val, bool) else 0
        encoding = str(data.get("encoding") or "").strip().lower()
        content = data.get("content")

        if reported_size > self.config.max_readme_bytes or encoding == "none":
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=reported_size,
                skip_reason="readme_too_large",
                detail=f"README exceeds {self.config.max_readme_bytes} bytes (reported={reported_size}).",
            )

        if encoding != "base64" or not isinstance(content, str):
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=reported_size,
                skip_reason="unsupported_encoding",
                detail=f"Unexpected README encoding: {encoding!r}.",
            )

        try:
            raw_bytes = base64.b64decode(content, validate=False)
        except (binascii.Error, ValueError) as exc:
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=reported_size,
                skip_reason="unsupported_encoding",
                detail=f"Base64 decode failed: {exc}",
            )

        if len(raw_bytes) > self.config.max_readme_bytes:
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=len(raw_bytes),
                skip_reason="readme_too_large",
                detail=f"Decoded README exceeds {self.config.max_readme_bytes} bytes.",
            )

        try:
            raw_readme = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=len(raw_bytes),
                skip_reason="unsupported_encoding",
                detail=f"UTF-8 decode failed: {exc}",
            )

        if not raw_readme.strip():
            return ReadmeFetchResult(
                ok=False,
                readme_sha=readme_sha,
                readme_name=readme_name,
                readme_size_bytes=len(raw_bytes),
                skip_reason="missing_readme",
                detail="README file is empty.",
            )

        readme_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        return ReadmeFetchResult(
            ok=True,
            raw_readme=raw_readme,
            readme_sha=readme_sha,
            readme_sha256=readme_sha256,
            readme_name=readme_name,
            readme_size_bytes=len(raw_bytes),
        )