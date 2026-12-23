"""Reusable GitHub REST API client with rate-limit and retry handling (P2-02).

Uses a persistent requests.Session() for Keep-Alive connection reuse and reads
X-GitHub-Api-Version strictly from CrawlerConfig.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

import requests

from src.crawler.config import CrawlerConfig

logger = logging.getLogger(__name__)


class GitHubAuthError(RuntimeError):
    """Raised immediately on HTTP 401 (missing/invalid/expired token)."""


@dataclass
class RateLimitState:
    """Rate-limit metadata parsed from GitHub response headers."""

    resource: str = "core"
    limit: int | None = None
    remaining: int | None = None
    used: int | None = None
    reset_epoch: int | None = None


@dataclass(frozen=True)
class ApiResponse:
    """Structured result returned by GitHubClient requests."""

    ok: bool
    status_code: int
    data: Dict[str, Any] | None = None
    error_code: str | None = None
    message: str = ""
    rate_limit: RateLimitState | None = None


@dataclass
class ClientStats:
    """Counters for crawl summary reporting."""

    requests_made: int = 0
    retries_performed: int = 0
    rate_limit_waits: int = 0
    total_wait_seconds: float = 0.0
    errors_by_status: Dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.errors_by_status is None:
            self.errors_by_status = {}

    def record_error(self, key: str) -> None:
        self.errors_by_status[key] = self.errors_by_status.get(key, 0) + 1


def _parse_int_header(headers: Mapping[str, str], name: str) -> int | None:
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


class GitHubClient:
    """Sequential, rate-limit-aware client for the GitHub REST API."""

    def __init__(
        self,
        config: CrawlerConfig,
        *,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._time = time_fn
        self.session = session or requests.Session()

        headers: Dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": config.api_version,
            "User-Agent": config.user_agent,
        }
        if config.github_token:
            headers["Authorization"] = f"Bearer {config.github_token}"
        self.session.headers.update(headers)

        self.rate_limits: Dict[str, RateLimitState] = {}
        self.stats = ClientStats()
        self._last_request_ts: Dict[str, float] = {}

    def __enter__(self) -> "GitHubClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    # ------------------------------------------------------------------
    # Public API helpers
    # ------------------------------------------------------------------

    def search_repositories(
        self,
        query: str,
        *,
        page: int = 1,
        per_page: int | None = None,
        sort: str = "stars",
        order: str = "desc",
    ) -> ApiResponse:
        """Call GET /search/repositories for one page of candidates."""
        resolved_per_page = min(per_page or self.config.search_per_page, 100)
        return self._request_json(
            "/search/repositories",
            resource="search",
            min_delay_sec=self.config.search_delay_sec,
            params={
                "q": query,
                "sort": sort,
                "order": order,
                "per_page": resolved_per_page,
                "page": page,
            },
        )

    def get_readme(self, full_name: str) -> ApiResponse:
        """Call GET /repos/{owner}/{repo}/readme returning JSON metadata + base64 content."""
        if "/" not in full_name or len(full_name.split("/")) != 2:
            return ApiResponse(
                ok=False,
                status_code=0,
                error_code="invalid_repo_name",
                message=f"Expected 'owner/repo', got {full_name!r}.",
            )
        return self._request_json(
            f"/repos/{full_name}/readme",
            resource="core",
            min_delay_sec=self.config.readme_delay_sec,
            headers={"Accept": "application/vnd.github+json"},
        )

    # ------------------------------------------------------------------
    # Internal request, rate-limit, and retry machinery
    # ------------------------------------------------------------------

    def _apply_polite_delay(self, resource: str, min_delay_sec: float) -> None:
        last_ts = self._last_request_ts.get(resource)
        if last_ts is not None:
            elapsed = self._time() - last_ts
            remaining = min_delay_sec - elapsed
            if remaining > 0:
                self._sleep(remaining)

    def _update_rate_limit(self, headers: Mapping[str, str], fallback_resource: str) -> RateLimitState:
        resource = (headers.get("x-ratelimit-resource") or fallback_resource).strip()
        state = RateLimitState(
            resource=resource,
            limit=_parse_int_header(headers, "x-ratelimit-limit"),
            remaining=_parse_int_header(headers, "x-ratelimit-remaining"),
            used=_parse_int_header(headers, "x-ratelimit-used"),
            reset_epoch=_parse_int_header(headers, "x-ratelimit-reset"),
        )
        self.rate_limits[resource] = state
        return state

    def _is_rate_limit_403(
        self,
        headers: Mapping[str, str],
        rate_limit: RateLimitState,
        body_message: str,
    ) -> bool:
        if _parse_retry_after(headers) is not None:
            return True
        if rate_limit.remaining == 0:
            return True
        lowered = body_message.lower()
        return "rate limit" in lowered or "secondary rate limit" in lowered

    def _compute_rate_limit_wait(
        self,
        headers: Mapping[str, str],
        rate_limit: RateLimitState,
        attempt: int,
    ) -> float:
        retry_after = _parse_retry_after(headers)
        if retry_after is not None:
            return retry_after + 1.0

        if rate_limit.remaining == 0 and rate_limit.reset_epoch is not None:
            wait = (rate_limit.reset_epoch - self._time()) + 2.0
            return max(1.0, wait)

        # Secondary rate limit without Retry-After header
        return self.config.secondary_rate_limit_wait_sec * (2**attempt)

    def _wait_seconds(self, seconds: float, reason: str) -> bool:
        if seconds > self.config.max_rate_limit_wait_sec:
            logger.error(
                "Required wait (%.1fs) for %s exceeds max_rate_limit_wait_sec (%.1fs).",
                seconds,
                reason,
                self.config.max_rate_limit_wait_sec,
            )
            return False
        logger.warning("Waiting %.1fs due to %s...", seconds, reason)
        self.stats.rate_limit_waits += 1
        self.stats.total_wait_seconds += seconds
        self._sleep(seconds)
        return True

    @staticmethod
    def _extract_message(response: requests.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("message"), str):
                return payload["message"]
        except ValueError:
            pass
        return response.text[:200].strip()

    def _request_json(
        self,
        path: str,
        *,
        resource: str,
        min_delay_sec: float,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> ApiResponse:
        url = f"{self.config.api_base_url.rstrip('/')}{path}"
        max_attempts = self.config.max_retries + 1

        for attempt in range(max_attempts):
            self._apply_polite_delay(resource, min_delay_sec)

            try:
                self.stats.requests_made += 1
                self._last_request_ts[resource] = self._time()
                response = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.config.request_timeout_sec,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                self.stats.record_error("network_error")
                if attempt < self.config.max_retries:
                    self.stats.retries_performed += 1
                    wait = self.config.backoff_base_sec * (2**attempt)
                    logger.warning(
                        "Network error on %s (%s). Retrying in %.1fs (%d/%d).",
                        path,
                        type(exc).__name__,
                        wait,
                        attempt + 1,
                        self.config.max_retries,
                    )
                    self._sleep(wait)
                    continue
                return ApiResponse(
                    ok=False,
                    status_code=0,
                    error_code="network_error",
                    message=str(exc),
                )

            rate_limit = self._update_rate_limit(response.headers, resource)
            status = response.status_code

            if status == 200:
                try:
                    data = response.json()
                except ValueError:
                    self.stats.record_error("invalid_json")
                    return ApiResponse(
                        ok=False,
                        status_code=status,
                        error_code="invalid_json",
                        message="Response body was not valid JSON.",
                        rate_limit=rate_limit,
                    )
                if not isinstance(data, dict):
                    self.stats.record_error("unexpected_json_type")
                    return ApiResponse(
                        ok=False,
                        status_code=status,
                        error_code="invalid_json",
                        message="Expected JSON object from GitHub API.",
                        rate_limit=rate_limit,
                    )
                return ApiResponse(ok=True, status_code=status, data=data, rate_limit=rate_limit)

            body_message = self._extract_message(response)

            if status == 401:
                self.stats.record_error("401")
                raise GitHubAuthError(
                    "GitHub API returned 401 Unauthorized. Check GITHUB_TOKEN in .env "
                    f"(message: {body_message})."
                )

            if status in (404, 451):
                self.stats.record_error(str(status))
                code = "not_found" if status == 404 else "unavailable_legal"
                return ApiResponse(
                    ok=False,
                    status_code=status,
                    error_code=code,
                    message=body_message,
                    rate_limit=rate_limit,
                )

            if status == 422:
                self.stats.record_error("422")
                logger.warning("GitHub API 422 on %s: %s", path, body_message)
                return ApiResponse(
                    ok=False,
                    status_code=status,
                    error_code="validation_error",
                    message=body_message,
                    rate_limit=rate_limit,
                )

            if status == 429 or (
                status == 403 and self._is_rate_limit_403(response.headers, rate_limit, body_message)
            ):
                self.stats.record_error(str(status))
                if attempt < self.config.max_retries:
                    wait = self._compute_rate_limit_wait(response.headers, rate_limit, attempt)
                    if not self._wait_seconds(wait, f"HTTP {status} rate limit on {path}"):
                        return ApiResponse(
                            ok=False,
                            status_code=status,
                            error_code="rate_limit_exceeded",
                            message=body_message,
                            rate_limit=rate_limit,
                        )
                    self.stats.retries_performed += 1
                    continue
                return ApiResponse(
                    ok=False,
                    status_code=status,
                    error_code="rate_limit_exceeded",
                    message=body_message,
                    rate_limit=rate_limit,
                )

            if status == 403:
                self.stats.record_error("403_forbidden")
                return ApiResponse(
                    ok=False,
                    status_code=status,
                    error_code="forbidden",
                    message=body_message,
                    rate_limit=rate_limit,
                )

            if 500 <= status < 600:
                self.stats.record_error(str(status))
                if attempt < self.config.max_retries:
                    self.stats.retries_performed += 1
                    wait = self.config.backoff_base_sec * (2**attempt)
                    logger.warning(
                        "GitHub API %d on %s. Retrying in %.1fs (%d/%d).",
                        status,
                        path,
                        wait,
                        attempt + 1,
                        self.config.max_retries,
                    )
                    self._sleep(wait)
                    continue
                return ApiResponse(
                    ok=False,
                    status_code=status,
                    error_code="server_error",
                    message=body_message,
                    rate_limit=rate_limit,
                )

            # Any other unexpected status code
            self.stats.record_error(str(status))
            return ApiResponse(
                ok=False,
                status_code=status,
                error_code="api_error",
                message=body_message,
                rate_limit=rate_limit,
            )

        return ApiResponse(ok=False, status_code=0, error_code="api_error", message="Retry loop exhausted.")