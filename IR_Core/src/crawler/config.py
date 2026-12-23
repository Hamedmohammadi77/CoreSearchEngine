"""Crawler configuration and lightweight .env loader (Phase 2, P2-01).

Zero third-party dependencies: loads .env using Python's standard library
without overriding variables already set in the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE entries from a local .env file into os.environ.

    Existing environment variables always take precedence.
    """
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class TopicQuery:
    """Single segmented GitHub repository search query with target quota."""

    key: str
    query: str
    quota: int
    is_fallback: bool = False


def default_primary_topics() -> Tuple[TopicQuery, ...]:
    """Balanced Game Dev sub-topic queries totaling 2,000 target repositories."""
    return (
        TopicQuery(
            key="unity",
            query="topic:unity stars:>30 fork:false archived:false",
            quota=450,
        ),
        TopicQuery(
            key="godot",
            query="topic:godot stars:>30 fork:false archived:false",
            quota=350,
        ),
        TopicQuery(
            key="unreal-engine",
            query="topic:unreal-engine stars:>30 fork:false archived:false",
            quota=300,
        ),
        TopicQuery(
            key="game-engine",
            query="topic:game-engine stars:>30 fork:false archived:false",
            quota=300,
        ),
        TopicQuery(
            key="game-development",
            query="topic:game-development stars:>30 fork:false archived:false",
            quota=350,
        ),
        TopicQuery(
            key="shaders",
            query="topic:shaders stars:>30 fork:false archived:false",
            quota=250,
        ),
    )


def default_fallback_topics() -> Tuple[TopicQuery, ...]:
    """Overflow Game Dev topics used if primary queries drop below target."""
    return (
        TopicQuery(
            key="ecs",
            query="topic:ecs stars:>30 fork:false archived:false",
            quota=250,
            is_fallback=True,
        ),
        TopicQuery(
            key="bevy",
            query="topic:bevy stars:>30 fork:false archived:false",
            quota=250,
            is_fallback=True,
        ),
        TopicQuery(
            key="sdl2",
            query="topic:sdl2 stars:>30 fork:false archived:false",
            quota=250,
            is_fallback=True,
        ),
        TopicQuery(
            key="gamedev",
            query="topic:gamedev stars:>30 fork:false archived:false",
            quota=300,
            is_fallback=True,
        ),
    )


@dataclass(frozen=True)
class CrawlerConfig:
    """Centralized configuration for the GitHub crawler."""

    # Target & domain queries
    target_total: int = 2000
    primary_topics: Tuple[TopicQuery, ...] = field(
        default_factory=default_primary_topics
    )
    fallback_topics: Tuple[TopicQuery, ...] = field(
        default_factory=default_fallback_topics
    )

    # GitHub REST API settings (never hardcode token or version inside client)
    api_base_url: str = "https://api.github.com"
    api_version: str = "2026-03-10"
    github_token: str | None = field(default=None, repr=False)
    user_agent: str = "CoreSearchEngine-Crawler/1.0 (Academic IR Project)"

    # Filtering thresholds (aligned with PROJECT_SCOPE.md)
    min_stars: int = 31  # matches stars:>30
    min_readme_chars: int = 300
    min_readme_words: int = 50
    max_readme_bytes: int = 1_048_576  # 1 MB standard GitHub contents limit

    # Rate limiting, timeouts & retries
    search_per_page: int = 100
    search_max_pages: int = 10  # GitHub hard cap: 1,000 results/query
    search_delay_sec: float = 2.1  # keeps authenticated search safely < 30 req/min
    readme_delay_sec: float = 0.35  # polite delay against secondary rate limits
    request_timeout_sec: float = 15.0
    max_retries: int = 3
    backoff_base_sec: float = 2.0
    secondary_rate_limit_wait_sec: float = 60.0
    max_rate_limit_wait_sec: float = 3600.0

    # Storage paths
    db_path: Path = Path("data/raw/core_search.db")
    report_path: Path = Path("data/raw/crawl_report.json")

    def safe_summary(self) -> Dict[str, object]:
        """Return a JSON-serializable config summary with secrets redacted."""
        return {
            "target_total": self.target_total,
            "api_base_url": self.api_base_url,
            "api_version": self.api_version,
            "has_github_token": bool(self.github_token),
            "min_stars": self.min_stars,
            "min_readme_chars": self.min_readme_chars,
            "min_readme_words": self.min_readme_words,
            "max_readme_bytes": self.max_readme_bytes,
            "primary_topics": [
                {"key": t.key, "query": t.query, "quota": t.quota}
                for t in self.primary_topics
            ],
            "fallback_topics": [
                {"key": t.key, "query": t.query, "quota": t.quota}
                for t in self.fallback_topics
            ],
            "db_path": str(self.db_path),
            "report_path": str(self.report_path),
        }

    @classmethod
    def from_env(
        cls,
        *,
        env_path: Path = Path(".env"),
        target_total: int | None = None,
    ) -> "CrawlerConfig":
        """Build configuration from .env + process environment variables."""
        load_dotenv(env_path)

        token = os.getenv("GITHUB_TOKEN", "").strip() or None
        api_version = os.getenv("GITHUB_API_VERSION", "2026-03-10").strip()
        if not api_version:
            raise ValueError("GITHUB_API_VERSION must not be empty.")

        resolved_target = (
            target_total
            if target_total is not None
            else int(os.getenv("CRAWL_TARGET_TOTAL", "2000"))
        )
        if resolved_target <= 0:
            raise ValueError("target_total must be a positive integer.")

        return cls(
            target_total=resolved_target,
            api_version=api_version,
            github_token=token,
            db_path=Path(os.getenv("CRAWL_DB_PATH", "data/raw/core_search.db")),
            report_path=Path(
                os.getenv("CRAWL_REPORT_PATH", "data/raw/crawl_report.json")
            ),
        )
