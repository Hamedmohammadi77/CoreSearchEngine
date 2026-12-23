"""Segmented GitHub repository search and candidate extraction (Phase 2, P2-03).

Discovers public Game Dev repositories via GET /search/repositories without
downloading source code or exceeding GitHub's 1,000-result-per-query limit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Tuple

from src.crawler.config import CrawlerConfig, TopicQuery
from src.crawler.github_client import GitHubClient

logger = logging.getLogger(__name__)

# Non-overlapping fallback star buckets when a single query reports > 1,000 matches.
DEFAULT_STAR_SLICES: Tuple[str, ...] = (
    "stars:>1000",
    "stars:301..1000",
    "stars:101..300",
    "stars:31..100",
)


@dataclass(frozen=True)
class RepoCandidate:
    """Normalized repository metadata extracted from GitHub search results."""

    repo_id: int
    full_name: str
    name: str
    url: str
    description: str
    language: str | None
    stars: int
    topics: Tuple[str, ...]
    created_at: str
    updated_at: str
    is_fork: bool
    is_archived: bool
    discovered_topic: str
    discovered_query: str


def parse_repo_candidate(
    item: Mapping[str, Any],
    *,
    topic_key: str,
    query: str,
) -> RepoCandidate | None:
    """Parse one raw GitHub search item into a RepoCandidate, or None if invalid."""
    repo_id = item.get("id")
    full_name = item.get("full_name")
    name = item.get("name")

    if not isinstance(repo_id, int) or isinstance(repo_id, bool):
        return None
    if not isinstance(full_name, str) or "/" not in full_name:
        return None
    if not isinstance(name, str) or not name.strip():
        return None

    raw_topics = item.get("topics")
    topics: Tuple[str, ...] = (
        tuple(t.strip().lower() for t in raw_topics if isinstance(t, str) and t.strip())
        if isinstance(raw_topics, list)
        else ()
    )

    description = item.get("description")
    language = item.get("language")
    stars = item.get("stargazers_count", 0)

    return RepoCandidate(
        repo_id=repo_id,
        full_name=full_name.strip(),
        name=name.strip(),
        url=str(item.get("html_url") or f"https://github.com/{full_name.strip()}"),
        description=description.strip() if isinstance(description, str) else "",
        language=language.strip() if isinstance(language, str) and language.strip() else None,
        stars=int(stars) if isinstance(stars, int) and not isinstance(stars, bool) else 0,
        topics=topics,
        created_at=str(item.get("created_at") or ""),
        updated_at=str(item.get("updated_at") or ""),
        is_fork=bool(item.get("fork", False)),
        is_archived=bool(item.get("archived", False)),
        discovered_topic=topic_key,
        discovered_query=query,
    )


def _replace_stars_qualifier(query: str, new_slice: str) -> str:
    """Replace an existing stars:... token in a GitHub query with a narrower slice."""
    tokens = [tok for tok in query.split() if not tok.startswith("stars:")]
    tokens.append(new_slice)
    return " ".join(tokens)


class RepoSearcher:
    """Executes paginated sub-topic queries and yields unique RepoCandidate objects."""

    def __init__(self, client: GitHubClient, config: CrawlerConfig) -> None:
        self.client = client
        self.config = config
        self.incomplete_results_count: int = 0
        self.search_pages_fetched: int = 0
        self.candidates_discovered: int = 0

    def iter_topic_candidates(
        self,
        topic: TopicQuery,
        *,
        enable_star_splitting: bool = True,
    ) -> Iterator[RepoCandidate]:
        """Yield candidates for a single sub-topic query, splitting if capped at 1,000."""
        total_count = yield from self._iter_single_query(topic.key, topic.query)

        # If GitHub reports more than 1,000 matches, re-query non-overlapping star slices
        # so the runner can still fill the topic's quota despite the 1,000-result cap.
        if (
            enable_star_splitting
            and total_count is not None
            and total_count > self.config.search_per_page * self.config.search_max_pages
        ):
            logger.info(
                "Topic '%s' has %d total matches (> 1,000 cap); enabling star-range slices.",
                topic.key,
                total_count,
            )
            for star_slice in DEFAULT_STAR_SLICES:
                sliced_query = _replace_stars_qualifier(topic.query, star_slice)
                yield from self._iter_single_query(topic.key, sliced_query)

    def _iter_single_query(
        self,
        topic_key: str,
        query: str,
    ) -> Iterator[RepoCandidate]:
        """Yield candidates across pages 1..search_max_pages; return reported total_count."""
        per_page = min(self.config.search_per_page, 100)
        total_count: int | None = None

        for page in range(1, self.config.search_max_pages + 1):
            resp = self.client.search_repositories(
                query,
                page=page,
                per_page=per_page,
                sort="stars",
                order="desc",
            )
            self.search_pages_fetched += 1

            if not resp.ok or resp.data is None:
                logger.warning(
                    "Search failed for topic='%s' page=%d (code=%s): %s",
                    topic_key,
                    page,
                    resp.error_code,
                    resp.message,
                )
                break

            if page == 1 and isinstance(resp.data.get("total_count"), int):
                total_count = resp.data["total_count"]

            if resp.data.get("incomplete_results"):
                self.incomplete_results_count += 1
                logger.warning(
                    "GitHub reported incomplete_results=True for topic='%s' page=%d.",
                    topic_key,
                    page,
                )

            items = resp.data.get("items")
            if not isinstance(items, list) or not items:
                break

            for raw_item in items:
                if not isinstance(raw_item, dict):
                    continue
                candidate = parse_repo_candidate(raw_item, topic_key=topic_key, query=query)
                if candidate is not None:
                    self.candidates_discovered += 1
                    yield candidate

            if len(items) < per_page:
                break

        return total_count