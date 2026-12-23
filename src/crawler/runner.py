"""CLI orchestrator for the GitHub Game Dev crawler (Phase 2, P2-07).

Flow:
  Sub-Topic Query -> RepoSearcher -> Stage A Filter & Dedup -> ReadmeFetcher
  -> Stage B Quality & English Filter -> RawRepositoryStorage -> crawl_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Set

from src.crawler.config import CrawlerConfig, TopicQuery
from src.crawler.filters import CandidateFilter
from src.crawler.github_client import GitHubAuthError, GitHubClient
from src.crawler.readme_fetcher import ReadmeFetcher
from src.crawler.repo_searcher import RepoSearcher
from src.crawler.storage import RawRepositoryStorage

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


class CrawlRunner:
    """Coordinates segmented topic crawling, quotas, resume, and reporting."""

    def __init__(
        self,
        config: CrawlerConfig,
        *,
        client: GitHubClient,
        storage: RawRepositoryStorage | None,
        dry_run: bool = False,
        resume: bool = False,
        per_topic_override: int | None = None,
        topics_override: tuple[TopicQuery, ...] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.storage = storage
        self.dry_run = dry_run
        self.resume = resume
        self.per_topic_override = per_topic_override
        self.topics_override = topics_override

        self.searcher = RepoSearcher(client, config)
        self.fetcher = ReadmeFetcher(client, config)
        self.filter = CandidateFilter(config)

        self.skip_reasons: Dict[str, int] = {}
        self.newly_saved: int = 0

    def _record_skip(self, reason: str) -> None:
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def _iter_topics(self) -> Iterable[TopicQuery]:
        if self.topics_override is not None:
            yield from self.topics_override
            return
        yield from self.config.primary_topics
        yield from self.config.fallback_topics

    def run(self) -> Dict[str, Any]:
        started_at = _utc_now_iso()
        start_mono = time.monotonic()
        interrupted = False

        seen_repo_ids: Set[int] = set()
        seen_readme_hashes: Set[str] = set()
        topic_counts: Dict[str, int] = {}
        simulated_languages: Dict[str, int] = {}

        if self.resume and self.storage is not None:
            seen_repo_ids = self.storage.get_seen_repo_ids()
            seen_readme_hashes = self.storage.get_seen_readme_hashes()
            topic_counts = self.storage.get_topic_counts()
            logger.info(
                "Resuming crawl: %d existing repositories already saved.",
                len(seen_repo_ids),
            )

        total_collected = len(seen_repo_ids)

        try:
            for topic in self._iter_topics():
                if total_collected >= self.config.target_total:
                    break

                quota = (
                    self.per_topic_override
                    if self.per_topic_override is not None
                    else topic.quota
                )
                current_topic_saved = topic_counts.get(topic.key, 0)
                if current_topic_saved >= quota and not topic.is_fallback:
                    logger.info(
                        "Topic '%s' already at quota (%d/%d); skipping.",
                        topic.key,
                        current_topic_saved,
                        quota,
                    )
                    continue

                if topic.is_fallback:
                    logger.info(
                        "Entering fallback topic '%s' (total=%d/%d).",
                        topic.key,
                        total_collected,
                        self.config.target_total,
                    )
                else:
                    logger.info(
                        "Crawling topic '%s' (quota=%d, current=%d, total=%d/%d).",
                        topic.key,
                        quota,
                        current_topic_saved,
                        total_collected,
                        self.config.target_total,
                    )

                for candidate in self.searcher.iter_topic_candidates(topic):
                    if total_collected >= self.config.target_total:
                        break
                    if topic_counts.get(topic.key, 0) >= quota:
                        break

                    # Stage A: fast pre-fetch filter & repo_id dedup
                    stage_a = self.filter.check_candidate(candidate, seen_repo_ids)
                    if not stage_a.passed:
                        self._record_skip(stage_a.reason or "filtered_stage_a")
                        continue

                    # Mark repo_id seen before fetching so overlapping topics never re-fetch it
                    seen_repo_ids.add(candidate.repo_id)

                    readme = self.fetcher.fetch(candidate.full_name)
                    if not readme.ok or readme.raw_readme is None or readme.readme_sha256 is None:
                        self._record_skip(readme.skip_reason or "api_error")
                        continue

                    # Stage B: README quality, hash dedup & English check
                    stage_b = self.filter.check_readme(
                        readme.raw_readme,
                        readme.readme_sha256,
                        seen_readme_hashes,
                    )
                    if not stage_b.passed:
                        self._record_skip(stage_b.reason or "filtered_stage_b")
                        continue

                    if not self.dry_run and self.storage is not None:
                        inserted = self.storage.save_repository(candidate, readme)
                        if not inserted:
                            self._record_skip("duplicate_repo_id")
                            continue

                    seen_readme_hashes.add(readme.readme_sha256)
                    topic_counts[topic.key] = topic_counts.get(topic.key, 0) + 1
                    total_collected += 1
                    self.newly_saved += 1

                    lang = candidate.language or "Unknown"
                    simulated_languages[lang] = simulated_languages.get(lang, 0) + 1

                    if self.newly_saved % 25 == 0 or total_collected >= self.config.target_total:
                        logger.info(
                            "Progress: total=%d/%d | newly_saved=%d | topic '%s'=%d/%d | requests=%d",
                            total_collected,
                            self.config.target_total,
                            self.newly_saved,
                            topic.key,
                            topic_counts[topic.key],
                            quota,
                            self.client.stats.requests_made,
                        )
        except KeyboardInterrupt:
            interrupted = True
            logger.warning("Crawl interrupted by user (Ctrl+C). Saving partial report.")

        finished_at = _utc_now_iso()
        elapsed = round(time.monotonic() - start_mono, 2)

        if not self.dry_run and self.storage is not None:
            final_total = self.storage.count_repositories()
            final_topics = self.storage.get_topic_counts()
            final_languages = self.storage.get_language_counts()
            dataset_sha256 = self.storage.compute_dataset_sha256()
            integrity = self.storage.check_integrity()
        else:
            final_total = total_collected
            final_topics = dict(sorted(topic_counts.items()))
            final_languages = dict(sorted(simulated_languages.items()))
            dataset_sha256 = None
            integrity = None

        report: Dict[str, Any] = {
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed,
            "interrupted": interrupted,
            "dry_run": self.dry_run,
            "resume": self.resume,
            "api_version": self.config.api_version,
            "target_total": self.config.target_total,
            "total_collected": final_total,
            "newly_saved_this_run": self.newly_saved,
            "topic_breakdown": final_topics,
            "language_breakdown": final_languages,
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "search_stats": {
                "search_pages_fetched": self.searcher.search_pages_fetched,
                "candidates_discovered": self.searcher.candidates_discovered,
                "incomplete_results_count": self.searcher.incomplete_results_count,
            },
            "client_stats": {
                "requests_made": self.client.stats.requests_made,
                "retries_performed": self.client.stats.retries_performed,
                "rate_limit_waits": self.client.stats.rate_limit_waits,
                "total_wait_seconds": round(self.client.stats.total_wait_seconds, 2),
                "errors_by_status": dict(sorted(self.client.stats.errors_by_status.items())),
            },
            "dataset_sha256": dataset_sha256,
            "integrity_check": integrity,
            "config_summary": self.config.safe_summary(),
        }

        _write_json_report(self.config.report_path, report)
        logger.info("Crawl report written to %s", self.config.report_path)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine GitHub Game Dev Crawler")
    parser.add_argument("--target", type=int, default=None, help="Target total unique repositories")
    parser.add_argument("--per-topic", type=int, default=None, help="Override quota per topic")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and filter without writing to SQLite")
    parser.add_argument("--resume", action="store_true", help="Resume from existing SQLite database")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Small check: 12 repos across first 2 primary topics (separate smoke_test.db)",
    )
    parser.add_argument("--db", type=Path, default=None, help="SQLite output path override")
    parser.add_argument("--report", type=Path, default=None, help="JSON report path override")
    parser.add_argument("--env", type=Path, default=Path(".env"), help="Path to .env file")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config = CrawlerConfig.from_env(env_path=args.env, target_total=args.target)
    topics_override: tuple[TopicQuery, ...] | None = None
    per_topic_override = args.per_topic

    if args.smoke_test:
        config = replace(
            config,
            target_total=args.target or 12,
            db_path=args.db or Path("data/raw/smoke_test.db"),
            report_path=args.report or Path("data/raw/smoke_test_report.json"),
        )
        topics_override = config.primary_topics[:2]
        per_topic_override = args.per_topic or 6
    else:
        if args.db is not None:
            config = replace(config, db_path=args.db)
        if args.report is not None:
            config = replace(config, report_path=args.report)

    if not config.github_token:
        logger.warning(
            "GITHUB_TOKEN is not set. Unauthenticated rate limits are very low "
            "(60 req/hr core, 10 req/min search)."
        )

    storage: RawRepositoryStorage | None = None
    try:
        if not args.dry_run:
            storage = RawRepositoryStorage(config.db_path)
        elif args.resume and config.db_path.is_file():
            storage = RawRepositoryStorage(config.db_path)

        with GitHubClient(config) as client:
            runner = CrawlRunner(
                config,
                client=client,
                storage=storage,
                dry_run=args.dry_run,
                resume=args.resume,
                per_topic_override=per_topic_override,
                topics_override=topics_override,
            )
            report = runner.run()
    except GitHubAuthError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        if storage is not None:
            storage.close()

    print(
        f"Done | collected={report['total_collected']}/{report['target_total']} "
        f"| newly_saved={report['newly_saved_this_run']} "
        f"| elapsed={report['elapsed_seconds']}s "
        f"| report={config.report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())