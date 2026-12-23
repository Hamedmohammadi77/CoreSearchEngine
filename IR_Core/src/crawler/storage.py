"""Idempotent SQLite raw document storage and resume helpers (Phase 2, P2-06).

Stores untouched raw_readme and repository metadata keyed by GitHub numeric
repo_id. Reserves processed_text (NULL) for Phase 3.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Set

from src.crawler.readme_fetcher import ReadmeFetchResult
from src.crawler.repo_searcher import RepoCandidate

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repositories (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id INTEGER NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    language TEXT,
    stars INTEGER NOT NULL DEFAULT 0,
    topics_json TEXT NOT NULL DEFAULT '[]',
    raw_readme TEXT NOT NULL,
    processed_text TEXT,
    readme_name TEXT,
    readme_sha TEXT,
    readme_sha256 TEXT NOT NULL,
    readme_size_bytes INTEGER NOT NULL DEFAULT 0,
    discovered_topic TEXT NOT NULL,
    discovered_query TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    crawled_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_repositories_topic
    ON repositories(discovered_topic);

CREATE INDEX IF NOT EXISTS idx_repositories_sha256
    ON repositories(readme_sha256);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RawRepositoryStorage:
    """SQLite persistence layer for raw crawled repositories."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        if isinstance(self.db_path, Path):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(_SCHEMA_SQL)

    def __enter__(self) -> "RawRepositoryStorage":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save_repository(
        self,
        candidate: RepoCandidate,
        readme: ReadmeFetchResult,
        *,
        crawled_at: str | None = None,
    ) -> bool:
        """Persist one raw repository record idempotently.

        Returns True if a new row was inserted, False if repo_id already existed.
        """
        if not readme.ok or readme.raw_readme is None or readme.readme_sha256 is None:
            raise ValueError("Cannot persist an unsuccessful ReadmeFetchResult.")

        timestamp = crawled_at or _utc_now_iso()
        topics_json = json.dumps(list(candidate.topics), ensure_ascii=False)

        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT OR IGNORE INTO repositories (
                    repo_id, full_name, name, url, description, language, stars,
                    topics_json, raw_readme, processed_text, readme_name, readme_sha,
                    readme_sha256, readme_size_bytes, discovered_topic,
                    discovered_query, created_at, updated_at, crawled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.repo_id,
                    candidate.full_name,
                    candidate.name,
                    candidate.url,
                    candidate.description,
                    candidate.language,
                    candidate.stars,
                    topics_json,
                    readme.raw_readme,
                    readme.readme_name,
                    readme.readme_sha,
                    readme.readme_sha256,
                    readme.readme_size_bytes,
                    candidate.discovered_topic,
                    candidate.discovered_query,
                    candidate.created_at,
                    candidate.updated_at,
                    timestamp,
                ),
            )
        return cursor.rowcount == 1

    # ------------------------------------------------------------------
    # Resume & reporting helpers
    # ------------------------------------------------------------------

    def get_seen_repo_ids(self) -> Set[int]:
        rows = self.conn.execute("SELECT repo_id FROM repositories").fetchall()
        return {int(r["repo_id"]) for r in rows}

    def get_seen_readme_hashes(self) -> Set[str]:
        rows = self.conn.execute("SELECT readme_sha256 FROM repositories").fetchall()
        return {str(r["readme_sha256"]) for r in rows}

    def count_repositories(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM repositories").fetchone()
        return int(row["cnt"])

    def get_topic_counts(self) -> Dict[str, int]:
        rows = self.conn.execute(
            """
            SELECT discovered_topic, COUNT(*) AS cnt
            FROM repositories
            GROUP BY discovered_topic
            ORDER BY cnt DESC, discovered_topic ASC
            """
        ).fetchall()
        return {str(r["discovered_topic"]): int(r["cnt"]) for r in rows}

    def get_language_counts(self) -> Dict[str, int]:
        rows = self.conn.execute(
            """
            SELECT COALESCE(language, 'Unknown') AS lang, COUNT(*) AS cnt
            FROM repositories
            GROUP BY lang
            ORDER BY cnt DESC, lang ASC
            """
        ).fetchall()
        return {str(r["lang"]): int(r["cnt"]) for r in rows}

    def compute_dataset_sha256(self) -> str:
        """Compute a deterministic snapshot SHA-256 ordered by repo_id ASC."""
        digest = hashlib.sha256()
        rows = self.conn.execute(
            "SELECT repo_id, readme_sha256 FROM repositories ORDER BY repo_id ASC"
        ).fetchall()
        for row in rows:
            digest.update(f"{row['repo_id']}:{row['readme_sha256']}\n".encode("utf-8"))
        return digest.hexdigest()

    def check_integrity(self) -> Dict[str, Any]:
        """Verify basic raw dataset integrity invariants."""
        total = self.count_repositories()
        dup_ids = int(
            self.conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM (
                    SELECT repo_id FROM repositories GROUP BY repo_id HAVING COUNT(*) > 1
                )
                """
            ).fetchone()["cnt"]
        )
        empty_readme = int(
            self.conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM repositories
                WHERE raw_readme IS NULL OR TRIM(raw_readme) = ''
                """
            ).fetchone()["cnt"]
        )
        missing_meta = int(
            self.conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM repositories
                WHERE TRIM(COALESCE(full_name, '')) = '' OR TRIM(COALESCE(url, '')) = ''
                """
            ).fetchone()["cnt"]
        )
        return {
            "ok": (dup_ids == 0 and empty_readme == 0 and missing_meta == 0),
            "total_rows": total,
            "duplicate_repo_ids": dup_ids,
            "null_or_empty_readme": empty_readme,
            "missing_required_metadata": missing_meta,
        }