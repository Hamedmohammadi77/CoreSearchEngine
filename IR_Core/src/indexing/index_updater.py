"""Atomic incremental add / update / remove / rebuild operations (Phase 4, P4-06).

Every mutation keeps postings, df, orphan terms (df == 0 pruned), doc_stats,
N, total_tokens, avgdl, and vocabulary-wide IDF strictly consistent with a full
rebuild from scratch.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Iterable, List, Set

from src.indexing.config import IndexConfig
from src.indexing.index_builder import BuildResult, IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.indexing.index_store import save_index
from src.indexing.schema import init_index_schema
from src.indexing.statistics import (
    compute_avgdl,
    compute_content_sha256,
    compute_doc_length,
    compute_idf,
    compute_term_frequencies,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IndexUpdater:
    """Maintains a persisted SQLite Inverted Index atomically."""

    def __init__(self, conn: sqlite3.Connection, config: IndexConfig | None = None) -> None:
        self.conn = conn
        self.config = config or IndexConfig()
        init_index_schema(self.conn)

    # ------------------------------------------------------------------
    # Public maintenance operations
    # ------------------------------------------------------------------

    def add_document(self, doc: ProcessedIndexInput, *, indexed_at: str | None = None) -> bool:
        """Add a new processed document atomically.

        Raises ValueError if doc_id already exists.
        Returns False if document is empty / below min_doc_tokens (skipped cleanly).
        """
        raw_text = (doc.processed_text or "").strip()
        if not raw_text:
            return False
        tokens = raw_text.split()
        doc_length = compute_doc_length(tokens)
        if doc_length < self.config.min_doc_tokens:
            return False

        exists = self.conn.execute(
            "SELECT 1 FROM doc_stats WHERE doc_id = ?", (doc.doc_id,)
        ).fetchone()
        if exists is not None:
            raise ValueError(f"Document doc_id={doc.doc_id} already exists. Use update_document().")

        timestamp = indexed_at or _utc_now_iso()
        with self.conn:
            affected = self._insert_doc_and_postings(doc, raw_text, tokens, doc_length, timestamp)
            self._refresh_affected_df(affected)
            self._recompute_global_stats(updated_at=timestamp)
        return True

    def remove_document(self, doc_id: int, *, updated_at: str | None = None) -> bool:
        """Remove a document and prune orphan terms atomically.

        Returns False if doc_id was not indexed.
        """
        timestamp = updated_at or _utc_now_iso()
        with self.conn:
            exists = self.conn.execute(
                "SELECT 1 FROM doc_stats WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if exists is None:
                return False

            affected = self._delete_doc_and_postings(doc_id)
            self._refresh_affected_df(affected)
            self._recompute_global_stats(updated_at=timestamp)
        return True

    def update_document(self, doc: ProcessedIndexInput, *, indexed_at: str | None = None) -> str:
        """Update an existing document (or add if new; remove if updated text is empty).

        Returns one of: "added", "updated", "removed", "skipped".
        """
        timestamp = indexed_at or _utc_now_iso()
        raw_text = (doc.processed_text or "").strip()
        tokens = raw_text.split() if raw_text else []
        doc_length = compute_doc_length(tokens)
        is_valid = bool(raw_text) and doc_length >= self.config.min_doc_tokens

        with self.conn:
            existed = (
                self.conn.execute("SELECT 1 FROM doc_stats WHERE doc_id = ?", (doc.doc_id,)).fetchone()
                is not None
            )

            affected: Set[int] = set()
            if existed:
                affected.update(self._delete_doc_and_postings(doc.doc_id))

            if is_valid:
                affected.update(
                    self._insert_doc_and_postings(doc, raw_text, tokens, doc_length, timestamp)
                )

            if affected or existed or is_valid:
                self._refresh_affected_df(affected)
                self._recompute_global_stats(updated_at=timestamp)

        if existed and is_valid:
            return "updated"
        if existed and not is_valid:
            return "removed"
        if not existed and is_valid:
            return "added"
        return "skipped"

    def rebuild(
        self,
        documents: Iterable[ProcessedIndexInput],
        *,
        source_dataset_sha256: str = "",
        built_at: str | None = None,
    ) -> BuildResult:
        """Perform a clean atomic full rebuild using IndexBuilder."""
        result = IndexBuilder(self.config).build(
            documents,
            source_dataset_sha256=source_dataset_sha256,
            built_at=built_at,
        )
        save_index(self.conn, result.index)
        return result

    # ------------------------------------------------------------------
    # Internal transactional helpers (caller must hold transaction)
    # ------------------------------------------------------------------

    def _delete_doc_and_postings(self, doc_id: int) -> Set[int]:
        rows = self.conn.execute(
            "SELECT term_id FROM postings WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        affected_term_ids = {int(r["term_id"]) for r in rows}
        # ON DELETE CASCADE removes postings for doc_id automatically
        self.conn.execute("DELETE FROM doc_stats WHERE doc_id = ?", (doc_id,))
        return affected_term_ids

    def _insert_doc_and_postings(
        self,
        doc: ProcessedIndexInput,
        raw_text: str,
        tokens: List[str],
        doc_length: int,
        timestamp: str,
    ) -> Set[int]:
        self.conn.execute(
            """
            INSERT INTO doc_stats (doc_id, repo_id, doc_length, content_sha256, indexed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc.doc_id, doc.repo_id, doc_length, compute_content_sha256(raw_text), timestamp),
        )

        tf_map = compute_term_frequencies(tokens)
        terms_list = sorted(tf_map.keys())
        self.conn.executemany(
            "INSERT OR IGNORE INTO terms (term, df, idf) VALUES (?, 0, 0.0)",
            [(t,) for t in terms_list],
        )

        placeholders = ",".join("?" for _ in terms_list)
        term_id_rows = self.conn.execute(
            f"SELECT term, term_id FROM terms WHERE term IN ({placeholders})",
            terms_list,
        ).fetchall()
        term_id_map = {str(r["term"]): int(r["term_id"]) for r in term_id_rows}

        posting_rows = [(term_id_map[t], doc.doc_id, tf_map[t]) for t in terms_list]
        self.conn.executemany(
            "INSERT INTO postings (term_id, doc_id, tf) VALUES (?, ?, ?)",
            posting_rows,
        )
        return set(term_id_map.values())

    def _refresh_affected_df(self, affected_term_ids: Set[int]) -> None:
        if not affected_term_ids:
            return
        ids = [(tid,) for tid in sorted(affected_term_ids)]
        self.conn.executemany(
            """
            UPDATE terms
            SET df = (SELECT COUNT(*) FROM postings WHERE postings.term_id = terms.term_id)
            WHERE term_id = ?
            """,
            ids,
        )
        # Prune orphan terms whose last posting was removed
        self.conn.execute("DELETE FROM terms WHERE df = 0")

    def _recompute_global_stats(self, *, updated_at: str) -> None:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(doc_length), 0) AS total_tokens FROM doc_stats"
        ).fetchone()
        total_docs = int(row["n"])
        total_tokens = int(row["total_tokens"])
        avgdl = compute_avgdl(total_tokens, total_docs)

        term_rows = self.conn.execute("SELECT term_id, df FROM terms").fetchall()
        total_terms = len(term_rows)

        idf_updates = [
            (compute_idf(total_docs, int(r["df"]), formula=self.config.idf_formula), int(r["term_id"]))
            for r in term_rows
        ]
        if idf_updates:
            self.conn.executemany("UPDATE terms SET idf = ? WHERE term_id = ?", idf_updates)

        meta_rows = [
            ("total_docs", str(total_docs)),
            ("total_terms", str(total_terms)),
            ("total_tokens", str(total_tokens)),
            ("avgdl", repr(avgdl)),
            ("idf_formula", self.config.idf_formula),
            ("schema_version", self.config.schema_version),
            ("built_at", updated_at),
        ]
        self.conn.executemany(
            """
            INSERT INTO index_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            meta_rows,
        )