"""Atomic SQLite persistence and in-memory snapshot loader (Phase 4, P4-05).

Provides save_index() for transactional full rebuilds and load_index() to hydrate
a thread-safe InvertedIndex snapshot into memory once at startup.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from src.indexing.index_model import (
    DocStats,
    IndexMeta,
    InvertedIndex,
    Posting,
    TermEntry,
)
from src.indexing.schema import init_index_schema, open_index_connection


class IndexNotBuiltError(RuntimeError):
    """Raised when attempting to load an index DB that does not exist or is unbuilt."""


def save_index(conn: sqlite3.Connection, index: InvertedIndex) -> None:
    """Persist an InvertedIndex into SQLite inside one atomic transaction.

    Replaces existing index rows completely; rolls back automatically on any error.
    """
    init_index_schema(conn)

    meta = index.meta
    doc_rows = [
        (d.doc_id, d.repo_id, d.doc_length, d.content_sha256, d.indexed_at)
        for d in index.iter_doc_stats()
    ]
    term_rows = [(t.term, t.df, t.idf) for t in index.iter_terms()]
    meta_rows = [
        ("total_docs", str(meta.total_docs)),
        ("total_terms", str(meta.total_terms)),
        ("total_tokens", str(meta.total_tokens)),
        ("avgdl", repr(meta.avgdl)),
        ("idf_formula", meta.idf_formula),
        ("schema_version", meta.schema_version),
        ("built_at", meta.built_at),
        ("source_dataset_sha256", meta.source_dataset_sha256),
    ]

    with conn:
        # Delete in FK-safe order
        conn.execute("DELETE FROM postings")
        conn.execute("DELETE FROM terms")
        conn.execute("DELETE FROM doc_stats")
        conn.execute("DELETE FROM index_meta")

        if doc_rows:
            conn.executemany(
                """
                INSERT INTO doc_stats (doc_id, repo_id, doc_length, content_sha256, indexed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                doc_rows,
            )

        if term_rows:
            conn.executemany(
                "INSERT INTO terms (term, df, idf) VALUES (?, ?, ?)",
                term_rows,
            )

            # Resolve assigned term_ids in one query for fast bulk posting insert
            term_id_map: Dict[str, int] = {
                str(row["term"]): int(row["term_id"])
                for row in conn.execute("SELECT term, term_id FROM terms").fetchall()
            }

            posting_rows: List[Tuple[int, int, int]] = []
            for entry in index.iter_terms():
                tid = term_id_map[entry.term]
                for p in entry.postings:
                    posting_rows.append((tid, p.doc_id, p.tf))

            if posting_rows:
                conn.executemany(
                    "INSERT INTO postings (term_id, doc_id, tf) VALUES (?, ?, ?)",
                    posting_rows,
                )

        conn.executemany(
            "INSERT INTO index_meta (key, value) VALUES (?, ?)",
            meta_rows,
        )


def save_index_to_path(index: InvertedIndex, db_path: Path | str) -> None:
    """Open index DB, persist atomically, and close cleanly."""
    conn = open_index_connection(db_path)
    try:
        save_index(conn, index)
    finally:
        conn.close()


def _read_meta(conn: sqlite3.Connection) -> IndexMeta:
    try:
        rows = conn.execute("SELECT key, value FROM index_meta").fetchall()
    except sqlite3.OperationalError as exc:
        raise IndexNotBuiltError(
            "Index schema is missing (index_meta table not found). Run index builder first."
        ) from exc

    kv = {str(r["key"]): str(r["value"]) for r in rows}
    required = ("total_docs", "total_terms", "total_tokens", "avgdl", "idf_formula")
    missing = [k for k in required if k not in kv]
    if missing:
        raise IndexNotBuiltError(
            f"Index metadata is incomplete or unbuilt (missing keys: {missing}). Run index builder first."
        )

    return IndexMeta(
        total_docs=int(kv["total_docs"]),
        total_terms=int(kv["total_terms"]),
        total_tokens=int(kv["total_tokens"]),
        avgdl=float(kv["avgdl"]),
        idf_formula=kv["idf_formula"],
        schema_version=kv.get("schema_version", "1.0"),
        built_at=kv.get("built_at", ""),
        source_dataset_sha256=kv.get("source_dataset_sha256", ""),
    )


def load_index(conn: sqlite3.Connection) -> InvertedIndex:
    """Load the full persisted InvertedIndex snapshot from SQLite into memory."""
    meta = _read_meta(conn)

    docs_map: Dict[int, DocStats] = {}
    for row in conn.execute(
        "SELECT doc_id, repo_id, doc_length, content_sha256, indexed_at FROM doc_stats ORDER BY doc_id ASC"
    ).fetchall():
        doc_id = int(row["doc_id"])
        docs_map[doc_id] = DocStats(
            doc_id=doc_id,
            repo_id=int(row["repo_id"]),
            doc_length=int(row["doc_length"]),
            content_sha256=str(row["content_sha256"]),
            indexed_at=str(row["indexed_at"]),
        )

    postings_by_term_id: Dict[int, List[Posting]] = defaultdict(list)
    for row in conn.execute(
        "SELECT term_id, doc_id, tf FROM postings ORDER BY term_id ASC, doc_id ASC"
    ).fetchall():
        postings_by_term_id[int(row["term_id"])].append(
            Posting(doc_id=int(row["doc_id"]), tf=int(row["tf"]))
        )

    terms_map: Dict[str, TermEntry] = {}
    for row in conn.execute(
        "SELECT term_id, term, df, idf FROM terms ORDER BY term ASC"
    ).fetchall():
        term_id = int(row["term_id"])
        term = str(row["term"])
        terms_map[term] = TermEntry(
            term=term,
            df=int(row["df"]),
            idf=float(row["idf"]),
            postings=tuple(postings_by_term_id.get(term_id, ())),
        )

    return InvertedIndex(meta=meta, terms=terms_map, docs=docs_map)


def load_index_from_path(db_path: Path | str, *, read_only: bool = True) -> InvertedIndex:
    """Load InvertedIndex from disk (opens read-only by default for runtime safety)."""
    target = Path(db_path)
    if not target.is_file():
        raise IndexNotBuiltError(f"Index database not found: {target}. Run index builder first.")

    if read_only:
        uri = f"{target.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
    else:
        conn = open_index_connection(target)

    try:
        return load_index(conn)
    finally:
        conn.close()