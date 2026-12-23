"""SQLite schema initialization and safe connection helpers (Phase 4, P4-01).

Keeps the Inverted Index in its own SQLite database so Phase 2/3 data
(raw_readme, processed_text) is never mutated.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS doc_stats (
    doc_id INTEGER PRIMARY KEY,
    repo_id INTEGER NOT NULL UNIQUE,
    doc_length INTEGER NOT NULL CHECK (doc_length > 0),
    content_sha256 TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS terms (
    term_id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL UNIQUE,
    df INTEGER NOT NULL CHECK (df >= 0),
    idf REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS postings (
    term_id INTEGER NOT NULL,
    doc_id INTEGER NOT NULL,
    tf INTEGER NOT NULL CHECK (tf > 0),
    PRIMARY KEY (term_id, doc_id),
    FOREIGN KEY (term_id) REFERENCES terms(term_id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id) REFERENCES doc_stats(doc_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_postings_doc_id
    ON postings(doc_id);

CREATE INDEX IF NOT EXISTS idx_terms_df
    ON terms(df DESC);
"""


def open_index_connection(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection configured with Row factory and foreign keys ON."""
    target = str(db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_index_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create all Inverted Index tables and lookup indexes."""
    conn.execute("PRAGMA foreign_keys = ON;")
    with conn:
        conn.executescript(SCHEMA_SQL)