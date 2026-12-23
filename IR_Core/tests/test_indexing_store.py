"""Unit tests for SQLite schema, atomic persistence, and loader (Phase 4, P4-05 & P4-08)."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pytest

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.indexing.index_store import (
    IndexNotBuiltError,
    load_index,
    load_index_from_path,
    save_index,
    save_index_to_path,
)
from src.indexing.schema import init_index_schema, open_index_connection


def _build_sample():
    docs = [
        ProcessedIndexInput(1, 101, "unity object pooling c# unity"),
        ProcessedIndexInput(2, 102, "godot pathfinding a* gdscript"),
        ProcessedIndexInput(3, 103, "vulkan shader glsl pipeline unity"),
    ]
    return IndexBuilder(IndexConfig()).build(docs, built_at="2026-12-23T00:00:00+00:00").index


def test_schema_idempotent_and_foreign_keys_enforced() -> None:
    conn = open_index_connection(":memory:")
    init_index_schema(conn)
    init_index_schema(conn)  # second call must succeed cleanly

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO postings (term_id, doc_id, tf) VALUES (999, 888, 1)")
    conn.close()


def test_round_trip_save_and_load_exact_equality(tmp_path: Path) -> None:
    db_path = tmp_path / "idx.db"
    built = _build_sample()
    save_index_to_path(built, db_path)

    loaded = load_index_from_path(db_path, read_only=True)
    assert loaded.meta == built.meta
    assert loaded.doc_ids() == built.doc_ids()
    assert loaded.total_postings() == built.total_postings()

    for built_term in built.iter_terms():
        loaded_term = loaded.get_term_entry(built_term.term)
        assert loaded_term is not None
        assert loaded_term.df == built_term.df
        assert math.isclose(loaded_term.idf, built_term.idf, rel_tol=1e-12)
        assert loaded_term.postings == built_term.postings


def test_atomic_rollback_on_write_failure() -> None:
    conn = open_index_connection(":memory:")
    built = _build_sample()
    save_index(conn, built)

    # Inject a BEFORE INSERT trigger on index_meta to simulate failure mid-transaction
    conn.execute(
        """
        CREATE TRIGGER fail_meta BEFORE INSERT ON index_meta
        BEGIN
            SELECT RAISE(ABORT, 'simulated failure');
        END;
        """
    )

    smaller = IndexBuilder(IndexConfig()).build(
        [ProcessedIndexInput(99, 999, "only one doc")]
    ).index

    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        save_index(conn, smaller)

    # Original index must remain completely intact after rollback
    after = load_index(conn)
    assert after.meta.total_docs == 3
    assert after.doc_ids() == (1, 2, 3)
    conn.close()


def test_loading_unbuilt_or_missing_db_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(IndexNotBuiltError):
        load_index_from_path(tmp_path / "does_not_exist.db")

    empty_conn = open_index_connection(":memory:")
    init_index_schema(empty_conn)
    with pytest.raises(IndexNotBuiltError):
        load_index(empty_conn)
    empty_conn.close()