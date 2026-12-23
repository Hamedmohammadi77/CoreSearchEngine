"""Unit tests for incremental add/update/remove and verify_index (Phase 4, P4-06..P4-08)."""

from __future__ import annotations

import math

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import InvertedIndex, ProcessedIndexInput
from src.indexing.index_store import load_index, save_index
from src.indexing.index_updater import IndexUpdater
from src.indexing.runner import verify_index
from src.indexing.schema import open_index_connection


def _assert_indexes_match(a: InvertedIndex, b: InvertedIndex) -> None:
    assert a.meta.total_docs == b.meta.total_docs
    assert a.meta.total_terms == b.meta.total_terms
    assert a.meta.total_tokens == b.meta.total_tokens
    assert math.isclose(a.meta.avgdl, b.meta.avgdl, rel_tol=1e-12)
    assert a.doc_ids() == b.doc_ids()

    a_terms = [t.term for t in a.iter_terms()]
    b_terms = [t.term for t in b.iter_terms()]
    assert a_terms == b_terms

    for term in a_terms:
        ta = a.get_term_entry(term)
        tb = b.get_term_entry(term)
        assert ta is not None and tb is not None
        assert ta.df == tb.df
        assert math.isclose(ta.idf, tb.idf, rel_tol=1e-12)
        assert ta.postings == tb.postings


def test_incremental_add_update_remove_matches_full_rebuild() -> None:
    cfg = IndexConfig(idf_formula="smooth_ln")
    builder = IndexBuilder(cfg)

    d1 = ProcessedIndexInput(1, 101, "unity pooling c# unity")
    d2 = ProcessedIndexInput(2, 102, "godot pathfinding a* rareterm")
    d3 = ProcessedIndexInput(3, 103, "vulkan shader glsl")
    d2_updated = ProcessedIndexInput(2, 102, "godot gdscript shader unity")

    conn = open_index_connection(":memory:")
    updater = IndexUpdater(conn, cfg)
    save_index(conn, builder.build([d1, d2]).index)

    # 1. Add d3
    assert updater.add_document(d3) is True
    assert verify_index(conn)["ok"] is True
    _assert_indexes_match(load_index(conn), builder.build([d1, d2, d3]).index)

    # 2. Update d2 (removes 'rareterm' orphan term!)
    assert updater.update_document(d2_updated) == "updated"
    loaded_after_update = load_index(conn)
    assert loaded_after_update.has_term("rareterm") is False
    assert verify_index(conn)["ok"] is True
    _assert_indexes_match(loaded_after_update, builder.build([d1, d2_updated, d3]).index)

    # 3. Remove d1
    assert updater.remove_document(1) is True
    assert updater.remove_document(999) is False
    assert verify_index(conn)["ok"] is True
    _assert_indexes_match(load_index(conn), builder.build([d2_updated, d3]).index)

    # 4. Updating a doc to empty text removes it cleanly
    assert updater.update_document(ProcessedIndexInput(3, 103, "   ")) == "removed"
    assert verify_index(conn)["ok"] is True
    _assert_indexes_match(load_index(conn), builder.build([d2_updated]).index)
    conn.close()


def test_verify_index_catches_intentional_corruption() -> None:
    cfg = IndexConfig()
    conn = open_index_connection(":memory:")
    save_index(conn, IndexBuilder(cfg).build([
        ProcessedIndexInput(1, 101, "unity pooling"),
        ProcessedIndexInput(2, 102, "godot pooling"),
    ]).index)
    assert verify_index(conn)["ok"] is True

    # Corrupt stored df and avgdl intentionally
    conn.execute("UPDATE terms SET df = 99 WHERE term = 'pooling'")
    conn.execute("UPDATE index_meta SET value = '999.0' WHERE key = 'avgdl'")
    conn.commit()

    check = verify_index(conn)
    assert check["ok"] is False
    assert any("avgdl mismatch" in e for e in check["errors"])
    assert any("df mismatches" in e for e in check["errors"])
    conn.close()