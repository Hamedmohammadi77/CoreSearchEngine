"""Unit tests for pure IndexBuilder (Phase 4, P4-04 & P4-08)."""

from __future__ import annotations

import math

import pytest

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import Posting, ProcessedIndexInput


def test_hand_verified_toy_corpus_build() -> None:
    docs = [
        ProcessedIndexInput(doc_id=2, repo_id=200, processed_text="unity pooling unity"),
        ProcessedIndexInput(doc_id=1, repo_id=100, processed_text="godot pathfinding a* unity"),
        ProcessedIndexInput(doc_id=3, repo_id=300, processed_text="   "),  # skipped empty
    ]
    res = IndexBuilder(IndexConfig(idf_formula="smooth_ln")).build(docs, built_at="t0")
    idx = res.index

    # Only 2 non-empty docs indexed -> N=2, total_tokens=3+4=7, avgdl=3.5
    # Unique terms: a*, godot, pathfinding, pooling, unity -> 5
    assert idx.meta.total_docs == 2
    assert idx.meta.total_tokens == 7
    assert idx.meta.total_terms == 5
    assert math.isclose(idx.meta.avgdl, 3.5, rel_tol=1e-12)
    assert len(res.skipped_documents) == 1
    assert res.skipped_documents[0].doc_id == 3
    assert res.skipped_documents[0].reason == "empty_processed_text"

    # Deterministic postings sorted by doc_id ascending
    assert idx.get_postings("unity") == (Posting(doc_id=1, tf=1), Posting(doc_id=2, tf=2))
    assert idx.get_term_stats("unity").df == 2
    assert math.isclose(idx.get_term_stats("unity").idf, 1.0, rel_tol=1e-12)
    assert math.isclose(idx.get_term_stats("pooling").idf, math.log(3 / 2) + 1.0, rel_tol=1e-12)
    assert idx.get_doc_length(1) == 4
    assert idx.get_doc_length(2) == 3
    assert idx.get_doc_length(3) is None
    assert idx.has_term("a*") is True
    assert idx.has_term("missing") is False


def test_empty_and_single_document_corpus() -> None:
    builder = IndexBuilder(IndexConfig())
    empty = builder.build([])
    assert empty.index.meta.total_docs == 0
    assert empty.index.meta.avgdl == 0.0
    assert empty.index.total_postings() == 0

    single = builder.build([ProcessedIndexInput(1, 10, "shader shader glsl")])
    assert single.index.meta.total_docs == 1
    assert single.index.meta.total_terms == 2
    assert single.index.meta.avgdl == 3.0
    assert single.index.get_postings("shader") == (Posting(1, 2),)


def test_rejects_duplicate_doc_id_and_repo_id() -> None:
    builder = IndexBuilder(IndexConfig())
    with pytest.raises(ValueError, match="Duplicate doc_id"):
        builder.build([
            ProcessedIndexInput(1, 10, "unity"),
            ProcessedIndexInput(1, 11, "godot"),
        ])
    with pytest.raises(ValueError, match="Duplicate repo_id"):
        builder.build([
            ProcessedIndexInput(1, 10, "unity"),
            ProcessedIndexInput(2, 10, "godot"),
        ])