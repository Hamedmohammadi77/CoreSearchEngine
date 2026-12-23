"""Hand-calculated unit tests for TFIDFRetriever (Phase 6, P6-03 & P6-08)."""

from __future__ import annotations

import math

import pytest

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.query.query_processor import QueryProcessor
from src.retrieval.config import RetrievalConfig
from src.retrieval.tfidf_retriever import TFIDFRetriever


def _toy_index():
    docs = [
        ProcessedIndexInput(1, 101, "unity pooling unity"),   # len=3
        ProcessedIndexInput(2, 102, "unity godot"),           # len=2
        ProcessedIndexInput(3, 103, "shader glsl"),           # len=2
    ]
    return IndexBuilder(IndexConfig(idf_formula="smooth_ln")).build(docs).index


def test_tfidf_hand_calculated_without_and_with_l2_norm() -> None:
    idx = _toy_index()
    pq = QueryProcessor().process("unity pooling")

    idf_unity = math.log(4 / 3) + 1.0
    idf_pooling = math.log(4 / 2) + 1.0
    idf_godot = math.log(4 / 2) + 1.0

    raw_d1 = (1.0 + math.log(2)) * idf_unity + 1.0 * idf_pooling
    raw_d2 = 1.0 * idf_unity

    # 1. Sublinear TF, no length normalization
    r_no_norm = TFIDFRetriever(idx, RetrievalConfig(tfidf_use_length_norm=False)).retrieve(pq, top_k=5)
    assert r_no_norm.total_matched == 2
    assert [d.doc_id for d in r_no_norm.ranked_documents] == [1, 2]
    assert r_no_norm.ranked_documents[0].score == pytest.approx(raw_d1, rel=1e-12)
    assert r_no_norm.ranked_documents[1].score == pytest.approx(raw_d2, rel=1e-12)
    assert r_no_norm.ranked_documents[0].matched_terms == ("pooling", "unity")

    # 2. Sublinear TF, WITH L2 cosine length normalization
    norm_d1 = math.sqrt(((1.0 + math.log(2)) * idf_unity) ** 2 + idf_pooling**2)
    norm_d2 = math.sqrt(idf_unity**2 + idf_godot**2)
    r_norm = TFIDFRetriever(idx, RetrievalConfig(tfidf_use_length_norm=True)).retrieve(pq, top_k=5)
    assert r_norm.ranked_documents[0].score == pytest.approx(raw_d1 / norm_d1, rel=1e-12)
    assert r_norm.ranked_documents[1].score == pytest.approx(raw_d2 / norm_d2, rel=1e-12)


def test_tfidf_raw_tf_qtf_oov_and_tie_breaking() -> None:
    idx = _toy_index()
    pq_dup = QueryProcessor().process("unity unity")
    idf_unity = math.log(4 / 3) + 1.0

    # Raw TF + qtf=2, no norm -> doc 1 has 2 * 2 * idf_unity
    ret_qtf = TFIDFRetriever(idx, RetrievalConfig(tfidf_sublinear_tf=False, tfidf_use_length_norm=False, tfidf_use_qtf=True))
    res = ret_qtf.retrieve(pq_dup, top_k=2)
    assert res.ranked_documents[0].score == pytest.approx(4.0 * idf_unity, rel=1e-12)

    # All-OOV returns empty cleanly
    oov = TFIDFRetriever(idx).retrieve(QueryProcessor().process("nonexistentterm"), top_k=5)
    assert oov.total_matched == 0 and oov.ranked_documents == []

    # Tie-breaking: identical docs -> ascending doc_id
    tie_idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(5, 50, "unity shader"),
        ProcessedIndexInput(2, 20, "unity shader"),
    ]).index
    tie_res = TFIDFRetriever(tie_idx).retrieve(QueryProcessor().process("unity"), top_k=2)
    assert [d.doc_id for d in tie_res.ranked_documents] == [2, 5]
    assert [d.rank for d in tie_res.ranked_documents] == [1, 2]