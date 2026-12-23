"""Hand-calculated unit tests and IR property checks for BM25Retriever (Phase 6, P6-04 & P6-08)."""

from __future__ import annotations

import math

import pytest

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import InvertedIndex, ProcessedIndexInput, TermEntry
from src.query.query_processor import QueryProcessor
from src.retrieval.bm25_retriever import BM25Retriever, compute_bm25_idf
from src.retrieval.config import RetrievalConfig


def _toy_index():
    docs = [
        ProcessedIndexInput(1, 101, "unity pooling unity"),   # len=3
        ProcessedIndexInput(2, 102, "unity godot"),           # len=2
        ProcessedIndexInput(3, 103, "shader glsl"),           # len=2
    ]
    return IndexBuilder(IndexConfig(idf_formula="smooth_ln")).build(docs).index


def test_bm25_hand_calculated_scores() -> None:
    idx = _toy_index()
    cfg = RetrievalConfig(bm25_k1=1.5, bm25_b=0.75, bm25_use_qtf=True)
    pq = QueryProcessor().process("unity pooling")

    N = 3
    avgdl = 7 / 3
    idf_unity = math.log(((3 - 2 + 0.5) / (2 + 0.5)) + 1.0)
    idf_pooling = math.log(((3 - 1 + 0.5) / (1 + 0.5)) + 1.0)

    dl1 = 1 - 0.75 + 0.75 * (3 / avgdl)
    dl2 = 1 - 0.75 + 0.75 * (2 / avgdl)
    expected_d1 = (
        idf_unity * (2 * 2.5) / (2 + 1.5 * dl1)
        + idf_pooling * (1 * 2.5) / (1 + 1.5 * dl1)
    )
    expected_d2 = idf_unity * (1 * 2.5) / (1 + 1.5 * dl2)

    res = BM25Retriever(idx, cfg).retrieve(pq, top_k=5)
    assert res.total_matched == 2
    assert [d.doc_id for d in res.ranked_documents] == [1, 2]
    assert res.ranked_documents[0].score == pytest.approx(expected_d1, rel=1e-12)
    assert res.ranked_documents[1].score == pytest.approx(expected_d2, rel=1e-12)


def test_bm25_never_reuses_stored_tfidf_idf() -> None:
    idx = _toy_index()
    # Poison stored TF-IDF idf values to verify BM25 ignores them completely
    poisoned_terms = {
        e.term: TermEntry(term=e.term, df=e.df, idf=9999.0, postings=e.postings)
        for e in idx.iter_terms()
    }
    poisoned_idx = InvertedIndex(
        meta=idx.meta,
        terms=poisoned_terms,
        docs={d.doc_id: d for d in idx.iter_doc_stats()},
    )
    pq = QueryProcessor().process("unity pooling")

    r_clean = BM25Retriever(idx).retrieve(pq, top_k=5)
    r_poisoned = BM25Retriever(poisoned_idx).retrieve(pq, top_k=5)
    assert r_clean.ranked_documents[0].score == pytest.approx(r_poisoned.ranked_documents[0].score, rel=1e-12)


def test_bm25_length_normalization_and_tf_saturation() -> None:
    # Length normalization: same tf=1, shorter doc beats longer doc
    len_idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(1, 10, "pooling " + " ".join(f"w{i}" for i in range(4))),   # len=5
        ProcessedIndexInput(2, 20, "pooling " + " ".join(f"x{i}" for i in range(49))),  # len=50
    ]).index
    len_res = BM25Retriever(len_idx, RetrievalConfig(bm25_k1=1.5, bm25_b=0.75)).retrieve(
        QueryProcessor().process("pooling"), top_k=2
    )
    assert [d.doc_id for d in len_res.ranked_documents] == [1, 2]

    # TF saturation: equal doc length (20), marginal gain 1->2 > 10->11
    def _doc(doc_id: int, tf: int) -> ProcessedIndexInput:
        fillers = [f"f{i}" for i in range(20 - tf)]
        return ProcessedIndexInput(doc_id, doc_id * 10, " ".join(["pooling"] * tf + fillers))

    sat_idx = IndexBuilder(IndexConfig()).build([_doc(1, 1), _doc(2, 2), _doc(3, 10), _doc(4, 11)]).index
    scores = {
        d.doc_id: d.score
        for d in BM25Retriever(sat_idx, RetrievalConfig(bm25_k1=1.5, bm25_b=0.75)).retrieve(
            QueryProcessor().process("pooling"), top_k=4
        ).ranked_documents
    }
    assert (scores[2] - scores[1]) > (scores[4] - scores[3])


def test_bm25_idf_non_negative_and_empty_index_safe() -> None:
    assert compute_bm25_idf(10, 10) > 0.0
    assert compute_bm25_idf(0, 0) == 0.0

    empty_idx = IndexBuilder(IndexConfig()).build([]).index
    res = BM25Retriever(empty_idx).retrieve(QueryProcessor().process("unity"), top_k=5)
    assert res.total_matched == 0 and res.ranked_documents == []

    with pytest.raises(ValueError):
        BM25Retriever(empty_idx).retrieve(QueryProcessor().process("unity"), top_k=0)