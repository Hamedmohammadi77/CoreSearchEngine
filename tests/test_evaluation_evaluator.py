"""Unit tests for evaluator and head-to-head comparison (Phase 7, P7-04 & P7-08)."""

from __future__ import annotations

import json

from src.evaluation.evaluator import compare_head_to_head, evaluate_model
from src.evaluation.models import TestQuery
from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.retrieval.result_generator import InMemoryMetadataStore, RepositoryMetadata
from src.retrieval.search_engine import SearchEngine


def test_evaluator_runs_both_models_and_serializes_cleanly() -> None:
    idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(1, 101, "unity object pooling"),
        ProcessedIndexInput(2, 102, "godot a* pathfinding"),
    ]).index
    meta = InMemoryMetadataStore({
        1: RepositoryMetadata(1, 101, "dev/unity", "unity", "https://github.com/dev/unity", "Unity pool", "C#", 10, ("unity",), "2026-01-01"),
        2: RepositoryMetadata(2, 102, "dev/godot", "godot", "https://github.com/dev/godot", "Godot A*", "GDScript", 10, ("godot",), "2026-01-01"),
    })
    eng = SearchEngine(index=idx, metadata_lookup=meta)
    queries = [
        TestQuery("q1", "unity pooling", "keyword", "unity"),
        TestQuery("q2", "a* godot", "keyword", "godot"),
    ]
    rel = {"q1": {101}, "q2": {102}}

    r_tfidf = evaluate_model(eng, "tfidf", queries, rel, k_values=(5, 10), map_depth=10)
    r_bm25 = evaluate_model(eng, "bm25", queries, rel, k_values=(5, 10), map_depth=10)
    cmp_res = compare_head_to_head(r_tfidf, r_bm25)

    assert r_tfidf.map_score == 1.0
    assert r_bm25.map_score == 1.0
    assert cmp_res["ties"] == 2
    assert json.loads(json.dumps(r_bm25.to_dict()))["map_score"] == 1.0