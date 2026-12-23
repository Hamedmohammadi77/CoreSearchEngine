"""End-to-end offline tests for SearchEngine (Phase 6, P6-06 & P6-08)."""

from __future__ import annotations

import pytest

from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.retrieval.config import RetrievalConfig
from src.retrieval.result_generator import InMemoryMetadataStore, RepositoryMetadata
from src.retrieval.search_engine import SearchEngine


def _build_engine() -> SearchEngine:
    idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(1, 101, "unity object pooling c# unity pooling"),
        ProcessedIndexInput(2, 102, "godot a* pathfinding gdscript"),
    ]).index
    meta = InMemoryMetadataStore({
        1: RepositoryMetadata(1, 101, "dev/unity-pool", "unity-pool", "https://github.com/dev/unity-pool", "Unity object pooling", "C#", 100, ("unity",), "2026-01-01"),
        2: RepositoryMetadata(2, 102, "dev/godot-astar", "godot-astar", "https://github.com/dev/godot-astar", "Godot A* pathfinding", "GDScript", 80, ("godot",), "2026-01-02"),
    })
    return SearchEngine(index=idx, metadata_lookup=meta, config=RetrievalConfig(default_top_k=5))


def test_search_engine_end_to_end_both_models() -> None:
    engine = _build_engine()

    r_bm25 = engine.search("How to implement Object Pooling in Unity?", model="bm25", top_k=2)
    r_tfidf = engine.search("A* pathfinding in Godot", model="tfidf", top_k=2)

    assert r_bm25.status == "ok" and r_bm25.results[0].repo_id == 101
    assert r_tfidf.status == "ok" and r_tfidf.results[0].repo_id == 102
    assert r_bm25.execution_time_ms >= 0.0


def test_search_engine_edge_cases_and_validation() -> None:
    engine = _build_engine()

    assert engine.search("   ").status == "empty_query"
    assert engine.search("how to in the of").status == "empty_query"
    assert engine.search("nonexistentxyzzzy").status == "no_results"

    with pytest.raises(ValueError, match="Unknown retrieval model"):
        engine.search("unity", model="semantic_llm")
    with pytest.raises(ValueError, match="top_k"):
        engine.search("unity", top_k=0)