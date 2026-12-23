"""Unit tests for controlled parameter optimizer (Phase 7, P7-06 & P7-08)."""

from __future__ import annotations

from src.evaluation.config import EvaluationConfig
from src.evaluation.models import TestQuery
from src.evaluation.optimizer import run_optimization
from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.query.query_processor import QueryProcessor
from src.retrieval.result_generator import InMemoryMetadataStore, RepositoryMetadata


def test_optimizer_is_deterministic_and_reports_splits() -> None:
    idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(1, 101, "unity pooling " + " ".join(f"w{i}" for i in range(10))),
        ProcessedIndexInput(2, 102, "godot pathfinding a* " + " ".join(f"x{i}" for i in range(10))),
    ]).index
    meta = InMemoryMetadataStore({
        1: RepositoryMetadata(1, 101, "dev/u", "u", "https://github.com/dev/u", "U", "C#", 10, ("unity",), "2026-01-01"),
        2: RepositoryMetadata(2, 102, "dev/g", "g", "https://github.com/dev/g", "G", "GDScript", 10, ("godot",), "2026-01-01"),
    })
    queries = [
        TestQuery("q1", "unity pooling", "keyword", "unity"),
        TestQuery("q2", "godot pathfinding", "keyword", "godot"),
    ]
    eval_cfg = EvaluationConfig(
        k_values=(5, 10),
        map_depth=10,
        bm25_k1_grid=(1.2, 1.5),
        bm25_b_grid=(0.5, 0.75),
    )

    out1 = run_optimization(
        index=idx,
        metadata_lookup=meta,
        query_processor=QueryProcessor(),
        queries=queries,
        relevant_sets={"q1": {101}, "q2": {102}},
        eval_config=eval_cfg,
    )
    out2 = run_optimization(
        index=idx,
        metadata_lookup=meta,
        query_processor=QueryProcessor(),
        queries=queries,
        relevant_sets={"q1": {101}, "q2": {102}},
        eval_config=eval_cfg,
    )

    assert len(out1["bm25_grid_results"]) == 4
    assert len(out1["tfidf_variant_results"]) == 4
    assert out1["recommended"] == out2["recommended"]
    assert "even_split_map" in out1["best_bm25"]["split_check"]