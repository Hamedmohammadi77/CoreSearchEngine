"""Unit tests for blinded pooling and query/qrels validators (Phase 7, P7-01/P7-02/P7-08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.models import TestQuery, load_relevance_judgments, load_test_queries
from src.evaluation.pooling import build_blinded_pool
from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.retrieval.result_generator import InMemoryMetadataStore, RepositoryMetadata
from src.retrieval.search_engine import SearchEngine


def _engine() -> SearchEngine:
    idx = IndexBuilder(IndexConfig()).build([
        ProcessedIndexInput(1, 101, "unity pooling unity"),
        ProcessedIndexInput(2, 102, "unity pooling godot"),
        ProcessedIndexInput(3, 103, "unity shader"),
    ]).index
    meta = InMemoryMetadataStore({
        1: RepositoryMetadata(1, 101, "dev/a", "a", "https://github.com/dev/a", "A", "C#", 10, ("unity",), "2026-01-01"),
        2: RepositoryMetadata(2, 102, "dev/b", "b", "https://github.com/dev/b", "B", "C#", 20, ("unity",), "2026-01-01"),
        3: RepositoryMetadata(3, 103, "dev/c", "c", "https://github.com/dev/c", "C", "C#", 30, ("unity",), "2026-01-01"),
    })
    return SearchEngine(index=idx, metadata_lookup=meta)


def test_pooling_is_deduplicated_blinded_and_deterministically_shuffled() -> None:
    queries = [TestQuery("q01", "unity pooling", "keyword", "unity")]
    eng = _engine()

    p1 = build_blinded_pool(eng, queries, pool_k=3, shuffle_seed=42)
    p2 = build_blinded_pool(eng, queries, pool_k=3, shuffle_seed=42)

    assert p1["queries"][0]["candidates"] == p2["queries"][0]["candidates"]
    cands = p1["queries"][0]["candidates"]
    assert len(cands) == len({c["repo_id"] for c in cands})
    # Must NOT leak model, rank, or score!
    for c in cands:
        assert "model" not in c
        assert "rank" not in c
        assert "score" not in c


def test_validators_reject_malformed_queries_and_qrels(tmp_path: Path) -> None:
    bad_q = tmp_path / "bad_q.json"
    bad_q.write_text(json.dumps({"queries": [
        {"query_id": "q1", "query_text": "unity", "category": "keyword"},
        {"query_id": "q1", "query_text": "godot", "category": "keyword"},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate query_id"):
        load_test_queries(bad_q)

    bad_label = tmp_path / "bad_rel.json"
    bad_label.write_text(json.dumps({"judgments": [
        {"query_id": "q1", "repo_id": 101, "relevance": 2}
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid relevance label"):
        load_relevance_judgments(bad_label)

    dup_pair = tmp_path / "dup_rel.json"
    dup_pair.write_text(json.dumps({"judgments": [
        {"query_id": "q1", "repo_id": 101, "relevance": 1},
        {"query_id": "q1", "repo_id": 101, "relevance": 0},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate judgment"):
        load_relevance_judgments(dup_pair)