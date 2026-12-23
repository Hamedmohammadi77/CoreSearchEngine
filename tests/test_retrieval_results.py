"""Unit tests for ResultGenerator and SearchResponse serialization (Phase 6, P6-05 & P6-08)."""

from __future__ import annotations

import json

from src.query.query_processor import QueryProcessor
from src.retrieval.models import RankedDocument
from src.retrieval.result_generator import InMemoryMetadataStore, RepositoryMetadata, ResultGenerator


def test_result_generator_enriches_metadata_and_skips_missing_rows() -> None:
    store = InMemoryMetadataStore({
        1: RepositoryMetadata(
            doc_id=1,
            repo_id=101,
            full_name="dev/unity-pool",
            name="unity-pool",
            url="https://github.com/dev/unity-pool",
            description="A super clean and lightweight object pooling system for Unity games.",
            language="C#",
            stars=250,
            topics=("unity", "object-pooling"),
            updated_at="2026-10-01T00:00:00Z",
        )
    })
    gen = ResultGenerator(store, snippet_max_chars=40)
    pq = QueryProcessor().process("unity pooling")
    ranked = [
        RankedDocument(doc_id=1, rank=1, score=2.5, matched_terms=("pooling", "unity")),
        RankedDocument(doc_id=999, rank=2, score=1.0, matched_terms=("unity",)),  # missing metadata
    ]

    resp = gen.build_response(
        processed_query=pq,
        ranked_documents=ranked,
        model="bm25",
        top_k=5,
        total_matched=2,
        execution_time_ms=1.23,
    )

    assert resp.status == "ok"
    assert len(resp.results) == 1
    item = resp.results[0]
    assert item.repo_id == 101
    assert item.rank == 1
    assert item.snippet.endswith("…")
    assert len(item.snippet) <= 40

    parsed = json.loads(json.dumps(resp.to_dict()))
    assert parsed["model"] == "bm25"
    assert parsed["results"][0]["full_name"] == "dev/unity-pool"