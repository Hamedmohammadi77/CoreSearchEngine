"""Unit tests for QueryProcessor and ProcessedQuery (Phase 5, P5-02/P5-03/P5-05)."""

from __future__ import annotations

import json

from src.query.config import QueryConfig
from src.query.query_processor import QueryProcessor


def test_normal_natural_language_and_keyword_queries() -> None:
    qp = QueryProcessor()
    res = qp.process("How to implement Object Pooling in Unity?")

    assert res.status == "ok"
    assert res.is_empty is False
    assert res.tokens == ["implement", "object", "pooling", "unity"]
    assert res.unique_terms == ["implement", "object", "pooling", "unity"]
    assert res.term_frequencies == {"implement": 1, "object": 1, "pooling": 1, "unity": 1}
    assert "how" in res.removed_stopwords and "to" in res.removed_stopwords and "in" in res.removed_stopwords

    # JSON serialization safety
    dumped = json.loads(json.dumps(res.to_dict()))
    assert dumped["tokens"] == res.tokens


def test_edge_cases_empty_punctuation_emoji_and_stopwords() -> None:
    qp = QueryProcessor()

    assert qp.process("").status == "empty_input"
    assert qp.process("   ").is_empty is True

    punct = qp.process("??? !!! ---")
    assert punct.is_empty is True and punct.status == "only_punctuation"

    emoji = qp.process("🎮🔥✨")
    assert emoji.is_empty is True and emoji.status == "only_punctuation"

    sw_only = qp.process("how to in the of and")
    assert sw_only.is_empty is True and sw_only.status == "only_stopwords"


def test_duplicate_terms_and_tech_tokens() -> None:
    qp = QueryProcessor()
    dup = qp.process("Unity unity object pooling unity")
    assert dup.tokens == ["unity", "unity", "object", "pooling", "unity"]
    assert dup.unique_terms == ["unity", "object", "pooling"]
    assert dup.term_frequencies == {"unity": 3, "object": 1, "pooling": 1}

    tech = qp.process("A* pathfinding in C++ C# .NET Node.js Godot 4.0")
    assert tech.tokens == ["a*", "pathfinding", "c++", "c#", ".net", "node.js", "godot"]


def test_max_tokens_policy_and_determinism() -> None:
    qp_reject = QueryProcessor(QueryConfig(max_tokens=2, overflow_policy="reject"))
    assert qp_reject.process("unity godot unreal").status == "too_long"

    qp_trunc = QueryProcessor(QueryConfig(max_tokens=2, overflow_policy="truncate"))
    r1 = qp_trunc.process("unity godot unreal")
    r2 = qp_trunc.process("unity godot unreal")
    assert r1.status == "truncated"
    assert r1.tokens == ["unity", "godot"]
    assert r1.to_dict() == r2.to_dict()