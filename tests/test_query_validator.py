"""Unit tests for query configuration and input validation (Phase 5, P5-01 & P5-05)."""

from __future__ import annotations

import pytest

from src.query.config import QueryConfig
from src.query.validator import validate_query


def test_non_string_query_raises_type_error() -> None:
    cfg = QueryConfig()
    with pytest.raises(TypeError):
        validate_query(None, cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_query(123, cfg)  # type: ignore[arg-type]


def test_empty_whitespace_and_control_chars() -> None:
    cfg = QueryConfig()
    assert validate_query("", cfg).status == "empty_input"
    assert validate_query("   \t\n\u00a0  ", cfg).status == "empty_input"
    assert validate_query("\x00\u200b", cfg).status == "empty_input"

    cleaned = validate_query("Unity\x00\u200b   Pooling\tGuide", cfg)
    assert cleaned.ok is True
    assert cleaned.sanitized_query == "Unity Pooling Guide"


def test_overflow_policy_reject_and_truncate() -> None:
    long_q = "a" * 25
    rejected = validate_query(long_q, QueryConfig(max_query_length=10, overflow_policy="reject"))
    assert rejected.ok is False and rejected.status == "too_long"

    truncated = validate_query(long_q, QueryConfig(max_query_length=10, overflow_policy="truncate"))
    assert truncated.ok is True
    assert truncated.status == "truncated"
    assert truncated.was_truncated is True
    assert len(truncated.sanitized_query) == 10