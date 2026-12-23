"""Hand-calculated unit tests for IR evaluation metrics (Phase 7, P7-03 & P7-08)."""

from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    average_precision,
    compute_percentile,
    f1_at_k,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)


def test_perfect_inverted_and_mixed_rankings() -> None:
    rel = {10, 20, 30}

    # Perfect ranking
    perfect = [10, 20, 30, 40, 50]
    assert precision_at_k(perfect, rel, 5) == pytest.approx(0.6)
    assert recall_at_k(perfect, rel, 5) == pytest.approx(1.0)
    assert f1_at_k(0.6, 1.0) == pytest.approx(0.75)
    assert average_precision(perfect, rel) == pytest.approx(1.0)

    # Inverted ranking
    inverted = [40, 50, 10, 20, 30]
    assert precision_at_k(inverted, rel, 2) == pytest.approx(0.0)
    assert recall_at_k(inverted, rel, 2) == pytest.approx(0.0)
    assert f1_at_k(0.0, 0.0) == pytest.approx(0.0)
    assert average_precision(inverted, rel) == pytest.approx((1 / 3 + 2 / 4 + 3 / 5) / 3)

    # Mixed ranking
    mixed = [10, 40, 20, 50, 60]
    p5 = precision_at_k(mixed, rel, 5)
    r5 = recall_at_k(mixed, rel, 5)
    assert p5 == pytest.approx(0.4)
    assert r5 == pytest.approx(2 / 3)
    assert f1_at_k(p5, r5) == pytest.approx(0.5)
    assert average_precision(mixed, rel) == pytest.approx((1 / 1 + 2 / 3) / 3)


def test_fewer_than_k_empty_and_duplicate_guards() -> None:
    rel = {10, 20, 30}
    # Fewer retrieved than K still uses fixed denominator K
    assert precision_at_k([10, 40], rel, 5) == pytest.approx(0.2)
    assert recall_at_k([10, 40], rel, 5) == pytest.approx(1 / 3)

    # Zero relevant / zero retrieved
    assert precision_at_k([], rel, 5) == 0.0
    assert recall_at_k([10, 20], set(), 5) == 0.0
    assert average_precision([10, 20], set()) == 0.0
    assert mean_average_precision([]) == 0.0
    assert mean_average_precision([1.0, 0.5, 0.0]) == pytest.approx(0.5)

    assert compute_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == pytest.approx(3.0)

    with pytest.raises(ValueError, match="duplicate"):
        precision_at_k([10, 10, 20], rel, 3)
    with pytest.raises(ValueError):
        precision_at_k([10], rel, 0)