"""Hand-calculated unit tests for pure IR statistics (Phase 4, P4-02 & P4-08)."""

from __future__ import annotations

import math

import pytest

from src.indexing.statistics import (
    compute_avgdl,
    compute_doc_length,
    compute_idf,
    compute_term_frequencies,
)


def test_hand_calculated_tf_and_doc_length() -> None:
    tokens = ["unity", "pooling", "unity", "c#", "unity", "pooling"]
    assert compute_doc_length(tokens) == 6
    assert compute_term_frequencies(tokens) == {"unity": 3, "pooling": 2, "c#": 1}


def test_hand_calculated_idf_smooth_and_classic() -> None:
    # Toy corpus: N = 4
    assert math.isclose(compute_idf(4, 1, formula="smooth_ln"), math.log(5 / 2) + 1.0, rel_tol=1e-12)
    assert math.isclose(compute_idf(4, 4, formula="smooth_ln"), 1.0, rel_tol=1e-12)

    assert math.isclose(compute_idf(4, 1, formula="classic_ln"), math.log(4.0), rel_tol=1e-12)
    assert math.isclose(compute_idf(4, 4, formula="classic_ln"), 0.0, abs_tol=1e-12)


def test_idf_and_avgdl_edge_guards() -> None:
    assert compute_idf(0, 0) == 0.0
    assert compute_idf(5, 0) == 0.0
    assert compute_avgdl(0, 0) == 0.0
    assert compute_avgdl(100, 0) == 0.0
    assert math.isclose(compute_avgdl(15, 4), 3.75, rel_tol=1e-12)

    with pytest.raises(ValueError):
        compute_idf(3, 4)
    with pytest.raises(ValueError):
        compute_idf(3, 1, formula="unknown")