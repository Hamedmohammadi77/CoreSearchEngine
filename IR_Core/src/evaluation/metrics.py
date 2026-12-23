"""Pure from-scratch Information Retrieval evaluation metrics (Phase 7, P7-03).

No database, network, or retriever dependencies.
All formulas follow standard academic IR conventions:
  - P@K  = |ranked[:K] ∩ R| / K          (fixed denominator K even if fewer retrieved)
  - R@K  = |ranked[:K] ∩ R| / |R|        (returns 0.0 when |R| == 0)
  - F1@K = 2 * P * R / (P + R)           (returns 0.0 when P + R == 0)
  - AP   = (1 / |R|) * sum_{i=1..M} P@i * rel(i)   (returns 0.0 when |R| == 0)
  - MAP  = mean(AP across queries)       (returns 0.0 when empty)
"""

from __future__ import annotations

import math
from typing import AbstractSet, Sequence


def _validate_no_duplicates(ranked_ids: Sequence[int]) -> None:
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Ranked document list contains duplicate IDs.")


def precision_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    k: int,
) -> float:
    """Compute Precision@K with standard fixed denominator K."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    _validate_no_duplicates(ranked_ids)
    if not ranked_ids or not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / k


def recall_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    k: int,
) -> float:
    """Compute Recall@K, returning 0.0 safely when relevant_ids is empty."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    _validate_no_duplicates(ranked_ids)
    if not relevant_ids or not ranked_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def f1_at_k(precision: float, recall: float) -> float:
    """Compute harmonic mean F1-Score from precision and recall."""
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return (2.0 * precision * recall) / denom


def average_precision(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    *,
    max_k: int | None = None,
) -> float:
    """Compute Average Precision (AP) normalized by total relevant count |R|."""
    if max_k is not None and (isinstance(max_k, bool) or not isinstance(max_k, int) or max_k <= 0):
        raise ValueError(f"max_k must be a positive integer or None, got {max_k!r}.")
    _validate_no_duplicates(ranked_ids)
    if not relevant_ids or not ranked_ids:
        return 0.0

    cutoff = ranked_ids[:max_k] if max_k is not None else ranked_ids
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(cutoff, start=1):
        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_ids)


def mean_average_precision(ap_scores: Sequence[float]) -> float:
    """Compute arithmetic Mean Average Precision (MAP) across queries."""
    if not ap_scores:
        return 0.0
    return sum(ap_scores) / len(ap_scores)


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute deterministic percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (percentile / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))