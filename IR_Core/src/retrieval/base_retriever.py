"""Shared abstract base class and deterministic ranking helpers (Phase 6, P6-02)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Mapping, Set

from src.retrieval.models import RankedDocument, RetrievalResult
from src.query.models import ProcessedQuery


def validate_top_k(top_k: int, max_top_k: int) -> int:
    """Validate requested Top-K limit strictly."""
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError(f"top_k must be an integer, got {type(top_k).__name__}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}.")
    if top_k > max_top_k:
        raise ValueError(f"top_k={top_k} exceeds max_top_k={max_top_k}.")
    return top_k


def rank_scores(
    scores: Mapping[int, float],
    matched_terms_map: Mapping[int, Set[str]],
    top_k: int,
) -> RetrievalResult:
    """Filter valid positive scores, sort deterministically by (-score, doc_id), assign 1-based rank."""
    valid_items = [
        (doc_id, score)
        for doc_id, score in scores.items()
        if math.isfinite(score) and score > 0.0
    ]
    total_matched = len(valid_items)

    # Deterministic tie-breaking: descending score, then ascending doc_id
    valid_items.sort(key=lambda pair: (-pair[1], pair[0]))
    top_items = valid_items[:top_k]

    ranked: List[RankedDocument] = [
        RankedDocument(
            doc_id=doc_id,
            rank=idx,
            score=score,
            matched_terms=tuple(sorted(matched_terms_map.get(doc_id, set()))),
        )
        for idx, (doc_id, score) in enumerate(top_items, start=1)
    ]
    return RetrievalResult(ranked_documents=ranked, total_matched=total_matched)


class BaseRetriever(ABC):
    """Unified interface implemented by TFIDFRetriever and BM25Retriever."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical lowercase model identifier (e.g. 'tfidf', 'bm25')."""

    @abstractmethod
    def retrieve(self, processed_query: ProcessedQuery, top_k: int | None = None) -> RetrievalResult:
        """Score matching documents and return deterministic Top-K RankedDocuments."""