"""Processed query data contract (Phase 5, P5-02)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class ProcessedQuery:
    """Structured output produced by QueryProcessor for downstream Phase 6 retrieval."""

    raw_query: str
    normalized_text: str
    tokens: List[str]
    unique_terms: List[str]
    term_frequencies: Dict[str, int]
    removed_stopwords: List[str]
    is_empty: bool
    status: str  # "ok" | "empty_input" | "only_punctuation" | "only_stopwords" | "too_long" | "truncated"

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable copy of this ProcessedQuery."""
        return {
            "raw_query": self.raw_query,
            "normalized_text": self.normalized_text,
            "tokens": list(self.tokens),
            "unique_terms": list(self.unique_terms),
            "term_frequencies": dict(self.term_frequencies),
            "removed_stopwords": list(self.removed_stopwords),
            "is_empty": self.is_empty,
            "status": self.status,
        }