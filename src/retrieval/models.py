"""Typed retrieval and search response data contracts (Phase 6, P6-01)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class RankedDocument:
    """Single ranked document output returned by TF-IDF or BM25 retrievers."""

    doc_id: int
    rank: int
    score: float
    matched_terms: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "rank": self.rank,
            "score": round(self.score, 6),
            "matched_terms": list(self.matched_terms),
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Retriever output containing Top-K ranked docs plus total matched count."""

    ranked_documents: List[RankedDocument]
    total_matched: int


@dataclass(frozen=True)
class SearchResultItem:
    """Metadata-enriched search result item ready for CLI, evaluation, and Backend API."""

    doc_id: int
    repo_id: int
    rank: int
    score: float
    full_name: str
    name: str
    url: str
    description: str
    language: str | None
    stars: int
    topics: Tuple[str, ...]
    updated_at: str
    snippet: str = ""
    matched_terms: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "repo_id": self.repo_id,
            "rank": self.rank,
            "score": round(self.score, 6),
            "full_name": self.full_name,
            "name": self.name,
            "url": self.url,
            "description": self.description,
            "language": self.language,
            "stars": self.stars,
            "topics": list(self.topics),
            "updated_at": self.updated_at,
            "snippet": self.snippet,
            "matched_terms": list(self.matched_terms),
        }


@dataclass(frozen=True)
class SearchResponse:
    """Top-level structured search response returned by SearchEngine."""

    query: str
    normalized_terms: List[str]
    model: str
    top_k: int
    total_matched: int
    execution_time_ms: float
    status: str  # "ok" | "empty_query" | "no_results"
    results: List[SearchResultItem]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "normalized_terms": list(self.normalized_terms),
            "model": self.model,
            "top_k": self.top_k,
            "total_matched": self.total_matched,
            "execution_time_ms": round(self.execution_time_ms, 3),
            "status": self.status,
            "results": [item.to_dict() for item in self.results],
        }