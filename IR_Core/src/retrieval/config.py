"""Centralized configuration for TF-IDF and BM25 retrieval (Phase 6, P6-01)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

SUPPORTED_MODELS = ("bm25", "tfidf")


@dataclass(frozen=True)
class RetrievalConfig:
    """Configurable retrieval hyperparameters and runtime paths."""

    default_model: str = "bm25"
    default_top_k: int = 10
    max_top_k: int = 100

    # TF-IDF settings (uses Phase 4 stored smooth_ln IDF)
    tfidf_sublinear_tf: bool = True
    tfidf_use_length_norm: bool = True
    tfidf_use_qtf: bool = True

    # Okapi BM25 settings (computes its own IDF_BM25 directly from N and df)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_use_qtf: bool = True

    # Result enrichment settings
    snippet_max_chars: int = 240

    # Storage paths (all reads are offline & read-only)
    index_db_path: Path = Path("data/index/inverted_index.db")
    metadata_db_path: Path = Path("data/raw/core_search.db")
    sanity_check_path: Path = Path("data/retrieval/sanity_check.json")

    def __post_init__(self) -> None:
        if self.default_model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported default_model={self.default_model!r}. "
                f"Expected one of {SUPPORTED_MODELS}."
            )
        if self.default_top_k < 1 or self.max_top_k < 1:
            raise ValueError("default_top_k and max_top_k must be >= 1.")
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k cannot exceed max_top_k.")
        if self.bm25_k1 < 0.0:
            raise ValueError("bm25_k1 must be >= 0.0.")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError("bm25_b must be between 0.0 and 1.0.")
        if self.snippet_max_chars < 0:
            raise ValueError("snippet_max_chars must be >= 0.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "default_model": self.default_model,
            "default_top_k": self.default_top_k,
            "max_top_k": self.max_top_k,
            "tfidf_sublinear_tf": self.tfidf_sublinear_tf,
            "tfidf_use_length_norm": self.tfidf_use_length_norm,
            "tfidf_use_qtf": self.tfidf_use_qtf,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "bm25_use_qtf": self.bm25_use_qtf,
            "snippet_max_chars": self.snippet_max_chars,
            "index_db_path": str(self.index_db_path),
            "metadata_db_path": str(self.metadata_db_path),
        }