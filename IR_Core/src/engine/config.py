"""Final runtime configuration with Phase 7 recommended defaults (Phase 8, P8-01).

Defaults reflect docs/reports/EVALUATION_REPORT.md:
  - default_model = "tfidf" (sublinear_tf=True, use_length_norm=True -> MAP=0.4721)
  - tuned bm25    = k1=2.0, b=0.75 (MAP=0.3846, improved 14/20 queries vs baseline)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.query.config import QueryConfig
from src.retrieval.config import SUPPORTED_MODELS, RetrievalConfig


@dataclass(frozen=True)
class EngineConfig:
    """Runtime configuration for the public CoreSearchEngine facade."""

    # Paths (opened strictly read-only at runtime)
    index_db_path: Path = Path("data/index/inverted_index.db")
    metadata_db_path: Path = Path("data/raw/core_search.db")
    read_only: bool = True

    # Phase 7 recommended defaults
    default_model: str = "tfidf"
    default_top_k: int = 10
    max_top_k: int = 100

    # TF-IDF settings (winning Phase 7 configuration)
    tfidf_sublinear_tf: bool = True
    tfidf_use_length_norm: bool = True
    tfidf_use_qtf: bool = True

    # Tuned Okapi BM25 settings (best Phase 7 BM25 grid point)
    bm25_k1: float = 2.0
    bm25_b: float = 0.75
    bm25_use_qtf: bool = True

    # Query validation & snippet bounds
    max_query_length: int = 500
    max_tokens: int = 32
    snippet_max_chars: int = 240

    def __post_init__(self) -> None:
        if self.default_model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported default_model={self.default_model!r}. "
                f"Expected one of {SUPPORTED_MODELS}."
            )
        if self.default_top_k < 1 or self.max_top_k < 1 or self.default_top_k > self.max_top_k:
            raise ValueError("Invalid top_k bounds in EngineConfig.")
        if not self.read_only:
            raise ValueError("CoreSearchEngine runtime config requires read_only=True.")

    def to_retrieval_config(self) -> RetrievalConfig:
        return RetrievalConfig(
            default_model=self.default_model,
            default_top_k=self.default_top_k,
            max_top_k=self.max_top_k,
            tfidf_sublinear_tf=self.tfidf_sublinear_tf,
            tfidf_use_length_norm=self.tfidf_use_length_norm,
            tfidf_use_qtf=self.tfidf_use_qtf,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            bm25_use_qtf=self.bm25_use_qtf,
            snippet_max_chars=self.snippet_max_chars,
            index_db_path=self.index_db_path,
            metadata_db_path=self.metadata_db_path,
        )

    def to_query_config(self) -> QueryConfig:
        return QueryConfig(
            max_query_length=self.max_query_length,
            max_tokens=self.max_tokens,
            overflow_policy="reject",
        )

    @classmethod
    def from_env(cls) -> "EngineConfig":
        """Build EngineConfig allowing optional environment-variable overrides."""
        default_model = os.getenv("SEARCH_DEFAULT_MODEL", "tfidf").strip().lower()
        default_top_k = int(os.getenv("SEARCH_DEFAULT_TOP_K", "10"))
        max_top_k = int(os.getenv("SEARCH_MAX_TOP_K", "100"))
        index_path = Path(os.getenv("SEARCH_INDEX_DB_PATH", "data/index/inverted_index.db"))
        meta_path = Path(os.getenv("SEARCH_METADATA_DB_PATH", "data/raw/core_search.db"))

        return cls(
            index_db_path=index_path,
            metadata_db_path=meta_path,
            default_model=default_model,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )