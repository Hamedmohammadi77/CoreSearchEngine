"""Centralized configuration for Inverted Index construction (Phase 4, P4-01)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

SUPPORTED_IDF_FORMULAS = ("smooth_ln", "classic_ln")


@dataclass(frozen=True)
class IndexConfig:
    """Configuration for building, storing, and verifying the SQLite Inverted Index."""

    # Source corpus (read-only) and standalone index DB
    source_db_path: Path = Path("data/raw/core_search.db")
    index_db_path: Path = Path("data/index/inverted_index.db")
    report_path: Path = Path("data/index/index_report.json")

    # IR statistics & schema metadata
    #   "smooth_ln"  -> ln((N + 1) / (df + 1)) + 1.0   (default, always > 0)
    #   "classic_ln" -> ln(N / df)
    # Note: Phase 6 BM25 computes its own IDF directly from N and df.
    idf_formula: str = "smooth_ln"
    schema_version: str = "1.0"
    min_doc_tokens: int = 1
    batch_size: int = 1000

    def __post_init__(self) -> None:
        if self.idf_formula not in SUPPORTED_IDF_FORMULAS:
            raise ValueError(
                f"Unsupported idf_formula={self.idf_formula!r}. "
                f"Expected one of {SUPPORTED_IDF_FORMULAS}."
            )
        if self.min_doc_tokens < 1:
            raise ValueError("min_doc_tokens must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_db_path": str(self.source_db_path),
            "index_db_path": str(self.index_db_path),
            "report_path": str(self.report_path),
            "idf_formula": self.idf_formula,
            "schema_version": self.schema_version,
            "min_doc_tokens": self.min_doc_tokens,
            "batch_size": self.batch_size,
        }