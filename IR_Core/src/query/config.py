"""Centralized query processing configuration (Phase 5, P5-01).

Pulls text-normalization and stop-word defaults directly from Phase 3's
ProcessingConfig so documents and queries always stay in the exact same term space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.processing.config import ProcessingConfig

SUPPORTED_OVERFLOW_POLICIES = ("reject", "truncate")


def _default_processing_config() -> ProcessingConfig:
    return ProcessingConfig()


@dataclass(frozen=True)
class QueryConfig:
    """Configuration controlling query validation and shared Phase 3 text processing."""

    max_query_length: int = 500
    max_tokens: int = 32
    overflow_policy: str = "reject"  # "reject" -> too_long | "truncate" -> truncated

    # Shared single-source-of-truth defaults mirroring Phase 3
    stopwords_path: Path = field(default_factory=lambda: _default_processing_config().stopwords_path)
    remove_stopwords: bool = field(default_factory=lambda: _default_processing_config().remove_stopwords)
    min_token_length: int = field(default_factory=lambda: _default_processing_config().min_token_length)
    strip_urls: bool = field(default_factory=lambda: _default_processing_config().strip_urls)
    drop_pure_numbers: bool = field(default_factory=lambda: _default_processing_config().drop_pure_numbers)

    def __post_init__(self) -> None:
        if self.max_query_length < 1:
            raise ValueError("max_query_length must be >= 1.")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1.")
        if self.overflow_policy not in SUPPORTED_OVERFLOW_POLICIES:
            raise ValueError(
                f"Unsupported overflow_policy={self.overflow_policy!r}. "
                f"Expected one of {SUPPORTED_OVERFLOW_POLICIES}."
            )

    @classmethod
    def from_processing_config(
        cls,
        processing_config: ProcessingConfig,
        *,
        max_query_length: int = 500,
        max_tokens: int = 32,
        overflow_policy: str = "reject",
    ) -> "QueryConfig":
        """Build a QueryConfig guaranteed to mirror an explicit ProcessingConfig."""
        return cls(
            max_query_length=max_query_length,
            max_tokens=max_tokens,
            overflow_policy=overflow_policy,
            stopwords_path=processing_config.stopwords_path,
            remove_stopwords=processing_config.remove_stopwords,
            min_token_length=processing_config.min_token_length,
            strip_urls=processing_config.strip_urls,
            drop_pure_numbers=processing_config.drop_pure_numbers,
        )