"""Centralized configuration for document processing (Phase 3, P3-01).

All toggles and paths live here so Phase 3 (Document Processing) and Phase 5
(Query Processing) share identical normalization and stop-word behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

DEFAULT_STOPWORDS_PATH = Path(__file__).with_name("stopwords_en.txt")


@dataclass(frozen=True)
class ProcessingConfig:
    """Configurable preprocessing flags aligned with Phase 1 architecture."""

    # Markdown extraction toggles
    remove_code_blocks: bool = True
    keep_inline_code: bool = True
    remove_images_and_badges: bool = True
    strip_urls: bool = True
    keep_table_text: bool = True

    # Document composition (confirmed in PROJECT_SCOPE.md)
    include_repo_name: bool = True
    include_description: bool = True
    include_topics: bool = True

    # Tokenization & stop-word settings (shared with Phase 5 Query Processing)
    stopwords_path: Path = DEFAULT_STOPWORDS_PATH
    remove_stopwords: bool = True
    min_token_length: int = 1
    drop_pure_numbers: bool = True
    min_processed_tokens: int = 20

    # Storage & reporting paths
    db_path: Path = Path("data/raw/core_search.db")
    report_path: Path = Path("data/processed/processing_report.json")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "remove_code_blocks": self.remove_code_blocks,
            "keep_inline_code": self.keep_inline_code,
            "remove_images_and_badges": self.remove_images_and_badges,
            "strip_urls": self.strip_urls,
            "keep_table_text": self.keep_table_text,
            "include_repo_name": self.include_repo_name,
            "include_description": self.include_description,
            "include_topics": self.include_topics,
            "stopwords_path": str(self.stopwords_path),
            "remove_stopwords": self.remove_stopwords,
            "min_token_length": self.min_token_length,
            "drop_pure_numbers": self.drop_pure_numbers,
            "min_processed_tokens": self.min_processed_tokens,
            "db_path": str(self.db_path),
            "report_path": str(self.report_path),
        }