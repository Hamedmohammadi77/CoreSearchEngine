"""Pure single-document processing pipeline (Phase 3, P3-05).

Pipeline:
  RawDocument (raw_readme + approved metadata)
    -> MarkdownCleaner
    -> text_normalizer.tokenize
    -> StopwordFilter
    -> ProcessedDocument

Strictly side-effect free (no SQLite reads/writes) and never mutates raw_readme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from src.processing.config import ProcessingConfig
from src.processing.markdown_cleaner import MarkdownCleaner
from src.processing.stopword_filter import StopwordFilter
from src.processing.text_normalizer import join_tokens, tokenize


@dataclass(frozen=True)
class RawDocument:
    """Input contract representing one raw crawled repository document."""

    doc_id: int
    repo_id: int
    raw_readme: str
    name: str = ""
    description: str = ""
    topics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ProcessedDocument:
    """Output contract produced for one processed document."""

    doc_id: int
    repo_id: int
    processed_text: str
    tokens: List[str]
    raw_char_count: int
    cleaned_char_count: int
    raw_token_count: int
    processed_token_count: int
    stopwords_removed: int
    status: str  # "ok" | "too_short" | "empty"
    warnings: Tuple[str, ...] = ()


class DocumentProcessor:
    """Orchestrates Markdown cleaning, normalization, tokenization, and stop-word removal."""

    def __init__(
        self,
        config: ProcessingConfig | None = None,
        *,
        cleaner: MarkdownCleaner | None = None,
        stopword_filter: StopwordFilter | None = None,
    ) -> None:
        self.config = config or ProcessingConfig()
        self.cleaner = cleaner or MarkdownCleaner(self.config)
        self.stopword_filter = (
            stopword_filter
            if stopword_filter is not None
            else (StopwordFilter(stopwords_path=self.config.stopwords_path) if self.config.remove_stopwords else None)
        )

    def process(self, doc: RawDocument) -> ProcessedDocument:
        """Transform one RawDocument into a ProcessedDocument without mutating input."""
        raw_readme = doc.raw_readme or ""
        cleaned_readme = self.cleaner.clean(raw_readme)

        # Combine approved metadata fields as plain text (confirmed in PROJECT_SCOPE.md)
        parts: List[str] = []
        if self.config.include_repo_name and doc.name:
            parts.append(doc.name)
        if self.config.include_description and doc.description:
            parts.append(doc.description)
        if self.config.include_topics and doc.topics:
            parts.append(" ".join(doc.topics))
        if cleaned_readme:
            parts.append(cleaned_readme)

        combined_cleaned = " ".join(parts).strip()

        raw_tokens = tokenize(
            combined_cleaned,
            min_token_length=self.config.min_token_length,
            strip_urls=self.config.strip_urls,
        )

        if self.config.remove_stopwords and self.stopword_filter is not None:
            filtered = self.stopword_filter.filter_with_stats(raw_tokens)
            final_tokens = filtered.tokens
            removed_count = filtered.removed_count
        else:
            final_tokens = raw_tokens
            removed_count = 0

        warnings: List[str] = []
        if not cleaned_readme:
            warnings.append("empty_cleaned_readme")

        if not final_tokens:
            status = "empty"
            warnings.append("no_tokens_remaining")
        elif len(final_tokens) < self.config.min_processed_tokens:
            status = "too_short"
            warnings.append(
                f"below_min_tokens ({len(final_tokens)} < {self.config.min_processed_tokens})"
            )
        else:
            status = "ok"

        return ProcessedDocument(
            doc_id=doc.doc_id,
            repo_id=doc.repo_id,
            processed_text=join_tokens(final_tokens),
            tokens=final_tokens,
            raw_char_count=len(raw_readme),
            cleaned_char_count=len(combined_cleaned),
            raw_token_count=len(raw_tokens),
            processed_token_count=len(final_tokens),
            stopwords_removed=removed_count,
            status=status,
            warnings=tuple(warnings),
        )