"""Stateless QueryProcessor reusing Phase 3 text processing directly (Phase 5, P5-03).

Pipeline:
  Raw User Query
    -> validate_query
    -> src.processing.text_normalizer (normalize_text + tokenize)
    -> src.processing.stopword_filter (StopwordFilter)
    -> Query Term Stats (unique_terms + term_frequencies)
    -> ProcessedQuery

Zero SQLite, zero Inverted Index, zero Markdown parsing, zero network access.
"""

from __future__ import annotations

from collections import Counter
from typing import List

from src.processing.stopword_filter import StopwordFilter
from src.processing.text_normalizer import normalize_text, tokenize
from src.query.config import QueryConfig
from src.query.models import ProcessedQuery
from src.query.validator import validate_query


class QueryProcessor:
    """Converts raw user queries into ProcessedQuery objects matching Phase 3 terms."""

    def __init__(
        self,
        config: QueryConfig | None = None,
        *,
        stopword_filter: StopwordFilter | None = None,
    ) -> None:
        self.config = config or QueryConfig()
        # Load stop-word file once at initialization (never per query).
        self._stopword_filter: StopwordFilter | None = (
            stopword_filter
            if stopword_filter is not None
            else (
                StopwordFilter(stopwords_path=self.config.stopwords_path)
                if self.config.remove_stopwords
                else None
            )
        )

    def process(self, raw_query: str) -> ProcessedQuery:
        """Validate, normalize, tokenize, and structure a single raw user query."""
        validation = validate_query(raw_query, self.config)
        if not validation.ok:
            return ProcessedQuery(
                raw_query=raw_query,
                normalized_text="",
                tokens=[],
                unique_terms=[],
                term_frequencies={},
                removed_stopwords=[],
                is_empty=True,
                status=validation.status,
            )

        normalized = normalize_text(
            validation.sanitized_query,
            strip_urls=self.config.strip_urls,
        )
        raw_tokens = tokenize(
            validation.sanitized_query,
            min_token_length=self.config.min_token_length,
            strip_urls=self.config.strip_urls,
            drop_pure_numbers=self.config.drop_pure_numbers,
        )

        if not raw_tokens:
            return ProcessedQuery(
                raw_query=raw_query,
                normalized_text=normalized,
                tokens=[],
                unique_terms=[],
                term_frequencies={},
                removed_stopwords=[],
                is_empty=True,
                status="only_punctuation",
            )

        kept_tokens: List[str] = []
        removed_stopwords: List[str] = []
        if self.config.remove_stopwords and self._stopword_filter is not None:
            for tok in raw_tokens:
                if self._stopword_filter.is_stopword(tok):
                    removed_stopwords.append(tok)
                else:
                    kept_tokens.append(tok)
        else:
            kept_tokens = list(raw_tokens)

        if not kept_tokens:
            return ProcessedQuery(
                raw_query=raw_query,
                normalized_text=normalized,
                tokens=[],
                unique_terms=[],
                term_frequencies={},
                removed_stopwords=removed_stopwords,
                is_empty=True,
                status="only_stopwords",
            )

        was_truncated = validation.was_truncated
        if len(kept_tokens) > self.config.max_tokens:
            if self.config.overflow_policy == "reject":
                return ProcessedQuery(
                    raw_query=raw_query,
                    normalized_text=normalized,
                    tokens=[],
                    unique_terms=[],
                    term_frequencies={},
                    removed_stopwords=removed_stopwords,
                    is_empty=True,
                    status="too_long",
                )
            kept_tokens = kept_tokens[: self.config.max_tokens]
            was_truncated = True

        unique_terms = list(dict.fromkeys(kept_tokens))
        term_frequencies = dict(Counter(kept_tokens))
        status = "truncated" if was_truncated else "ok"

        return ProcessedQuery(
            raw_query=raw_query,
            normalized_text=normalized,
            tokens=kept_tokens,
            unique_terms=unique_terms,
            term_frequencies=term_frequencies,
            removed_stopwords=removed_stopwords,
            is_empty=False,
            status=status,
        )