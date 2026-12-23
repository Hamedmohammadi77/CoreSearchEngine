"""In-memory Inverted Index data models and decoupled read interface (Phase 4, P4-03).

Downstream retrieval modules (Phase 6) consume InvertedIndex through these clean
methods without touching SQLite tables or embedding SQL queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Mapping, Tuple


@dataclass(frozen=True)
class ProcessedIndexInput:
    """Input document contract consumed from Phase 3 processed storage."""

    doc_id: int
    repo_id: int
    processed_text: str


@dataclass(frozen=True)
class Posting:
    """Single postings-list entry storing raw term frequency inside a document."""

    doc_id: int
    tf: int


@dataclass(frozen=True)
class TermStats:
    """Lightweight vocabulary entry statistics (without postings list)."""

    term: str
    df: int
    idf: float


@dataclass(frozen=True)
class TermEntry:
    """Full vocabulary entry including deterministically sorted postings."""

    term: str
    df: int
    idf: float
    postings: Tuple[Posting, ...]


@dataclass(frozen=True)
class DocStats:
    """Per-document index metadata needed for normalization and updates."""

    doc_id: int
    repo_id: int
    doc_length: int
    content_sha256: str = ""
    indexed_at: str = ""


@dataclass(frozen=True)
class IndexMeta:
    """Corpus-level metadata for the built Inverted Index."""

    total_docs: int
    total_terms: int
    total_tokens: int
    avgdl: float
    idf_formula: str
    schema_version: str = "1.0"
    built_at: str = ""
    source_dataset_sha256: str = ""


class InvertedIndex:
    """Thread-safe read-oriented snapshot of the Inverted Index held in memory."""

    def __init__(
        self,
        *,
        meta: IndexMeta,
        terms: Mapping[str, TermEntry],
        docs: Mapping[int, DocStats],
    ) -> None:
        self.meta: IndexMeta = meta
        self._terms: Dict[str, TermEntry] = dict(terms)
        self._docs: Dict[int, DocStats] = dict(docs)
        self._total_postings: int = sum(len(entry.postings) for entry in self._terms.values())

    def has_term(self, term: str) -> bool:
        return term in self._terms

    def get_postings(self, term: str) -> Tuple[Posting, ...]:
        entry = self._terms.get(term)
        return entry.postings if entry is not None else ()

    def get_term_stats(self, term: str) -> TermStats | None:
        entry = self._terms.get(term)
        if entry is None:
            return None
        return TermStats(term=entry.term, df=entry.df, idf=entry.idf)

    def get_term_entry(self, term: str) -> TermEntry | None:
        return self._terms.get(term)

    def get_doc_stats(self, doc_id: int) -> DocStats | None:
        return self._docs.get(doc_id)

    def get_doc_length(self, doc_id: int) -> int | None:
        stats = self._docs.get(doc_id)
        return stats.doc_length if stats is not None else None

    def get_repo_id(self, doc_id: int) -> int | None:
        stats = self._docs.get(doc_id)
        return stats.repo_id if stats is not None else None

    def doc_ids(self) -> Tuple[int, ...]:
        return tuple(sorted(self._docs.keys()))

    def iter_terms(self) -> Iterator[TermEntry]:
        for term in sorted(self._terms.keys()):
            yield self._terms[term]

    def iter_doc_stats(self) -> Iterator[DocStats]:
        for doc_id in sorted(self._docs.keys()):
            yield self._docs[doc_id]

    def total_postings(self) -> int:
        return self._total_postings