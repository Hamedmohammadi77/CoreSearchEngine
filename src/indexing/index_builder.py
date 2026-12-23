"""Pure Inverted Index builder (Phase 4, P4-04).

Transforms Phase 3 ProcessedIndexInput documents into an in-memory InvertedIndex.
Strictly free of SQLite I/O so it can be unit tested directly on toy corpora.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Set, Tuple

from src.indexing.config import IndexConfig
from src.indexing.index_model import (
    DocStats,
    IndexMeta,
    InvertedIndex,
    Posting,
    ProcessedIndexInput,
    TermEntry,
)
from src.indexing.statistics import (
    compute_avgdl,
    compute_content_sha256,
    compute_doc_length,
    compute_idf,
    compute_term_frequencies,
)

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SkippedDocument:
    """Explicit record of a document skipped during index construction."""

    doc_id: int
    repo_id: int
    reason: str


@dataclass(frozen=True)
class BuildResult:
    """Output of a pure Inverted Index build."""

    index: InvertedIndex
    skipped_documents: Tuple[SkippedDocument, ...]


class IndexBuilder:
    """Builds a deterministic unigram InvertedIndex from processed token strings."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config or IndexConfig()

    def build(
        self,
        documents: Iterable[ProcessedIndexInput],
        *,
        source_dataset_sha256: str = "",
        built_at: str | None = None,
    ) -> BuildResult:
        """Build an InvertedIndex from processed documents.

        - Skips empty or too-short documents cleanly (without inflating N / avgdl).
        - Raises ValueError on duplicate doc_id or duplicate repo_id.
        - Sorts postings deterministically by doc_id ascending.
        """
        timestamp = built_at or _utc_now_iso()
        seen_doc_ids: Set[int] = set()
        seen_repo_ids: Set[int] = set()

        postings_map: Dict[str, List[Posting]] = defaultdict(list)
        docs_map: Dict[int, DocStats] = {}
        skipped: List[SkippedDocument] = []
        total_tokens = 0

        for doc in documents:
            if doc.doc_id in seen_doc_ids:
                raise ValueError(f"Duplicate doc_id encountered during index build: {doc.doc_id}")
            if doc.repo_id in seen_repo_ids:
                raise ValueError(f"Duplicate repo_id encountered during index build: {doc.repo_id}")
            seen_doc_ids.add(doc.doc_id)
            seen_repo_ids.add(doc.repo_id)

            raw_text = (doc.processed_text or "").strip()
            if not raw_text:
                logger.info("Skipping empty document doc_id=%d repo_id=%d", doc.doc_id, doc.repo_id)
                skipped.append(SkippedDocument(doc.doc_id, doc.repo_id, "empty_processed_text"))
                continue

            # Strictly consume Phase 3 whitespace-delimited tokens (no re-tokenization).
            tokens = raw_text.split()
            doc_length = compute_doc_length(tokens)
            if doc_length < self.config.min_doc_tokens:
                logger.info(
                    "Skipping short document doc_id=%d repo_id=%d (tokens=%d < %d)",
                    doc.doc_id,
                    doc.repo_id,
                    doc_length,
                    self.config.min_doc_tokens,
                )
                skipped.append(SkippedDocument(doc.doc_id, doc.repo_id, "below_min_doc_tokens"))
                continue

            tf_map = compute_term_frequencies(tokens)
            for term, tf in tf_map.items():
                postings_map[term].append(Posting(doc_id=doc.doc_id, tf=tf))

            docs_map[doc.doc_id] = DocStats(
                doc_id=doc.doc_id,
                repo_id=doc.repo_id,
                doc_length=doc_length,
                content_sha256=compute_content_sha256(raw_text),
                indexed_at=timestamp,
            )
            total_tokens += doc_length

        total_docs = len(docs_map)
        total_terms = len(postings_map)
        avgdl = compute_avgdl(total_tokens, total_docs)

        terms_map: Dict[str, TermEntry] = {}
        for term in sorted(postings_map.keys()):
            sorted_postings = tuple(sorted(postings_map[term], key=lambda p: p.doc_id))
            df = len(sorted_postings)
            idf = compute_idf(total_docs, df, formula=self.config.idf_formula)
            terms_map[term] = TermEntry(
                term=term,
                df=df,
                idf=idf,
                postings=sorted_postings,
            )

        meta = IndexMeta(
            total_docs=total_docs,
            total_terms=total_terms,
            total_tokens=total_tokens,
            avgdl=avgdl,
            idf_formula=self.config.idf_formula,
            schema_version=self.config.schema_version,
            built_at=timestamp,
            source_dataset_sha256=source_dataset_sha256,
        )

        return BuildResult(
            index=InvertedIndex(meta=meta, terms=terms_map, docs=docs_map),
            skipped_documents=tuple(skipped),
        )