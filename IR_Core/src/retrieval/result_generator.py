"""Metadata enrichment and SearchResponse construction (Phase 6, P6-05).

Decoupled completely from TF-IDF and BM25 scoring. Loads only lightweight
repository metadata (never raw_readme) in read-only mode.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Protocol, Tuple

from src.query.models import ProcessedQuery
from src.retrieval.models import RankedDocument, SearchResponse, SearchResultItem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RepositoryMetadata:
    """Lightweight metadata displayed in search results (excludes raw_readme)."""

    doc_id: int
    repo_id: int
    full_name: str
    name: str
    url: str
    description: str
    language: str | None
    stars: int
    topics: Tuple[str, ...]
    updated_at: str


class MetadataLookup(Protocol):
    """Read-only metadata lookup interface consumed by ResultGenerator."""

    def get_many(self, doc_ids: Iterable[int]) -> Dict[int, RepositoryMetadata]:
        ...


def _parse_topics(topics_json: str | None) -> Tuple[str, ...]:
    if not topics_json:
        return ()
    try:
        parsed = json.loads(topics_json)
        if isinstance(parsed, list):
            return tuple(str(t) for t in parsed if isinstance(t, str) and t.strip())
    except ValueError:
        pass
    return ()


def _build_snippet(description: str, max_chars: int) -> str:
    """Build a clean plain-text excerpt from repository description."""
    if max_chars <= 0:
        return ""
    text = " ".join((description or "").split())
    if not text or len(text) <= max_chars:
        return text
    cutoff = text[: max_chars - 1].rsplit(" ", 1)[0]
    if not cutoff:
        cutoff = text[: max_chars - 1]
    return f"{cutoff.rstrip('.,;: ')}…"


class InMemoryMetadataStore:
    """Thread-safe in-memory metadata snapshot loaded once from SQLite (read-only)."""

    def __init__(self, records: Mapping[int, RepositoryMetadata]) -> None:
        self._records: Dict[int, RepositoryMetadata] = dict(records)

    @classmethod
    def from_sqlite(cls, db_path: Path | str) -> "InMemoryMetadataStore":
        target = Path(db_path)
        if not target.is_file():
            raise FileNotFoundError(f"Metadata database not found: {target}")

        uri = f"{target.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT doc_id, repo_id, full_name, name, url, description,
                       language, stars, topics_json, updated_at
                FROM repositories
                """
            ).fetchall()
        finally:
            conn.close()

        records: Dict[int, RepositoryMetadata] = {}
        for row in rows:
            doc_id = int(row["doc_id"])
            records[doc_id] = RepositoryMetadata(
                doc_id=doc_id,
                repo_id=int(row["repo_id"]),
                full_name=str(row["full_name"] or ""),
                name=str(row["name"] or ""),
                url=str(row["url"] or ""),
                description=str(row["description"] or ""),
                language=str(row["language"]) if row["language"] is not None else None,
                stars=int(row["stars"] or 0),
                topics=_parse_topics(row["topics_json"]),
                updated_at=str(row["updated_at"] or ""),
            )
        return cls(records)

    def get_many(self, doc_ids: Iterable[int]) -> Dict[int, RepositoryMetadata]:
        out: Dict[int, RepositoryMetadata] = {}
        for doc_id in doc_ids:
            meta = self._records.get(doc_id)
            if meta is not None:
                out[doc_id] = meta
        return out


class ResultGenerator:
    """Enriches Top-K RankedDocuments into a structured SearchResponse."""

    def __init__(self, metadata_lookup: MetadataLookup, *, snippet_max_chars: int = 240) -> None:
        self._metadata = metadata_lookup
        self.snippet_max_chars = snippet_max_chars

    def build_response(
        self,
        *,
        processed_query: ProcessedQuery,
        ranked_documents: List[RankedDocument],
        model: str,
        top_k: int,
        total_matched: int,
        execution_time_ms: float,
    ) -> SearchResponse:
        if processed_query.is_empty:
            return SearchResponse(
                query=processed_query.raw_query,
                normalized_terms=[],
                model=model,
                top_k=top_k,
                total_matched=0,
                execution_time_ms=execution_time_ms,
                status="empty_query",
                results=[],
            )

        if not ranked_documents:
            return SearchResponse(
                query=processed_query.raw_query,
                normalized_terms=list(processed_query.tokens),
                model=model,
                top_k=top_k,
                total_matched=0,
                execution_time_ms=execution_time_ms,
                status="no_results",
                results=[],
            )

        meta_map = self._metadata.get_many(doc.doc_id for doc in ranked_documents)
        items: List[SearchResultItem] = []

        for ranked in ranked_documents:
            meta = meta_map.get(ranked.doc_id)
            if meta is None:
                logger.warning("Missing repository metadata for doc_id=%d; skipping result.", ranked.doc_id)
                continue

            items.append(
                SearchResultItem(
                    doc_id=ranked.doc_id,
                    repo_id=meta.repo_id,
                    rank=len(items) + 1,
                    score=ranked.score,
                    full_name=meta.full_name,
                    name=meta.name,
                    url=meta.url,
                    description=meta.description,
                    language=meta.language,
                    stars=meta.stars,
                    topics=meta.topics,
                    updated_at=meta.updated_at,
                    snippet=_build_snippet(meta.description, self.snippet_max_chars),
                    matched_terms=ranked.matched_terms,
                )
            )

        status = "ok" if items else "no_results"
        return SearchResponse(
            query=processed_query.raw_query,
            normalized_terms=list(processed_query.tokens),
            model=model,
            top_k=top_k,
            total_matched=total_matched if items else 0,
            execution_time_ms=execution_time_ms,
            status=status,
            results=items,
        )