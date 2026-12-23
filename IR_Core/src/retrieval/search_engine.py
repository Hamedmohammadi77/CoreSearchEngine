"""Thread-safe offline SearchEngine facade (Phase 6, P6-06).

Pipeline:
  Raw User Query
    -> QueryProcessor (Phase 5)
    -> Selected Retriever (TF-IDF or Okapi BM25) over in-memory InvertedIndex
    -> ResultGenerator (in-memory lightweight metadata snapshot)
    -> SearchResponse

Zero GitHub API calls, zero Markdown parsing, zero shared SQLite connection.
"""

from __future__ import annotations

import time
from typing import Dict

from src.indexing.index_model import InvertedIndex
from src.indexing.index_store import load_index_from_path
from src.query.config import QueryConfig
from src.query.query_processor import QueryProcessor
from src.retrieval.base_retriever import BaseRetriever, validate_top_k
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.config import RetrievalConfig
from src.retrieval.models import SearchResponse
from src.retrieval.result_generator import InMemoryMetadataStore, MetadataLookup, ResultGenerator
from src.retrieval.tfidf_retriever import TFIDFRetriever


class SearchEngine:
    """Clean, reusable facade orchestrating the complete offline Search Pipeline."""

    def __init__(
        self,
        *,
        index: InvertedIndex,
        metadata_lookup: MetadataLookup,
        query_processor: QueryProcessor | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.index = index
        self.query_processor = query_processor or QueryProcessor()
        self.result_generator = ResultGenerator(
            metadata_lookup,
            snippet_max_chars=self.config.snippet_max_chars,
        )
        self._retrievers: Dict[str, BaseRetriever] = {
            "tfidf": TFIDFRetriever(index, self.config),
            "bm25": BM25Retriever(index, self.config),
        }

    @classmethod
    def from_databases(
        cls,
        config: RetrievalConfig | None = None,
        *,
        query_config: QueryConfig | None = None,
    ) -> "SearchEngine":
        """Load the InvertedIndex and lightweight metadata snapshot into memory once."""
        resolved = config or RetrievalConfig()
        index = load_index_from_path(resolved.index_db_path, read_only=True)
        metadata_store = InMemoryMetadataStore.from_sqlite(resolved.metadata_db_path)
        query_processor = QueryProcessor(query_config)
        return cls(
            index=index,
            metadata_lookup=metadata_store,
            query_processor=query_processor,
            config=resolved,
        )

    def search(
        self,
        query: str,
        *,
        model: str | None = None,
        top_k: int | None = None,
    ) -> SearchResponse:
        """Execute an offline search query using 'bm25' or 'tfidf'."""
        selected_model = (model or self.config.default_model).strip().lower()
        if selected_model not in self._retrievers:
            raise ValueError(
                f"Unknown retrieval model {model!r}. "
                f"Expected one of {tuple(sorted(self._retrievers.keys()))}."
            )

        resolved_k = validate_top_k(
            self.config.default_top_k if top_k is None else top_k,
            self.config.max_top_k,
        )

        start = time.perf_counter()
        processed = self.query_processor.process(query)

        if processed.is_empty:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return self.result_generator.build_response(
                processed_query=processed,
                ranked_documents=[],
                model=selected_model,
                top_k=resolved_k,
                total_matched=0,
                execution_time_ms=elapsed_ms,
            )

        retrieval = self._retrievers[selected_model].retrieve(processed, top_k=resolved_k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return self.result_generator.build_response(
            processed_query=processed,
            ranked_documents=retrieval.ranked_documents,
            model=selected_model,
            top_k=resolved_k,
            total_matched=retrieval.total_matched,
            execution_time_ms=elapsed_ms,
        )