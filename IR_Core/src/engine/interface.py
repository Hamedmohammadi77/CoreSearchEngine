"""Single public integration facade for Backend & Android consumers (Phase 8, P8-02).

Callers import ONLY from src.engine — never from crawler, processing, indexing,
or retrieval internals. Runtime execution is 100% offline, read-only, and
thread-safe (index and lightweight metadata are loaded into memory once).
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List

from src.engine.config import EngineConfig
from src.engine.exceptions import IndexUnavailableError, InvalidSearchRequestError
from src.indexing.index_store import IndexNotBuiltError, load_index_from_path
from src.query.query_processor import QueryProcessor
from src.retrieval.config import SUPPORTED_MODELS
from src.retrieval.result_generator import InMemoryMetadataStore
from src.retrieval.search_engine import SearchEngine


class CoreSearchEngine:
    """Stable public search engine interface."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._closed = False
        self._engine: SearchEngine | None = None
        self._load_runtime()

    def _load_runtime(self) -> None:
        ret_cfg = self.config.to_retrieval_config()
        q_cfg = self.config.to_query_config()

        try:
            index = load_index_from_path(self.config.index_db_path, read_only=True)
            if index.meta.total_docs <= 0:
                raise IndexUnavailableError(
                    "Inverted index is empty (total_docs=0). Run Phase 4 index builder."
                )
            metadata_store = InMemoryMetadataStore.from_sqlite(self.config.metadata_db_path)
        except IndexUnavailableError:
            raise
        except (IndexNotBuiltError, FileNotFoundError, sqlite3.Error, ValueError) as exc:
            raise IndexUnavailableError(
                f"Search index could not be loaded: {exc}"
            ) from exc

        query_processor = QueryProcessor(q_cfg)
        self._engine = SearchEngine(
            index=index,
            metadata_lookup=metadata_store,
            query_processor=query_processor,
            config=ret_cfg,
        )

    def __enter__(self) -> "CoreSearchEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release runtime references cleanly."""
        self._engine = None
        self._closed = True

    def get_supported_models(self) -> List[str]:
        """Return selectable retrieval model identifiers."""
        return list(SUPPORTED_MODELS)

    def health_check(self) -> Dict[str, Any]:
        """Return readiness and index metadata (never exposes local file paths or secrets)."""
        if self._closed or self._engine is None:
            return {
                "status": "unavailable",
                "index_loaded": False,
                "total_docs": 0,
                "total_terms": 0,
                "avgdl": 0.0,
                "default_model": self.config.default_model,
                "supported_models": self.get_supported_models(),
                "schema_version": "",
                "built_at": "",
            }

        meta = self._engine.index.meta
        return {
            "status": "ok",
            "index_loaded": True,
            "total_docs": meta.total_docs,
            "total_terms": meta.total_terms,
            "avgdl": round(meta.avgdl, 4),
            "default_model": self.config.default_model,
            "supported_models": self.get_supported_models(),
            "schema_version": meta.schema_version,
            "built_at": meta.built_at,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        model: str | None = None,
    ) -> Dict[str, Any]:
        """Execute an offline search and return a JSON-serializable response dict.

        - Empty / whitespace / punctuation / stop-word-only query -> status="empty_query", results=[]
        - Valid query with no matches                             -> status="no_results", results=[]
        - Invalid type / length / top_k / unknown model           -> raises InvalidSearchRequestError
        - Closed / unavailable index                              -> raises IndexUnavailableError
        """
        if self._closed or self._engine is None:
            raise IndexUnavailableError("Search engine is closed or index is unavailable.")

        if not isinstance(query, str):
            raise InvalidSearchRequestError(
                f"Parameter 'query' must be a string, got {type(query).__name__}."
            )

        selected_model = (
            self.config.default_model
            if model is None
            else (model.strip().lower() if isinstance(model, str) else "")
        )
        if selected_model not in SUPPORTED_MODELS:
            raise InvalidSearchRequestError(
                f"Unsupported model {model!r}. Expected one of {self.get_supported_models()}."
            )

        resolved_k = self.config.default_top_k if top_k is None else top_k
        if isinstance(resolved_k, bool) or not isinstance(resolved_k, int):
            raise InvalidSearchRequestError(
                f"Parameter 'top_k' must be an integer, got {type(resolved_k).__name__}."
            )
        if resolved_k <= 0 or resolved_k > self.config.max_top_k:
            raise InvalidSearchRequestError(
                f"Parameter 'top_k' must be between 1 and {self.config.max_top_k}, got {resolved_k}."
            )

        # Reject overly long queries explicitly with structured InvalidSearchRequestError
        processed = self._engine.query_processor.process(query)
        if processed.status == "too_long":
            raise InvalidSearchRequestError(
                f"Query exceeds maximum allowed length ({self.config.max_query_length} chars) "
                f"or token count ({self.config.max_tokens} tokens)."
            )

        try:
            response = self._engine.search(query, model=selected_model, top_k=resolved_k)
        except ValueError as exc:
            raise InvalidSearchRequestError(str(exc)) from exc

        return response.to_dict()