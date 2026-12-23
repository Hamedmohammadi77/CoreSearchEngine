"""Public typed exceptions for CoreSearchEngine (Phase 8, P8-02)."""

from __future__ import annotations

from typing import Any, Dict


class SearchEngineError(Exception):
    """Base exception carrying a stable machine-readable error code."""

    default_code = "search_engine_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code: str = code or self.default_code
        self.message: str = message

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": "error",
            "error": {
                "code": self.code,
                "message": self.message,
            },
        }


class InvalidSearchRequestError(SearchEngineError):
    """Raised on invalid query type, length, top_k, or model parameters (HTTP 400)."""

    default_code = "invalid_request"


class IndexUnavailableError(SearchEngineError):
    """Raised when the SQLite index/metadata DB is missing, corrupt, or closed (HTTP 503)."""

    default_code = "index_unavailable"
