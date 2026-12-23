"""Public CoreSearchEngine integration package (Phase 8)."""

from src.engine.config import EngineConfig
from src.engine.exceptions import (
    IndexUnavailableError,
    InvalidSearchRequestError,
    SearchEngineError,
)
from src.engine.interface import CoreSearchEngine

__all__ = [
    "CoreSearchEngine",
    "EngineConfig",
    "SearchEngineError",
    "InvalidSearchRequestError",
    "IndexUnavailableError",
]