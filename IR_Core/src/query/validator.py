"""Pure query input validation and sanitization (Phase 5, P5-01)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.query.config import QueryConfig

_RE_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ValidationResult:
    """Explicit outcome of validating a raw user query string."""

    ok: bool
    sanitized_query: str
    status: str  # "ok" | "empty_input" | "too_long" | "truncated"
    was_truncated: bool = False


def _strip_control_chars(text: str) -> str:
    """Replace null bytes and Unicode control/format chars with spaces."""
    return "".join(
        ch if (ch in "\n\r\t " or not unicodedata.category(ch).startswith("C")) else " "
        for ch in text
    )


def validate_query(raw_query: str, config: QueryConfig) -> ValidationResult:
    """Validate type, strip control characters, collapse whitespace, and enforce length limit.

    Raises TypeError if raw_query is not a str.
    """
    if not isinstance(raw_query, str):
        raise TypeError(f"Query must be a str, got {type(raw_query).__name__}.")

    cleaned = _strip_control_chars(raw_query)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()

    if not cleaned:
        return ValidationResult(ok=False, sanitized_query="", status="empty_input")

    if len(cleaned) > config.max_query_length:
        if config.overflow_policy == "reject":
            return ValidationResult(ok=False, sanitized_query="", status="too_long")
        truncated = cleaned[: config.max_query_length].rstrip()
        if not truncated:
            return ValidationResult(ok=False, sanitized_query="", status="empty_input")
        return ValidationResult(
            ok=True,
            sanitized_query=truncated,
            status="truncated",
            was_truncated=True,
        )

    return ValidationResult(ok=True, sanitized_query=cleaned, status="ok")