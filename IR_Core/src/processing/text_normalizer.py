"""Shared deterministic text normalizer and tokenizer (Phase 3, P3-03).

Reused directly by Phase 5 (Query Processing) so indexed terms and query
terms undergo the exact same normalization and tokenization rules.
Zero Markdown parsing and zero SQLite dependencies.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Sequence

_RE_RAW_URL = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
_RE_POSSESSIVE_S = re.compile(r"(?<=[a-z0-9])['’]s\b")
_RE_WHITESPACE = re.compile(r"\s+")

# Tech-aware tokenizer (ordered from most specific to general):
#   1. Special Game Dev / programming tokens: c++, g++, c#, f#, a*, .net
#   2. Dotted tech names/files with safe suffixes: node.js, three.js, asp.net, socket.io, etc.
#   3. Standard alphanumeric tokens (splits hyphens, slashes, underscores, dashes cleanly
#      so "object-pooling" -> ["object", "pooling"] and "foo/bar" -> ["foo", "bar"])
_RE_TOKEN = re.compile(
    r"(?<![a-z0-9])(?:"
    r"c\+\+|g\+\+|c#|f#|a\*|\.net"
    r")(?![a-z0-9])"
    r"|"
    r"\b[a-z][a-z0-9]*(?:\.(?:js|ts|net|io|py|cs|rs|cpp|glsl|hlsl|shader|md|json|xml|yaml|yml|toml))+\b"
    r"|"
    r"[a-z0-9]+"
)


def _strip_control_chars(text: str) -> str:
    """Replace non-printable control characters (except whitespace) with spaces."""
    return "".join(
        ch if (ch in "\n\r\t " or not unicodedata.category(ch).startswith("C")) else " "
        for ch in text
    )


def normalize_text(text: str, *, strip_urls: bool = True) -> str:
    """Apply deterministic NFKC normalization, control-char cleanup, and lowercasing."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = _strip_control_chars(normalized)
    normalized = normalized.lower()

    if strip_urls:
        normalized = _RE_RAW_URL.sub(" ", normalized)

    normalized = _RE_POSSESSIVE_S.sub("", normalized)
    return _RE_WHITESPACE.sub(" ", normalized).strip()


def tokenize(
    text: str,
    *,
    min_token_length: int = 1,
    strip_urls: bool = True,
    drop_pure_numbers: bool = True,
) -> List[str]:
    """Normalize and tokenize text deterministically without gluing adjacent words.

    Examples:
      "How to implement Object-Pooling in Unity?" -> ["how", "to", "implement", "object", "pooling", "in", "unity"]
      "A* pathfinding in C# & .NET (Node.js/API)" -> ["a*", "pathfinding", "in", "c#", ".net", "node.js", "api"]
      "Godot 4.0 and UE5 in 2026"                 -> ["godot", "ue5"] (when drop_pure_numbers=True)
    """
    normalized = normalize_text(text, strip_urls=strip_urls)
    if not normalized:
        return []

    tokens = _RE_TOKEN.findall(normalized)
    if drop_pure_numbers:
        tokens = [tok for tok in tokens if not tok.isdigit()]
    if min_token_length > 1:
        tokens = [tok for tok in tokens if len(tok) >= min_token_length]
    return tokens


def join_tokens(tokens: Sequence[str]) -> str:
    """Serialize normalized tokens as a single-space-delimited string."""
    return " ".join(tokens)
