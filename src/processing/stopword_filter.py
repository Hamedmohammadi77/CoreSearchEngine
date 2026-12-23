"""Reusable English stop-word filter (Phase 3, P3-04).

Loads the configured stop-word file once and filters tokens in-order.
No stemming or lemmatization is performed. Reused directly by Phase 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, Iterable, List, Sequence

from src.processing.config import DEFAULT_STOPWORDS_PATH


@dataclass(frozen=True)
class StopwordFilterResult:
    """Filtered tokens plus basic removal statistics."""

    tokens: List[str]
    original_count: int
    remaining_count: int
    removed_count: int


def load_stopwords(path: Path = DEFAULT_STOPWORDS_PATH) -> FrozenSet[str]:
    """Load lowercase stop words from a UTF-8 file (ignores blank lines and # comments)."""
    if not path.is_file():
        raise FileNotFoundError(f"Stop-word file not found: {path}")

    words = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip().lower()
        if not line or line.startswith("#"):
            continue
        words.add(line)
    return frozenset(words)


class StopwordFilter:
    """Independent, reusable stop-word filter backed by a frozen set."""

    def __init__(
        self,
        *,
        stopwords_path: Path | None = None,
        stopwords: Iterable[str] | None = None,
    ) -> None:
        if stopwords is not None:
            self.stopwords: FrozenSet[str] = frozenset(w.strip().lower() for w in stopwords if w.strip())
        else:
            self.stopwords = load_stopwords(stopwords_path or DEFAULT_STOPWORDS_PATH)

    def is_stopword(self, token: str) -> bool:
        return token.lower() in self.stopwords

    def filter_tokens(self, tokens: Sequence[str]) -> List[str]:
        """Return non-stop-word tokens while preserving original order."""
        return [tok for tok in tokens if tok.lower() not in self.stopwords]

    def filter_with_stats(self, tokens: Sequence[str]) -> StopwordFilterResult:
        """Filter tokens and return removal statistics."""
        filtered = self.filter_tokens(tokens)
        original = len(tokens)
        remaining = len(filtered)
        return StopwordFilterResult(
            tokens=filtered,
            original_count=original,
            remaining_count=remaining,
            removed_count=original - remaining,
        )