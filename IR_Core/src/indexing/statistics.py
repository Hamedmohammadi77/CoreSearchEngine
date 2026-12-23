"""Pure Information Retrieval statistics helpers (Phase 4, P4-02).

No database or file I/O: all functions are deterministic, finite-guarded, and
easily verified against hand-calculated toy corpora.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Dict, Sequence


def compute_term_frequencies(tokens: Sequence[str]) -> Dict[str, int]:
    """Return raw term frequency mapping {term: count} for one document's tokens."""
    return dict(Counter(tokens))


def compute_doc_length(tokens: Sequence[str]) -> int:
    """Return total token count for one document after Phase 3 preprocessing."""
    return len(tokens)


def compute_idf(total_docs: int, df: int, *, formula: str = "smooth_ln") -> float:
    """Compute Inverse Document Frequency (TF-IDF variant) safely.

    Formulas:
      - "smooth_ln":  ln((N + 1) / (df + 1)) + 1.0  (always finite & > 0 when N >= 1)
      - "classic_ln": ln(N / df)

    Returns 0.0 when total_docs <= 0 or df <= 0.
    Note: Phase 6 BM25 computes its own IDF directly from N and df.
    """
    if total_docs <= 0 or df <= 0:
        return 0.0
    if df > total_docs:
        raise ValueError(f"Document frequency df={df} cannot exceed total_docs N={total_docs}.")

    if formula == "smooth_ln":
        value = math.log((total_docs + 1) / (df + 1)) + 1.0
    elif formula == "classic_ln":
        value = math.log(total_docs / df)
    else:
        raise ValueError(f"Unsupported IDF formula: {formula!r}")

    if not math.isfinite(value):
        return 0.0
    return value


def compute_avgdl(total_tokens: int, total_docs: int) -> float:
    """Compute average document length (total_tokens / N), returning 0.0 when N == 0."""
    if total_docs <= 0 or total_tokens <= 0:
        return 0.0
    value = total_tokens / total_docs
    return value if math.isfinite(value) else 0.0


def compute_content_sha256(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of a document's processed_text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()