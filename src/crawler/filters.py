"""Two-stage validation, filtering, and deduplication (Phase 2, P2-05).

Stage A (pre-fetch): deduplicates strictly by GitHub numeric repo_id, checks
fork/archived/stars, and excludes awesome-* curated lists in Python.

Stage B (post-fetch): strips Markdown noise ONLY into a temporary in-memory copy
to measure readable prose length, link density, and English language likelihood.
The caller always persists the untouched raw_readme.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import AbstractSet, FrozenSet

from src.crawler.config import CrawlerConfig
from src.crawler.repo_searcher import RepoCandidate

# ---------------------------------------------------------------------------
# Compiled regexes used strictly for temporary in-memory validation stripping
# ---------------------------------------------------------------------------
_RE_FENCED_BACKTICK = re.compile(r"```.*?```|```.*$", re.DOTALL)
_RE_FENCED_TILDE = re.compile(r"~~~.*?~~~|~~~.*$", re.DOTALL)
_RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_LINKED_IMAGE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_RE_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_RE_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_RE_RAW_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_INLINE_CODE = re.compile(r"`[^`]*`")
_RE_MD_SYMBOLS = re.compile(r"[#>*_|~]+")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_RE_BULLET_LINK_LINE = re.compile(r"^\s*[-*+]\s+\[[^\]]+\]\(https?://[^)]+\)", re.IGNORECASE)

_AWESOME_TOPICS: FrozenSet[str] = frozenset({"awesome", "awesome-list"})

# Unambiguous English function words for zero-dependency language detection
_ENGLISH_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "not",
        "you", "can", "your", "will", "have", "use", "using", "how", "into",
        "all", "when", "more", "also", "only", "which", "then", "than", "been",
        "were", "has", "had", "was", "but", "its", "our", "their", "should",
        "would", "could", "each", "between", "about", "after", "before",
        "through", "where", "while", "other", "does", "need", "make", "like",
        "here", "some", "such", "both", "very", "just", "most", "any", "may",
    }
)

# Distinctive Latin-script non-English function words (avoiding ambiguous overlaps)
_NON_ENGLISH_LATIN_WORDS: FrozenSet[str] = frozenset(
    {
        # German
        "der", "und", "nicht", "ist", "ein", "eine", "für", "mit", "wird", "können",
        # French
        "les", "une", "dans", "pour", "avec", "sont", "nous", "vous", "cette", "mais",
        # Spanish / Portuguese
        "los", "las", "una", "para", "como", "está", "también", "não", "uma", "são", "você",
        # Italian
        "della", "degli", "sono", "nella", "questo", "questa",
        # Polish
        "nie", "jest", "się", "oraz", "przez",
        # Turkish
        "bir", "için", "olarak", "veya",
        # Dutch
        "het", "een", "voor", "zijn", "wordt",
        # Indonesian / Malay
        "yang", "dan", "dengan", "untuk", "ini",
    }
)


@dataclass(frozen=True)
class FilterDecision:
    """Explicit keep/skip decision returned by filter checks."""

    passed: bool
    reason: str | None = None
    detail: str = ""


def strip_for_validation(raw_readme: str) -> str:
    """Return a temporary noise-stripped copy strictly for length/English checks.

    Never store this output as raw_readme or processed_text.
    """
    text = _RE_FENCED_BACKTICK.sub(" ", raw_readme)
    text = _RE_FENCED_TILDE.sub(" ", text)
    text = _RE_HTML_COMMENT.sub(" ", text)
    text = _RE_LINKED_IMAGE.sub(" ", text)
    text = _RE_IMAGE.sub(" ", text)

    # Keep anchor text only if it is meaningful text rather than a raw URL
    def _replace_link(match: re.Match[str]) -> str:
        anchor = match.group(1).strip()
        if not anchor or _RE_RAW_URL.fullmatch(anchor):
            return " "
        return f" {anchor} "

    text = _RE_MD_LINK.sub(_replace_link, text)
    text = _RE_RAW_URL.sub(" ", text)
    text = _RE_HTML_TAG.sub(" ", text)
    text = _RE_INLINE_CODE.sub(" ", text)
    text = _RE_MD_SYMBOLS.sub(" ", text)
    return _RE_WHITESPACE.sub(" ", text).strip()


def is_link_only_list(raw_readme: str, *, min_lines: int = 10, max_link_ratio: float = 0.75) -> bool:
    """Detect curated link-directory READMEs dominated by bulleted external links."""
    stripped_code = _RE_FENCED_BACKTICK.sub("", raw_readme)
    stripped_code = _RE_FENCED_TILDE.sub("", stripped_code)
    non_empty_lines = [line for line in stripped_code.splitlines() if line.strip()]
    if len(non_empty_lines) < min_lines:
        return False
    link_lines = sum(1 for line in non_empty_lines if _RE_BULLET_LINK_LINE.match(line))
    return (link_lines / len(non_empty_lines)) > max_link_ratio


def is_probably_english(cleaned_text: str) -> bool:
    """Lightweight zero-dependency English check on temporarily cleaned text.

    Rejects non-Latin scripts (Chinese/Japanese/Korean/Cyrillic/Arabic/etc.)
    and Latin-script READMEs dominated by non-English function words.
    """
    alpha_chars = [ch for ch in cleaned_text if ch.isalpha()]
    if len(alpha_chars) < 30:
        return False

    latin_chars = sum(1 for ch in alpha_chars if ord(ch) < 0x0250)
    if (latin_chars / len(alpha_chars)) < 0.85:
        return False

    words = [w.lower() for w in _RE_WORD.findall(cleaned_text)]
    if not words:
        return False

    eng_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    foreign_hits = sum(1 for w in words if w in _NON_ENGLISH_LATIN_WORDS)

    if eng_hits < 5 or (eng_hits / len(words)) < 0.08:
        return False
    if foreign_hits > (eng_hits * 0.5):
        return False
    return True


class CandidateFilter:
    """Applies Stage A (pre-fetch) and Stage B (post-fetch) repository rules."""

    def __init__(self, config: CrawlerConfig) -> None:
        self.config = config

    def check_candidate(
        self,
        candidate: RepoCandidate,
        seen_repo_ids: AbstractSet[int],
    ) -> FilterDecision:
        """Stage A: fast metadata filter executed before calling the README endpoint."""
        if candidate.repo_id in seen_repo_ids:
            return FilterDecision(False, "duplicate_repo_id", f"repo_id={candidate.repo_id}")

        if candidate.is_fork:
            return FilterDecision(False, "is_fork", candidate.full_name)

        if candidate.is_archived:
            return FilterDecision(False, "is_archived", candidate.full_name)

        if candidate.stars < self.config.min_stars:
            return FilterDecision(
                False,
                "below_star_threshold",
                f"stars={candidate.stars} < {self.config.min_stars}",
            )

        if "awesome" in candidate.name.lower() or any(t in _AWESOME_TOPICS for t in candidate.topics):
            return FilterDecision(False, "awesome_list", candidate.full_name)

        return FilterDecision(True)

    def check_readme(
        self,
        raw_readme: str,
        readme_sha256: str,
        seen_readme_hashes: AbstractSet[str],
    ) -> FilterDecision:
        """Stage B: quality and English filter on raw README (leaves raw_readme untouched)."""
        if not raw_readme or not raw_readme.strip():
            return FilterDecision(False, "missing_readme", "Empty README text.")

        if readme_sha256 in seen_readme_hashes:
            return FilterDecision(False, "duplicate_readme_hash", readme_sha256[:12])

        if is_link_only_list(raw_readme):
            return FilterDecision(False, "awesome_list", "link_only_list")

        cleaned = strip_for_validation(raw_readme)
        word_count = len(cleaned.split())

        if len(cleaned) < self.config.min_readme_chars or word_count < self.config.min_readme_words:
            return FilterDecision(
                False,
                "too_short",
                f"cleaned_chars={len(cleaned)}, words={word_count}",
            )

        if not is_probably_english(cleaned):
            return FilterDecision(False, "non_english", "Failed English prose heuristic.")

        return FilterDecision(True)