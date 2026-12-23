"""Markdown-to-plain-text extractor using markdown-it-py (Phase 3, P3-02).

Uses CommonMark + table + strikethrough token parsing (no extra dependencies)
to preserve readable prose while removing code blocks, images, badges, HTML
clutter, and raw URLs. Never mutates raw_readme.
"""

from __future__ import annotations

import html
import re
from typing import List

from markdown_it import MarkdownIt
from markdown_it.token import Token

from src.processing.config import ProcessingConfig

_RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_RAW_URL = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
_RE_TASK_CHECKBOX = re.compile(r"^\[[ xX]\]\s+")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_HORIZONTAL_RULE_ONLY = re.compile(r"^[\s\-_*=]+$")

# Block container tokens that should separate extracted text chunks with spaces/newlines
_BLOCK_BREAK_TOKENS = frozenset(
    {
        "heading_close",
        "paragraph_close",
        "blockquote_close",
        "list_item_close",
        "th_close",
        "td_close",
        "tr_close",
        "table_close",
        "hr",
    }
)


def _strip_html_keep_text(raw_html: str) -> str:
    """Remove script/style blocks, comments, and tags while keeping readable inner text."""
    text = _RE_HTML_COMMENT.sub(" ", raw_html)
    text = _RE_SCRIPT_STYLE.sub(" ", text)
    text = _RE_HTML_TAG.sub(" ", text)
    return html.unescape(text)


def _looks_like_url_only(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_RE_RAW_URL.fullmatch(stripped))


class MarkdownCleaner:
    """Extracts clean readable plain text from raw GitHub README Markdown."""

    def __init__(self, config: ProcessingConfig | None = None) -> None:
        self.config = config or ProcessingConfig()
        # "commonmark" + table + strikethrough avoids the optional linkify-it-py dep.
        self._md = MarkdownIt("commonmark").enable("table").enable("strikethrough")

    def clean(self, raw_markdown: str) -> str:
        """Convert raw Markdown text into clean plain text without modifying input."""
        if not raw_markdown or not raw_markdown.strip():
            return ""

        # Strip HTML comments up front so multi-line comments cannot confuse block parsing.
        prepared = _RE_HTML_COMMENT.sub(" ", raw_markdown)
        tokens = self._md.parse(prepared)

        chunks: List[str] = []
        in_table = False

        for token in tokens:
            t_type = token.type

            if t_type == "table_open":
                in_table = True
                continue
            if t_type == "table_close":
                in_table = False
                chunks.append(" ")
                continue

            if in_table and not self.config.keep_table_text:
                continue

            # Fenced (``` / ~~~, including unclosed fences) and indented code blocks
            if t_type in ("fence", "code_block"):
                if self.config.remove_code_blocks:
                    continue
                chunks.append(token.content)
                chunks.append(" ")
                continue

            if t_type == "html_block":
                cleaned_html = _strip_html_keep_text(token.content)
                if cleaned_html.strip():
                    chunks.append(cleaned_html)
                    chunks.append(" ")
                continue

            if t_type == "inline" and token.children:
                extracted = self._extract_inline(token.children)
                if extracted:
                    chunks.append(extracted)
                    chunks.append(" ")
                continue

            if t_type in _BLOCK_BREAK_TOKENS:
                chunks.append(" ")

        combined = "".join(chunks)
        combined = html.unescape(combined)

        if self.config.strip_urls:
            combined = _RE_RAW_URL.sub(" ", combined)

        # Clean stray whitespace and discard divider-only remnants
        cleaned = _RE_WHITESPACE.sub(" ", combined).strip()
        if not cleaned or _RE_HORIZONTAL_RULE_ONLY.fullmatch(cleaned):
            return ""
        return cleaned

    def _extract_inline(self, children: List[Token]) -> str:
        """Walk inline child tokens while dropping images, badges, and raw URLs."""
        parts: List[str] = []
        link_depth = 0
        link_buffer: List[str] = []
        at_inline_start = True

        def _emit(piece: str) -> None:
            if link_depth > 0:
                link_buffer.append(piece)
            else:
                parts.append(piece)

        for child in children:
            c_type = child.type

            if c_type == "image":
                # Handles both standalone images and linked badges [![alt](img)](url)
                if not self.config.remove_images_and_badges and child.content:
                    _emit(child.content)
                at_inline_start = False
                continue

            if c_type == "link_open":
                link_depth += 1
                continue

            if c_type == "link_close":
                if link_depth > 0:
                    link_depth -= 1
                if link_depth == 0:
                    anchor = _RE_WHITESPACE.sub(" ", "".join(link_buffer)).strip()
                    link_buffer.clear()
                    # Keep meaningful anchor text; drop empty/badge-only or raw-URL anchors
                    if anchor and not (self.config.strip_urls and _looks_like_url_only(anchor)):
                        parts.append(anchor)
                        parts.append(" ")
                at_inline_start = False
                continue

            if c_type == "text":
                txt = child.content
                if at_inline_start:
                    txt = _RE_TASK_CHECKBOX.sub("", txt)
                _emit(txt)
                at_inline_start = False
                continue

            if c_type == "code_inline":
                if self.config.keep_inline_code and child.content:
                    _emit(f" {child.content} ")
                at_inline_start = False
                continue

            if c_type in ("softbreak", "hardbreak"):
                _emit(" ")
                continue

            if c_type == "html_inline":
                # Preserve spacing around tags like <br>, <b>, </b>, while removing attributes
                _emit(" ")
                continue

        # Defensive flush in case of malformed unclosed link tokens
        if link_buffer:
            anchor = _RE_WHITESPACE.sub(" ", "".join(link_buffer)).strip()
            if anchor and not (self.config.strip_urls and _looks_like_url_only(anchor)):
                parts.append(anchor)

        return _RE_WHITESPACE.sub(" ", "".join(parts)).strip()


def clean_markdown(raw_markdown: str, config: ProcessingConfig | None = None) -> str:
    """Convenience function wrapping MarkdownCleaner.clean()."""
    return MarkdownCleaner(config=config).clean(raw_markdown)