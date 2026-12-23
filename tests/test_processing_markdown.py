"""Unit tests for MarkdownCleaner (Phase 3, P3-02 & P3-08)."""

from __future__ import annotations

from src.processing.config import ProcessingConfig
from src.processing.markdown_cleaner import MarkdownCleaner, clean_markdown


def test_preserves_headings_paragraphs_lists_quotes_and_emphasis() -> None:
    md = (
        "# Object Pooling\n\n"
        "Reuse **Unity** *prefabs* and ~~avoid~~ allocation spikes.\n\n"
        "> Best practice for mobile games.\n\n"
        "- [x] Warm up pool\n"
        "- [ ] Handle reset callback\n"
        "1. Return objects safely\n"
    )
    out = clean_markdown(md)
    for phrase in [
        "Object Pooling",
        "Unity",
        "prefabs",
        "avoid",
        "allocation spikes",
        "Best practice for mobile games",
        "Warm up pool",
        "Handle reset callback",
        "Return objects safely",
    ]:
        assert phrase in out
    assert "#" not in out
    assert "[x]" not in out
    assert "[ ]" not in out
    assert "**" not in out


def test_removes_fenced_tilde_unclosed_and_indented_code_blocks() -> None:
    md = (
        "Intro prose.\n\n"
        "```csharp\nvar secretBacktick = 123;\n```\n\n"
        "~~~python\nsecret_tilde = 456\n~~~\n\n"
        "    secret_indented = 789\n\n"
        "Middle prose.\n\n"
        "```glsl\nfloat unclosedSecret = 1.0;\n"
    )
    out = clean_markdown(md)
    assert "Intro prose" in out
    assert "Middle prose" in out
    assert "secretBacktick" not in out
    assert "secret_tilde" not in out
    assert "secret_indented" not in out
    assert "unclosedSecret" not in out


def test_inline_code_toggle() -> None:
    md = "Call `Instantiate` sparingly inside `Update`."
    assert "Instantiate" in clean_markdown(md, ProcessingConfig(keep_inline_code=True))
    assert "`" not in clean_markdown(md, ProcessingConfig(keep_inline_code=True))
    dropped = clean_markdown(md, ProcessingConfig(keep_inline_code=False))
    assert "Instantiate" not in dropped
    assert "Call" in dropped


def test_removes_images_badges_raw_urls_and_keeps_link_anchor_text() -> None:
    md = (
        "[![Build](https://img.shields.io/badge/build-passing-green)](https://ci.example.com)\n"
        "![Screenshot](https://example.com/demo.png)\n\n"
        "Read the [Unity Guide](https://docs.example.com/unity) or visit https://raw.example.com.\n"
        "Also skip [https://only-url.example.com](https://only-url.example.com).\n"
    )
    out = clean_markdown(md)
    assert "Unity Guide" in out
    assert "img.shields.io" not in out
    assert "demo.png" not in out
    assert "docs.example.com" not in out
    assert "raw.example.com" not in out
    assert "only-url.example.com" not in out
    assert "Build" not in out


def test_extracts_tables_and_strips_html_noise_while_keeping_inner_text() -> None:
    md = (
        "<!-- secret comment -->\n"
        "<div align='center'><h2>Engine Matrix</h2><img src='https://x.com/logo.png' alt='logo'></div>\n"
        "<script>alert('bad')</script>\n\n"
        "| Engine | Language |\n"
        "|---|---|\n"
        "| Godot | GDScript |\n"
        "| Unity | C# |\n\n"
        "Line one<br>Line two.\n"
    )
    out = clean_markdown(md)
    assert "Engine Matrix" in out
    assert "Godot" in out and "GDScript" in out
    assert "Unity" in out and "C#" in out
    assert "Line one Line two" in out
    assert "secret comment" not in out
    assert "alert" not in out
    assert "logo.png" not in out
    assert "<div" not in out
    assert "|" not in out


def test_empty_and_divider_only_markdown() -> None:
    cleaner = MarkdownCleaner()
    assert cleaner.clean("") == ""
    assert cleaner.clean("---\n\n<!-- only comment -->\n") == ""