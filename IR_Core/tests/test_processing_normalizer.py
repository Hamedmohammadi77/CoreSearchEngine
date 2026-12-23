"""Unit tests for shared text_normalizer and stopword_filter (Phase 3, P3-03/P3-04/P3-08)."""

from __future__ import annotations

from src.processing.stopword_filter import StopwordFilter
from src.processing.text_normalizer import normalize_text, tokenize


def test_normalizer_lowercases_nfkc_control_chars_and_urls() -> None:
    raw = "Ｕｎｉｔｙ\x00 Pooling — https://example.com/a\t\nGuide!"
    norm = normalize_text(raw)
    assert norm == "unity pooling — guide!"


def test_tokenizer_preserves_tech_tokens_and_avoids_word_gluing() -> None:
    assert tokenize("A* pathfinding in C++ and C# on .NET!") == [
        "a*", "pathfinding", "in", "c++", "and", "c#", "on", ".net"
    ]
    assert tokenize("Built with Node.js, Three.js, and socket.io") == [
        "built", "with", "node.js", "three.js", "and", "socket.io"
    ]
    assert tokenize("Object-Pooling foo/bar baz_qux Unity's engine—core") == [
        "object", "pooling", "foo", "bar", "baz", "qux", "unity", "engine", "core"
    ]
    assert tokenize("2D & 3D shaders with F# and g++") == [
        "2d", "3d", "shaders", "with", "f#", "and", "g++"
    ]


def test_tokenizer_drops_pure_numbers_but_keeps_alphanumeric_tech_tokens() -> None:
    assert tokenize("Godot 4.0 and UE5 with DX12 in 2026 version 0 1 2") == [
        "godot", "and", "ue5", "with", "dx12", "in", "version"
    ]
    assert tokenize("Godot 4 2026", drop_pure_numbers=False) == ["godot", "4", "2026"]

def test_tokenizer_min_length_and_empty_input() -> None:
    assert tokenize("") == []
    assert tokenize("a c 2d engine", min_token_length=2) == ["2d", "engine"]


def test_stopword_filter_preserves_order_and_short_tech_terms() -> None:
    sw = StopwordFilter()
    tokens = ["how", "to", "use", "using", "one", "see", "a*", "in", "c", "r", "go", "ai", "2d", "3d", "ecs", "and", "ui"]
    result = sw.filter_with_stats(tokens)

    assert result.tokens == ["a*", "c", "r", "go", "ai", "2d", "3d", "ecs", "ui"]
    assert result.removed_count == 8  # how, to, use, using, one, see, in, and
    assert sw.filter_tokens([]) == []