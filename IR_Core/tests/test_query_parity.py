"""Mandatory Document–Query parity and decoupling tests (Phase 5, P5-05)."""

from __future__ import annotations

import ast
from pathlib import Path

from src.processing.config import ProcessingConfig
from src.processing.document_processor import DocumentProcessor, RawDocument
from src.query.config import QueryConfig
from src.query.query_processor import QueryProcessor


def test_document_and_query_tokens_match_100_percent() -> None:
    proc_cfg = ProcessingConfig(
        include_repo_name=False,
        include_description=False,
        include_topics=False,
        min_processed_tokens=1,
    )
    doc_processor = DocumentProcessor(proc_cfg)
    query_processor = QueryProcessor(QueryConfig.from_processing_config(proc_cfg))

    samples = [
        "How to implement Object Pooling in Unity?",
        "A* pathfinding in Godot",
        "ECS architecture for real-time games",
        "C++ memory management and C# scripting on .NET",
        "Built with Node.js, Three.js, and socket.io",
        "Object-Pooling foo/bar baz_qux Unity's engine—core",
        "Godot 4.0 and UE5 with DX12 in 2026",
        "2D & 3D custom HLSL GLSL shaders",
        "c r go ai io db ui 2d 3d",
    ]

    for text in samples:
        doc_tokens = doc_processor.process(RawDocument(1, 1, raw_readme=text)).tokens
        query_tokens = query_processor.process(text).tokens
        assert query_tokens == doc_tokens, f"Parity mismatch for {text!r}: {query_tokens} vs {doc_tokens}"


def test_query_package_has_no_sqlite_network_crawler_or_index_imports() -> None:
    forbidden = {
        "sqlite3",
        "requests",
        "urllib",
        "http",
        "socket",
        "src.crawler",
        "src.indexing",
    }
    query_dir = Path("src/query")
    assert query_dir.is_dir()

    for py_file in query_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden and not alias.name.startswith(("src.crawler", "src.indexing")), (
                        f"Forbidden import {alias.name!r} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden and not node.module.startswith(("src.crawler", "src.indexing")), (
                    f"Forbidden import from {node.module!r} in {py_file}"
                )