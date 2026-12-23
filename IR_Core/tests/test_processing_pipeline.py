"""Unit tests for DocumentProcessor and batch runner (Phase 3, P3-05..P3-08)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.processing.config import ProcessingConfig
from src.processing.document_processor import DocumentProcessor, ProcessedDocument, RawDocument
from src.processing.runner import run_batch_processing


def _create_mock_raw_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE repositories (
            doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo_id INTEGER NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            name TEXT NOT NULL,
            url TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            language TEXT,
            stars INTEGER NOT NULL DEFAULT 0,
            topics_json TEXT NOT NULL DEFAULT '[]',
            raw_readme TEXT NOT NULL,
            processed_text TEXT
        );
        """
    )
    rows = [
        (
            101,
            "dev/unity-pool",
            "unity-pool",
            "https://github.com/dev/unity-pool",
            "Fast object pooling for Unity games",
            "C#",
            150,
            json.dumps(["unity", "object-pooling"]),
            "# Object Pooling\n[![Badge](https://img.shields.io/a)](https://x.com)\n"
            "Reuse bullets, enemies, particles, prefabs, and audio sources to prevent "
            "garbage collection spikes across gameplay scenes in Unity projects using C#.\n"
            "```csharp\nclass SecretCode {}\n```\n",
        ),
        (
            102,
            "dev/empty-code-only",
            "",
            "https://github.com/dev/empty-code-only",
            "",
            "C++",
            40,
            json.dumps([]),
            "```cpp\nint main() { return 0; }\n```\n![img](https://example.com/a.png)\n",
        ),
    ]
    conn.executemany(
        """
        INSERT INTO repositories (
            repo_id, full_name, name, url, description, language, stars, topics_json, raw_readme
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def test_document_processor_preserves_raw_readme_and_combines_metadata() -> None:
    raw_md = (
        "# A* Pathfinding\n\n"
        "Efficient grid navigation and heuristic search for Godot 2D and 3D games.\n"
        "```gdscript\nfunc secret_func(): pass\n```\n"
    )
    doc = RawDocument(
        doc_id=1,
        repo_id=500,
        name="godot-astar",
        description="Fast pathfinding plugin",
        topics=("godot", "pathfinding"),
        raw_readme=raw_md,
    )
    processor = DocumentProcessor(ProcessingConfig(min_processed_tokens=5))
    out = processor.process(doc)

    assert out.status == "ok"
    assert "a*" in out.tokens
    assert "godot" in out.tokens
    assert "plugin" in out.tokens
    assert "secret" not in out.processed_text
    assert doc.raw_readme == raw_md  # completely untouched
    assert "```gdscript" in doc.raw_readme


def test_document_processor_flags_empty_and_too_short() -> None:
    proc = DocumentProcessor(ProcessingConfig(min_processed_tokens=20))
    empty = proc.process(RawDocument(1, 1, "```py\nx=1\n```"))
    short = proc.process(RawDocument(2, 2, "Tiny Unity shader utility."))

    assert empty.status == "empty"
    assert "no_tokens_remaining" in empty.warnings
    assert short.status == "too_short"


def test_batch_runner_is_idempotent_keeps_raw_readme_and_isolates_failures(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    report_path = tmp_path / "report.json"
    _create_mock_raw_db(db_path)

    cfg = ProcessingConfig(db_path=db_path, report_path=report_path, min_processed_tokens=10)

    # Run 1: processes both rows
    r1 = run_batch_processing(cfg)
    assert r1["total_read"] == 2
    assert r1["total_succeeded"] == 2
    assert r1["status_counts"]["ok"] == 1
    assert r1["status_counts"]["empty"] == 1
    assert r1["noise_term_check"]["shields"] == 0
    assert r1["noise_term_check"]["https"] == 0

    conn = sqlite3.connect(str(db_path))
    row1 = conn.execute("SELECT raw_readme, processed_text, token_count FROM repositories WHERE repo_id = 101").fetchone()
    assert "SecretCode" in row1[0]  # raw_readme immutable!
    assert "secretcode" not in row1[1]
    assert row1[2] > 10
    conn.close()

    # Run 2 (no --force): idempotent, reads 0 unprocessed rows
    r2 = run_batch_processing(cfg)
    assert r2["total_read"] == 0

    # Run 3 (--force): reprocesses deterministically to identical output
    r3 = run_batch_processing(cfg, force=True)
    assert r3["total_read"] == 2
    conn = sqlite3.connect(str(db_path))
    row1_after = conn.execute("SELECT processed_text FROM repositories WHERE repo_id = 101").fetchone()
    assert row1_after[0] == row1[1]
    conn.close()

    # Failure isolation test: crash on repo_id=101, keep going on repo_id=102
    real_proc = DocumentProcessor(cfg)

    def flaky(doc: RawDocument) -> ProcessedDocument:
        if doc.repo_id == 101:
            raise RuntimeError("Simulated parser boom")
        return real_proc.process(doc)

    r_err = run_batch_processing(cfg, force=True, dry_run=True, process_fn=flaky)
    assert r_err["total_failed"] == 1
    assert r_err["total_succeeded"] == 1
    assert r_err["failed_documents"][0]["repo_id"] == 101