"""End-to-end integration and acceptance tests for CoreSearchEngine (Phase 8, P8-05)."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import pytest

from src.engine import (
    CoreSearchEngine,
    EngineConfig,
    IndexUnavailableError,
    InvalidSearchRequestError,
)
from src.indexing.config import IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.indexing.index_store import save_index_to_path
from src.processing.document_processor import DocumentProcessor, RawDocument


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_dbs(tmp_path: Path) -> tuple[Path, Path]:
    meta_db = tmp_path / "meta.db"
    idx_db = tmp_path / "index.db"

    conn = sqlite3.connect(str(meta_db))
    conn.executescript(
        """
        CREATE TABLE repositories (
            doc_id INTEGER PRIMARY KEY,
            repo_id INTEGER NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            name TEXT NOT NULL,
            url TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            language TEXT,
            stars INTEGER NOT NULL DEFAULT 0,
            topics_json TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL DEFAULT ''
        );
        """
    )
    raw_docs = [
        (
            1, 1001, "dev/unity-pool", "unity-pool", "https://github.com/dev/unity-pool",
            "Fast object pooling library for Unity games.", "C#", 300,
            json.dumps(["unity", "object-pooling"]), "2026-10-01T00:00:00Z",
            "# Object Pooling in Unity\nReuse bullets and prefabs to eliminate garbage collection spikes in Unity C# games.\n",
        ),
        (
            2, 1002, "dev/godot-astar", "godot-astar", "https://github.com/dev/godot-astar",
            "A* pathfinding toolkit for Godot.", "GDScript", 220,
            json.dumps(["godot", "pathfinding"]), "2026-10-02T00:00:00Z",
            "# A* Pathfinding in Godot\nGrid navigation and heuristic A* pathfinding designed for Godot 2D games.\n",
        ),
        (
            3, 1003, "dev/hlsl-water", "hlsl-water", "https://github.com/dev/hlsl-water",
            "Stylized HLSL water shader.", "HLSL", 180,
            json.dumps(["shaders", "hlsl"]), "2026-10-03T00:00:00Z",
            "# HLSL Water Shader\nCustom real-time wave reflections and refraction shader written in HLSL.\n",
        ),
    ]
    conn.executemany(
        """
        INSERT INTO repositories (
            doc_id, repo_id, full_name, name, url, description, language, stars, topics_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [r[:10] for r in raw_docs],
    )
    conn.commit()
    conn.close()

    processor = DocumentProcessor()
    processed_inputs = [
        ProcessedIndexInput(
            doc_id=r[0],
            repo_id=r[1],
            processed_text=processor.process(
                RawDocument(doc_id=r[0], repo_id=r[1], name=r[3], description=r[5], raw_readme=r[10])
            ).processed_text,
        )
        for r in raw_docs
    ]
    built = IndexBuilder(IndexConfig()).build(processed_inputs).index
    save_index_to_path(built, idx_db)
    return idx_db, meta_db


def test_synthetic_end_to_end_contract_and_read_only_safety(tmp_path: Path) -> None:
    idx_db, meta_db = _build_synthetic_dbs(tmp_path)
    idx_hash_before = _sha256_file(idx_db)
    meta_hash_before = _sha256_file(meta_db)

    cfg = EngineConfig(index_db_path=idx_db, metadata_db_path=meta_db)
    with CoreSearchEngine(cfg) as engine:
        assert engine.get_supported_models() == ["bm25", "tfidf"] or set(engine.get_supported_models()) == {"bm25", "tfidf"}

        health = engine.health_check()
        assert health["status"] == "ok"
        assert health["index_loaded"] is True
        assert health["total_docs"] == 3
        assert health["default_model"] == "tfidf"
        assert str(tmp_path) not in json.dumps(health)  # no local paths leaked

        for model in (None, "tfidf", "bm25"):
            res = engine.search("How to implement Object Pooling in Unity?", top_k=2, model=model)
            # JSON serializable & matches contract keys
            encoded = json.loads(json.dumps(res))
            assert set(encoded.keys()) == {
                "query", "normalized_terms", "model", "top_k",
                "total_matched", "execution_time_ms", "status", "results",
            }
            assert encoded["status"] == "ok"
            assert encoded["model"] == (model or "tfidf")
            assert 1 <= len(encoded["results"]) <= 2
            assert encoded["results"][0]["repo_id"] == 1001
            assert [item["rank"] for item in encoded["results"]] == list(range(1, len(encoded["results"]) + 1))
            scores = [item["score"] for item in encoded["results"]]
            assert all(math.isfinite(s) and s > 0 for s in scores)
            assert scores == sorted(scores, reverse=True)

        # Edge cases return predictable empty responses
        assert engine.search("   ")["status"] == "empty_query"
        assert engine.search("???")["status"] == "empty_query"
        assert engine.search("how to in the of")["status"] == "empty_query"
        assert engine.search("xyzzynonexistent999")["status"] == "no_results"

        # Invalid requests raise typed InvalidSearchRequestError
        with pytest.raises(InvalidSearchRequestError):
            engine.search(123)  # type: ignore[arg-type]
        with pytest.raises(InvalidSearchRequestError):
            engine.search("unity", top_k=0)
        with pytest.raises(InvalidSearchRequestError):
            engine.search("unity", top_k=999)
        with pytest.raises(InvalidSearchRequestError):
            engine.search("unity", model="llm_semantic")
        with pytest.raises(InvalidSearchRequestError):
            engine.search("u" * 600)

    # Closed engine reports unavailable cleanly
    assert engine.health_check()["status"] == "unavailable"
    with pytest.raises(IndexUnavailableError):
        engine.search("unity")

    # Zero mutation to SQLite DB files
    assert _sha256_file(idx_db) == idx_hash_before
    assert _sha256_file(meta_db) == meta_hash_before


def test_missing_or_corrupt_index_raises_index_unavailable(tmp_path: Path) -> None:
    with pytest.raises(IndexUnavailableError):
        CoreSearchEngine(
            EngineConfig(
                index_db_path=tmp_path / "missing.db",
                metadata_db_path=tmp_path / "missing_meta.db",
            )
        )

    bad_db = tmp_path / "corrupt.db"
    bad_db.write_bytes(b"not a valid sqlite database")
    with pytest.raises(IndexUnavailableError):
        CoreSearchEngine(
            EngineConfig(index_db_path=bad_db, metadata_db_path=bad_db)
        )


_REAL_INDEX = Path("data/index/inverted_index.db")
_REAL_META = Path("data/raw/core_search.db")


@pytest.mark.skipif(
    not (_REAL_INDEX.is_file() and _REAL_META.is_file()),
    reason="Real 2,000-repo SQLite databases not present.",
)
def test_real_dataset_smoke_check() -> None:
    with CoreSearchEngine() as engine:
        health = engine.health_check()
        assert health["status"] == "ok"
        assert health["total_docs"] == 2000

        for model in ("tfidf", "bm25"):
            res = engine.search("How to implement Object Pooling in Unity?", top_k=5, model=model)
            assert res["status"] == "ok"
            assert len(res["results"]) == 5
            assert res["execution_time_ms"] < 100.0
            
            
