"""Offline unit tests for RawRepositoryStorage and CrawlRunner (Phase 2, P2-06..P2-08)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List

from src.crawler.config import CrawlerConfig, TopicQuery
from src.crawler.github_client import GitHubClient
from src.crawler.readme_fetcher import ReadmeFetchResult
from src.crawler.repo_searcher import RepoCandidate
from src.crawler.runner import CrawlRunner
from src.crawler.storage import RawRepositoryStorage


_GOOD_ENGLISH_README = (
    "# Game Dev Toolkit\n\n"
    "This library provides a clean and fast architecture for building games with "
    "reusable systems. When you create levels, enemies, and visual effects during "
    "gameplay, you can manage memory and frame rates much more effectively with "
    "this package. Read the full documentation to learn how to configure systems, "
    "avoid allocations, and organize your scenes cleanly for production projects.\n"
)


class _FakeResp:
    def __init__(self, status_code: int, data: Dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._data = data
        self.headers: Dict[str, str] = {}
        self.text = ""

    def json(self) -> Dict[str, Any]:
        return self._data or {}


class _RouterSession:
    """Routes mock search & README HTTP requests deterministically with zero network."""

    def __init__(
        self,
        search_map: Dict[str, List[Dict[str, Any]]],
        readme_map: Dict[str, str],
    ) -> None:
        self.search_map = search_map
        self.readme_map = readme_map
        self.headers: Dict[str, str] = {}
        self.readme_calls: List[str] = []

    def get(self, url: str, params=None, headers=None, timeout=None) -> _FakeResp:
        if url.endswith("/search/repositories"):
            q = (params or {})["q"]
            return _FakeResp(200, {"total_count": len(self.search_map.get(q, [])), "items": self.search_map.get(q, [])})

        if url.endswith("/readme"):
            repo_full = url.split("/repos/")[1].rsplit("/readme", 1)[0]
            self.readme_calls.append(repo_full)
            if repo_full not in self.readme_map:
                return _FakeResp(404, {"message": "Not Found"})
            raw_bytes = self.readme_map[repo_full].encode("utf-8")
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            return _FakeResp(
                200,
                {
                    "name": "README.md",
                    "sha": f"sha-{repo_full}",
                    "size": len(raw_bytes),
                    "encoding": "base64",
                    "content": encoded,
                },
            )

        return _FakeResp(404, {"message": "Unknown route"})

    def close(self) -> None:
        pass


def _candidate(repo_id: int, name: str, topic: str = "unity", lang: str = "C#") -> RepoCandidate:
    return RepoCandidate(
        repo_id=repo_id,
        full_name=f"dev/{name}",
        name=name,
        url=f"https://github.com/dev/{name}",
        description="Game dev library",
        language=lang,
        stars=100,
        topics=(topic,),
        created_at="2024-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        is_fork=False,
        is_archived=False,
        discovered_topic=topic,
        discovered_query=f"topic:{topic}",
    )


def _search_item(repo_id: int, name: str, lang: str = "C#") -> Dict[str, Any]:
    return {
        "id": repo_id,
        "name": name,
        "full_name": f"dev/{name}",
        "html_url": f"https://github.com/dev/{name}",
        "description": "Game dev toolkit",
        "language": lang,
        "stargazers_count": 200,
        "topics": ["gamedev"],
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "fork": False,
        "archived": False,
    }


def _readme(text: str, sha256: str) -> ReadmeFetchResult:
    return ReadmeFetchResult(
        ok=True,
        raw_readme=text,
        readme_sha="abc",
        readme_sha256=sha256,
        readme_name="README.md",
        readme_size_bytes=len(text.encode("utf-8")),
    )


# ---------------------------------------------------------------------------
# Storage tests (P2-06)
# ---------------------------------------------------------------------------

def test_storage_is_idempotent_and_preserves_raw_readme(tmp_path: Path) -> None:
    db = tmp_path / "raw.db"
    with RawRepositoryStorage(db) as store:
        raw = "# Title\n\n```csharp\nint x = 1;\n```\n"
        assert store.save_repository(_candidate(1, "repo-a"), _readme(raw, "h1")) is True
        # Duplicate repo_id ignored
        assert store.save_repository(_candidate(1, "repo-a-renamed"), _readme("other", "h2")) is False
        assert store.count_repositories() == 1
        row = store.conn.execute("SELECT raw_readme, processed_text FROM repositories WHERE repo_id = 1").fetchone()
        assert row["raw_readme"] == raw
        assert row["processed_text"] is None
        assert store.check_integrity()["ok"] is True


def test_storage_snapshot_hash_is_order_independent() -> None:
    with RawRepositoryStorage(":memory:") as s1, RawRepositoryStorage(":memory:") as s2:
        s1.save_repository(_candidate(1, "a"), _readme("one", "hash1"))
        s1.save_repository(_candidate(2, "b"), _readme("two", "hash2"))

        s2.save_repository(_candidate(2, "b"), _readme("two", "hash2"))
        s2.save_repository(_candidate(1, "a"), _readme("one", "hash1"))

        assert s1.compute_dataset_sha256() == s2.compute_dataset_sha256()


# ---------------------------------------------------------------------------
# Runner tests (P2-07 & P2-08)
# ---------------------------------------------------------------------------

def test_runner_dedups_across_topics_uses_fallback_and_writes_report(tmp_path: Path) -> None:
    t_unity = TopicQuery("unity", "q-unity", quota=2)
    t_godot = TopicQuery("godot", "q-godot", quota=2)
    t_ecs = TopicQuery("ecs", "q-ecs", quota=2, is_fallback=True)

    search_map = {
        # unity has 1 valid + 1 missing README
        "q-unity": [_search_item(1, "unity-one", "C#"), _search_item(2, "unity-missing", "C#")],
        # godot repeats repo_id=1 (should NOT re-fetch its README!) + 1 valid
        "q-godot": [_search_item(1, "unity-one", "C#"), _search_item(3, "godot-one", "GDScript")],
        # fallback ecs supplies the 3rd valid repo to hit target_total=3
        "q-ecs": [_search_item(4, "ecs-one", "Rust")],
    }
    readme_map = {
        "dev/unity-one": _GOOD_ENGLISH_README + "\nUnique A.\n",
        "dev/godot-one": _GOOD_ENGLISH_README + "\nUnique B.\n",
        "dev/ecs-one": _GOOD_ENGLISH_README + "\nUnique C.\n",
    }

    db_path = tmp_path / "crawl.db"
    report_path = tmp_path / "crawl_report.json"
    cfg = CrawlerConfig(
        target_total=3,
        primary_topics=(t_unity, t_godot),
        fallback_topics=(t_ecs,),
        api_version="2026-03-10",
        github_token="super-secret-token",
        search_delay_sec=0.0,
        readme_delay_sec=0.0,
        db_path=db_path,
        report_path=report_path,
    )
    session = _RouterSession(search_map, readme_map)

    with RawRepositoryStorage(db_path) as store, GitHubClient(cfg, session=session, sleep_fn=lambda _: None) as client:
        report = CrawlRunner(cfg, client=client, storage=store).run()

    assert report["total_collected"] == 3
    assert report["newly_saved_this_run"] == 3
    assert report["api_version"] == "2026-03-10"
    assert report["skip_reasons"]["duplicate_repo_id"] == 1
    assert report["skip_reasons"]["missing_readme"] == 1
    assert session.readme_calls.count("dev/unity-one") == 1
    assert report["integrity_check"]["ok"] is True
    assert report["dataset_sha256"]

    raw_json = report_path.read_text(encoding="utf-8")
    assert "super-secret-token" not in raw_json
    assert json.loads(raw_json)["topic_breakdown"] == {"ecs": 1, "godot": 1, "unity": 1}


def test_runner_resume_skips_existing_and_dry_run_writes_nothing(tmp_path: Path) -> None:
    t_unity = TopicQuery("unity", "q-unity", quota=2)
    search_map = {
        "q-unity": [_search_item(1, "already-saved"), _search_item(2, "brand-new")],
    }
    readme_map = {
        "dev/already-saved": _GOOD_ENGLISH_README + "\nOne.\n",
        "dev/brand-new": _GOOD_ENGLISH_README + "\nTwo.\n",
    }

    db_path = tmp_path / "resume.db"
    report_path = tmp_path / "report.json"
    cfg = CrawlerConfig(
        target_total=2,
        primary_topics=(t_unity,),
        fallback_topics=(),
        search_delay_sec=0.0,
        readme_delay_sec=0.0,
        db_path=db_path,
        report_path=report_path,
    )

    with RawRepositoryStorage(db_path) as store:
        store.save_repository(_candidate(1, "already-saved"), _readme(_GOOD_ENGLISH_README + "\nOne.\n", "h1"))

        session = _RouterSession(search_map, readme_map)
        with GitHubClient(cfg, session=session, sleep_fn=lambda _: None) as client:
            report = CrawlRunner(cfg, client=client, storage=store, resume=True).run()

        assert report["newly_saved_this_run"] == 1
        assert report["total_collected"] == 2
        assert "dev/already-saved" not in session.readme_calls

    # Dry run must not write to SQLite
    dry_db = tmp_path / "dry.db"
    assert not dry_db.exists()
    dry_cfg = CrawlerConfig(
        target_total=1,
        primary_topics=(t_unity,),
        fallback_topics=(),
        search_delay_sec=0.0,
        readme_delay_sec=0.0,
        db_path=dry_db,
        report_path=tmp_path / "dry_report.json",
    )
    session2 = _RouterSession(search_map, readme_map)
    with GitHubClient(dry_cfg, session=session2, sleep_fn=lambda _: None) as client:
        dry_report = CrawlRunner(dry_cfg, client=client, storage=None, dry_run=True).run()

    assert dry_report["dry_run"] is True
    assert dry_report["newly_saved_this_run"] == 1
    assert not dry_db.exists()