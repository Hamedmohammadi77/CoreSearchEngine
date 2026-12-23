"""Offline unit tests for Phase 2 Steps 1–2 (config, client, searcher, fetcher, filters)."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from src.crawler.config import CrawlerConfig, TopicQuery, load_dotenv
from src.crawler.filters import (
    CandidateFilter,
    is_link_only_list,
    is_probably_english,
    strip_for_validation,
)
from src.crawler.github_client import GitHubAuthError, GitHubClient
from src.crawler.readme_fetcher import ReadmeFetcher
from src.crawler.repo_searcher import RepoSearcher, parse_repo_candidate


# ---------------------------------------------------------------------------
# Helpers (fake HTTP session / responses — no network access)
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(
        self,
        status_code: int,
        json_data: Dict[str, Any] | None = None,
        headers: Dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.text = text

    def json(self) -> Dict[str, Any]:
        if self._json_data is None:
            raise ValueError("No JSON body")
        return self._json_data


class FakeSession:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.headers: Dict[str, str] = {}
        self.calls: List[Dict[str, Any]] = []
        self.closed = False

    def get(self, url: str, params=None, headers=None, timeout=None) -> FakeResponse:
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self) -> None:
        self.closed = True


def _make_config(**overrides: Any) -> CrawlerConfig:
    defaults: Dict[str, Any] = {
        "github_token": "test-token",
        "api_version": "2026-03-10",
        "search_delay_sec": 0.0,
        "readme_delay_sec": 0.0,
        "backoff_base_sec": 1.0,
        "secondary_rate_limit_wait_sec": 10.0,
        "max_retries": 2,
    }
    defaults.update(overrides)
    return CrawlerConfig(**defaults)


def _sample_repo_item(repo_id: int = 101, name: str = "unity-pooling", **extra: Any) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": repo_id,
        "name": name,
        "full_name": f"dev/{name}",
        "html_url": f"https://github.com/dev/{name}",
        "description": "Object pooling toolkit for Unity",
        "language": "C#",
        "stargazers_count": 120,
        "topics": ["unity", "object-pooling"],
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "fork": False,
        "archived": False,
    }
    item.update(extra)
    return item


# ---------------------------------------------------------------------------
# 1. Config tests (P2-01)
# ---------------------------------------------------------------------------

def test_primary_topic_quotas_sum_to_2000() -> None:
    cfg = _make_config()
    assert sum(t.quota for t in cfg.primary_topics) == 2000
    assert "test-token" not in str(cfg.safe_summary())
    assert cfg.safe_summary()["has_github_token"] is True


def test_load_dotenv_handles_utf8_bom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_bytes("\ufeffGITHUB_TOKEN=bom-secret\n".encode("utf-8"))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    load_dotenv(env_file)
    assert "bom-secret" == __import__("os").environ.get("GITHUB_TOKEN")


# ---------------------------------------------------------------------------
# 2. GitHubClient tests (P2-02)
# ---------------------------------------------------------------------------

def test_client_sets_auth_and_configurable_api_version() -> None:
    cfg = _make_config(api_version="2026-03-10", github_token="my-pat")
    session = FakeSession([FakeResponse(200, {"items": []})])
    with GitHubClient(cfg, session=session, sleep_fn=lambda _: None) as client:
        resp = client.search_repositories("topic:unity", page=1)

    assert resp.ok is True
    assert session.headers["Authorization"] == "Bearer my-pat"
    assert session.headers["X-GitHub-Api-Version"] == "2026-03-10"
    assert session.closed is True


def test_client_401_fails_fast() -> None:
    session = FakeSession([FakeResponse(401, {"message": "Bad credentials"})])
    client = GitHubClient(_make_config(), session=session, sleep_fn=lambda _: None)
    with pytest.raises(GitHubAuthError):
        client.get_readme("dev/repo")
    assert len(session.calls) == 1


def test_client_404_and_422_do_not_retry() -> None:
    session = FakeSession([
        FakeResponse(404, {"message": "Not Found"}),
        FakeResponse(422, {"message": "Only the first 1000 search results are available"}),
    ])
    client = GitHubClient(_make_config(), session=session, sleep_fn=lambda _: None)

    r404 = client.get_readme("dev/missing")
    r422 = client.search_repositories("topic:unity", page=11)

    assert r404.ok is False and r404.error_code == "not_found"
    assert r422.ok is False and r422.error_code == "validation_error"
    assert len(session.calls) == 2


def test_client_retries_429_using_retry_after_and_tracks_headers() -> None:
    sleeps: List[float] = []
    session = FakeSession([
        FakeResponse(429, {"message": "rate limit"}, headers={"Retry-After": "5"}),
        FakeResponse(
            200,
            {"items": []},
            headers={
                "x-ratelimit-resource": "search",
                "x-ratelimit-limit": "30",
                "x-ratelimit-remaining": "28",
                "x-ratelimit-used": "2",
                "x-ratelimit-reset": "2000000000",
            },
        ),
    ])
    client = GitHubClient(_make_config(), session=session, sleep_fn=sleeps.append)
    resp = client.search_repositories("topic:unity")

    assert resp.ok is True
    assert sleeps == [6.0]  # Retry-After (5s) + 1s buffer
    assert client.stats.rate_limit_waits == 1
    assert client.rate_limits["search"].remaining == 28


def test_client_403_non_rate_limit_is_forbidden_without_retry() -> None:
    session = FakeSession([
        FakeResponse(403, {"message": "Repository access blocked"}, headers={"x-ratelimit-remaining": "4900"}),
    ])
    client = GitHubClient(_make_config(), session=session, sleep_fn=lambda _: None)
    resp = client.get_readme("dev/blocked")
    assert resp.ok is False and resp.error_code == "forbidden"
    assert len(session.calls) == 1


def test_client_retries_transient_5xx_and_timeout() -> None:
    sleeps: List[float] = []
    session = FakeSession([
        requests.Timeout("timed out"),
        FakeResponse(503, {"message": "Service unavailable"}),
        FakeResponse(200, {"name": "README.md"}),
    ])
    client = GitHubClient(_make_config(max_retries=2), session=session, sleep_fn=sleeps.append)
    resp = client.get_readme("dev/repo")
    assert resp.ok is True
    assert sleeps == [1.0, 2.0]
    assert client.stats.retries_performed == 2


# ---------------------------------------------------------------------------
# 3. RepoSearcher tests (P2-03)
# ---------------------------------------------------------------------------

def test_searcher_logs_incomplete_results_and_splits_over_1000() -> None:
    responses = [
        FakeResponse(200, {"total_count": 1500, "incomplete_results": True, "items": [_sample_repo_item(1)]}),
        # 4 star-slice fallback queries
        FakeResponse(200, {"total_count": 100, "items": [_sample_repo_item(2)]}),
        FakeResponse(200, {"total_count": 200, "items": [_sample_repo_item(3)]}),
        FakeResponse(200, {"total_count": 400, "items": [_sample_repo_item(4)]}),
        FakeResponse(200, {"total_count": 800, "items": [_sample_repo_item(5)]}),
    ]
    session = FakeSession(responses)
    cfg = _make_config()
    searcher = RepoSearcher(GitHubClient(cfg, session=session, sleep_fn=lambda _: None), cfg)
    topic = TopicQuery("unity", "topic:unity stars:>30 fork:false archived:false", 450)

    found = list(searcher.iter_topic_candidates(topic))
    assert [c.repo_id for c in found] == [1, 2, 3, 4, 5]
    assert searcher.incomplete_results_count == 1
    assert any("stars:>1000" in call["params"]["q"] for call in session.calls)


def test_parse_repo_candidate_handles_null_optional_fields() -> None:
    item = _sample_repo_item(999, description=None, language=None, topics=None)
    cand = parse_repo_candidate(item, topic_key="unity", query="topic:unity")
    assert cand is not None
    assert cand.description == ""
    assert cand.language is None
    assert cand.topics == ()


# ---------------------------------------------------------------------------
# 4. ReadmeFetcher tests (P2-04)
# ---------------------------------------------------------------------------

def test_readme_fetcher_decodes_base64_and_preserves_exact_text() -> None:
    original = "# Unity Pooling\r\n```csharp\nclass Pool {}\n```\nHello world.\n"
    raw_bytes = original.encode("utf-8")
    encoded = base64.encodebytes(raw_bytes).decode("ascii")  # includes newlines every 76 chars

    session = FakeSession([
        FakeResponse(200, {
            "name": "README.md",
            "sha": "abc123",
            "size": len(raw_bytes),
            "encoding": "base64",
            "content": encoded,
        })
    ])
    cfg = _make_config()
    res = ReadmeFetcher(GitHubClient(cfg, session=session, sleep_fn=lambda _: None), cfg).fetch("dev/unity-pooling")

    assert res.ok is True
    assert res.raw_readme == original
    assert res.readme_sha == "abc123"
    assert res.readme_sha256 == hashlib.sha256(raw_bytes).hexdigest()


def test_readme_fetcher_skips_missing_oversized_and_invalid_utf8() -> None:
    cfg = _make_config(max_readme_bytes=100)
    bad_utf8 = base64.b64encode(b"\xff\xfe\x00").decode("ascii")
    session = FakeSession([
        FakeResponse(404, {"message": "Not Found"}),
        FakeResponse(200, {"name": "README.md", "size": 5000, "encoding": "none", "content": ""}),
        FakeResponse(200, {"name": "README.md", "size": 3, "encoding": "base64", "content": bad_utf8}),
    ])
    fetcher = ReadmeFetcher(GitHubClient(cfg, session=session, sleep_fn=lambda _: None), cfg)

    assert fetcher.fetch("dev/a").skip_reason == "missing_readme"
    assert fetcher.fetch("dev/b").skip_reason == "readme_too_large"
    assert fetcher.fetch("dev/c").skip_reason == "unsupported_encoding"


# ---------------------------------------------------------------------------
# 5. CandidateFilter tests (P2-05)
# ---------------------------------------------------------------------------

def test_stage_a_filters_dedup_fork_archived_stars_and_awesome() -> None:
    flt = CandidateFilter(_make_config(min_stars=31))
    seen = {10}

    dup = parse_repo_candidate(_sample_repo_item(10), topic_key="unity", query="q")
    fork = parse_repo_candidate(_sample_repo_item(11, fork=True), topic_key="unity", query="q")
    arch = parse_repo_candidate(_sample_repo_item(12, archived=True), topic_key="unity", query="q")
    low = parse_repo_candidate(_sample_repo_item(13, stargazers_count=10), topic_key="unity", query="q")
    awesome_name = parse_repo_candidate(_sample_repo_item(14, name="Awesome-Unity"), topic_key="unity", query="q")
    awesome_topic = parse_repo_candidate(_sample_repo_item(15, name="unity-links", topics=["awesome-list"]), topic_key="unity", query="q")
    good = parse_repo_candidate(_sample_repo_item(16, name="unity-pool"), topic_key="unity", query="q")

    assert flt.check_candidate(dup, seen).reason == "duplicate_repo_id"
    assert flt.check_candidate(fork, seen).reason == "is_fork"
    assert flt.check_candidate(arch, seen).reason == "is_archived"
    assert flt.check_candidate(low, seen).reason == "below_star_threshold"
    assert flt.check_candidate(awesome_name, seen).reason == "awesome_list"
    assert flt.check_candidate(awesome_topic, seen).reason == "awesome_list"
    assert flt.check_candidate(good, seen).passed is True


def test_stage_b_accepts_english_gamedev_readme_with_code_and_badges() -> None:
    readme = (
        "# Object Pooling for Unity\n"
        "[![Build](https://img.shields.io/badge/build-passing-green)](https://example.com)\n"
        "<!-- comment to ignore -->\n"
        "<div align='center'><img src='logo.png' /></div>\n\n"
        "This library provides a fast and reusable object pooling system for Unity games. "
        "When you spawn and destroy bullets, enemies, or visual effects during gameplay, "
        "garbage collection spikes can hurt your frame rate. With this package, you can "
        "preallocate instances before gameplay starts and return them to the pool when they "
        "are no longer needed. Read the [documentation](https://example.com/docs) to learn "
        "how to configure pool sizes, warm up prefabs, and handle custom reset callbacks.\n\n"
        "```csharp\nvar pool = new ObjectPool<Bullet>(createFunc);\n```\n"
    )
    sha = hashlib.sha256(readme.encode("utf-8")).hexdigest()
    decision = CandidateFilter(_make_config()).check_readme(readme, sha, set())
    assert decision.passed is True
    # Confirm stripping helper actually removed noise while original stays untouched
    stripped = strip_for_validation(readme)
    assert "img.shields.io" not in stripped
    assert "ObjectPool<Bullet>" not in stripped
    assert "```csharp" in readme


def test_stage_b_rejects_short_duplicate_hash_links_and_non_english() -> None:
    flt = CandidateFilter(_make_config())

    short = "# My Game\n![gif](demo.gif)\n```csharp\nvoid Start() {}\n```\n"
    assert flt.check_readme(short, "h1", set()).reason == "too_short"
    assert flt.check_readme(short, "dup-hash", {"dup-hash"}).reason == "duplicate_readme_hash"

    link_list = "\n".join(f"- [Tool {i}](https://example.com/{i})" for i in range(15))
    assert is_link_only_list(link_list) is True
    assert flt.check_readme(link_list, "h2", set()).reason == "awesome_list"

    german = (
        "Dieses Projekt ist eine moderne Game Engine für die Entwicklung von Spielen mit "
        "einer einfachen Architektur und guter Dokumentation. Mit diesem Werkzeug können "
        "Sie schnell neue Szenen erstellen und das Rendering optimieren. Es wird nicht nur "
        "für kleine Projekte sondern auch für große Teams mit vielen Entwicklern verwendet. "
        "Die Konfiguration ist einfach und für Anfänger und Profis geeignet. "
    ) * 2
    assert flt.check_readme(german, "h3", set()).reason == "non_english"

    assert is_probably_english("这是一个用于Unity游戏开发的对象池库，包含完整的文档和示例代码，适合所有开发者使用。" * 4) is False
    assert is_probably_english("Эта библиотека предоставляет быструю систему пула объектов для разработки игр на движке Unity." * 4) is False