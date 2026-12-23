"""CLI runner and qualitative sanity-check script (Phase 6, P6-06 & P6-07)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.retrieval.config import RetrievalConfig
from src.retrieval.models import SearchResponse
from src.retrieval.search_engine import SearchEngine

DEFAULT_SANITY_QUERIES: List[str] = [
    "How to implement Object Pooling in Unity?",
    "A* pathfinding in Godot",
    "ECS architecture",
    "C++ memory management game engine",
    "custom HLSL GLSL water shader",
    "Godot 4.0 2D pixel art",
    "Unreal Engine multiplayer networking",
    "C# .NET game framework",
    "   ",
    "how to in the of",
    "xyzzynonexistenttoken999",
]


def _print_response(resp: SearchResponse) -> None:
    print(
        f"\n[{resp.model.upper()}] query={resp.query!r} | status={resp.status} "
        f"| matched={resp.total_matched} | time={resp.execution_time_ms:.2f}ms"
    )
    if not resp.results:
        print("  (no results)")
        return
    for item in resp.results:
        desc = (item.description[:80] + "…") if len(item.description) > 80 else item.description
        print(
            f"  #{item.rank:2d} | score={item.score:7.4f} | ★{item.stars:<6d} "
            f"| {item.full_name} ({item.language or 'Unknown'})"
        )
        if desc:
            print(f"       {desc}")


def run_sanity_check(engine: SearchEngine, output_path: Path, *, top_k: int = 5) -> Dict[str, Any]:
    """Run representative Game Dev + edge-case queries across both TF-IDF and BM25."""
    entries: List[Dict[str, Any]] = []
    for query in DEFAULT_SANITY_QUERIES:
        tfidf_resp = engine.search(query, model="tfidf", top_k=top_k)
        bm25_resp = engine.search(query, model="bm25", top_k=top_k)
        entries.append(
            {
                "query": query,
                "tfidf": tfidf_resp.to_dict(),
                "bm25": bm25_resp.to_dict(),
            }
        )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "index_meta": {
            "total_docs": engine.index.meta.total_docs,
            "total_terms": engine.index.meta.total_terms,
            "avgdl": round(engine.index.meta.avgdl, 4),
            "tfidf_idf_formula": engine.index.meta.idf_formula,
        },
        "retrieval_config": engine.config.to_dict(),
        "queries": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Search CLI (Phase 6)")
    parser.add_argument("--query", type=str, default=None, help="Search query string")
    parser.add_argument(
        "--model",
        choices=("tfidf", "bm25", "both"),
        default="both",
        help="Retrieval model to run",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of results to return")
    parser.add_argument("--index-db", type=Path, default=None, help="Inverted index SQLite path")
    parser.add_argument("--meta-db", type=Path, default=None, help="Metadata SQLite path")
    parser.add_argument("--sanity-check", action="store_true", help="Run 11-query sanity check & save JSON")
    parser.add_argument("--output", type=Path, default=None, help="Sanity check JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = RetrievalConfig()
    if args.index_db is not None:
        config = replace(config, index_db_path=args.index_db)
    if args.meta_db is not None:
        config = replace(config, metadata_db_path=args.meta_db)
    if args.output is not None:
        config = replace(config, sanity_check_path=args.output)

    engine = SearchEngine.from_databases(config)

    if args.sanity_check:
        k = args.top_k if args.top_k != 10 else 5
        payload = run_sanity_check(engine, config.sanity_check_path, top_k=k)
        print(f"Saved sanity check ({len(payload['queries'])} queries, top_k={k}) -> {config.sanity_check_path}")
        # Print quick preview for the first 3 core queries
        for entry in payload["queries"][:3]:
            print(f"\n=== {entry['query']} ===")
            print("  TF-IDF:", [r["full_name"] for r in entry["tfidf"]["results"]])
            print("  BM25  :", [r["full_name"] for r in entry["bm25"]["results"]])
        return 0

    if not args.query:
        raise SystemExit("Provide --query \"...\" or --sanity-check.")

    models = ("tfidf", "bm25") if args.model == "both" else (args.model,)
    for m in models:
        resp = engine.search(args.query, model=m, top_k=args.top_k)
        _print_response(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())