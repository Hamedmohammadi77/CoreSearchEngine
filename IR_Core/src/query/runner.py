"""Sample query inspection CLI (Phase 5, P5-04)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from src.query.config import SUPPORTED_OVERFLOW_POLICIES, QueryConfig
from src.query.query_processor import QueryProcessor

DEFAULT_SAMPLE_QUERIES: List[str] = [
    "How to implement Object Pooling in Unity?",
    "A* pathfinding in Godot",
    "ECS architecture",
    "Unity unity object pooling",
    "C++ memory management game engine",
    "C# .NET shader tools",
    "Node.js Three.js WebGL2",
    "Godot 4.0 2D pixel art",
    "custom HLSL GLSL water shader",
    "   ",
    "??? !!! ---",
    "how to in the of and",
    "Unity\x00\u200b Pooling   —  https://example.com/docs",
    "unity " * 120,
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Query Processor Inspector (Phase 5)")
    parser.add_argument("--query", type=str, default=None, help="Process a single query string")
    parser.add_argument("--input", type=Path, default=None, help="Text file with one query per line")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument(
        "--policy",
        choices=SUPPORTED_OVERFLOW_POLICIES,
        default="reject",
        help="Overflow policy for queries exceeding max length/tokens",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    processor = QueryProcessor(QueryConfig(overflow_policy=args.policy))

    if args.query is not None:
        queries = [args.query]
    elif args.input is not None:
        queries = [
            line.rstrip("\r\n")
            for line in args.input.read_text(encoding="utf-8-sig").splitlines()
        ]
    else:
        queries = DEFAULT_SAMPLE_QUERIES

    results = [processor.process(q).to_dict() for q in queries]
    payload = json.dumps(results, indent=2, ensure_ascii=False)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Saved {len(results)} processed queries to {args.output}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())