"""Interactive command-line interface for CoreSearchEngine.

Uses ONLY the public Phase 8 facade (src.engine) with zero extra dependencies.

Usage:
  uv run python cli.py
  uv run python cli.py "How to implement Object Pooling in Unity?" --model both --top-k 5
  uv run python cli.py --health
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import webbrowser
from typing import Any, Dict, List, Tuple

from src.engine import (
    CoreSearchEngine,
    EngineConfig,
    IndexUnavailableError,
    InvalidSearchRequestError,
)

# Enable ANSI escape sequences on Windows PowerShell / cmd without third-party libs.
if os.name == "nt":
    os.system("")

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(text: str) -> str:
    return _c("1", text)


def dim(text: str) -> str:
    return _c("2", text)


def cyan(text: str) -> str:
    return _c("36", text)


def green(text: str) -> str:
    return _c("32", text)


def yellow(text: str) -> str:
    return _c("33", text)


def red(text: str) -> str:
    return _c("31", text)


def magenta(text: str) -> str:
    return _c("35", text)


PRESET_QUERIES: List[Tuple[str, str]] = [
    ("How to implement Object Pooling in Unity?", "Canonical NL query"),
    ("A* pathfinding in Godot", "Tests preserved a* token"),
    ("ECS architecture", "Broad Game Dev pattern"),
    ("C++ memory management game engine", "Longer-doc BM25 strength"),
    ("custom HLSL GLSL water shader", "Shader languages"),
    ("Godot 4.0 2D pixel art platformer", "Pure-number drop + 2d"),
    ("how to in the of", "Edge case: stop-words only"),
    ("xyzzynonexistent999", "Edge case: zero matches"),
]


def _fit(text: str, width: int) -> str:
    """Truncate or pad plain text to exact visible width (call BEFORE coloring)."""
    clean = " ".join((text or "").split())
    if len(clean) > width:
        return clean[: max(0, width - 1)] + "…"
    return clean.ljust(width)


def _term_width(default: int = 100) -> int:
    return max(72, min(140, shutil.get_terminal_size((default, 24)).columns))


def _print_banner(health: Dict[str, Any]) -> None:
    w = min(_term_width(), 92)
    line = "═" * (w - 2)
    print(cyan(f"╔{line}╗"))
    title = "CoreSearchEngine  ·  Game Dev Documentation Search CLI"
    print(cyan("║") + bold(title.center(w - 2)) + cyan("║"))
    meta = (
        f"Docs: {health['total_docs']:,}  │  Vocab: {health['total_terms']:,}  "
        f"│  avgdl: {health['avgdl']}  │  Default: {health['default_model'].upper()}"
    )
    print(cyan("║") + green(meta.center(w - 2)) + cyan("║"))
    print(cyan(f"╚{line}╝"))
    print(dim("Type any query to search, or /help for commands.\n"))


def _print_help() -> None:
    print(bold("\nCommands:"))
    rows = [
        ("<query>", "Search immediately using the current mode and top_k"),
        ("/model <m>", "Switch mode: tfidf | bm25 | both   (alias: /m)"),
        ("/topk <N>", "Set results count 1..100           (alias: /k)"),
        ("/compare", "Side-by-side TF-IDF vs BM25 table for last query"),
        ("/info [m] <#>", "Inspect full metadata (e.g. /info 1 or /info bm25 2)"),
        ("/open [m] <#>", "Open repo URL in browser (e.g. /open 1)"),
        ("/preset", "Choose from 8 built-in Game Dev & edge-case queries"),
        ("/health", "Show live engine health check JSON"),
        ("/clear", "Clear the terminal screen"),
        ("/help", "Show this help message             (alias: /h, /?)"),
        ("/quit", "Exit cleanly                       (alias: /q, /exit)"),
    ]
    for cmd, desc in rows:
        print(f"  {cyan(_fit(cmd, 18))} {desc}")
    print()


def _print_single_response(resp: Dict[str, Any]) -> None:
    model_tag = bold(magenta(f"[{resp['model'].upper()}]"))
    status_color = green if resp["status"] == "ok" else yellow
    print(
        f"\n{model_tag} {status_color(resp['status'])}  "
        f"│  matched={resp['total_matched']:,}  "
        f"│  time={resp['execution_time_ms']:.2f} ms"
    )
    if resp["normalized_terms"]:
        print(dim(f"Tokens: {', '.join(resp['normalized_terms'])}"))

    results = resp["results"]
    if not results:
        print(yellow("  No matching repositories found.\n"))
        return

    print()
    for item in results:
        lang = item["language"] or "Unknown"
        stars = f"★{item['stars']:,}"
        header = (
            f"  {cyan(f'#{item[\"rank\"]:>2d}')} "
            f"{bold(item['full_name'])} "
            f"{dim(f'({lang})')}  "
            f"{yellow(stars)}  "
            f"{green(f'score={item[\"score\"]:.4f}')}"
        )
        print(header)
        if item["snippet"]:
            print(f"      {item['snippet'][:105]}")
        matched = ", ".join(item["matched_terms"])
        print(dim(f"      matched=[{matched}]  │  {item['url']}"))
    print()


def _print_side_by_side(tfidf_resp: Dict[str, Any], bm25_resp: Dict[str, Any]) -> None:
    total_w = _term_width()
    col_w = max(32, (total_w - 5) // 2)

    t_res = tfidf_resp["results"]
    b_res = bm25_resp["results"]
    t_ids = {r["repo_id"] for r in t_res}
    b_ids = {r["repo_id"] for r in b_res}
    overlap = t_ids & b_ids

    print(
        f"\n{bold('Query:')} {tfidf_resp['query']}  "
        f"{dim(f'│  tokens={tfidf_resp[\"normalized_terms\"]}  │  overlap={len(overlap)}')}"
    )

    t_hdr = f"TF-IDF ({tfidf_resp['execution_time_ms']:.2f}ms, matched={tfidf_resp['total_matched']})"
    b_hdr = f"BM25   ({bm25_resp['execution_time_ms']:.2f}ms, matched={bm25_resp['total_matched']})"
    sep = "─" * col_w

    print(f"{cyan('┌' + sep + '┬' + sep + '┐')}")
    print(
        f"{cyan('│')}{bold(magenta(_fit(' ' + t_hdr, col_w)))}"
        f"{cyan('│')}{bold(magenta(_fit(' ' + b_hdr, col_w)))}"
        f"{cyan('│')}"
    )
    print(f"{cyan('├' + sep + '┼' + sep + '┤')}")

    rows = max(len(t_res), len(b_res), 1)
    for i in range(rows):
        left_raw = " (no results)" if i == 0 and not t_res else ""
        right_raw = " (no results)" if i == 0 and not b_res else ""
        left_shared = False
        right_shared = False

        if i < len(t_res):
            r = t_res[i]
            mark = "*" if r["repo_id"] in overlap else " "
            left_shared = r["repo_id"] in overlap
            left_raw = f"#{r['rank']:<2d}{mark} {r['score']:.3f}  {r['full_name']}"
        if i < len(b_res):
            r = b_res[i]
            mark = "*" if r["repo_id"] in overlap else " "
            right_shared = r["repo_id"] in overlap
            right_raw = f"#{r['rank']:<2d}{mark} {r['score']:.3f}  {r['full_name']}"

        left_cell = _fit(left_raw, col_w)
        right_cell = _fit(right_raw, col_w)
        if left_shared:
            left_cell = green(left_cell)
        if right_shared:
            right_cell = green(right_cell)

        print(f"{cyan('│')}{left_cell}{cyan('│')}{right_cell}{cyan('│')}")

    print(f"{cyan('└' + sep + '┴' + sep + '┘')}")
    print(dim("  * green = appears in both TF-IDF and BM25 Top-K  │  try /info tfidf 1  or  /open bm25 1\n"))


def _print_item_info(item: Dict[str, Any], model: str) -> None:
    print(f"\n{bold(cyan(f'=== [{model.upper()} #{item[\"rank\"]}] {item[\"full_name\"]} ==='))}")
    print(f"  Score    : {green(f'{item[\"score\"]:.6f}')}")
    print(f"  Repo ID  : {item['repo_id']}  │  Doc ID: {item['doc_id']}")
    print(f"  Language : {item['language'] or 'Unknown'}  │  Stars: ★{item['stars']:,}")
    print(f"  Updated  : {item['updated_at'] or 'n/a'}")
    print(f"  Topics   : {', '.join(item['topics']) if item['topics'] else '(none)'}")
    print(f"  Matched  : {', '.join(item['matched_terms'])}")
    print(f"  URL      : {cyan(item['url'])}")
    print(f"  Desc     : {item['description'] or '(no description)'}\n")


class InteractiveCLI:
    """Stateful interactive session wrapping CoreSearchEngine."""

    def __init__(self, engine: CoreSearchEngine, *, mode: str = "both", top_k: int = 5) -> None:
        self.engine = engine
        self.mode = mode
        self.top_k = top_k
        self.last_query: str | None = None
        self.last_responses: Dict[str, Dict[str, Any]] = {}

    def execute_search(self, query: str, *, force_mode: str | None = None) -> None:
        active_mode = force_mode or self.mode
        self.last_query = query
        try:
            if active_mode == "both":
                t_resp = self.engine.search(query, top_k=self.top_k, model="tfidf")
                b_resp = self.engine.search(query, top_k=self.top_k, model="bm25")
                self.last_responses = {"tfidf": t_resp, "bm25": b_resp}
                _print_side_by_side(t_resp, b_resp)
            else:
                resp = self.engine.search(query, top_k=self.top_k, model=active_mode)
                self.last_responses = {active_mode: resp}
                _print_single_response(resp)
        except InvalidSearchRequestError as exc:
            print(red(f"\n  Invalid request [{exc.code}]: {exc.message}\n"))
        except IndexUnavailableError as exc:
            print(red(f"\n  Index unavailable [{exc.code}]: {exc.message}\n"))

    def _resolve_result(self, args: List[str]) -> Tuple[str, Dict[str, Any]] | None:
        if not self.last_responses:
            print(yellow("  Run a search query first.\n"))
            return None

        default_model = "tfidf" if "tfidf" in self.last_responses else next(iter(self.last_responses))
        model = default_model
        rank_str = ""

        if len(args) == 1:
            rank_str = args[0]
        elif len(args) == 2:
            model = args[0].lower()
            rank_str = args[1]
        else:
            print(yellow("  Usage: /info [tfidf|bm25] <rank>  or  /open [tfidf|bm25] <rank>\n"))
            return None

        if model not in self.last_responses:
            print(yellow(f"  No cached results for model {model!r}. Available: {list(self.last_responses)}\n"))
            return None

        try:
            rank = int(rank_str)
        except ValueError:
            print(yellow(f"  Rank must be an integer, got {rank_str!r}.\n"))
            return None

        results = self.last_responses[model]["results"]
        if not (1 <= rank <= len(results)):
            print(yellow(f"  Rank out of range (1..{len(results)}).\n"))
            return None

        return model, results[rank - 1]

    def handle_command(self, line: str) -> bool:
        """Handle a /command. Return False to exit the loop."""
        parts = line.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/quit", "/q", "/exit"):
            return False

        if cmd in ("/help", "/h", "/?"):
            _print_help()
            return True

        if cmd == "/clear":
            print("\033[2J\033[H", end="")
            _print_banner(self.engine.health_check())
            return True

        if cmd == "/health":
            print(json.dumps(self.engine.health_check(), indent=2))
            print()
            return True

        if cmd in ("/model", "/m"):
            if not args or args[0].lower() not in ("tfidf", "bm25", "both"):
                print(yellow("  Usage: /model tfidf | bm25 | both\n"))
            else:
                self.mode = args[0].lower()
                print(green(f"  Switched mode -> {self.mode}\n"))
            return True

        if cmd in ("/topk", "/k"):
            if not args:
                print(yellow("  Usage: /topk <1..100>\n"))
                return True
            try:
                val = int(args[0])
                if not (1 <= val <= self.engine.config.max_top_k):
                    raise ValueError
                self.top_k = val
                print(green(f"  Set top_k -> {self.top_k}\n"))
            except ValueError:
                print(yellow(f"  top_k must be an integer between 1 and {self.engine.config.max_top_k}.\n"))
            return True

        if cmd == "/compare":
            if not self.last_query:
                print(yellow("  Run a search query first.\n"))
            else:
                self.execute_search(self.last_query, force_mode="both")
            return True

        if cmd == "/info":
            found = self._resolve_result(args)
            if found:
                _print_item_info(found[1], found[0])
            return True

        if cmd == "/open":
            found = self._resolve_result(args)
            if found:
                url = found[1]["url"]
                if url.startswith("https://github.com/"):
                    webbrowser.open(url)
                    print(green(f"  Opened {url}\n"))
                else:
                    print(yellow(f"  Refusing to open unexpected URL: {url}\n"))
            return True

        if cmd == "/preset":
            print(bold("\nPreset Test Queries:"))
            for idx, (q, note) in enumerate(PRESET_QUERIES, start=1):
                print(f"  {cyan(f'[{idx}]')} {q}  {dim(f'— {note}')}")
            try:
                pick = input(dim("Pick number (or Enter to cancel): ")).strip()
            except (KeyboardInterrupt, EOFError):
                print()
                return True
            if pick:
                try:
                    num = int(pick)
                    if 1 <= num <= len(PRESET_QUERIES):
                        self.execute_search(PRESET_QUERIES[num - 1][0])
                    else:
                        print(yellow("  Invalid number.\n"))
                except ValueError:
                    print(yellow("  Invalid number.\n"))
            return True

        print(yellow(f"  Unknown command {cmd!r}. Type /help for available commands.\n"))
        return True

    def run(self) -> None:
        _print_banner(self.engine.health_check())
        while True:
            prompt = f"{cyan('search')} {dim(f'[{self.mode} | k={self.top_k}]')}{bold(' > ')}"
            try:
                raw = input(prompt).strip()
            except (KeyboardInterrupt, EOFError):
                print(dim("\nBye!"))
                break

            if not raw:
                continue

            if raw.startswith("/"):
                if not self.handle_command(raw):
                    print(dim("Bye!"))
                    break
            else:
                self.execute_search(raw)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Interactive CLI")
    parser.add_argument("query", nargs="?", default=None, help="Optional one-shot search query")
    parser.add_argument("--model", choices=("tfidf", "bm25", "both"), default="both", help="Initial model mode")
    parser.add_argument("--top-k", type=int, default=5, help="Initial Top-K limit")
    parser.add_argument("--health", action="store_true", help="Print engine health check and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        engine = CoreSearchEngine(EngineConfig.from_env())
    except IndexUnavailableError as exc:
        print(red(f"ERROR [{exc.code}]: {exc.message}"))
        return 1

    with engine:
        if args.health:
            print(json.dumps(engine.health_check(), indent=2))
            return 0

        cli = InteractiveCLI(engine, mode=args.model, top_k=args.top_k)
        if args.query is not None:
            cli.execute_search(args.query)
            return 0

        cli.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())