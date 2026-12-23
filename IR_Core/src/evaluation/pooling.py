"""Blinded Cranfield result pooling and interactive annotation helper (Phase 7, P7-02).

Unions Top-K candidates from BOTH TF-IDF and BM25, hides model names/ranks/scores,
and shuffles deterministically so manual relevance labeling is unbiased.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.evaluation.models import RELEVANCE_CRITERIA, TestQuery
from src.retrieval.search_engine import SearchEngine


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_blinded_pool(
    engine: SearchEngine,
    queries: Sequence[TestQuery],
    *,
    pool_k: int = 10,
    shuffle_seed: int = 42,
) -> Dict[str, Any]:
    """Run both TF-IDF and BM25 at pool_k, union by repo_id, hide provenance, and shuffle."""
    pool_entries: List[Dict[str, Any]] = []
    total_pairs = 0

    for query in queries:
        candidates_by_repo_id: Dict[int, Dict[str, Any]] = {}

        for model_name in ("tfidf", "bm25"):
            resp = engine.search(query.query_text, model=model_name, top_k=pool_k)
            for item in resp.results:
                if item.repo_id not in candidates_by_repo_id:
                    # Strictly exclude model name, rank, and score to prevent annotator bias!
                    candidates_by_repo_id[item.repo_id] = {
                        "query_id": query.query_id,
                        "repo_id": item.repo_id,
                        "doc_id": item.doc_id,
                        "full_name": item.full_name,
                        "url": item.url,
                        "language": item.language,
                        "stars": item.stars,
                        "topics": list(item.topics),
                        "description": item.description,
                        "snippet": item.snippet,
                    }

        shuffled = list(candidates_by_repo_id.values())
        rng = random.Random(f"{shuffle_seed}:{query.query_id}")
        rng.shuffle(shuffled)
        total_pairs += len(shuffled)

        pool_entries.append(
            {
                "query_id": query.query_id,
                "query_text": query.query_text,
                "category": query.category,
                "domain": query.domain,
                "candidate_count": len(shuffled),
                "candidates": shuffled,
            }
        )

    return {
        "generated_at": _utc_now_iso(),
        "pool_k_per_model": pool_k,
        "shuffle_seed": shuffle_seed,
        "key_type": "repo_id",
        "total_queries": len(queries),
        "total_unique_pairs": total_pairs,
        "relevance_criteria": RELEVANCE_CRITERIA,
        "queries": pool_entries,
    }


def save_pool(pool_payload: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(pool_payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _save_qrels_file(
    qrels_path: Path,
    judgments_map: Dict[Tuple[str, int], int],
    *,
    frozen: bool,
) -> None:
    rows = [
        {"query_id": qid, "repo_id": repo_id, "relevance": rel}
        for (qid, repo_id), rel in sorted(judgments_map.items())
    ]
    payload = {
        "schema_version": "1.0",
        "key_type": "repo_id",
        "updated_at": _utc_now_iso(),
        "frozen": frozen,
        "relevance_criteria": RELEVANCE_CRITERIA,
        "total_judgments": len(rows),
        "judgments": rows,
    }
    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    qrels_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def annotate_pool_interactive(pool_path: Path, qrels_path: Path) -> None:
    """Fast resumable terminal judge: tap 1 (relevant), 0 (not), s (skip), or q (save & quit)."""
    pool = json.loads(pool_path.read_text(encoding="utf-8-sig"))
    judgments_map: Dict[Tuple[str, int], int] = {}

    if qrels_path.is_file():
        existing = json.loads(qrels_path.read_text(encoding="utf-8-sig"))
        if existing.get("frozen"):
            raise RuntimeError(
                f"{qrels_path} is marked frozen=true. Do not mutate frozen ground-truth qrels!"
            )
        for row in existing.get("judgments", []):
            judgments_map[(str(row["query_id"]), int(row["repo_id"]))] = int(row["relevance"])

    all_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for q_block in pool["queries"]:
        for cand in q_block["candidates"]:
            all_pairs.append((q_block, cand))

    total = len(all_pairs)
    print("\n=== Blinded Relevance Annotation ===")
    print(f"  1 = {RELEVANCE_CRITERIA['1']}")
    print(f"  0 = {RELEVANCE_CRITERIA['0']}")
    print("  s = skip for later | q = save & quit\n")

    for idx, (q_block, cand) in enumerate(all_pairs, start=1):
        key = (str(q_block["query_id"]), int(cand["repo_id"]))
        if key in judgments_map:
            continue

        print(f"--- [{idx}/{total}] (labeled={len(judgments_map)}) ---")
        print(f"QUERY  [{q_block['query_id']}]: {q_block['query_text']}")
        print(
            f"REPO   : {cand['full_name']} | lang={cand['language'] or 'Unknown'} "
            f"| ★{cand['stars']} | repo_id={cand['repo_id']}"
        )
        if cand.get("topics"):
            print(f"TOPICS : {', '.join(cand['topics'][:8])}")
        print(f"DESC   : {cand['description'] or '(no description)'}")
        print(f"URL    : {cand['url']}")

        while True:
            choice = input("Label [1 / 0 / s / q]: ").strip().lower()
            if choice in ("1", "0"):
                judgments_map[key] = int(choice)
                _save_qrels_file(qrels_path, judgments_map, frozen=False)
                break
            if choice == "s":
                break
            if choice == "q":
                _save_qrels_file(qrels_path, judgments_map, frozen=False)
                print(f"Saved {len(judgments_map)}/{total} judgments to {qrels_path}.")
                return
            print("Enter 1, 0, s, or q.")

    all_done = len(judgments_map) >= total
    _save_qrels_file(qrels_path, judgments_map, frozen=all_done)
    print(f"\nDone! Saved {len(judgments_map)}/{total} judgments to {qrels_path} (frozen={all_done}).")