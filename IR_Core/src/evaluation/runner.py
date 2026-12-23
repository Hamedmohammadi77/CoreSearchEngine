"""CLI orchestrator for pooling, annotation, baseline eval, error analysis, and tuning (Phase 7)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from src.evaluation.config import EvaluationConfig
from src.evaluation.evaluator import build_error_analysis, compare_head_to_head, evaluate_model
from src.evaluation.models import (
    load_relevance_judgments,
    load_test_queries,
    relevant_sets_from_qrels,
)
from src.evaluation.optimizer import run_optimization
from src.evaluation.pooling import annotate_pool_interactive, build_blinded_pool, save_pool
from src.indexing.index_store import load_index_from_path
from src.query.query_processor import QueryProcessor
from src.retrieval.config import RetrievalConfig
from src.retrieval.result_generator import InMemoryMetadataStore
from src.retrieval.search_engine import SearchEngine


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_summary_row(res) -> None:
    p5 = res.macro_precision_at_k.get(5, 0.0)
    p10 = res.macro_precision_at_k.get(10, 0.0)
    r5 = res.macro_recall_at_k.get(5, 0.0)
    r10 = res.macro_recall_at_k.get(10, 0.0)
    f5 = res.macro_f1_at_k.get(5, 0.0)
    f10 = res.macro_f1_at_k.get(10, 0.0)
    print(
        f"  {res.model_name.upper():5s} | P@5={p5:.4f} | P@10={p10:.4f} "
        f"| R@5={r5:.4f} | R@10={r10:.4f} | F1@5={f5:.4f} | F1@10={f10:.4f} "
        f"| MAP={res.map_score:.4f} | lat_mean={res.mean_latency_ms:.2f}ms (p95={res.p95_latency_ms:.2f}ms)"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Evaluation CLI (Phase 7)")
    parser.add_argument("--pool", action="store_true", help="Build blinded annotation pool from both baselines")
    parser.add_argument("--annotate", action="store_true", help="Run interactive resumable 1/0 annotator")
    parser.add_argument("--baseline", action="store_true", help="Evaluate baseline TF-IDF vs BM25 on frozen qrels")
    parser.add_argument("--error-analysis", action="store_true", help="Generate structured error analysis JSON")
    parser.add_argument("--optimize", action="store_true", help="Run controlled BM25 & TF-IDF parameter grids")
    parser.add_argument("--all-eval", action="store_true", help="Run --baseline, --error-analysis, and --optimize")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    eval_cfg = EvaluationConfig()
    ret_cfg = RetrievalConfig(
        index_db_path=eval_cfg.index_db_path,
        metadata_db_path=eval_cfg.metadata_db_path,
    )

    if args.annotate:
        annotate_pool_interactive(eval_cfg.annotation_pool_path, eval_cfg.qrels_path)
        return 0

    if args.all_eval:
        args.baseline = True
        args.error_analysis = True
        args.optimize = True

    if not any((args.pool, args.baseline, args.error_analysis, args.optimize)):
        build_arg_parser().print_help()
        return 0

    queries = load_test_queries(eval_cfg.test_queries_path)
    index = load_index_from_path(eval_cfg.index_db_path, read_only=True)
    metadata = InMemoryMetadataStore.from_sqlite(eval_cfg.metadata_db_path)
    qp = QueryProcessor()
    engine = SearchEngine(index=index, metadata_lookup=metadata, query_processor=qp, config=ret_cfg)

    if args.pool:
        pool = build_blinded_pool(
            engine,
            queries,
            pool_k=eval_cfg.pool_k,
            shuffle_seed=eval_cfg.shuffle_seed,
        )
        save_pool(pool, eval_cfg.annotation_pool_path)
        print(
            f"Saved blinded pool: {pool['total_queries']} queries, "
            f"{pool['total_unique_pairs']} unique pairs -> {eval_cfg.annotation_pool_path}"
        )
        return 0

    valid_qids = {q.query_id for q in queries}
    valid_repo_ids = {d.repo_id for d in index.iter_doc_stats()}
    qrels = load_relevance_judgments(
        eval_cfg.qrels_path,
        valid_query_ids=valid_qids,
        valid_repo_ids=valid_repo_ids,
    )
    rel_sets = relevant_sets_from_qrels(qrels)

    tfidf_res = evaluate_model(
        engine, "tfidf", queries, rel_sets,
        k_values=eval_cfg.k_values, map_depth=eval_cfg.map_depth,
    )
    bm25_res = evaluate_model(
        engine, "bm25", queries, rel_sets,
        k_values=eval_cfg.k_values, map_depth=eval_cfg.map_depth,
    )
    comparison = compare_head_to_head(tfidf_res, bm25_res)

    if args.baseline:
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "index_meta": {
                "total_docs": index.meta.total_docs,
                "total_terms": index.meta.total_terms,
                "avgdl": round(index.meta.avgdl, 4),
                "idf_formula": index.meta.idf_formula,
            },
            "k_values": list(eval_cfg.k_values),
            "map_depth": eval_cfg.map_depth,
            "num_queries": len(queries),
            "results": {
                "tfidf": tfidf_res.to_dict(),
                "bm25": bm25_res.to_dict(),
            },
            "head_to_head_ap": comparison,
        }
        _write_json(eval_cfg.baseline_results_path, payload)
        print("\n=== Baseline Comparison (Frozen Qrels) ===")
        _print_summary_row(tfidf_res)
        _print_summary_row(bm25_res)
        print(
            f"  Head-to-head AP: BM25 wins={comparison['bm25_wins']}, "
            f"TF-IDF wins={comparison['tfidf_wins']}, ties={comparison['ties']}"
        )
        print(f"  Saved -> {eval_cfg.baseline_results_path}")

    if args.error_analysis:
        ea = build_error_analysis(tfidf_res, bm25_res, comparison, engine, rel_sets)
        _write_json(eval_cfg.error_analysis_path, ea)
        print(f"  Saved error analysis -> {eval_cfg.error_analysis_path}")

    if args.optimize:
        opt = run_optimization(
            index=index,
            metadata_lookup=metadata,
            query_processor=qp,
            queries=queries,
            relevant_sets=rel_sets,
            eval_config=eval_cfg,
            base_retrieval_config=ret_cfg,
        )
        _write_json(eval_cfg.optimization_results_path, opt)
        print("\n=== Optimization Summary ===")
        print(f"  Best BM25  : {opt['best_bm25']['params']} -> MAP={opt['best_bm25']['map_score']:.4f} | split={opt['best_bm25']['split_check']}")
        print(f"  Best TF-IDF: {opt['best_tfidf']['params']} -> MAP={opt['best_tfidf']['map_score']:.4f} | split={opt['best_tfidf']['split_check']}")
        print(f"  Recommended: {opt['recommended']}")
        print(f"  Saved -> {eval_cfg.optimization_results_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())