"""Controlled in-scope parameter grid optimizer with split-stability checks (Phase 7, P7-06).

Never modifies frozen relevance_judgments.json.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from src.evaluation.config import EvaluationConfig
from src.evaluation.evaluator import evaluate_model
from src.evaluation.metrics import mean_average_precision
from src.evaluation.models import ModelEvaluationResult, TestQuery
from src.indexing.index_model import InvertedIndex
from src.query.query_processor import QueryProcessor
from src.retrieval.config import RetrievalConfig
from src.retrieval.result_generator import MetadataLookup
from src.retrieval.search_engine import SearchEngine


def _split_metrics(res: ModelEvaluationResult) -> Dict[str, float]:
    """Compute odd/even query split MAPs to flag small-query-set overfitting risk."""
    even_aps = [qm.average_precision for idx, qm in enumerate(res.per_query_metrics) if idx % 2 == 0]
    odd_aps = [qm.average_precision for idx, qm in enumerate(res.per_query_metrics) if idx % 2 == 1]
    even_map = mean_average_precision(even_aps)
    odd_map = mean_average_precision(odd_aps)
    return {
        "even_split_map": round(even_map, 6),
        "odd_split_map": round(odd_map, 6),
        "split_gap": round(abs(even_map - odd_map), 6),
    }


def _stability_vs_baseline(
    candidate: ModelEvaluationResult,
    baseline: ModelEvaluationResult,
    *,
    eps: float = 1e-9,
) -> Dict[str, int]:
    base_ap = {qm.query_id: qm.average_precision for qm in baseline.per_query_metrics}
    improved = hurt = unchanged = 0
    for qm in candidate.per_query_metrics:
        diff = qm.average_precision - base_ap[qm.query_id]
        if abs(diff) <= eps:
            unchanged += 1
        elif diff > 0:
            improved += 1
        else:
            hurt += 1
    return {"improved_queries": improved, "hurt_queries": hurt, "unchanged_queries": unchanged}


def run_optimization(
    *,
    index: InvertedIndex,
    metadata_lookup: MetadataLookup,
    query_processor: QueryProcessor,
    queries: Sequence[TestQuery],
    relevant_sets: Mapping[str, Set[int]],
    eval_config: EvaluationConfig,
    base_retrieval_config: RetrievalConfig | None = None,
) -> Dict[str, Any]:
    """Run controlled BM25 (k1, b) and TF-IDF weighting sweeps on frozen qrels."""
    base_cfg = base_retrieval_config or RetrievalConfig()
    primary_k = max(eval_config.k_values)

    # Baseline BM25 reference for per-query stability comparison
    base_engine = SearchEngine(
        index=index,
        metadata_lookup=metadata_lookup,
        query_processor=query_processor,
        config=base_cfg,
    )
    bm25_baseline = evaluate_model(
        base_engine,
        "bm25",
        queries,
        relevant_sets,
        k_values=eval_config.k_values,
        map_depth=eval_config.map_depth,
    )
    tfidf_baseline = evaluate_model(
        base_engine,
        "tfidf",
        queries,
        relevant_sets,
        k_values=eval_config.k_values,
        map_depth=eval_config.map_depth,
    )

    bm25_runs: List[Dict[str, Any]] = []
    for k1 in eval_config.bm25_k1_grid:
        for b in eval_config.bm25_b_grid:
            cfg = replace(base_cfg, bm25_k1=k1, bm25_b=b)
            eng = SearchEngine(
                index=index,
                metadata_lookup=metadata_lookup,
                query_processor=query_processor,
                config=cfg,
            )
            res = evaluate_model(
                eng,
                "bm25",
                queries,
                relevant_sets,
                k_values=eval_config.k_values,
                map_depth=eval_config.map_depth,
                model_config={"k1": k1, "b": b, "use_qtf": cfg.bm25_use_qtf},
            )
            bm25_runs.append(
                {
                    "params": {"k1": k1, "b": b},
                    "map_score": round(res.map_score, 6),
                    "macro_precision_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_precision_at_k.items())},
                    "macro_recall_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_recall_at_k.items())},
                    "macro_f1_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_f1_at_k.items())},
                    "stability_vs_default_bm25": _stability_vs_baseline(res, bm25_baseline),
                    "split_check": _split_metrics(res),
                    "_sort_key": (-res.map_score, -res.macro_precision_at_k[primary_k], k1, b),
                }
            )

    bm25_runs.sort(key=lambda r: r["_sort_key"])
    for r in bm25_runs:
        r.pop("_sort_key", None)

    tfidf_runs: List[Dict[str, Any]] = []
    for sublinear in (False, True):
        for use_norm in (False, True):
            cfg = replace(base_cfg, tfidf_sublinear_tf=sublinear, tfidf_use_length_norm=use_norm)
            eng = SearchEngine(
                index=index,
                metadata_lookup=metadata_lookup,
                query_processor=query_processor,
                config=cfg,
            )
            res = evaluate_model(
                eng,
                "tfidf",
                queries,
                relevant_sets,
                k_values=eval_config.k_values,
                map_depth=eval_config.map_depth,
                model_config={
                    "sublinear_tf": sublinear,
                    "use_length_norm": use_norm,
                    "use_qtf": cfg.tfidf_use_qtf,
                },
            )
            tfidf_runs.append(
                {
                    "params": {"sublinear_tf": sublinear, "use_length_norm": use_norm},
                    "map_score": round(res.map_score, 6),
                    "macro_precision_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_precision_at_k.items())},
                    "macro_recall_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_recall_at_k.items())},
                    "macro_f1_at_k": {str(k): round(v, 6) for k, v in sorted(res.macro_f1_at_k.items())},
                    "stability_vs_default_tfidf": _stability_vs_baseline(res, tfidf_baseline),
                    "split_check": _split_metrics(res),
                    "_sort_key": (-res.map_score, -res.macro_precision_at_k[primary_k], int(not sublinear), int(not use_norm)),
                }
            )

    tfidf_runs.sort(key=lambda r: r["_sort_key"])
    for r in tfidf_runs:
        r.pop("_sort_key", None)

    best_bm25 = bm25_runs[0]
    best_tfidf = tfidf_runs[0]
    recommended_model = "bm25" if best_bm25["map_score"] >= best_tfidf["map_score"] else "tfidf"
    recommended_params = best_bm25["params"] if recommended_model == "bm25" else best_tfidf["params"]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_metric": "MAP",
        "num_queries": len(queries),
        "k_values": list(eval_config.k_values),
        "map_depth": eval_config.map_depth,
        "overfitting_warning": (
            "Tuning was evaluated on a fixed 20-query academic dataset. "
            "Verify split_gap and stability_vs_default before changing defaults."
        ),
        "baseline_reference": {
            "bm25": {"params": {"k1": base_cfg.bm25_k1, "b": base_cfg.bm25_b}, "map_score": round(bm25_baseline.map_score, 6)},
            "tfidf": {
                "params": {"sublinear_tf": base_cfg.tfidf_sublinear_tf, "use_length_norm": base_cfg.tfidf_use_length_norm},
                "map_score": round(tfidf_baseline.map_score, 6),
            },
        },
        "best_bm25": best_bm25,
        "best_tfidf": best_tfidf,
        "recommended": {
            "model": recommended_model,
            "params": recommended_params,
            "map_score": best_bm25["map_score"] if recommended_model == "bm25" else best_tfidf["map_score"],
        },
        "bm25_grid_results": bm25_runs,
        "tfidf_variant_results": tfidf_runs,
    }