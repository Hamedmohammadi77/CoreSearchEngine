"""Model evaluator, head-to-head comparator, and error-analysis builder (Phase 7, P7-04 & P7-05)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from src.evaluation.metrics import (
    average_precision,
    compute_percentile,
    f1_at_k,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)
from src.evaluation.models import ModelEvaluationResult, QueryMetrics, TestQuery
from src.retrieval.search_engine import SearchEngine


def evaluate_model(
    engine: SearchEngine,
    model_name: str,
    queries: Sequence[TestQuery],
    relevant_sets: Mapping[str, Set[int]],
    *,
    k_values: Tuple[int, ...] = (5, 10),
    map_depth: int = 100,
    model_config: Dict[str, Any] | None = None,
) -> ModelEvaluationResult:
    """Evaluate one model configuration on identical queries, qrels, and cutoffs."""
    per_query: List[QueryMetrics] = []
    latencies: List[float] = []

    p_sums: Dict[int, float] = {k: 0.0 for k in k_values}
    r_sums: Dict[int, float] = {k: 0.0 for k in k_values}
    f1_sums: Dict[int, float] = {k: 0.0 for k in k_values}
    ap_scores: List[float] = []

    for query in queries:
        rel_ids = relevant_sets.get(query.query_id, set())
        resp = engine.search(query.query_text, model=model_name, top_k=map_depth)
        ranked_repo_ids = [item.repo_id for item in resp.results]

        p_map: Dict[int, float] = {}
        r_map: Dict[int, float] = {}
        f1_map: Dict[int, float] = {}
        for k in k_values:
            pk = precision_at_k(ranked_repo_ids, rel_ids, k)
            rk = recall_at_k(ranked_repo_ids, rel_ids, k)
            fk = f1_at_k(pk, rk)
            p_map[k] = pk
            r_map[k] = rk
            f1_map[k] = fk
            p_sums[k] += pk
            r_sums[k] += rk
            f1_sums[k] += fk

        ap = average_precision(ranked_repo_ids, rel_ids, max_k=map_depth)
        ap_scores.append(ap)
        latencies.append(resp.execution_time_ms)

        per_query.append(
            QueryMetrics(
                query_id=query.query_id,
                query_text=query.query_text,
                num_relevant=len(rel_ids),
                num_retrieved=len(ranked_repo_ids),
                precision_at_k=p_map,
                recall_at_k=r_map,
                f1_at_k=f1_map,
                average_precision=ap,
                latency_ms=resp.execution_time_ms,
                retrieved_repo_ids=tuple(ranked_repo_ids),
            )
        )

    n = len(queries)
    macro_p = {k: (p_sums[k] / n if n else 0.0) for k in k_values}
    macro_r = {k: (r_sums[k] / n if n else 0.0) for k in k_values}
    macro_f1 = {k: (f1_sums[k] / n if n else 0.0) for k in k_values}
    mean_lat = (sum(latencies) / n) if n else 0.0
    p95_lat = compute_percentile(latencies, 95.0)

    resolved_cfg = dict(model_config) if model_config is not None else dict(engine.config.to_dict())
    return ModelEvaluationResult(
        model_name=model_name,
        model_config=resolved_cfg,
        macro_precision_at_k=macro_p,
        macro_recall_at_k=macro_r,
        macro_f1_at_k=macro_f1,
        map_score=mean_average_precision(ap_scores),
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        per_query_metrics=per_query,
    )


def compare_head_to_head(
    tfidf_result: ModelEvaluationResult,
    bm25_result: ModelEvaluationResult,
    *,
    tie_eps: float = 1e-9,
) -> Dict[str, Any]:
    """Compare TF-IDF and BM25 per-query AP win/tie/loss counts."""
    tfidf_by_q = {m.query_id: m.average_precision for m in tfidf_result.per_query_metrics}
    bm25_by_q = {m.query_id: m.average_precision for m in bm25_result.per_query_metrics}

    bm25_wins = 0
    tfidf_wins = 0
    ties = 0
    deltas: List[Dict[str, Any]] = []

    for qm in bm25_result.per_query_metrics:
        qid = qm.query_id
        ap_bm25 = bm25_by_q[qid]
        ap_tfidf = tfidf_by_q[qid]
        diff = ap_bm25 - ap_tfidf

        if abs(diff) <= tie_eps:
            winner = "tie"
            ties += 1
        elif diff > 0:
            winner = "bm25"
            bm25_wins += 1
        else:
            winner = "tfidf"
            tfidf_wins += 1

        deltas.append(
            {
                "query_id": qid,
                "query_text": qm.query_text,
                "ap_tfidf": round(ap_tfidf, 6),
                "ap_bm25": round(ap_bm25, 6),
                "delta_bm25_minus_tfidf": round(diff, 6),
                "winner": winner,
            }
        )

    return {
        "bm25_wins": bm25_wins,
        "tfidf_wins": tfidf_wins,
        "ties": ties,
        "per_query_deltas": deltas,
    }


def _inspect_query_top_results(
    engine: SearchEngine,
    query_text: str,
    rel_ids: Set[int],
    *,
    top_k: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for model_name in ("tfidf", "bm25"):
        resp = engine.search(query_text, model=model_name, top_k=top_k)
        out[model_name] = [
            {
                "rank": item.rank,
                "repo_id": item.repo_id,
                "full_name": item.full_name,
                "score": round(item.score, 4),
                "doc_length": engine.index.get_doc_length(item.doc_id),
                "matched_terms": list(item.matched_terms),
                "relevant": 1 if item.repo_id in rel_ids else 0,
                "description": item.description[:140],
            }
            for item in resp.results
        ]
    return out


def build_error_analysis(
    tfidf_result: ModelEvaluationResult,
    bm25_result: ModelEvaluationResult,
    comparison: Dict[str, Any],
    engine: SearchEngine,
    relevant_sets: Mapping[str, Set[int]],
    *,
    top_inspect: int = 5,
) -> Dict[str, Any]:
    """Extract lowest-AP queries and largest BM25/TF-IDF disagreements for manual diagnosis."""
    deltas = list(comparison["per_query_deltas"])

    lowest_both = sorted(
        deltas,
        key=lambda d: ((d["ap_tfidf"] + d["ap_bm25"]) / 2.0, d["query_id"]),
    )[:5]
    largest_bm25_wins = sorted(
        [d for d in deltas if d["delta_bm25_minus_tfidf"] > 0],
        key=lambda d: (-d["delta_bm25_minus_tfidf"], d["query_id"]),
    )[:3]
    largest_tfidf_wins = sorted(
        [d for d in deltas if d["delta_bm25_minus_tfidf"] < 0],
        key=lambda d: (d["delta_bm25_minus_tfidf"], d["query_id"]),
    )[:3]

    def _enrich(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        enriched: List[Dict[str, Any]] = []
        for entry in items:
            qid = entry["query_id"]
            rel_ids = relevant_sets.get(qid, set())
            enriched.append(
                {
                    **entry,
                    "num_relevant": len(rel_ids),
                    "top_results": _inspect_query_top_results(
                        engine, entry["query_text"], rel_ids, top_k=top_inspect
                    ),
                }
            )
        return enriched

    return {
        "lowest_ap_both_models": _enrich(lowest_both),
        "largest_bm25_wins": _enrich(largest_bm25_wins),
        "largest_tfidf_wins": _enrich(largest_tfidf_wins),
        "avgdl": round(engine.index.meta.avgdl, 4),
    }