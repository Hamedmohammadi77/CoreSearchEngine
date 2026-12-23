"""Typed evaluation data models and strict schema validators (Phase 7, P7-01).

Uses GitHub's stable numeric repo_id (NOT internal doc_id) as the ground-truth
key in relevance_judgments.json so annotations survive index rebuilds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Mapping, Set, Tuple

VALID_QUERY_CATEGORIES = ("natural_language", "keyword", "technical_term")

RELEVANCE_CRITERIA = {
    "1": "Relevant: README directly explains, implements, or serves as technical documentation for the query topic.",
    "0": "Not relevant: off-topic, wrong game engine when query specifies one, too generic, or mentions term only incidentally.",
}


@dataclass(frozen=True)
class TestQuery:
    """Single fixed evaluation query."""

    query_id: str
    query_text: str
    category: str
    domain: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_text": self.query_text,
            "category": self.category,
            "domain": self.domain,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class QueryMetrics:
    """Per-query retrieval evaluation metrics."""

    query_id: str
    query_text: str
    num_relevant: int
    num_retrieved: int
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    f1_at_k: Dict[int, float]
    average_precision: float
    latency_ms: float
    retrieved_repo_ids: Tuple[int, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_text": self.query_text,
            "num_relevant": self.num_relevant,
            "num_retrieved": self.num_retrieved,
            "precision_at_k": {str(k): round(v, 6) for k, v in sorted(self.precision_at_k.items())},
            "recall_at_k": {str(k): round(v, 6) for k, v in sorted(self.recall_at_k.items())},
            "f1_at_k": {str(k): round(v, 6) for k, v in sorted(self.f1_at_k.items())},
            "average_precision": round(self.average_precision, 6),
            "latency_ms": round(self.latency_ms, 3),
            "retrieved_repo_ids": list(self.retrieved_repo_ids),
        }


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Aggregated evaluation result for one model configuration."""

    model_name: str
    model_config: Dict[str, Any]
    macro_precision_at_k: Dict[int, float]
    macro_recall_at_k: Dict[int, float]
    macro_f1_at_k: Dict[int, float]
    map_score: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_query_metrics: List[QueryMetrics]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_config": dict(self.model_config),
            "macro_precision_at_k": {str(k): round(v, 6) for k, v in sorted(self.macro_precision_at_k.items())},
            "macro_recall_at_k": {str(k): round(v, 6) for k, v in sorted(self.macro_recall_at_k.items())},
            "macro_f1_at_k": {str(k): round(v, 6) for k, v in sorted(self.macro_f1_at_k.items())},
            "map_score": round(self.map_score, 6),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "per_query_metrics": [qm.to_dict() for qm in self.per_query_metrics],
        }


# ---------------------------------------------------------------------------
# Strict JSON loaders & validators
# ---------------------------------------------------------------------------

def load_test_queries(path: Path) -> List[TestQuery]:
    """Load and strictly validate data/evaluation/test_queries.json."""
    if not path.is_file():
        raise FileNotFoundError(f"Test queries file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_queries = payload.get("queries") if isinstance(payload, dict) else payload
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("test_queries.json must contain a non-empty list of queries.")

    seen_ids: Set[str] = set()
    queries: List[TestQuery] = []

    for idx, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            raise ValueError(f"Query entry #{idx} must be a JSON object.")
        qid = str(item.get("query_id") or "").strip()
        qtext = str(item.get("query_text") or "").strip()
        category = str(item.get("category") or "").strip()
        if not qid:
            raise ValueError(f"Query entry #{idx} is missing query_id.")
        if qid in seen_ids:
            raise ValueError(f"Duplicate query_id found: {qid!r}.")
        if not qtext:
            raise ValueError(f"Query {qid!r} has empty query_text.")
        if category not in VALID_QUERY_CATEGORIES:
            raise ValueError(
                f"Query {qid!r} has invalid category {category!r}. "
                f"Expected one of {VALID_QUERY_CATEGORIES}."
            )
        seen_ids.add(qid)
        queries.append(
            TestQuery(
                query_id=qid,
                query_text=qtext,
                category=category,
                domain=str(item.get("domain") or "").strip(),
                notes=str(item.get("notes") or "").strip(),
            )
        )
    return queries


def load_relevance_judgments(
    path: Path,
    *,
    valid_query_ids: AbstractSet[str] | None = None,
    valid_repo_ids: AbstractSet[int] | None = None,
) -> Dict[str, Dict[int, int]]:
    """Load and validate relevance_judgments.json -> {query_id: {repo_id: 0|1}}."""
    if not path.is_file():
        raise FileNotFoundError(f"Relevance judgments file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_items = payload.get("judgments") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        raise ValueError("relevance_judgments.json must contain a 'judgments' list.")

    seen_pairs: Set[Tuple[str, int]] = set()
    qrels: Dict[str, Dict[int, int]] = {}

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"Judgment entry #{idx} must be a JSON object.")

        qid = str(item.get("query_id") or "").strip()
        repo_id = item.get("repo_id")
        rel = item.get("relevance")

        if not qid:
            raise ValueError(f"Judgment entry #{idx} is missing query_id.")
        if valid_query_ids is not None and qid not in valid_query_ids:
            raise ValueError(f"Judgment references unknown query_id {qid!r}.")

        if isinstance(repo_id, bool) or not isinstance(repo_id, int) or repo_id <= 0:
            raise ValueError(f"Judgment entry #{idx} has invalid repo_id: {repo_id!r}.")
        if valid_repo_ids is not None and repo_id not in valid_repo_ids:
            raise ValueError(f"Judgment references unknown repo_id {repo_id} not in corpus.")

        if isinstance(rel, bool) or rel not in (0, 1):
            raise ValueError(
                f"Judgment ({qid}, {repo_id}) has invalid relevance label {rel!r}. Must be 0 or 1."
            )

        pair = (qid, repo_id)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate judgment pair found: query_id={qid!r}, repo_id={repo_id}.")
        seen_pairs.add(pair)

        qrels.setdefault(qid, {})[repo_id] = int(rel)

    return qrels


def relevant_sets_from_qrels(qrels: Mapping[str, Mapping[int, int]]) -> Dict[str, Set[int]]:
    """Extract {query_id: set of repo_ids labeled 1}."""
    return {
        qid: {repo_id for repo_id, label in labels.items() if label == 1}
        for qid, labels in qrels.items()
    }