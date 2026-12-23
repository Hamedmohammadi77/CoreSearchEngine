"""Centralized evaluation configuration (Phase 7, P7-01)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class EvaluationConfig:
    """Paths, cutoffs, pooling settings, and controlled tuning grids."""

    # Input / output paths
    test_queries_path: Path = Path("data/evaluation/test_queries.json")
    annotation_pool_path: Path = Path("data/evaluation/annotation_pool.json")
    qrels_path: Path = Path("data/evaluation/relevance_judgments.json")
    baseline_results_path: Path = Path("data/evaluation/baseline_results.json")
    error_analysis_path: Path = Path("data/evaluation/error_analysis.json")
    optimization_results_path: Path = Path("data/evaluation/optimization_results.json")

    # Search engine databases (read-only)
    index_db_path: Path = Path("data/index/inverted_index.db")
    metadata_db_path: Path = Path("data/raw/core_search.db")

    # Standard cutoffs & pooling parameters
    k_values: Tuple[int, ...] = (5, 10)
    pool_k: int = 10
    map_depth: int = 100
    shuffle_seed: int = 42

    # Controlled in-scope tuning grids (P7-06)
    bm25_k1_grid: Tuple[float, ...] = (0.9, 1.2, 1.5, 2.0)
    bm25_b_grid: Tuple[float, ...] = (0.3, 0.5, 0.75, 0.9)

    def __post_init__(self) -> None:
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError("k_values must contain positive integers.")
        if self.pool_k <= 0:
            raise ValueError("pool_k must be > 0.")
        if self.map_depth < max(self.k_values):
            raise ValueError("map_depth must be >= max(k_values).")