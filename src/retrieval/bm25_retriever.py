"""From-scratch Okapi BM25 retrieval and ranking model (Phase 6, P6-04).

Formula:
  IDF_BM25(t) = ln(((N - df(t) + 0.5) / (df(t) + 0.5)) + 1.0)
                (non-negative Robertson-Sparck Jones / Lucene variant,
                 computed strictly from N and df — NEVER reuses TF-IDF's stored idf)

  score(D, Q) = sum_{t in Q} q_w(t, Q) * IDF_BM25(t) *
                  [ tf(t, D) * (k1 + 1) ] /
                  [ tf(t, D) + k1 * (1 - b + b * (|D| / avgdl)) ]

  where q_w(t, Q) = qtf(t, Q) if bm25_use_qtf else 1.0.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Set

from src.indexing.index_model import InvertedIndex
from src.query.models import ProcessedQuery
from src.retrieval.base_retriever import BaseRetriever, rank_scores, validate_top_k
from src.retrieval.config import RetrievalConfig
from src.retrieval.models import RetrievalResult


def compute_bm25_idf(total_docs: int, df: int) -> float:
    """Compute non-negative BM25 IDF strictly from N and df."""
    if total_docs <= 0 or df <= 0:
        return 0.0
    if df > total_docs:
        raise ValueError(f"df={df} cannot exceed total_docs={total_docs}.")

    ratio = (total_docs - df + 0.5) / (df + 0.5)
    value = math.log(ratio + 1.0)
    return value if math.isfinite(value) else 0.0


class BM25Retriever(BaseRetriever):
    """Pure, stateless Okapi BM25 retriever reading strictly from InvertedIndex."""

    def __init__(
        self,
        index: InvertedIndex,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()

    @property
    def model_name(self) -> str:
        return "bm25"

    def retrieve(self, processed_query: ProcessedQuery, top_k: int | None = None) -> RetrievalResult:
        resolved_k = validate_top_k(
            self.config.default_top_k if top_k is None else top_k,
            self.config.max_top_k,
        )

        total_docs = self.index.meta.total_docs
        avgdl = self.index.meta.avgdl
        if processed_query.is_empty or total_docs <= 0 or avgdl <= 0.0:
            return RetrievalResult(ranked_documents=[], total_matched=0)

        k1 = self.config.bm25_k1
        b = self.config.bm25_b

        scores: Dict[int, float] = defaultdict(float)
        matched_terms: Dict[int, Set[str]] = defaultdict(set)

        if self.config.bm25_use_qtf:
            query_items = processed_query.term_frequencies.items()
        else:
            query_items = ((term, 1) for term in processed_query.unique_terms)

        for term, qtf in query_items:
            term_stats = self.index.get_term_stats(term)
            if term_stats is None or term_stats.df <= 0:
                continue  # OOV term skipped cleanly

            idf_bm25 = compute_bm25_idf(total_docs, term_stats.df)
            if idf_bm25 <= 0.0:
                continue

            q_weight = float(qtf) if self.config.bm25_use_qtf else 1.0

            for posting in self.index.get_postings(term):
                if posting.tf <= 0:
                    continue
                doc_length = self.index.get_doc_length(posting.doc_id)
                if doc_length is None or doc_length <= 0:
                    continue

                denom = posting.tf + k1 * (1.0 - b + b * (doc_length / avgdl))
                if denom <= 0.0:
                    continue

                tf_component = (posting.tf * (k1 + 1.0)) / denom
                scores[posting.doc_id] += q_weight * idf_bm25 * tf_component
                matched_terms[posting.doc_id].add(term)

        return rank_scores(scores, matched_terms, resolved_k)