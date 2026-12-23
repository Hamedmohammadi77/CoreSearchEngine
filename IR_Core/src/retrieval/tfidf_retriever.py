"""From-scratch TF-IDF retrieval and ranking model (Phase 6, P6-03).

Formula (baseline):
  w_tf(t, D) = (1 + ln(tf(t, D)))  if sublinear_tf else tf(t, D)
  w_td(t, D) = w_tf(t, D) * idf(t)   (uses Phase 4 stored smooth_ln IDF)
  q_w(t, Q)  = qtf(t, Q)             if use_qtf else 1.0

  score(D, Q) = sum_{t in Q} [ q_w(t, Q) * w_td(t, D) ] / norm(D)

  where norm(D) = sqrt(sum_{t in D} w_td(t, D)^2) if use_length_norm else 1.0
  (precomputed once at initialization from InvertedIndex — zero SQL during search).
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


def compute_tf_weight(tf: int, *, sublinear: bool = True) -> float:
    """Compute document term-frequency weight safely."""
    if tf <= 0:
        return 0.0
    if sublinear:
        return 1.0 + math.log(tf)
    return float(tf)


class TFIDFRetriever(BaseRetriever):
    """Pure, stateless TF-IDF retriever reading strictly from InvertedIndex."""

    def __init__(
        self,
        index: InvertedIndex,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        self._doc_norms: Dict[int, float] = (
            self._precompute_doc_norms() if self.config.tfidf_use_length_norm else {}
        )

    @property
    def model_name(self) -> str:
        return "tfidf"

    def _precompute_doc_norms(self) -> Dict[int, float]:
        """Precompute Euclidean (L2) TF-IDF document norms once from InvertedIndex."""
        norm_sq: Dict[int, float] = defaultdict(float)
        sublinear = self.config.tfidf_sublinear_tf

        for entry in self.index.iter_terms():
            idf = entry.idf
            if idf <= 0.0 or not math.isfinite(idf):
                continue
            for posting in entry.postings:
                w = compute_tf_weight(posting.tf, sublinear=sublinear) * idf
                norm_sq[posting.doc_id] += w * w

        return {
            doc_id: math.sqrt(val)
            for doc_id, val in norm_sq.items()
            if val > 0.0 and math.isfinite(val)
        }

    def retrieve(self, processed_query: ProcessedQuery, top_k: int | None = None) -> RetrievalResult:
        resolved_k = validate_top_k(
            self.config.default_top_k if top_k is None else top_k,
            self.config.max_top_k,
        )

        if processed_query.is_empty or self.index.meta.total_docs <= 0:
            return RetrievalResult(ranked_documents=[], total_matched=0)

        scores: Dict[int, float] = defaultdict(float)
        matched_terms: Dict[int, Set[str]] = defaultdict(set)

        if self.config.tfidf_use_qtf:
            query_items = processed_query.term_frequencies.items()
        else:
            query_items = ((term, 1) for term in processed_query.unique_terms)

        sublinear = self.config.tfidf_sublinear_tf

        for term, qtf in query_items:
            term_stats = self.index.get_term_stats(term)
            if term_stats is None or term_stats.df <= 0:
                continue  # OOV term skipped cleanly

            idf = term_stats.idf
            if idf <= 0.0 or not math.isfinite(idf):
                continue

            q_weight = float(qtf) if self.config.tfidf_use_qtf else 1.0
            for posting in self.index.get_postings(term):
                tf_w = compute_tf_weight(posting.tf, sublinear=sublinear)
                scores[posting.doc_id] += q_weight * tf_w * idf
                matched_terms[posting.doc_id].add(term)

        if self.config.tfidf_use_length_norm:
            normalized_scores: Dict[int, float] = {}
            for doc_id, raw_score in scores.items():
                norm = self._doc_norms.get(doc_id, 0.0)
                if norm > 0.0:
                    normalized_scores[doc_id] = raw_score / norm
            scores = normalized_scores

        return rank_scores(scores, matched_terms, resolved_k)