"""Result reranking helpers: Maximal Marginal Relevance (MMR) & lexical boosts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .bm25 import tokenize
from .embeddings import cosine_similarity


@dataclass
class RerankCandidate:
    id: str
    vector: list[float]
    base_score: float
    text: str = ""
    metadata: dict[str, object] | None = None


def mmr_rerank(
    query_vector: Sequence[float],
    candidates: Sequence[RerankCandidate],
    *,
    k: int = 5,
    lambda_mult: float = 0.7,
) -> list[RerankCandidate]:
    """Select k diverse yet relevant results using Maximal Marginal Relevance."""
    if not candidates or k <= 0:
        return []
    lam = max(0.0, min(1.0, lambda_mult))
    remaining = list(candidates)
    selected: list[RerankCandidate] = []
    query_sims = {c.id: cosine_similarity(query_vector, c.vector) for c in remaining}

    while remaining and len(selected) < k:
        best_idx = 0
        best_val = float("-inf")
        for idx, cand in enumerate(remaining):
            rel = query_sims[cand.id]
            if not selected:
                score = rel
            else:
                redundancy = max(cosine_similarity(cand.vector, s.vector) for s in selected)
                score = lam * rel - (1.0 - lam) * redundancy
            if score > best_val:
                best_val = score
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected


def lexical_boost_rerank(
    query_text: str,
    candidates: Sequence[RerankCandidate],
    *,
    exact_phrase_boost: float = 0.35,
    token_overlap_boost: float = 0.15,
    field_boosts: Mapping[str, float] | None = None,
) -> list[RerankCandidate]:
    """Re-score candidates by combining dense score with local lexical overlap boosts."""
    q_terms = set(tokenize(query_text))
    phrase = query_text.strip().lower()
    f_boosts = dict(field_boosts or {})
    rescored: list[tuple[float, RerankCandidate]] = []

    for cand in candidates:
        score = float(cand.base_score)
        body = cand.text.lower()
        if phrase and phrase in body:
            score += exact_phrase_boost
        if q_terms:
            doc_terms = set(tokenize(cand.text))
            overlap = len(q_terms & doc_terms) / len(q_terms)
            score += token_overlap_boost * overlap
        if cand.metadata:
            for key, weight in f_boosts.items():
                if cand.metadata.get(key):
                    score += float(weight)
        rescored.append((score, cand))

    rescored.sort(key=lambda item: (-item[0], item[1].id))
    return [c for _, c in rescored]


def normalize_scores(values: Sequence[float]) -> list[float]:
    """Min-max normalize a sequence of scores into [0, 1]."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / span for v in values]


def reciprocal_discount(ranks: Sequence[int]) -> float:
    """Compute DCG-style discount sum for relevance evaluation."""
    return sum(1.0 / math.log2(r + 1.0) for r in ranks if r >= 1)
