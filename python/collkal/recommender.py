"""Vector-based recommendation helpers: profile building, Rocchio, and diversity.

Builds user/session taste vectors from interaction histories with exponential
recency decay, applies positive/negative feedback steering, and scores
candidate items with optional category diversity caps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    inv = 1.0 / norm
    return [float(x) * inv for x in vec]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


@dataclass(frozen=True)
class Interaction:
    """User interaction event tied to an item vector."""

    item_id: str
    weight: float = 1.0
    age_days: float = 0.0


@dataclass(frozen=True)
class CandidateItem:
    """Item eligible for recommendation scoring and diversity reranking."""

    item_id: str
    vector: tuple[float, ...]
    category: str = ""
    popularity: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Recommendation:
    """Ranked recommendation output."""

    item_id: str
    score: float
    similarity: float
    category: str


def build_user_profile(
    interactions: Sequence[Interaction],
    item_vectors: Mapping[str, Sequence[float]],
    *,
    half_life_days: float = 14.0,
) -> list[float]:
    """Aggregate interacted item embeddings with exponential recency decay."""
    if not interactions:
        return []
    if half_life_days <= 0.0:
        raise ValueError("half_life_days must be positive")
    decay_k = math.log(2.0) / half_life_days
    dim: int | None = None
    acc: list[float] = []
    total_w = 0.0
    for event in interactions:
        vec = item_vectors.get(event.item_id)
        if vec is None:
            continue
        if dim is None:
            dim = len(vec)
            acc = [0.0] * dim
        elif len(vec) != dim:
            raise ValueError("All item vectors must share the same dimension")
        eff_w = float(event.weight) * math.exp(-decay_k * max(0.0, float(event.age_days)))
        total_w += abs(eff_w)
        for i in range(dim):
            acc[i] += eff_w * float(vec[i])
    if dim is None or total_w <= 1e-12:
        return []
    return _normalize(acc)


def rocchio_update(
    query: Sequence[float],
    positives: Sequence[Sequence[float]] = (),
    negatives: Sequence[Sequence[float]] = (),
    *,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
) -> list[float]:
    """Apply Rocchio relevance feedback steering to a profile/query vector."""
    dim = len(query)
    out = [alpha * float(x) for x in query]
    if positives:
        inv_p = beta / len(positives)
        for vec in positives:
            if len(vec) != dim:
                raise ValueError("Positive vector dimension mismatch")
            for i in range(dim):
                out[i] += inv_p * float(vec[i])
    if negatives:
        inv_n = gamma / len(negatives)
        for vec in negatives:
            if len(vec) != dim:
                raise ValueError("Negative vector dimension mismatch")
            for i in range(dim):
                out[i] -= inv_n * float(vec[i])
    return _normalize(out)


def recommend_items(
    profile: Sequence[float],
    candidates: Sequence[CandidateItem],
    *,
    top_k: int = 10,
    exclude_ids: set[str] | frozenset[str] = frozenset(),
    max_per_category: int | None = None,
    popularity_boost: float = 0.0,
) -> list[Recommendation]:
    """Score and rank candidate items with optional category diversity caps."""
    if top_k <= 0 or not candidates:
        return []
    has_profile = bool(profile) and any(abs(x) > 1e-12 for x in profile)
    scored: list[Recommendation] = []
    for item in candidates:
        if item.item_id in exclude_ids:
            continue
        sim = _cosine(profile, item.vector) if has_profile else 0.0
        final = sim + popularity_boost * float(item.popularity)
        scored.append(
            Recommendation(
                item_id=item.item_id,
                score=final,
                similarity=sim,
                category=item.category,
            )
        )
    scored.sort(key=lambda r: (-r.score, r.item_id))

    if max_per_category is None or max_per_category <= 0:
        return scored[:top_k]

    chosen: list[Recommendation] = []
    cat_counts: dict[str, int] = {}
    for rec in scored:
        if len(chosen) >= top_k:
            break
        if rec.category:
            used = cat_counts.get(rec.category, 0)
            if used >= max_per_category:
                continue
            cat_counts[rec.category] = used + 1
        chosen.append(rec)
    return chosen
