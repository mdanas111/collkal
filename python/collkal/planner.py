"""Cost-based query execution planner for Collkal collections.

Selects between exact flat scan, KD-tree, HNSW, IVF, RP-forest, and
pre-filter vs. post-filter execution strategies using collection statistics
and query latency/recall goals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

IndexStrategy = Literal["flat", "kd_tree", "hnsw", "ivf", "rp_forest", "hybrid_rrf"]
FilterStrategy = Literal["none", "pre_filter", "post_filter", "iterative"]


@dataclass(frozen=True)
class CollectionProfile:
    """Statistical profile of a target collection used by the planner."""

    num_vectors: int
    dimension: int
    metric: str = "cosine"
    has_hnsw: bool = True
    has_ivf: bool = False
    has_bm25: bool = False
    tombstone_ratio: float = 0.0
    avg_vector_norm: float = 1.0


@dataclass(frozen=True)
class QueryShape:
    """Characteristics of an incoming search query."""

    top_k: int = 10
    has_text_query: bool = False
    has_filter: bool = False
    estimated_selectivity: float = 1.0  # fraction of rows passing filter
    target_recall: float = 0.95
    prefer_exact: bool = False


@dataclass(frozen=True)
class QueryPlan:
    """Chosen execution plan and estimated work metrics."""

    index_strategy: IndexStrategy
    filter_strategy: FilterStrategy
    ef_search: int
    nprobe: int
    estimated_distance_ops: int
    estimated_latency_ms: float
    suggest_compaction: bool
    reasons: tuple[str, ...]


def plan_query(profile: CollectionProfile, query: QueryShape) -> QueryPlan:
    """Choose the lowest-cost index and filter plan meeting ``target_recall``."""
    n = max(0, profile.num_vectors)
    d = max(1, profile.dimension)
    k = max(1, query.top_k)
    sel = max(0.0, min(1.0, query.estimated_selectivity))
    reasons: list[str] = []

    if n == 0:
        return QueryPlan(
            index_strategy="flat",
            filter_strategy="none",
            ef_search=0,
            nprobe=0,
            estimated_distance_ops=0,
            estimated_latency_ms=0.0,
            suggest_compaction=False,
            reasons=("Collection is empty.",),
        )

    suggest_compact = profile.tombstone_ratio >= 0.25
    if suggest_compact:
        reasons.append(f"Tombstone ratio {profile.tombstone_ratio:.0%} warrants compaction.")

    if not query.has_filter:
        filter_strategy: FilterStrategy = "none"
    elif sel <= 0.08:
        filter_strategy = "pre_filter"
        reasons.append(f"Low filter selectivity ({sel:.1%}) favors exact pre-filtering.")
    elif sel >= 0.65:
        filter_strategy = "post_filter"
        reasons.append(f"High filter selectivity ({sel:.1%}) favors post-filtering.")
    else:
        filter_strategy = "iterative"
        reasons.append(f"Moderate filter selectivity ({sel:.1%}) favors iterative expansion.")

    ef_search = 0
    nprobe = 0
    effective_n = int(n * sel) if filter_strategy == "pre_filter" else n

    if query.has_text_query and profile.has_bm25:
        index_strategy: IndexStrategy = "hybrid_rrf"
        ef_search = max(k * 4, 64)
        ops = min(effective_n, max(k * 8, int(math.log2(max(n, 2)) * 24)))
        reasons.append("Text + vector query with BM25 available selects hybrid RRF fusion.")
    elif query.prefer_exact or effective_n <= 2000 or filter_strategy == "pre_filter":
        index_strategy = "flat"
        ops = effective_n
        reasons.append("Small candidate set or exact requirement favors flat scan.")
    elif d <= 16 and query.target_recall >= 0.99 and profile.metric == "l2":
        index_strategy = "kd_tree"
        ops = max(k * 4, int(math.sqrt(n) * 4))
        reasons.append("Low-dimensional exact L2 query suits median-split KD-tree.")
    elif profile.has_hnsw and (n <= 250_000 or query.target_recall >= 0.93):
        index_strategy = "hnsw"
        base_ef = 160 if query.target_recall >= 0.98 else (96 if query.target_recall >= 0.94 else 56)
        ef_search = max(k * 2, base_ef)
        ops = min(n, int(math.log2(max(n, 2)) * ef_search * 0.65))
        reasons.append(f"HNSW selected with ef_search={ef_search} for target recall {query.target_recall:.2f}.")
    elif profile.has_ivf:
        index_strategy = "ivf"
        nlist = max(4, int(math.sqrt(n)))
        nprobe = max(2, min(nlist, int(math.ceil(nlist * (0.20 if query.target_recall >= 0.95 else 0.08)))))
        ops = int((n / nlist) * nprobe)
        reasons.append(f"IVF selected with nprobe={nprobe}/{nlist} for large-scale throughput.")
    else:
        index_strategy = "rp_forest"
        ops = min(n, max(k * 10, int(math.sqrt(n) * 6)))
        reasons.append("Random-projection forest chosen as fallback ANN structure.")

    # Rough CPU cost model: ~1.8ns per float multiply-add + graph overhead
    est_ms = (ops * d * 1.8e-6) + (0.04 if index_strategy in ("hnsw", "hybrid_rrf") else 0.01)
    return QueryPlan(
        index_strategy=index_strategy,
        filter_strategy=filter_strategy,
        ef_search=ef_search,
        nprobe=nprobe,
        estimated_distance_ops=ops,
        estimated_latency_ms=round(est_ms, 4),
        suggest_compaction=suggest_compact,
        reasons=tuple(reasons),
    )


def explain_plan(plan: QueryPlan) -> str:
    """Render a human-readable multi-line explanation of a ``QueryPlan``."""
    lines = [
        f"Index: {plan.index_strategy} | Filter: {plan.filter_strategy}",
        f"Params: ef_search={plan.ef_search}, nprobe={plan.nprobe}",
        f"Estimated ops: {plan.estimated_distance_ops:,} (~{plan.estimated_latency_ms:.3f} ms)",
    ]
    if plan.suggest_compaction:
        lines.append("Maintenance: compaction recommended")
    for reason in plan.reasons:
        lines.append(f"  - {reason}")
    return "\n".join(lines)
