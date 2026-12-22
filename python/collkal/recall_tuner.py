"""Automated Recall-vs-Latency Pareto frontier tuner for Collkal indexes.

Generates reproducible synthetic workloads, runs exact brute-force ground
truth, sweeps candidate search hyperparameters, identifies Pareto-optimal
configurations, and recommends the fastest setting meeting a recall SLA.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .eval import recall_at_k


@dataclass(frozen=True)
class TuningPoint:
    """Measured recall and latency for a single index configuration."""

    label: str
    params: dict[str, object]
    recall_at_k: float
    mean_latency_ms: float
    p95_latency_ms: float
    qps: float
    is_pareto_optimal: bool = False


@dataclass(frozen=True)
class TuningReport:
    """Complete parameter sweep result with Pareto frontier and SLA pick."""

    target_recall: float
    top_k: int
    num_queries: int
    points: tuple[TuningPoint, ...]
    pareto_frontier: tuple[TuningPoint, ...]
    recommended: TuningPoint | None

    def to_markdown(self) -> str:
        """Render the tuning sweep as a Markdown summary table."""
        lines = [
            "| Config | Recall@K | Mean ms | P95 ms | QPS | Pareto |",
            "| --- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for pt in self.points:
            mark = "yes" if pt.is_pareto_optimal else ""
            lines.append(
                f"| {pt.label} | {pt.recall_at_k:.4f} | {pt.mean_latency_ms:.3f} | "
                f"{pt.p95_latency_ms:.3f} | {pt.qps:.1f} | {mark} |"
            )
        if self.recommended is not None:
            lines.append(
                f"\nRecommended for recall >= {self.target_recall:.2f}: "
                f"**{self.recommended.label}** ({self.recommended.mean_latency_ms:.3f} ms avg)"
            )
        return "\n".join(lines)


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _cosine_dist(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return 1.0 - max(-1.0, min(1.0, dot / (na * nb)))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def compute_exact_ground_truth(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    *,
    top_k: int = 10,
    metric: str = "cosine",
) -> list[list[str]]:
    """Compute exact nearest-neighbor ID lists for every query vector."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    if metric not in ("cosine", "l2"):
        raise ValueError("metric must be 'cosine' or 'l2'")
    dist_fn = _cosine_dist if metric == "cosine" else _euclidean
    truth: list[list[str]] = []
    for q in queries:
        ranked = sorted(
            ((dist_fn(q, vec), doc_id) for doc_id, vec in zip(ids, vectors)),
            key=lambda pair: (pair[0], pair[1]),
        )
        truth.append([doc_id for _, doc_id in ranked[:top_k]])
    return truth


def generate_tuning_workload(
    *,
    num_docs: int = 200,
    num_queries: int = 20,
    dimension: int = 16,
    clusters: int = 5,
    spread: float = 0.25,
    seed: int = 42,
) -> tuple[list[str], list[list[float]], list[list[float]]]:
    """Create deterministic clustered base vectors and perturbed query vectors."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dimension)] for _ in range(max(1, clusters))]
    ids: list[str] = []
    vectors: list[list[float]] = []
    for i in range(num_docs):
        center = centers[i % len(centers)]
        ids.append(f"doc-{i}")
        vectors.append([c + rng.gauss(0.0, spread) for c in center])
    queries: list[list[float]] = []
    for i in range(num_queries):
        base = vectors[(i * 7) % max(1, len(vectors))] if vectors else [0.0] * dimension
        queries.append([v + rng.gauss(0.0, spread * 0.35) for v in base])
    return ids, vectors, queries


def compute_pareto_frontier(points: Sequence[TuningPoint]) -> list[TuningPoint]:
    """Return non-dominated points maximizing recall and minimizing latency."""
    frontier: list[TuningPoint] = []
    for candidate in points:
        dominated = False
        for other in points:
            if other is candidate:
                continue
            no_worse_recall = other.recall_at_k >= candidate.recall_at_k - 1e-12
            no_worse_latency = other.mean_latency_ms <= candidate.mean_latency_ms + 1e-12
            strictly_better = (
                other.recall_at_k > candidate.recall_at_k + 1e-12
                or other.mean_latency_ms < candidate.mean_latency_ms - 1e-12
            )
            if no_worse_recall and no_worse_latency and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(
                TuningPoint(
                    label=candidate.label,
                    params=candidate.params,
                    recall_at_k=candidate.recall_at_k,
                    mean_latency_ms=candidate.mean_latency_ms,
                    p95_latency_ms=candidate.p95_latency_ms,
                    qps=candidate.qps,
                    is_pareto_optimal=True,
                )
            )
    frontier.sort(key=lambda pt: (pt.recall_at_k, -pt.mean_latency_ms))
    return frontier


def run_recall_sweep(
    configs: Sequence[tuple[str, Mapping[str, object]]],
    search_factory: Callable[[Mapping[str, object]], Callable[[Sequence[float], int], Sequence[str]]],
    queries: Sequence[Sequence[float]],
    ground_truth: Sequence[Sequence[str]],
    *,
    top_k: int = 10,
    target_recall: float = 0.90,
) -> TuningReport:
    """Evaluate a list of hyperparameter configs against ground-truth neighbors."""
    if len(queries) != len(ground_truth):
        raise ValueError("queries and ground_truth must have equal length")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    raw_points: list[TuningPoint] = []
    for label, params in configs:
        search_fn = search_factory(params)
        latencies: list[float] = []
        recalls: list[float] = []
        for q, expected in zip(queries, ground_truth):
            t0 = time.perf_counter()
            got = list(search_fn(q, top_k))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            recalls.append(recall_at_k(got, frozenset(expected), top_k))
        mean_lat = (sum(latencies) / len(latencies)) if latencies else 0.0
        p95_lat = _percentile(latencies, 95.0)
        mean_rec = (sum(recalls) / len(recalls)) if recalls else 0.0
        qps = (1000.0 / mean_lat) if mean_lat > 1e-9 else 0.0
        raw_points.append(
            TuningPoint(
                label=label,
                params=dict(params),
                recall_at_k=mean_rec,
                mean_latency_ms=mean_lat,
                p95_latency_ms=p95_lat,
                qps=qps,
            )
        )

    frontier = compute_pareto_frontier(raw_points)
    frontier_labels = {pt.label for pt in frontier}
    annotated = tuple(
        TuningPoint(
            label=pt.label,
            params=pt.params,
            recall_at_k=pt.recall_at_k,
            mean_latency_ms=pt.mean_latency_ms,
            p95_latency_ms=pt.p95_latency_ms,
            qps=pt.qps,
            is_pareto_optimal=(pt.label in frontier_labels),
        )
        for pt in raw_points
    )

    meeting_sla = [pt for pt in annotated if pt.recall_at_k >= target_recall]
    recommended = min(meeting_sla, key=lambda pt: (pt.mean_latency_ms, -pt.recall_at_k)) if meeting_sla else (
        max(annotated, key=lambda pt: (pt.recall_at_k, -pt.mean_latency_ms)) if annotated else None
    )
    return TuningReport(
        target_recall=target_recall,
        top_k=top_k,
        num_queries=len(queries),
        points=annotated,
        pareto_frontier=tuple(frontier),
        recommended=recommended,
    )


def summarize_tuning_efficiency(report: TuningReport) -> dict[str, float]:
    """Compute spread between fastest and highest-recall configs in a sweep."""
    if not report.points:
        return {"min_recall": 0.0, "max_recall": 0.0, "min_latency_ms": 0.0, "max_latency_ms": 0.0, "frontier_size": 0.0}
    recalls = [pt.recall_at_k for pt in report.points]
    lats = [pt.mean_latency_ms for pt in report.points]
    return {
        "min_recall": min(recalls),
        "max_recall": max(recalls),
        "min_latency_ms": min(lats),
        "max_latency_ms": max(lats),
        "frontier_size": float(len(report.pareto_frontier)),
    }
