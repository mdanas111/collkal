"""Information retrieval and vector-search evaluation metrics for Collkal.

Provides standard ranking metrics (Recall@K, Precision@K, MRR, MAP, nDCG@K,
HitRate@K, F1@K, Latency summary), bootstrap confidence intervals,
per-query regression diffs, and formatted Markdown/ASCII comparison tables.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class QueryJudgment:
    """Ground-truth relevance judgments for a single evaluation query."""

    query_id: str
    relevant_ids: frozenset[str]
    grades: dict[str, float] = field(default_factory=dict)

    def grade_of(self, doc_id: str) -> float:
        """Return graded relevance for ``doc_id`` (defaults to binary 1.0/0.0)."""
        if self.grades:
            return float(self.grades.get(doc_id, 0.0))
        return 1.0 if doc_id in self.relevant_ids else 0.0


@dataclass(frozen=True)
class QueryMetrics:
    """Computed metrics for one query at a fixed cutoff ``k``."""

    query_id: str
    k: int
    recall: float
    precision: float
    f1: float
    hit_rate: float
    reciprocal_rank: float
    average_precision: float
    ndcg: float
    latency_ms: float = 0.0


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate evaluation report across a query suite."""

    name: str
    k: int
    num_queries: int
    mean_recall: float
    mean_precision: float
    mean_f1: float
    mean_hit_rate: float
    mrr: float
    map_score: float
    mean_ndcg: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    per_query: tuple[QueryMetrics, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize aggregate metrics to a JSON-friendly dictionary."""
        return {
            "name": self.name,
            "k": self.k,
            "num_queries": self.num_queries,
            "recall_at_k": round(self.mean_recall, 6),
            "precision_at_k": round(self.mean_precision, 6),
            "f1_at_k": round(self.mean_f1, 6),
            "hit_rate_at_k": round(self.mean_hit_rate, 6),
            "mrr": round(self.mrr, 6),
            "map": round(self.map_score, 6),
            "ndcg_at_k": round(self.mean_ndcg, 6),
            "latency_p50_ms": round(self.latency_p50_ms, 4),
            "latency_p95_ms": round(self.latency_p95_ms, 4),
            "latency_p99_ms": round(self.latency_p99_ms, 4),
            "latency_mean_ms": round(self.latency_mean_ms, 4),
        }


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    """Fraction of relevant items found in the top-``k`` results."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    top = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    """Fraction of top-``k`` results that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / k


def f1_at_k(retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    """Harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0.0:
        return 0.0
    return 2.0 * p * r / (p + r)


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int) -> float:
    """Return 1.0 if at least one relevant item appears in top-``k`` else 0.0."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]
    return 1.0 if any(doc_id in relevant for doc_id in top) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int | None = None) -> float:
    """Reciprocal of the 1-based rank of the first relevant result."""
    ordered = _dedupe_preserve_order(retrieved)
    if k is not None:
        if k <= 0:
            raise ValueError("k must be positive")
        ordered = ordered[:k]
    for rank, doc_id in enumerate(ordered, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(
    retrieved: Sequence[str],
    relevant: set[str] | frozenset[str],
    k: int,
) -> float:
    """Average Precision truncated at ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    top = _dedupe_preserve_order(retrieved)[:k]
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    denom = min(len(relevant), k)
    return precision_sum / denom if denom > 0 else 0.0


def dcg_at_k(retrieved: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """Discounted Cumulative Gain using ``(2^rel - 1) / log2(rank + 1)``."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = _dedupe_preserve_order(retrieved)[:k]
    total = 0.0
    for rank, doc_id in enumerate(top, start=1):
        rel = float(grades.get(doc_id, 0.0))
        if rel > 0.0:
            total += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    return total


def ndcg_at_k(
    retrieved: Sequence[str],
    judgment: QueryJudgment,
    k: int,
) -> float:
    """Normalized DCG at ``k`` supporting both binary and graded judgments."""
    if k <= 0:
        raise ValueError("k must be positive")
    grades = judgment.grades if judgment.grades else {doc_id: 1.0 for doc_id in judgment.relevant_ids}
    if not grades:
        return 0.0
    actual = dcg_at_k(retrieved, grades, k)
    ideal_rels = sorted((g for g in grades.values() if g > 0.0), reverse=True)[:k]
    ideal = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        ideal += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    if ideal <= 0.0:
        return 0.0
    return actual / ideal


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile ``p`` in ``[0, 100]``."""
    if not values:
        return 0.0
    if p <= 0.0:
        return float(min(values))
    if p >= 100.0:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    idx = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def evaluate_query(
    judgment: QueryJudgment,
    retrieved: Sequence[str],
    k: int,
    latency_ms: float = 0.0,
) -> QueryMetrics:
    """Compute all IR metrics for a single query result list."""
    rel = judgment.relevant_ids
    return QueryMetrics(
        query_id=judgment.query_id,
        k=k,
        recall=recall_at_k(retrieved, rel, k),
        precision=precision_at_k(retrieved, rel, k),
        f1=f1_at_k(retrieved, rel, k),
        hit_rate=hit_rate_at_k(retrieved, rel, k),
        reciprocal_rank=reciprocal_rank(retrieved, rel, k),
        average_precision=average_precision_at_k(retrieved, rel, k),
        ndcg=ndcg_at_k(retrieved, judgment, k),
        latency_ms=float(latency_ms),
    )


def evaluate_run(
    name: str,
    judgments: Sequence[QueryJudgment],
    results: Mapping[str, Sequence[str]],
    k: int = 10,
    latencies_ms: Mapping[str, float] | None = None,
) -> EvaluationReport:
    """Evaluate a named retrieval run against ground-truth judgments."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not judgments:
        return EvaluationReport(
            name=name,
            k=k,
            num_queries=0,
            mean_recall=0.0,
            mean_precision=0.0,
            mean_f1=0.0,
            mean_hit_rate=0.0,
            mrr=0.0,
            map_score=0.0,
            mean_ndcg=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            latency_p99_ms=0.0,
            latency_mean_ms=0.0,
            per_query=(),
        )
    per_q: list[QueryMetrics] = []
    latencies: list[float] = []
    for judgment in judgments:
        retrieved = results.get(judgment.query_id, ())
        lat = float(latencies_ms.get(judgment.query_id, 0.0)) if latencies_ms else 0.0
        per_q.append(evaluate_query(judgment, retrieved, k, latency_ms=lat))
        latencies.append(lat)

    n = float(len(per_q))
    return EvaluationReport(
        name=name,
        k=k,
        num_queries=len(per_q),
        mean_recall=sum(m.recall for m in per_q) / n,
        mean_precision=sum(m.precision for m in per_q) / n,
        mean_f1=sum(m.f1 for m in per_q) / n,
        mean_hit_rate=sum(m.hit_rate for m in per_q) / n,
        mrr=sum(m.reciprocal_rank for m in per_q) / n,
        map_score=sum(m.average_precision for m in per_q) / n,
        mean_ndcg=sum(m.ndcg for m in per_q) / n,
        latency_p50_ms=percentile(latencies, 50.0),
        latency_p95_ms=percentile(latencies, 95.0),
        latency_p99_ms=percentile(latencies, 99.0),
        latency_mean_ms=sum(latencies) / n,
        per_query=tuple(per_q),
    )


def bootstrap_confidence_interval(
    values: Sequence[float],
    confidence: float = 0.95,
    iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean, low, high)`` percentile bootstrap CI for a metric sample."""
    if not values:
        return (0.0, 0.0, 0.0)
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    rng = random.Random(seed)
    n = len(values)
    mean_val = sum(values) / n
    samples: list[float] = []
    for _ in range(iterations):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    alpha = (1.0 - confidence) / 2.0
    lo = percentile(samples, alpha * 100.0)
    hi = percentile(samples, (1.0 - alpha) * 100.0)
    return (mean_val, lo, hi)


def paired_bootstrap_pvalue(
    baseline: Sequence[float],
    candidate: Sequence[float],
    iterations: int = 1000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap p-value testing ``mean(candidate - baseline) != 0``."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have equal length")
    if not baseline:
        return 1.0
    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate)]
    obs = abs(sum(diffs) / len(diffs))
    if obs == 0.0:
        return 1.0
    mean_diff = sum(diffs) / len(diffs)
    centered = [d - mean_diff for d in diffs]
    rng = random.Random(seed)
    n = len(centered)
    extreme = 0
    for _ in range(iterations):
        sample_mean = abs(sum(centered[rng.randrange(n)] for _ in range(n)) / n)
        if sample_mean >= obs - 1e-12:
            extreme += 1
    return (extreme + 1.0) / (iterations + 1.0)


@dataclass(frozen=True)
class QueryDelta:
    """Per-query metric comparison between a baseline and candidate run."""

    query_id: str
    baseline_value: float
    candidate_value: float
    delta: float


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    metric: str = "ndcg",
    epsilon: float = 1e-9,
) -> dict[str, object]:
    """Compare two evaluation reports on a chosen per-query metric."""
    valid_metrics: dict[str, Callable[[QueryMetrics], float]] = {
        "recall": lambda m: m.recall,
        "precision": lambda m: m.precision,
        "f1": lambda m: m.f1,
        "hit_rate": lambda m: m.hit_rate,
        "reciprocal_rank": lambda m: m.reciprocal_rank,
        "average_precision": lambda m: m.average_precision,
        "ndcg": lambda m: m.ndcg,
        "latency_ms": lambda m: m.latency_ms,
    }
    if metric not in valid_metrics:
        raise ValueError(f"Unsupported metric: {metric}")
    getter = valid_metrics[metric]
    base_map = {m.query_id: getter(m) for m in baseline.per_query}
    cand_map = {m.query_id: getter(m) for m in candidate.per_query}
    common = sorted(set(base_map) & set(cand_map))

    deltas: list[QueryDelta] = []
    wins = losses = ties = 0
    base_vals: list[float] = []
    cand_vals: list[float] = []
    for qid in common:
        b = base_map[qid]
        c = cand_map[qid]
        d = c - b
        base_vals.append(b)
        cand_vals.append(c)
        deltas.append(QueryDelta(qid, b, c, d))
        if d > epsilon:
            wins += 1
        elif d < -epsilon:
            losses += 1
        else:
            ties += 1

    mean_base = sum(base_vals) / len(base_vals) if base_vals else 0.0
    mean_cand = sum(cand_vals) / len(cand_vals) if cand_vals else 0.0
    pval = paired_bootstrap_pvalue(base_vals, cand_vals) if common else 1.0
    deltas_sorted = sorted(deltas, key=lambda x: x.delta, reverse=True)
    return {
        "metric": metric,
        "baseline": baseline.name,
        "candidate": candidate.name,
        "queries_compared": len(common),
        "baseline_mean": round(mean_base, 6),
        "candidate_mean": round(mean_cand, 6),
        "mean_delta": round(mean_cand - mean_base, 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value": round(pval, 6),
        "top_improvements": deltas_sorted[:3],
        "top_regressions": list(reversed(deltas_sorted[-3:])),
    }


def format_markdown_table(reports: Sequence[EvaluationReport]) -> str:
    """Render one or more evaluation reports as a GitHub-flavored Markdown table."""
    header = (
        "| Run | K | Queries | Recall@K | Precision@K | MRR | MAP | nDCG@K | P50 ms | P95 ms |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    for r in reports:
        rows.append(
            f"| {r.name} | {r.k} | {r.num_queries} | {r.mean_recall:.4f} | "
            f"{r.mean_precision:.4f} | {r.mrr:.4f} | {r.map_score:.4f} | "
            f"{r.mean_ndcg:.4f} | {r.latency_p50_ms:.2f} | {r.latency_p95_ms:.2f} |"
        )
    return "\n".join(rows)


def rank_overlap(a: Sequence[str], b: Sequence[str], k: int) -> float:
    """Jaccard overlap between the top-``k`` results of two ranking lists."""
    if k <= 0:
        raise ValueError("k must be positive")
    sa = set(_dedupe_preserve_order(a)[:k])
    sb = set(_dedupe_preserve_order(b)[:k])
    union = sa | sb
    if not union:
        return 1.0
    return len(sa & sb) / len(union)


def spearman_rank_correlation(a: Sequence[str], b: Sequence[str]) -> float:
    """Spearman correlation over items shared by two ranked result lists."""
    rank_a = {doc_id: idx for idx, doc_id in enumerate(_dedupe_preserve_order(a))}
    rank_b = {doc_id: idx for idx, doc_id in enumerate(_dedupe_preserve_order(b))}
    common = [doc_id for doc_id in rank_a if doc_id in rank_b]
    n = len(common)
    if n < 2:
        return 1.0 if n == 1 else 0.0
    d_sq = sum((rank_a[doc_id] - rank_b[doc_id]) ** 2 for doc_id in common)
    return 1.0 - (6.0 * d_sq) / (n * (n * n - 1))


def sweep_parameter(
    values: Sequence[object],
    runner: Callable[[object], tuple[Mapping[str, Sequence[str]], Mapping[str, float] | None]],
    judgments: Sequence[QueryJudgment],
    k: int = 10,
    label: str = "param",
) -> list[EvaluationReport]:
    """Run an evaluation sweep across candidate index hyperparameters."""
    reports: list[EvaluationReport] = []
    for val in values:
        results, lats = runner(val)
        reports.append(evaluate_run(f"{label}={val}", judgments, results, k=k, latencies_ms=lats))
    return reports
