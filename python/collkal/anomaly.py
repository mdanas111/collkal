"""Vector outlier and anomaly detection utilities for Collkal collections.

Supports centroid z-score outliers, kNN average-distance density scoring,
Local Outlier Factor (LOF), and regularized Mahalanobis distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .linalg import cholesky_decompose, column_means, covariance_matrix


@dataclass(frozen=True)
class AnomalyScore:
    """Scored anomaly record sorted by descending outlier likelihood."""

    id: str
    score: float
    is_anomaly: bool
    detail: str = ""


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def compute_centroid(vectors: Sequence[Sequence[float]]) -> list[float]:
    """Compute the arithmetic mean vector of a non-empty batch."""
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError("All vectors must share the same dimension")
        for i, val in enumerate(vec):
            acc[i] += float(val)
    inv = 1.0 / len(vectors)
    return [x * inv for x in acc]


def centroid_zscore_outliers(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    z_threshold: float = 2.5,
) -> list[AnomalyScore]:
    """Flag vectors whose distance to the global centroid exceeds ``z_threshold``."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    if len(vectors) < 2:
        return [AnomalyScore(id=i, score=0.0, is_anomaly=False, detail="insufficient_samples") for i in ids]
    center = compute_centroid(vectors)
    dists = [_euclidean(v, center) for v in vectors]
    mean_d = sum(dists) / len(dists)
    var = sum((d - mean_d) ** 2 for d in dists) / len(dists)
    std = math.sqrt(var)
    results: list[AnomalyScore] = []
    for doc_id, dist in zip(ids, dists):
        z = (dist - mean_d) / std if std > 1e-12 else 0.0
        results.append(
            AnomalyScore(
                id=doc_id,
                score=z,
                is_anomaly=z >= z_threshold,
                detail=f"dist={dist:.4f}",
            )
        )
    results.sort(key=lambda r: (-r.score, r.id))
    return results


def knn_distance_outliers(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    k: int = 5,
    threshold_ratio: float = 1.8,
) -> list[AnomalyScore]:
    """Score points by their average Euclidean distance to their ``k`` nearest neighbors."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    n = len(vectors)
    if n <= 1:
        return [AnomalyScore(id=i, score=0.0, is_anomaly=False) for i in ids]
    eff_k = max(1, min(k, n - 1))
    avg_dists: list[float] = []
    for i in range(n):
        dists = sorted(_euclidean(vectors[i], vectors[j]) for j in range(n) if j != i)
        avg_dists.append(sum(dists[:eff_k]) / eff_k)
    global_mean = sum(avg_dists) / n
    cutoff = global_mean * threshold_ratio
    results = [
        AnomalyScore(
            id=ids[i],
            score=(avg_dists[i] / global_mean) if global_mean > 1e-12 else 0.0,
            is_anomaly=avg_dists[i] > cutoff and global_mean > 1e-12,
            detail=f"knn_avg={avg_dists[i]:.4f}",
        )
        for i in range(n)
    ]
    results.sort(key=lambda r: (-r.score, r.id))
    return results


def local_outlier_factor(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    k: int = 5,
    lof_threshold: float = 1.5,
) -> list[AnomalyScore]:
    """Compute Breunig et al. Local Outlier Factor (LOF) for every vector."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    n = len(vectors)
    if n <= 2:
        return [AnomalyScore(id=i, score=1.0, is_anomaly=False) for i in ids]
    eff_k = max(1, min(k, n - 1))

    dist_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = _euclidean(vectors[i], vectors[j])
            dist_mat[i][j] = d
            dist_mat[j][i] = d

    neighbors: list[list[int]] = []
    k_dist: list[float] = []
    for i in range(n):
        ordered = sorted((dist_mat[i][j], j) for j in range(n) if j != i)
        k_dist.append(ordered[eff_k - 1][0])
        neighbors.append([idx for _, idx in ordered[:eff_k]])

    lrd: list[float] = []
    for i in range(n):
        reach_sum = sum(max(k_dist[nbr], dist_mat[i][nbr]) for nbr in neighbors[i])
        avg_reach = reach_sum / eff_k
        lrd.append(1.0 / max(avg_reach, 1e-12))

    results: list[AnomalyScore] = []
    for i in range(n):
        nbr_lrd = sum(lrd[nbr] for nbr in neighbors[i]) / eff_k
        score = nbr_lrd / max(lrd[i], 1e-12)
        results.append(
            AnomalyScore(
                id=ids[i],
                score=score,
                is_anomaly=score >= lof_threshold,
                detail=f"lrd={lrd[i]:.4f}",
            )
        )
    results.sort(key=lambda r: (-r.score, r.id))
    return results


def mahalanobis_outliers(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    *,
    reg: float = 1e-3,
    threshold_quantile: float = 0.95,
) -> list[AnomalyScore]:
    """Score vectors by regularized Mahalanobis distance using Cholesky solve."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    n = len(vectors)
    if n < 3:
        return [AnomalyScore(id=i, score=0.0, is_anomaly=False) for i in ids]
    rows = [[float(x) for x in v] for v in vectors]
    means = column_means(rows)
    centered = [[row[c] - means[c] for c in range(len(means))] for row in rows]
    cov = [list(r) for r in covariance_matrix(centered, ddof=1)]
    dim = len(means)
    for i in range(dim):
        cov[i][i] += reg
    chol = cholesky_decompose(cov)

    dists: list[float] = []
    for r in range(n):
        # Forward solve L * y = (x - mean)
        y = [0.0] * dim
        for i in range(dim):
            s = centered[r][i]
            for k in range(i):
                s -= chol[i][k] * y[k]
            y[i] = s / chol[i][i]
        dists.append(math.sqrt(sum(val * val for val in y)))

    sorted_d = sorted(dists)
    q_idx = min(len(sorted_d) - 1, max(0, int(math.floor(threshold_quantile * (len(sorted_d) - 1)))))
    cutoff = sorted_d[q_idx]
    results = [
        AnomalyScore(
            id=ids[i],
            score=dists[i],
            is_anomaly=dists[i] > cutoff,
            detail=f"cutoff={cutoff:.4f}",
        )
        for i in range(n)
    ]
    results.sort(key=lambda r: (-r.score, r.id))
    return results
