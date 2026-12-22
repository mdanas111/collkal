"""Clustering quality evaluation metrics for Collkal vector collections.

Implements Silhouette score, Davies-Bouldin index, Calinski-Harabasz score,
within-cluster sum of squares (inertia), and Adjusted Rand Index (ARI) for
comparing predicted clusterings against reference labels.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ClusteringReport:
    """Aggregate quality metrics for a vector clustering assignment."""

    num_points: int
    num_clusters: int
    inertia: float
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float


def _sq_l2(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _l2(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(_sq_l2(a, b))


def _centroid(points: Sequence[Sequence[float]]) -> list[float]:
    dim = len(points[0])
    acc = [0.0] * dim
    for p in points:
        for d in range(dim):
            acc[d] += float(p[d])
    inv = 1.0 / len(points)
    return [v * inv for v in acc]


def inertia_score(vectors: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Within-cluster sum of squared Euclidean distances to cluster centroids."""
    if len(vectors) != len(labels):
        raise ValueError("vectors and labels must have equal length")
    groups: dict[int, list[Sequence[float]]] = defaultdict(list)
    for vec, lbl in zip(vectors, labels):
        groups[lbl].append(vec)
    total = 0.0
    for pts in groups.values():
        center = _centroid(pts)
        total += sum(_sq_l2(p, center) for p in pts)
    return total


def silhouette_score(vectors: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Mean Silhouette coefficient in ``[-1, 1]`` (higher is better)."""
    if len(vectors) != len(labels):
        raise ValueError("vectors and labels must have equal length")
    n = len(vectors)
    unique = set(labels)
    if n < 3 or len(unique) < 2 or len(unique) >= n:
        return 0.0

    groups: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        groups[lbl].append(idx)

    total_s = 0.0
    for i in range(n):
        own_lbl = labels[i]
        own_members = groups[own_lbl]
        if len(own_members) <= 1:
            continue
        a_i = sum(_l2(vectors[i], vectors[j]) for j in own_members if j != i) / (len(own_members) - 1)
        b_i = math.inf
        for other_lbl, members in groups.items():
            if other_lbl == own_lbl:
                continue
            avg = sum(_l2(vectors[i], vectors[j]) for j in members) / len(members)
            if avg < b_i:
                b_i = avg
        denom = max(a_i, b_i)
        if denom > 1e-12:
            total_s += (b_i - a_i) / denom
    return total_s / n


def davies_bouldin_score(vectors: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Davies-Bouldin index (non-negative; lower indicates tighter, separated clusters)."""
    if len(vectors) != len(labels):
        raise ValueError("vectors and labels must have equal length")
    groups: dict[int, list[Sequence[float]]] = defaultdict(list)
    for vec, lbl in zip(vectors, labels):
        groups[lbl].append(vec)
    cluster_ids = sorted(groups)
    k = len(cluster_ids)
    if k < 2:
        return 0.0

    centroids = {cid: _centroid(groups[cid]) for cid in cluster_ids}
    scatter = {
        cid: sum(_l2(p, centroids[cid]) for p in groups[cid]) / len(groups[cid])
        for cid in cluster_ids
    }
    total = 0.0
    for i in cluster_ids:
        worst = 0.0
        for j in cluster_ids:
            if i == j:
                continue
            dist = _l2(centroids[i], centroids[j])
            if dist <= 1e-12:
                continue
            ratio = (scatter[i] + scatter[j]) / dist
            if ratio > worst:
                worst = ratio
        total += worst
    return total / k


def calinski_harabasz_score(vectors: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Variance ratio criterion (higher indicates better-defined clusters)."""
    if len(vectors) != len(labels):
        raise ValueError("vectors and labels must have equal length")
    n = len(vectors)
    groups: dict[int, list[Sequence[float]]] = defaultdict(list)
    for vec, lbl in zip(vectors, labels):
        groups[lbl].append(vec)
    k = len(groups)
    if k < 2 or n <= k:
        return 0.0
    global_center = _centroid(vectors)
    between = 0.0
    within = 0.0
    for pts in groups.values():
        center = _centroid(pts)
        between += len(pts) * _sq_l2(center, global_center)
        within += sum(_sq_l2(p, center) for p in pts)
    if within <= 1e-12:
        return 0.0
    return (between / (k - 1)) / (within / (n - k))


def _comb2(x: int) -> int:
    return (x * (x - 1)) // 2 if x >= 2 else 0


def adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Adjusted Rand Index in ``[-1, 1]`` comparing two cluster labelings."""
    if len(labels_true) != len(labels_pred):
        raise ValueError("Label sequences must have equal length")
    n = len(labels_true)
    if n < 2:
        return 1.0
    contingency: Counter[tuple[int, int]] = Counter(zip(labels_true, labels_pred))
    row_sums = Counter(labels_true)
    col_sums = Counter(labels_pred)
    sum_comb_c = sum(_comb2(v) for v in contingency.values())
    sum_comb_a = sum(_comb2(v) for v in row_sums.values())
    sum_comb_b = sum(_comb2(v) for v in col_sums.values())
    total_pairs = _comb2(n)
    if total_pairs == 0:
        return 1.0
    expected = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) <= 1e-12:
        return 1.0 if sum_comb_c == max_index else 0.0
    return (sum_comb_c - expected) / denom


def evaluate_clustering(vectors: Sequence[Sequence[float]], labels: Sequence[int]) -> ClusteringReport:
    """Compute a complete ``ClusteringReport`` for the provided assignments."""
    return ClusteringReport(
        num_points=len(vectors),
        num_clusters=len(set(labels)),
        inertia=inertia_score(vectors, labels),
        silhouette=silhouette_score(vectors, labels),
        davies_bouldin=davies_bouldin_score(vectors, labels),
        calinski_harabasz=calinski_harabasz_score(vectors, labels),
    )
