"""Vector analytics, clustering, 2D PCA projection, and duplicate detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .engine import _compute_distance
from .quantization import _kmeans_pp


@dataclass
class ClusterSummary:
    cluster_id: int
    size: int
    centroid: list[float]
    member_ids: list[str]
    mean_intra_distance: float
    exemplar_id: str | None


@dataclass
class DuplicatePair:
    id_a: str
    id_b: str
    distance: float


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    if n <= 1e-12:
        return [1.0 if i == 0 else 0.0 for i in range(len(v))]
    return [x / n for x in v]


def _power_iteration_pc(centered: list[list[float]], dim: int, *, iters: int = 24) -> list[float]:
    vec = _normalize([1.0 / (i + 1.0) for i in range(dim)])
    for _ in range(iters):
        proj = [0.0] * dim
        for row in centered:
            s = _dot(row, vec)
            for d in range(dim):
                proj[d] += s * row[d]
        nxt = _normalize(proj)
        if sum((a - b) ** 2 for a, b in zip(vec, nxt)) < 1e-10:
            vec = nxt
            break
        vec = nxt
    return vec


def project_pca_2d(vectors: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Project arbitrary-dimensional vectors into 2D via deflated power iteration."""
    if not vectors:
        return []
    dim = len(vectors[0])
    n = len(vectors)
    if n == 1:
        return [(0.0, 0.0)]
    if dim == 1:
        return [(float(v[0]), 0.0) for v in vectors]

    mean = [sum(float(v[d]) for v in vectors) / n for d in range(dim)]
    centered = [[float(v[d]) - mean[d] for d in range(dim)] for v in vectors]

    pc1 = _power_iteration_pc(centered, dim)
    deflated = []
    for row in centered:
        c1 = _dot(row, pc1)
        deflated.append([row[d] - c1 * pc1[d] for d in range(dim)])
    pc2 = _power_iteration_pc(deflated, dim)

    coords: list[tuple[float, float]] = []
    for row in centered:
        coords.append((_dot(row, pc1), _dot(row, pc2)))
    return coords


def cluster_points(
    points: Mapping[str, Sequence[float]],
    *,
    k: int = 4,
    metric: str = "cosine",
    max_iters: int = 20,
    seed: int = 42,
) -> list[ClusterSummary]:
    """Group named vectors into k clusters with exemplar selection and coherence stats."""
    if not points:
        return []
    ids = list(points.keys())
    vecs = [list(map(float, points[pid])) for pid in ids]
    actual_k = max(1, min(k, len(vecs)))
    centroids = _kmeans_pp(vecs, actual_k, max_iters=max_iters, seed=seed)

    groups: list[list[int]] = [[] for _ in range(actual_k)]
    for i, vec in enumerate(vecs):
        best = min(range(actual_k), key=lambda c: _compute_distance(vec, centroids[c], metric))
        groups[best].append(i)

    summaries: list[ClusterSummary] = []
    for cid, member_indices in enumerate(groups):
        if not member_indices:
            continue
        dists = [_compute_distance(vecs[i], centroids[cid], metric) for i in member_indices]
        best_pos = min(range(len(member_indices)), key=lambda idx: dists[idx])
        summaries.append(
            ClusterSummary(
                cluster_id=cid,
                size=len(member_indices),
                centroid=centroids[cid],
                member_ids=[ids[i] for i in member_indices],
                mean_intra_distance=sum(dists) / len(dists),
                exemplar_id=ids[member_indices[best_pos]],
            )
        )
    summaries.sort(key=lambda s: -s.size)
    return summaries


def find_near_duplicates(
    points: Mapping[str, Sequence[float]],
    *,
    metric: str = "cosine",
    max_distance: float = 0.08,
    max_pairs: int = 50,
) -> list[DuplicatePair]:
    """Detect pairs of vectors closer than max_distance under the chosen metric."""
    ids = list(points.keys())
    vecs = [list(map(float, points[pid])) for pid in ids]
    pairs: list[DuplicatePair] = []
    n = len(ids)
    for i in range(n):
        vi = vecs[i]
        for j in range(i + 1, n):
            d = _compute_distance(vi, vecs[j], metric)
            if d <= max_distance:
                pairs.append(DuplicatePair(id_a=ids[i], id_b=ids[j], distance=d))
    pairs.sort(key=lambda p: (p.distance, p.id_a, p.id_b))
    return pairs[:max_pairs]


def find_outliers(
    points: Mapping[str, Sequence[float]],
    *,
    metric: str = "cosine",
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return points farthest from the collection centroid."""
    if not points:
        return []
    ids = list(points.keys())
    vecs = [list(map(float, points[pid])) for pid in ids]
    dim = len(vecs[0])
    centroid = [sum(v[d] for v in vecs) / len(vecs) for d in range(dim)]
    scored = [(ids[i], _compute_distance(vecs[i], centroid, metric)) for i in range(len(ids))]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]
