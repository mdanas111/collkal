"""Comprehensive vector distance and similarity metrics for Collkal.

All distance functions follow Collkal's convention: smaller values indicate
closer / more similar vectors. Similarity helpers return larger = more similar.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence


def _check_same_length(a: Sequence[float], b: Sequence[float]) -> int:
    la, lb = len(a), len(b)
    if la != lb:
        raise ValueError(f"Vector length mismatch: {la} vs {lb}")
    if la == 0:
        raise ValueError("Vectors must be non-empty")
    return la


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return sum(float(x) * float(y) for x, y in zip(a, b))


def l1_norm(a: Sequence[float]) -> float:
    return sum(abs(float(x)) for x in a)


def l2_norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in a))


def linf_norm(a: Sequence[float]) -> float:
    return max((abs(float(x)) for x in a), default=0.0)


def lp_norm(a: Sequence[float], p: float = 2.0) -> float:
    if p <= 0:
        raise ValueError("p must be positive")
    if math.isinf(p):
        return linf_norm(a)
    if p == 1.0:
        return l1_norm(a)
    if p == 2.0:
        return l2_norm(a)
    return sum(abs(float(x)) ** p for x in a) ** (1.0 / p)


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def squared_euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))


def manhattan_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return sum(abs(float(x) - float(y)) for x, y in zip(a, b))


def chebyshev_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def minkowski_distance(a: Sequence[float], b: Sequence[float], p: float = 3.0) -> float:
    _check_same_length(a, b)
    if p <= 0:
        raise ValueError("p must be positive")
    if math.isinf(p):
        return chebyshev_distance(a, b)
    return sum(abs(float(x) - float(y)) ** p for x, y in zip(a, b)) ** (1.0 / p)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx, fy = float(x), float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return 1.0 - cosine_similarity(a, b)


def angular_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Normalized angular distance in [0, 1]."""
    sim = cosine_similarity(a, b)
    return math.acos(max(-1.0, min(1.0, sim))) / math.pi


def inner_product_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return -dot_product(a, b)


def bray_curtis_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    num = sum(abs(float(x) - float(y)) for x, y in zip(a, b))
    den = sum(abs(float(x) + float(y)) for x, y in zip(a, b))
    return num / den if den > 1e-18 else 0.0


def canberra_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    total = 0.0
    for x, y in zip(a, b):
        fx, fy = float(x), float(y)
        den = abs(fx) + abs(fy)
        if den > 1e-18:
            total += abs(fx - fy) / den
    return total


def jaccard_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Continuous/binary Jaccard distance over non-zero support."""
    _check_same_length(a, b)
    inter = sum(1 for x, y in zip(a, b) if (x != 0) and (y != 0))
    union = sum(1 for x, y in zip(a, b) if (x != 0) or (y != 0))
    return 1.0 - (inter / union) if union > 0 else 0.0


def weighted_jaccard_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Generalized Ruzicka distance for non-negative vectors."""
    _check_same_length(a, b)
    num = sum(min(abs(float(x)), abs(float(y))) for x, y in zip(a, b))
    den = sum(max(abs(float(x)), abs(float(y))) for x, y in zip(a, b))
    return 1.0 - (num / den) if den > 1e-18 else 0.0


def dice_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    inter = sum(1 for x, y in zip(a, b) if (x != 0) and (y != 0))
    total = sum(1 for x in a if x != 0) + sum(1 for y in b if y != 0)
    return 1.0 - (2.0 * inter / total) if total > 0 else 0.0


def hamming_distance(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    diff = sum(1 for x, y in zip(a, b) if x != y)
    return diff / len(a)


def pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    n = _check_same_length(a, b)
    ma = sum(float(x) for x in a) / n
    mb = sum(float(y) for y in b) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for x, y in zip(a, b):
        dx = float(x) - ma
        dy = float(y) - mb
        num += dx * dy
        da += dx * dx
        db += dy * dy
    den = math.sqrt(da * db)
    return max(-1.0, min(1.0, num / den)) if den > 1e-18 else 0.0


def correlation_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return 1.0 - pearson_correlation(a, b)


def _rank_values(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    _check_same_length(a, b)
    return pearson_correlation(_rank_values(a), _rank_values(b))


def diagonal_mahalanobis_distance(
    a: Sequence[float],
    b: Sequence[float],
    variances: Sequence[float],
) -> float:
    _check_same_length(a, b)
    if len(variances) != len(a):
        raise ValueError("Variances vector length must match input vectors")
    total = 0.0
    for x, y, var in zip(a, b, variances):
        v = max(float(var), 1e-12)
        d = float(x) - float(y)
        total += (d * d) / v
    return math.sqrt(total)


def kl_divergence(p: Sequence[float], q: Sequence[float], *, eps: float = 1e-12) -> float:
    _check_same_length(p, q)
    total = 0.0
    for pi, qi in zip(p, q):
        fp = max(float(pi), eps)
        fq = max(float(qi), eps)
        total += fp * math.log(fp / fq)
    return total


def jensen_shannon_distance(p: Sequence[float], q: Sequence[float], *, eps: float = 1e-12) -> float:
    _check_same_length(p, q)
    m = [0.5 * (max(float(pi), 0.0) + max(float(qi), 0.0)) for pi, qi in zip(p, q)]
    js = 0.5 * (kl_divergence(p, m, eps=eps) + kl_divergence(q, m, eps=eps))
    return math.sqrt(max(0.0, js))


def softmax(logits: Sequence[float], *, temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    temp = max(temperature, 1e-6)
    scaled = [float(x) / temp for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


METRIC_REGISTRY: dict[str, Callable[[Sequence[float], Sequence[float]], float]] = {
    "l2": euclidean_distance,
    "l2Squared": squared_euclidean_distance,
    "manhattan": manhattan_distance,
    "chebyshev": chebyshev_distance,
    "cosine": cosine_distance,
    "angular": angular_distance,
    "innerProduct": inner_product_distance,
    "brayCurtis": bray_curtis_distance,
    "canberra": canberra_distance,
    "jaccard": jaccard_distance,
    "weightedJaccard": weighted_jaccard_distance,
    "dice": dice_distance,
    "hamming": hamming_distance,
    "correlation": correlation_distance,
    "jensenShannon": jensen_shannon_distance,
}


def get_metric_fn(name: str) -> Callable[[Sequence[float], Sequence[float]], float]:
    fn = METRIC_REGISTRY.get(name)
    if fn is None:
        raise ValueError(f"Unknown metric '{name}'. Supported: {sorted(METRIC_REGISTRY)}")
    return fn


def pairwise_distance_matrix(
    vectors: Sequence[Sequence[float]],
    metric: str = "cosine",
) -> list[list[float]]:
    """Compute a symmetric N x N pairwise distance matrix."""
    fn = get_metric_fn(metric)
    n = len(vectors)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        vi = vectors[i]
        for j in range(i + 1, n):
            d = fn(vi, vectors[j])
            mat[i][j] = d
            mat[j][i] = d
    return mat


def distance_summary(
    query: Sequence[float],
    corpus: Sequence[Sequence[float]],
    metric: str = "cosine",
) -> dict[str, float]:
    if not corpus:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    fn = get_metric_fn(metric)
    dists = [fn(query, v) for v in corpus]
    mean = sum(dists) / len(dists)
    var = sum((d - mean) ** 2 for d in dists) / len(dists)
    return {
        "min": min(dists),
        "max": max(dists),
        "mean": mean,
        "std": math.sqrt(var),
    }
