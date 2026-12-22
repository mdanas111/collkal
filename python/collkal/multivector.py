"""ColBERT-style multi-vector (late-interaction) scoring and pooling.

Each document and query is represented as a sequence of token embeddings.
Supports exact MaxSim scoring, mean/max/norm pooling, centroid compression,
and an in-memory multi-vector collection index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def _normalize_token(vec: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vec)
    inv = 1.0 / norm
    return tuple(float(x) * inv for x in vec)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class MultiVector:
    """Matrix of L2-normalized token embeddings for late interaction."""

    tokens: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.tokens:
            return
        dim = len(self.tokens[0])
        for tok in self.tokens:
            if len(tok) != dim:
                raise ValueError("All token vectors in a MultiVector must share the same dimension")

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def dimension(self) -> int:
        return len(self.tokens[0]) if self.tokens else 0

    @classmethod
    def from_raw(cls, vectors: Sequence[Sequence[float]], *, normalize: bool = True) -> "MultiVector":
        if normalize:
            return cls(tokens=tuple(_normalize_token(v) for v in vectors))
        return cls(tokens=tuple(tuple(float(x) for x in v) for v in vectors))

    def mean_pool(self) -> list[float]:
        """Average token embeddings into a single dense vector."""
        if not self.tokens:
            return []
        dim = self.dimension
        acc = [0.0] * dim
        for tok in self.tokens:
            for i in range(dim):
                acc[i] += tok[i]
        inv = 1.0 / len(self.tokens)
        return [x * inv for x in acc]

    def max_pool(self) -> list[float]:
        """Element-wise maximum across token embeddings."""
        if not self.tokens:
            return []
        dim = self.dimension
        acc = list(self.tokens[0])
        for tok in self.tokens[1:]:
            for i in range(dim):
                if tok[i] > acc[i]:
                    acc[i] = tok[i]
        return acc

    def reduce_by_stride(self, target_tokens: int) -> "MultiVector":
        """Compact token count by averaging contiguous windows."""
        if target_tokens <= 0:
            raise ValueError("target_tokens must be positive")
        if len(self.tokens) <= target_tokens:
            return self
        n = len(self.tokens)
        dim = self.dimension
        pooled: list[tuple[float, ...]] = []
        for bucket in range(target_tokens):
            start = (bucket * n) // target_tokens
            end = max(start + 1, ((bucket + 1) * n) // target_tokens)
            acc = [0.0] * dim
            for idx in range(start, end):
                tok = self.tokens[idx]
                for d in range(dim):
                    acc[d] += tok[d]
            inv = 1.0 / (end - start)
            pooled.append(_normalize_token([v * inv for v in acc]))
        return MultiVector(tokens=tuple(pooled))


def maxsim(query: MultiVector, doc: MultiVector, *, average: bool = False) -> float:
    """Compute ColBERT late-interaction MaxSim between query and document."""
    if query.num_tokens == 0 or doc.num_tokens == 0:
        return 0.0
    if query.dimension != doc.dimension:
        raise ValueError("Query and document MultiVectors must share the same dimension")
    total = 0.0
    for q_tok in query.tokens:
        best = max(_dot(q_tok, d_tok) for d_tok in doc.tokens)
        total += best
    return total / query.num_tokens if average else total


def token_alignment(query: MultiVector, doc: MultiVector) -> list[tuple[int, int, float]]:
    """Return ``(query_idx, best_doc_idx, similarity)`` for each query token."""
    if query.num_tokens == 0 or doc.num_tokens == 0:
        return []
    if query.dimension != doc.dimension:
        raise ValueError("Query and document MultiVectors must share the same dimension")
    alignments: list[tuple[int, int, float]] = []
    for qi, q_tok in enumerate(query.tokens):
        best_di = 0
        best_sim = -2.0
        for di, d_tok in enumerate(doc.tokens):
            sim = _dot(q_tok, d_tok)
            if sim > best_sim:
                best_sim = sim
                best_di = di
        alignments.append((qi, best_di, best_sim))
    return alignments


def compress_to_centroids(mv: MultiVector, num_centroids: int, iterations: int = 8) -> MultiVector:
    """Compress a ``MultiVector`` via deterministic k-means pooling."""
    if num_centroids <= 0:
        raise ValueError("num_centroids must be positive")
    if mv.num_tokens <= num_centroids:
        return mv
    dim = mv.dimension
    step = mv.num_tokens / num_centroids
    centroids = [list(mv.tokens[int(i * step)]) for i in range(num_centroids)]

    for _ in range(max(1, iterations)):
        sums = [[0.0] * dim for _ in range(num_centroids)]
        counts = [0] * num_centroids
        for tok in mv.tokens:
            best_c = 0
            best_sim = -2.0
            for ci, c in enumerate(centroids):
                sim = _dot(tok, c)
                if sim > best_sim:
                    best_sim = sim
                    best_c = ci
            counts[best_c] += 1
            for d in range(dim):
                sums[best_c][d] += tok[d]
        for ci in range(num_centroids):
            if counts[ci] > 0:
                inv = 1.0 / counts[ci]
                centroids[ci] = list(_normalize_token([v * inv for v in sums[ci]]))
    return MultiVector(tokens=tuple(tuple(c) for c in centroids))


class MultiVectorIndex:
    """Two-stage late-interaction index: mean-pooled shortlist + exact MaxSim."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._docs: dict[str, MultiVector] = {}
        self._centroids: dict[str, tuple[float, ...]] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    def __len__(self) -> int:
        return len(self._docs)

    def upsert(self, doc_id: str, mv: MultiVector) -> None:
        if mv.num_tokens > 0 and mv.dimension != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {mv.dimension}")
        self._docs[doc_id] = mv
        self._centroids[doc_id] = _normalize_token(mv.mean_pool()) if mv.num_tokens else tuple([0.0] * self._dimension)

    def delete(self, doc_id: str) -> bool:
        existed = doc_id in self._docs
        self._docs.pop(doc_id, None)
        self._centroids.pop(doc_id, None)
        return existed

    def search(
        self,
        query: MultiVector,
        top_k: int = 10,
        *,
        shortlist_k: int | None = None,
        average: bool = False,
    ) -> list[tuple[str, float]]:
        """Retrieve top-K documents using centroid pre-filtering and MaxSim rerank."""
        if top_k <= 0 or not self._docs or query.num_tokens == 0:
            return []
        if shortlist_k is not None and shortlist_k < len(self._docs):
            q_centroid = _normalize_token(query.mean_pool())
            coarse = sorted(
                ((doc_id, _dot(q_centroid, cent)) for doc_id, cent in self._centroids.items()),
                key=lambda pair: pair[1],
                reverse=True,
            )[: max(top_k, shortlist_k)]
            candidate_ids = [doc_id for doc_id, _ in coarse]
        else:
            candidate_ids = list(self._docs.keys())

        scored = [
            (doc_id, maxsim(query, self._docs[doc_id], average=average))
            for doc_id in candidate_ids
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]
