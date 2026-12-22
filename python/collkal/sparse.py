"""Sparse vector representations and SPLADE-style inverted postings index.

Complements dense embeddings with lexical/learned sparse vectors, supporting
top-k weight pruning, cosine/dot similarity, CSR matrix packing, inverted
index retrieval, and hybrid sparse+dense score fusion.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class SparseVector:
    """Immutable sorted sparse vector mapping integer token IDs to weights."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have equal length")
        for i in range(1, len(self.indices)):
            if self.indices[i] <= self.indices[i - 1]:
                raise ValueError("indices must be strictly ascending")

    @property
    def nnz(self) -> int:
        return len(self.indices)

    def norm(self) -> float:
        return math.sqrt(sum(v * v for v in self.values))

    def to_dict(self) -> dict[int, float]:
        return dict(zip(self.indices, self.values))

    @classmethod
    def from_dict(cls, mapping: Mapping[int, float], *, min_abs: float = 0.0) -> "SparseVector":
        items = sorted(
            ((int(k), float(v)) for k, v in mapping.items() if abs(float(v)) > min_abs),
            key=lambda pair: pair[0],
        )
        return cls(
            indices=tuple(k for k, _ in items),
            values=tuple(v for _, v in items),
        )

    @classmethod
    def from_dense(cls, vector: Sequence[float], *, min_abs: float = 1e-8) -> "SparseVector":
        indices: list[int] = []
        values: list[float] = []
        for idx, val in enumerate(vector):
            fval = float(val)
            if abs(fval) > min_abs:
                indices.append(idx)
                values.append(fval)
        return cls(indices=tuple(indices), values=tuple(values))

    def to_dense(self, dimension: int) -> list[float]:
        if dimension < 0:
            raise ValueError("dimension must be non-negative")
        out = [0.0] * dimension
        for idx, val in zip(self.indices, self.values):
            if 0 <= idx < dimension:
                out[idx] = val
        return out

    def normalize(self) -> "SparseVector":
        n = self.norm()
        if n <= 1e-12:
            return SparseVector(indices=(), values=())
        inv = 1.0 / n
        return SparseVector(indices=self.indices, values=tuple(v * inv for v in self.values))

    def prune_top_k(self, k: int) -> "SparseVector":
        """Keep only the ``k`` entries with largest absolute weight."""
        if k <= 0:
            return SparseVector(indices=(), values=())
        if len(self.indices) <= k:
            return self
        top = heapq.nlargest(k, zip(self.indices, self.values), key=lambda pair: abs(pair[1]))
        top.sort(key=lambda pair: pair[0])
        return SparseVector(
            indices=tuple(idx for idx, _ in top),
            values=tuple(val for _, val in top),
        )

    def scale(self, factor: float) -> "SparseVector":
        if factor == 0.0:
            return SparseVector(indices=(), values=())
        return SparseVector(indices=self.indices, values=tuple(v * factor for v in self.values))


def sparse_dot(a: SparseVector, b: SparseVector) -> float:
    """Two-pointer inner product between sorted sparse vectors."""
    i = j = 0
    na = len(a.indices)
    nb = len(b.indices)
    total = 0.0
    while i < na and j < nb:
        ia = a.indices[i]
        ib = b.indices[j]
        if ia == ib:
            total += a.values[i] * b.values[j]
            i += 1
            j += 1
        elif ia < ib:
            i += 1
        else:
            j += 1
    return total


def sparse_cosine(a: SparseVector, b: SparseVector) -> float:
    """Cosine similarity between two sparse vectors."""
    na = a.norm()
    nb = b.norm()
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sparse_dot(a, b) / (na * nb)


def sparse_add(a: SparseVector, b: SparseVector) -> SparseVector:
    """Element-wise sum of two sparse vectors."""
    merged: dict[int, float] = a.to_dict()
    for idx, val in zip(b.indices, b.values):
        updated = merged.get(idx, 0.0) + val
        if abs(updated) <= 1e-12:
            merged.pop(idx, None)
        else:
            merged[idx] = updated
    return SparseVector.from_dict(merged)


@dataclass(frozen=True)
class CSRMatrix:
    """Compressed Sparse Row matrix for compact batch storage."""

    indptr: tuple[int, ...]
    indices: tuple[int, ...]
    values: tuple[float, ...]
    num_cols: int

    @property
    def num_rows(self) -> int:
        return max(0, len(self.indptr) - 1)

    @property
    def nnz(self) -> int:
        return len(self.indices)

    def row(self, index: int) -> SparseVector:
        if not (0 <= index < self.num_rows):
            raise IndexError("row index out of bounds")
        start = self.indptr[index]
        end = self.indptr[index + 1]
        return SparseVector(
            indices=self.indices[start:end],
            values=self.values[start:end],
        )

    @classmethod
    def from_vectors(cls, vectors: Sequence[SparseVector], num_cols: int | None = None) -> "CSRMatrix":
        indptr: list[int] = [0]
        indices: list[int] = []
        values: list[float] = []
        max_col = -1
        for vec in vectors:
            indices.extend(vec.indices)
            values.extend(vec.values)
            indptr.append(len(indices))
            if vec.indices and vec.indices[-1] > max_col:
                max_col = vec.indices[-1]
        resolved_cols = (max_col + 1) if num_cols is None else num_cols
        return cls(
            indptr=tuple(indptr),
            indices=tuple(indices),
            values=tuple(values),
            num_cols=resolved_cols,
        )

    def matvec(self, query: SparseVector) -> list[float]:
        """Multiply every CSR row against ``query``."""
        scores: list[float] = []
        for r in range(self.num_rows):
            scores.append(sparse_dot(self.row(r), query))
        return scores


class SparseInvertedIndex:
    """Inverted postings index for fast inner-product search over sparse vectors."""

    def __init__(self) -> None:
        self._postings: dict[int, list[tuple[str, float]]] = {}
        self._vectors: dict[str, SparseVector] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def upsert(self, doc_id: str, vector: SparseVector) -> None:
        """Insert or replace a sparse vector document."""
        if doc_id in self._vectors:
            self.delete(doc_id)
        self._vectors[doc_id] = vector
        for term_id, weight in zip(vector.indices, vector.values):
            self._postings.setdefault(term_id, []).append((doc_id, weight))

    def delete(self, doc_id: str) -> bool:
        """Remove a document and clean its postings."""
        vec = self._vectors.pop(doc_id, None)
        if vec is None:
            return False
        for term_id in vec.indices:
            posting = self._postings.get(term_id)
            if posting is None:
                continue
            filtered = [(d, w) for d, w in posting if d != doc_id]
            if filtered:
                self._postings[term_id] = filtered
            else:
                del self._postings[term_id]
        return True

    def search(
        self,
        query: SparseVector,
        top_k: int = 10,
        *,
        prune_query_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Score matching documents via inverted postings and return top-K."""
        if top_k <= 0 or query.nnz == 0:
            return []
        active_query = query.prune_top_k(prune_query_k) if prune_query_k else query
        scores: dict[str, float] = {}
        for term_id, q_weight in zip(active_query.indices, active_query.values):
            posting = self._postings.get(term_id)
            if not posting:
                continue
            for doc_id, d_weight in posting:
                scores[doc_id] = scores.get(doc_id, 0.0) + q_weight * d_weight
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return ranked[:top_k]

    def stats(self) -> dict[str, float]:
        """Return postings-list density and vocabulary stats."""
        total_postings = sum(len(p) for p in self._postings.values())
        vocab = len(self._postings)
        return {
            "documents": float(len(self._vectors)),
            "vocabulary": float(vocab),
            "total_postings": float(total_postings),
            "avg_postings_per_term": (total_postings / vocab) if vocab else 0.0,
        }


def fuse_sparse_and_dense(
    sparse_hits: Sequence[tuple[str, float]],
    dense_hits: Sequence[tuple[str, float]],
    *,
    alpha: float = 0.5,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Min-max normalize and linearly fuse sparse and dense candidate scores."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if top_k <= 0:
        return []

    def _normalize_map(hits: Sequence[tuple[str, float]]) -> dict[str, float]:
        if not hits:
            return {}
        vals = [s for _, s in hits]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        if span <= 1e-12:
            return {doc_id: 1.0 for doc_id, _ in hits}
        return {doc_id: (score - lo) / span for doc_id, score in hits}

    s_norm = _normalize_map(sparse_hits)
    d_norm = _normalize_map(dense_hits)
    all_ids = set(s_norm) | set(d_norm)
    fused = [
        (doc_id, alpha * d_norm.get(doc_id, 0.0) + (1.0 - alpha) * s_norm.get(doc_id, 0.0))
        for doc_id in all_ids
    ]
    fused.sort(key=lambda pair: (-pair[1], pair[0]))
    return fused[:top_k]
