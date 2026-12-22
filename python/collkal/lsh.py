"""Locality-Sensitive Hashing (LSH) indexes for cosine and Euclidean search.

Implements multi-table random-hyperplane LSH (Charikar SimHash) for angular
similarity and p-stable L2 LSH (Datar-Immoor-Indyk-Mirrokni) for Euclidean
distance, with multi-probe bucket lookup and collision diagnostics.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _cosine_dist(a: Sequence[float], b: Sequence[float]) -> float:
    dot = _dot(a, b)
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


@dataclass(frozen=True)
class LshStats:
    """Bucket occupancy and collision statistics across all hash tables."""

    num_tables: int
    num_points: int
    avg_buckets_per_table: float
    avg_bucket_size: float
    max_bucket_size: int


class CosineLSHIndex:
    """Random-hyperplane LSH index for fast approximate cosine search."""

    def __init__(
        self,
        dimension: int,
        *,
        num_tables: int = 8,
        hash_bits: int = 12,
        seed: int = 42,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if num_tables <= 0 or hash_bits <= 0:
            raise ValueError("num_tables and hash_bits must be positive")
        self._dimension = dimension
        self._num_tables = num_tables
        self._hash_bits = hash_bits
        rng = random.Random(seed)
        self._planes: list[list[list[float]]] = [
            [[rng.gauss(0.0, 1.0) for _ in range(dimension)] for _ in range(hash_bits)]
            for _ in range(num_tables)
        ]
        self._tables: list[dict[int, list[str]]] = [defaultdict(list) for _ in range(num_tables)]
        self._vectors: dict[str, list[float]] = {}
        self._signatures: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def _signature(self, table_idx: int, vector: Sequence[float]) -> int:
        sig = 0
        for bit_idx, plane in enumerate(self._planes[table_idx]):
            if _dot(vector, plane) >= 0.0:
                sig |= 1 << bit_idx
        return sig

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector across all LSH hash tables."""
        if len(vector) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(vector)}")
        if doc_id in self._vectors:
            self.delete(doc_id)
        vec = [float(x) for x in vector]
        self._vectors[doc_id] = vec
        sigs: list[int] = []
        for t in range(self._num_tables):
            sig = self._signature(t, vec)
            sigs.append(sig)
            self._tables[t][sig].append(doc_id)
        self._signatures[doc_id] = sigs

    def delete(self, doc_id: str) -> bool:
        """Remove a vector from every hash table."""
        sigs = self._signatures.pop(doc_id, None)
        if sigs is None:
            return False
        self._vectors.pop(doc_id, None)
        for t, sig in enumerate(sigs):
            bucket = self._tables[t].get(sig)
            if bucket is not None:
                self._tables[t][sig] = [d for d in bucket if d != doc_id]
                if not self._tables[t][sig]:
                    del self._tables[t][sig]
        return True

    def query(
        self,
        vector: Sequence[float],
        top_k: int = 10,
        *,
        multi_probe_bits: int = 0,
    ) -> list[tuple[str, float]]:
        """Return ``(id, cosine_distance)`` for the closest candidate matches."""
        if len(vector) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(vector)}")
        if top_k <= 0 or not self._vectors:
            return []
        q = [float(x) for x in vector]
        candidates: set[str] = set()
        for t in range(self._num_tables):
            base_sig = self._signature(t, q)
            candidates.update(self._tables[t].get(base_sig, ()))
            if multi_probe_bits >= 1:
                # Flip single least-confident hyperplane bits
                margins = [
                    (abs(_dot(q, self._planes[t][b])), b)
                    for b in range(self._hash_bits)
                ]
                margins.sort(key=lambda pair: pair[0])
                for _, bit_idx in margins[: min(multi_probe_bits, self._hash_bits)]:
                    candidates.update(self._tables[t].get(base_sig ^ (1 << bit_idx), ()))
        scored = [(doc_id, _cosine_dist(q, self._vectors[doc_id])) for doc_id in candidates]
        scored.sort(key=lambda pair: (pair[1], pair[0]))
        return scored[:top_k]

    def stats(self) -> LshStats:
        bucket_counts = [len(table) for table in self._tables]
        all_sizes = [len(b) for table in self._tables for b in table.values()]
        return LshStats(
            num_tables=self._num_tables,
            num_points=len(self._vectors),
            avg_buckets_per_table=(sum(bucket_counts) / self._num_tables) if self._num_tables else 0.0,
            avg_bucket_size=(sum(all_sizes) / len(all_sizes)) if all_sizes else 0.0,
            max_bucket_size=max(all_sizes) if all_sizes else 0,
        )


class EuclideanLSHIndex:
    """p-stable E2LSH index for approximate Euclidean nearest-neighbor search."""

    def __init__(
        self,
        dimension: int,
        *,
        num_tables: int = 8,
        num_projections: int = 4,
        bucket_width: float = 1.5,
        seed: int = 99,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if num_tables <= 0 or num_projections <= 0:
            raise ValueError("num_tables and num_projections must be positive")
        if bucket_width <= 0.0:
            raise ValueError("bucket_width must be positive")
        self._dimension = dimension
        self._num_tables = num_tables
        self._num_projections = num_projections
        self._bucket_width = float(bucket_width)
        rng = random.Random(seed)
        self._a: list[list[list[float]]] = [
            [[rng.gauss(0.0, 1.0) for _ in range(dimension)] for _ in range(num_projections)]
            for _ in range(num_tables)
        ]
        self._b: list[list[float]] = [
            [rng.uniform(0.0, bucket_width) for _ in range(num_projections)]
            for _ in range(num_tables)
        ]
        self._tables: list[dict[tuple[int, ...], list[str]]] = [
            defaultdict(list) for _ in range(num_tables)
        ]
        self._vectors: dict[str, list[float]] = {}
        self._keys: dict[str, list[tuple[int, ...]]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def _hash_key(self, table_idx: int, vector: Sequence[float]) -> tuple[int, ...]:
        proj = self._a[table_idx]
        bias = self._b[table_idx]
        w = self._bucket_width
        return tuple(int(math.floor((_dot(vector, a_vec) + b_val) / w)) for a_vec, b_val in zip(proj, bias))

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a vector into all E2LSH tables."""
        if len(vector) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(vector)}")
        if doc_id in self._vectors:
            self.delete(doc_id)
        vec = [float(x) for x in vector]
        self._vectors[doc_id] = vec
        keys: list[tuple[int, ...]] = []
        for t in range(self._num_tables):
            k = self._hash_key(t, vec)
            keys.append(k)
            self._tables[t][k].append(doc_id)
        self._keys[doc_id] = keys

    def delete(self, doc_id: str) -> bool:
        """Remove a vector from every hash table."""
        keys = self._keys.pop(doc_id, None)
        if keys is None:
            return False
        self._vectors.pop(doc_id, None)
        for t, key in enumerate(keys):
            bucket = self._tables[t].get(key)
            if bucket is not None:
                self._tables[t][key] = [d for d in bucket if d != doc_id]
                if not self._tables[t][key]:
                    del self._tables[t][key]
        return True

    def query(self, vector: Sequence[float], top_k: int = 10, *, probe_neighbors: bool = False) -> list[tuple[str, float]]:
        """Return ``(id, euclidean_distance)`` for candidate matches."""
        if len(vector) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(vector)}")
        if top_k <= 0 or not self._vectors:
            return []
        q = [float(x) for x in vector]
        candidates: set[str] = set()
        for t in range(self._num_tables):
            base = self._hash_key(t, q)
            candidates.update(self._tables[t].get(base, ()))
            if probe_neighbors:
                for p in range(self._num_projections):
                    for delta in (-1, 1):
                        shifted = list(base)
                        shifted[p] += delta
                        candidates.update(self._tables[t].get(tuple(shifted), ()))
        scored = [(doc_id, _l2_dist(q, self._vectors[doc_id])) for doc_id in candidates]
        scored.sort(key=lambda pair: (pair[1], pair[0]))
        return scored[:top_k]

    def stats(self) -> LshStats:
        bucket_counts = [len(table) for table in self._tables]
        all_sizes = [len(b) for table in self._tables for b in table.values()]
        return LshStats(
            num_tables=self._num_tables,
            num_points=len(self._vectors),
            avg_buckets_per_table=(sum(bucket_counts) / self._num_tables) if self._num_tables else 0.0,
            avg_bucket_size=(sum(all_sizes) / len(all_sizes)) if all_sizes else 0.0,
            max_bucket_size=max(all_sizes) if all_sizes else 0,
        )
