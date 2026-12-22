"""Pure-Python vector quantization library for Collkal.

Implements:
- Scalar Quantization (SQ8 / uint8 per-dimension min-max quantization)
- Binary Quantization (BQ sign bits with popcount Hamming distance)
- Product Quantization (PQ with k-means++ codebook training and ADC lookup tables)
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass
from typing import Sequence


def _l2_sq(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _kmeans_pp(
    vectors: list[list[float]],
    k: int,
    *,
    max_iters: int = 16,
    seed: int = 42,
) -> list[list[float]]:
    if not vectors:
        return []
    k = min(k, len(vectors))
    dim = len(vectors[0])
    rng = random.Random(seed)
    centroids: list[list[float]] = [list(vectors[rng.randrange(len(vectors))])]

    while len(centroids) < k:
        dists = [min(_l2_sq(v, c) for c in centroids) for v in vectors]
        total = sum(dists)
        if total <= 1e-12:
            centroids.append(list(vectors[rng.randrange(len(vectors))]))
            continue
        r = rng.random() * total
        acc = 0.0
        chosen = 0
        for i, d in enumerate(dists):
            acc += d
            if acc >= r:
                chosen = i
                break
        centroids.append(list(vectors[chosen]))

    assignments = [0] * len(vectors)
    for _ in range(max_iters):
        changed = False
        for i, v in enumerate(vectors):
            best_c = min(range(k), key=lambda c: _l2_sq(v, centroids[c]))
            if best_c != assignments[i]:
                assignments[i] = best_c
                changed = True
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for v, c in zip(vectors, assignments):
            counts[c] += 1
            sc = sums[c]
            for d in range(dim):
                sc[d] += v[d]
        for c in range(k):
            if counts[c] > 0:
                inv = 1.0 / counts[c]
                centroids[c] = [x * inv for x in sums[c]]
        if not changed:
            break
    return centroids


@dataclass
class QuantizationStats:
    method: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    mean_squared_error: float


class ScalarQuantizer8:
    """Per-dimension affine uint8 scalar quantizer (4x memory reduction)."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.mins: list[float] = [0.0] * dimension
        self.scales: list[float] = [1.0] * dimension
        self.fitted = False

    def fit(self, vectors: Sequence[Sequence[float]]) -> "ScalarQuantizer8":
        if not vectors:
            raise ValueError("Cannot fit SQ8 on empty dataset")
        mins = [float("inf")] * self.dimension
        maxs = [float("-inf")] * self.dimension
        for vec in vectors:
            for d in range(self.dimension):
                val = float(vec[d])
                if val < mins[d]:
                    mins[d] = val
                if val > maxs[d]:
                    maxs[d] = val
        self.mins = mins
        self.scales = [max((maxs[d] - mins[d]) / 255.0, 1e-12) for d in range(self.dimension)]
        self.fitted = True
        return self

    def encode(self, vector: Sequence[float]) -> bytes:
        if not self.fitted:
            raise RuntimeError("ScalarQuantizer8 must be fitted before encode()")
        out = bytearray(self.dimension)
        for d in range(self.dimension):
            q = round((float(vector[d]) - self.mins[d]) / self.scales[d])
            out[d] = 0 if q < 0 else (255 if q > 255 else q)
        return bytes(out)

    def decode(self, code: bytes) -> list[float]:
        return [self.mins[d] + code[d] * self.scales[d] for d in range(self.dimension)]

    def distance_l2_sq(self, query: Sequence[float], code: bytes) -> float:
        total = 0.0
        for d in range(self.dimension):
            diff = float(query[d]) - (self.mins[d] + code[d] * self.scales[d])
            total += diff * diff
        return total

    def evaluate(self, vectors: Sequence[Sequence[float]]) -> QuantizationStats:
        encoded = [self.encode(v) for v in vectors]
        mse = 0.0
        for orig, code in zip(vectors, encoded):
            rec = self.decode(code)
            mse += _l2_sq(orig, rec) / self.dimension
        mse /= max(1, len(vectors))
        raw = len(vectors) * self.dimension * 4
        comp = len(vectors) * self.dimension + self.dimension * 8
        return QuantizationStats(
            method="sq8",
            raw_bytes=raw,
            compressed_bytes=comp,
            compression_ratio=raw / max(1, comp),
            mean_squared_error=mse,
        )

    def to_bytes(self) -> bytes:
        header = struct.pack("<I", self.dimension)
        return header + struct.pack(f"<{self.dimension}f", *self.mins) + struct.pack(f"<{self.dimension}f", *self.scales)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ScalarQuantizer8":
        dim = struct.unpack("<I", data[:4])[0]
        sq = cls(dim)
        off = 4
        sq.mins = list(struct.unpack(f"<{dim}f", data[off:off + dim * 4]))
        off += dim * 4
        sq.scales = list(struct.unpack(f"<{dim}f", data[off:off + dim * 4]))
        sq.fitted = True
        return sq


class BinaryQuantizer:
    """1-bit sign quantizer with Hamming distance (32x memory reduction)."""

    def __init__(self, dimension: int, thresholds: Sequence[float] | None = None) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.num_bytes = (dimension + 7) // 8
        self.thresholds = list(thresholds) if thresholds is not None else [0.0] * dimension

    def fit(self, vectors: Sequence[Sequence[float]]) -> "BinaryQuantizer":
        if not vectors:
            return self
        means = [0.0] * self.dimension
        for vec in vectors:
            for d in range(self.dimension):
                means[d] += float(vec[d])
        inv = 1.0 / len(vectors)
        self.thresholds = [m * inv for m in means]
        return self

    def encode(self, vector: Sequence[float]) -> bytes:
        packed = bytearray(self.num_bytes)
        for d in range(self.dimension):
            if float(vector[d]) >= self.thresholds[d]:
                packed[d >> 3] |= 1 << (d & 7)
        return bytes(packed)

    @staticmethod
    def hamming_distance(a: bytes, b: bytes) -> int:
        return sum((x ^ y).bit_count() for x, y in zip(a, b))

    def search_codes(self, query: Sequence[float], codes: Sequence[bytes], k: int = 10) -> list[tuple[int, int]]:
        q_code = self.encode(query)
        scored = [(self.hamming_distance(q_code, c), i) for i, c in enumerate(codes)]
        scored.sort(key=lambda item: (item[0], item[1]))
        return scored[:k]


class ProductQuantizer:
    """Product Quantizer using k-means++ sub-vector codebooks and ADC tables."""

    def __init__(self, dimension: int, *, subspaces: int = 8, k_sub: int = 64) -> None:
        if dimension <= 0 or subspaces <= 0 or dimension % subspaces != 0:
            raise ValueError("dimension must be positive and evenly divisible by subspaces")
        if not 2 <= k_sub <= 256:
            raise ValueError("k_sub must be between 2 and 256")
        self.dimension = dimension
        self.subspaces = subspaces
        self.sub_dim = dimension // subspaces
        self.k_sub = k_sub
        self.codebooks: list[list[list[float]]] = []
        self.fitted = False

    def fit(self, vectors: Sequence[Sequence[float]], *, max_iters: int = 14, seed: int = 42) -> "ProductQuantizer":
        if not vectors:
            raise ValueError("Cannot fit PQ on empty dataset")
        self.codebooks = []
        for m in range(self.subspaces):
            s0 = m * self.sub_dim
            s1 = s0 + self.sub_dim
            sub_vecs = [list(map(float, v[s0:s1])) for v in vectors]
            cb = _kmeans_pp(sub_vecs, self.k_sub, max_iters=max_iters, seed=seed + m)
            self.codebooks.append(cb)
        self.fitted = True
        return self

    def encode(self, vector: Sequence[float]) -> bytes:
        if not self.fitted:
            raise RuntimeError("ProductQuantizer must be fitted before encode()")
        code = bytearray(self.subspaces)
        for m in range(self.subspaces):
            s0 = m * self.sub_dim
            sub = vector[s0:s0 + self.sub_dim]
            cb = self.codebooks[m]
            code[m] = min(range(len(cb)), key=lambda c: _l2_sq(sub, cb[c]))
        return bytes(code)

    def decode(self, code: bytes) -> list[float]:
        vec: list[float] = []
        for m in range(self.subspaces):
            vec.extend(self.codebooks[m][code[m]])
        return vec

    def build_distance_table(self, query: Sequence[float]) -> list[list[float]]:
        """Precompute Asymmetric Distance Computation (ADC) lookup table for a query."""
        table: list[list[float]] = []
        for m in range(self.subspaces):
            s0 = m * self.sub_dim
            sub = query[s0:s0 + self.sub_dim]
            table.append([_l2_sq(sub, centroid) for centroid in self.codebooks[m]])
        return table

    @staticmethod
    def adc_distance(table: list[list[float]], code: bytes) -> float:
        return sum(table[m][code[m]] for m in range(len(code)))

    def evaluate(self, vectors: Sequence[Sequence[float]]) -> QuantizationStats:
        codes = [self.encode(v) for v in vectors]
        mse = 0.0
        for orig, code in zip(vectors, codes):
            rec = self.decode(code)
            mse += _l2_sq(orig, rec) / self.dimension
        mse /= max(1, len(vectors))
        raw = len(vectors) * self.dimension * 4
        codebook_bytes = sum(len(cb) * self.sub_dim * 4 for cb in self.codebooks)
        comp = len(vectors) * self.subspaces + codebook_bytes
        return QuantizationStats(
            method=f"pq-{self.subspaces}x{self.k_sub}",
            raw_bytes=raw,
            compressed_bytes=comp,
            compression_ratio=raw / max(1, comp),
            mean_squared_error=mse,
        )

    def estimate_recall_at_k(
        self,
        vectors: Sequence[Sequence[float]],
        queries: Sequence[Sequence[float]],
        *,
        k: int = 5,
    ) -> float:
        codes = [self.encode(v) for v in vectors]
        hits = 0
        for q in queries:
            exact = sorted(range(len(vectors)), key=lambda i: _l2_sq(q, vectors[i]))[:k]
            table = self.build_distance_table(q)
            approx = sorted(range(len(codes)), key=lambda i: self.adc_distance(table, codes[i]))[:k]
            hits += len(set(exact) & set(approx))
        denom = max(1, len(queries) * k)
        return math.fsum([hits]) / denom
