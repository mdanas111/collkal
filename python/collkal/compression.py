"""Additional vector compression codecs: FP16, INT4 packed nibbles, and Residual VQ."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

from .quantization import _kmeans_pp, _l2_sq


def encode_fp16(vector: Sequence[float]) -> bytes:
    """Pack float32 sequence into IEEE-754 half-precision (2 bytes/dim)."""
    return struct.pack(f"<{len(vector)}e", *(float(x) for x in vector))


def decode_fp16(data: bytes) -> list[float]:
    count = len(data) // 2
    if count == 0:
        return []
    return list(struct.unpack(f"<{count}e", data))


def fp32_to_bf16_bytes(vector: Sequence[float]) -> bytes:
    """Convert float32 values into truncated bfloat16 (upper 16 bits, little-endian)."""
    out = bytearray(len(vector) * 2)
    for idx, val in enumerate(vector):
        bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        # Round-to-nearest-even bias on bit 16
        rounding = 0x7FFF + ((bits >> 16) & 1)
        bf16 = ((bits + rounding) >> 16) & 0xFFFF
        struct.pack_into("<H", out, idx * 2, bf16)
    return bytes(out)


def bf16_bytes_to_fp32(data: bytes) -> list[float]:
    count = len(data) // 2
    out: list[float] = []
    for idx in range(count):
        bf16 = struct.unpack_from("<H", data, idx * 2)[0]
        bits = bf16 << 16
        out.append(struct.unpack("<f", struct.pack("<I", bits))[0])
    return out


@dataclass
class Int4Quantizer:
    """Symmetric per-vector or global 4-bit nibble quantizer (8x memory reduction)."""

    dimension: int
    mins: list[float]
    scales: list[float]

    @classmethod
    def fit(cls, vectors: Sequence[Sequence[float]]) -> "Int4Quantizer":
        if not vectors:
            raise ValueError("Cannot fit Int4Quantizer on empty vectors")
        dim = len(vectors[0])
        mins = [float("inf")] * dim
        maxs = [float("-inf")] * dim
        for v in vectors:
            for d in range(dim):
                fv = float(v[d])
                if fv < mins[d]:
                    mins[d] = fv
                if fv > maxs[d]:
                    maxs[d] = fv
        scales = [max((maxs[d] - mins[d]) / 15.0, 1e-12) for d in range(dim)]
        return cls(dimension=dim, mins=mins, scales=scales)

    def encode(self, vector: Sequence[float]) -> bytes:
        packed = bytearray((self.dimension + 1) // 2)
        for d in range(self.dimension):
            q = round((float(vector[d]) - self.mins[d]) / self.scales[d])
            nibble = 0 if q < 0 else (15 if q > 15 else q)
            if (d & 1) == 0:
                packed[d >> 1] |= nibble
            else:
                packed[d >> 1] |= nibble << 4
        return bytes(packed)

    def decode(self, code: bytes) -> list[float]:
        out = [0.0] * self.dimension
        for d in range(self.dimension):
            byte = code[d >> 1]
            nibble = (byte & 0x0F) if (d & 1) == 0 else ((byte >> 4) & 0x0F)
            out[d] = self.mins[d] + nibble * self.scales[d]
        return out

    def mean_squared_error(self, vectors: Sequence[Sequence[float]]) -> float:
        if not vectors:
            return 0.0
        err = 0.0
        for v in vectors:
            rec = self.decode(self.encode(v))
            err += _l2_sq(v, rec) / self.dimension
        return err / len(vectors)


class ResidualVectorQuantizer:
    """Multi-stage Residual Vector Quantizer (RVQ) with additive codebooks."""

    def __init__(self, dimension: int, *, stages: int = 3, k_per_stage: int = 16) -> None:
        if dimension <= 0 or stages <= 0 or k_per_stage < 2:
            raise ValueError("Invalid RVQ configuration")
        self.dimension = dimension
        self.stages = stages
        self.k_per_stage = k_per_stage
        self.codebooks: list[list[list[float]]] = []
        self.fitted = False

    def fit(
        self,
        vectors: Sequence[Sequence[float]],
        *,
        max_iters: int = 10,
        seed: int = 42,
    ) -> "ResidualVectorQuantizer":
        if not vectors:
            raise ValueError("Cannot fit RVQ on empty vectors")
        residuals = [list(map(float, v)) for v in vectors]
        self.codebooks = []
        for stage in range(self.stages):
            cb = _kmeans_pp(residuals, self.k_per_stage, max_iters=max_iters, seed=seed + stage)
            self.codebooks.append(cb)
            next_residuals: list[list[float]] = []
            for r in residuals:
                best = min(cb, key=lambda c: _l2_sq(r, c))
                next_residuals.append([ri - bi for ri, bi in zip(r, best)])
            residuals = next_residuals
        self.fitted = True
        return self

    def encode(self, vector: Sequence[float]) -> list[int]:
        if not self.fitted:
            raise RuntimeError("ResidualVectorQuantizer must be fitted before encode()")
        residual = list(map(float, vector))
        codes: list[int] = []
        for cb in self.codebooks:
            best_idx = min(range(len(cb)), key=lambda i: _l2_sq(residual, cb[i]))
            codes.append(best_idx)
            chosen = cb[best_idx]
            residual = [ri - ci for ri, ci in zip(residual, chosen)]
        return codes

    def decode(self, codes: Sequence[int]) -> list[float]:
        out = [0.0] * self.dimension
        for stage_idx, code in enumerate(codes):
            centroid = self.codebooks[stage_idx][code]
            for d in range(self.dimension):
                out[d] += centroid[d]
        return out

    def evaluate(self, vectors: Sequence[Sequence[float]]) -> dict[str, float]:
        mse = 0.0
        for v in vectors:
            rec = self.decode(self.encode(v))
            mse += _l2_sq(v, rec) / self.dimension
        mse /= max(1, len(vectors))
        raw_bytes = len(vectors) * self.dimension * 4
        comp_bytes = len(vectors) * self.stages
        return {
            "stages": float(self.stages),
            "mse": mse,
            "rmse": math.sqrt(mse),
            "compressionRatio": raw_bytes / max(1, comp_bytes),
        }


def compare_codecs(vectors: Sequence[Sequence[float]]) -> list[dict[str, float | str]]:
    """Compare FP16, BF16, INT4, and 2-stage RVQ fidelity and byte savings."""
    if not vectors:
        return []
    dim = len(vectors[0])
    raw_bytes = len(vectors) * dim * 4

    fp16_mse = sum(_l2_sq(v, decode_fp16(encode_fp16(v))) / dim for v in vectors) / len(vectors)
    bf16_mse = sum(_l2_sq(v, bf16_bytes_to_fp32(fp32_to_bf16_bytes(v))) / dim for v in vectors) / len(vectors)

    int4 = Int4Quantizer.fit(vectors)
    int4_mse = int4.mean_squared_error(vectors)
    int4_bytes = len(vectors) * ((dim + 1) // 2)

    rvq = ResidualVectorQuantizer(dim, stages=2, k_per_stage=min(8, len(vectors))).fit(vectors, max_iters=6)
    rvq_eval = rvq.evaluate(vectors)

    return [
        {"codec": "fp16", "bytes": len(vectors) * dim * 2, "ratio": round(raw_bytes / max(1, len(vectors) * dim * 2), 2), "mse": fp16_mse},
        {"codec": "bf16", "bytes": len(vectors) * dim * 2, "ratio": round(raw_bytes / max(1, len(vectors) * dim * 2), 2), "mse": bf16_mse},
        {"codec": "int4", "bytes": int4_bytes, "ratio": round(raw_bytes / max(1, int4_bytes), 2), "mse": int4_mse},
        {"codec": "rvq-2", "bytes": len(vectors) * 2, "ratio": round(rvq_eval["compressionRatio"], 2), "mse": rvq_eval["mse"]},
    ]
