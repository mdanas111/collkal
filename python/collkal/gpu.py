"""Optional GPU-accelerated batch distance kernels for Collkal (Python 3).

Supports PyTorch CUDA, PyTorch Apple Silicon MPS (Metal), CuPy, vectorized
NumPy CPU, and a zero-dependency pure-Python fallback. Optional packages are
imported lazily so Collkal works cleanly with stdlib-only Python installations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ComputeBackendInfo:
    backend: str  # "cuda" | "mps" | "cupy" | "numpy" | "cpu"
    device_name: str
    gpu_available: bool
    reason: str = ""


def detect_gpu_backend() -> ComputeBackendInfo:
    """Detect the fastest available compute backend in the current Python runtime."""
    # 1. PyTorch CUDA / MPS
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return ComputeBackendInfo(
                backend="cuda",
                device_name=torch.cuda.get_device_name(0),
                gpu_available=True,
            )
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return ComputeBackendInfo(
                backend="mps",
                device_name="Apple Silicon Metal (MPS)",
                gpu_available=True,
            )
    except Exception:
        pass

    # 2. CuPy (NVIDIA CUDA)
    try:
        import cupy as cp  # type: ignore[import-not-found]

        dev = cp.cuda.Device(0)
        return ComputeBackendInfo(
            backend="cupy",
            device_name=f"CUDA Device {dev.id}",
            gpu_available=True,
        )
    except Exception:
        pass

    # 3. NumPy vectorized CPU
    try:
        import numpy as np  # type: ignore[import-not-found]

        return ComputeBackendInfo(
            backend="numpy",
            device_name=f"NumPy {np.__version__} (vectorized CPU)",
            gpu_available=False,
            reason="No CUDA/MPS GPU package detected; using vectorized NumPy CPU.",
        )
    except Exception:
        pass

    return ComputeBackendInfo(
        backend="cpu",
        device_name="Python Pure-CPU Float32 fallback",
        gpu_available=False,
        reason="Install torch (CUDA/MPS) or cupy for GPU acceleration, or numpy for vectorized CPU.",
    )


def _pure_cpu_distances(
    query: list[float],
    vectors: list[list[float]],
    metric: str,
) -> list[float]:
    if metric == "l2":
        return [math.sqrt(sum((a - b) ** 2 for a, b in zip(query, v))) for v in vectors]
    if metric == "l2Squared":
        return [sum((a - b) ** 2 for a, b in zip(query, v)) for v in vectors]
    if metric == "innerProduct":
        return [-sum(a * b for a, b in zip(query, v)) for v in vectors]
    if metric == "cosine":
        na = math.sqrt(sum(a * a for a in query))
        out: list[float] = []
        for v in vectors:
            nb = math.sqrt(sum(b * b for b in v))
            denom = na * nb
            if denom == 0.0:
                out.append(1.0)
            else:
                dot = sum(a * b for a, b in zip(query, v))
                out.append(1.0 - (dot / denom))
        return out
    raise ValueError(f"Unsupported metric: {metric}")


def _xp_distances(xp: Any, q: Any, m: Any, metric: str) -> Any:
    if metric == "l2":
        diff = m - q
        return xp.sqrt(xp.sum(diff * diff, axis=1))
    if metric == "l2Squared":
        diff = m - q
        return xp.sum(diff * diff, axis=1)
    if metric == "innerProduct":
        return -xp.matmul(m, q)
    if metric == "cosine":
        dots = xp.matmul(m, q)
        na = xp.sqrt(xp.sum(q * q))
        nb = xp.sqrt(xp.sum(m * m, axis=1))
        denom = na * nb
        return xp.where(denom == 0.0, 1.0, 1.0 - (dots / denom))
    raise ValueError(f"Unsupported metric: {metric}")


def batch_distances(
    query: list[float],
    vectors: list[list[float]],
    metric: str = "cosine",
    backend: str = "auto",
) -> tuple[list[float], str]:
    """Compute batch distances using the selected or fastest available GPU/CPU backend.

    Returns ``(distances, backend_used)``.
    """
    if not vectors:
        return [], "cpu"

    chosen = detect_gpu_backend().backend if backend == "auto" else backend

    if chosen in ("cuda", "mps"):
        try:
            import torch  # type: ignore[import-not-found]

            device = torch.device(chosen)
            q = torch.tensor(query, dtype=torch.float32, device=device)
            m = torch.tensor(vectors, dtype=torch.float32, device=device)
            if metric in ("l2", "l2Squared"):
                diff = m - q
                res = torch.sum(diff * diff, dim=1)
                if metric == "l2":
                    res = torch.sqrt(res)
            elif metric == "innerProduct":
                res = -torch.matmul(m, q)
            elif metric == "cosine":
                dots = torch.matmul(m, q)
                denom = torch.norm(q) * torch.norm(m, dim=1)
                res = torch.where(denom == 0, torch.ones_like(denom), 1.0 - (dots / denom))
            else:
                raise ValueError(f"Unsupported metric: {metric}")
            return res.detach().cpu().tolist(), chosen
        except Exception:
            if backend != "auto":
                raise

    if chosen == "cupy":
        try:
            import cupy as cp  # type: ignore[import-not-found]

            q = cp.asarray(query, dtype=cp.float32)
            m = cp.asarray(vectors, dtype=cp.float32)
            res = _xp_distances(cp, q, m, metric)
            return cp.asnumpy(res).tolist(), "cupy"
        except Exception:
            if backend != "auto":
                raise

    if chosen == "numpy":
        try:
            import numpy as np  # type: ignore[import-not-found]

            q = np.asarray(query, dtype=np.float32)
            m = np.asarray(vectors, dtype=np.float32)
            res = _xp_distances(np, q, m, metric)
            return res.tolist(), "numpy"
        except Exception:
            if backend != "auto":
                raise

    return _pure_cpu_distances(query, vectors, metric), "cpu"
