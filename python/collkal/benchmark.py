"""Benchmark suite comparing Flat, HNSW, IVFFlat, SQ8, and Product Quantization."""

from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

from .engine import _compute_distance
from .hnsw import HNSWIndex
from .ivf import IVFFlatIndex, recommend_nlist
from .quantization import BinaryQuantizer, ProductQuantizer, ScalarQuantizer8


@dataclass
class IndexBenchmarkResult:
    name: str
    build_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    qps: float
    recall_at_k: float
    memory_estimate_bytes: int


def generate_clustered_vectors(
    count: int,
    dimension: int,
    *,
    clusters: int = 8,
    spread: float = 0.25,
    seed: int = 42,
) -> list[list[float]]:
    """Generate L2-normalized clustered synthetic vectors for repeatable benchmarks."""
    rng = random.Random(seed)
    centers: list[list[float]] = []
    for _ in range(max(1, clusters)):
        c = [rng.gauss(0.0, 1.0) for _ in range(dimension)]
        n = math.sqrt(sum(x * x for x in c)) or 1.0
        centers.append([x / n for x in c])

    vectors: list[list[float]] = []
    for i in range(count):
        base = centers[i % len(centers)]
        v = [base[d] + rng.gauss(0.0, spread) for d in range(dimension)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / n for x in v])
    return vectors


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _profile_queries(
    name: str,
    queries: Sequence[Sequence[float]],
    ground_truth: Sequence[set[str]],
    search_fn: Callable[[Sequence[float]], list[str]],
    *,
    k: int,
    build_ms: float,
    memory_bytes: int,
) -> IndexBenchmarkResult:
    latencies: list[float] = []
    hits = 0
    t_all = time.perf_counter()
    for q, truth in zip(queries, ground_truth):
        t0 = time.perf_counter()
        result_ids = search_fn(q)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        hits += len(set(result_ids[:k]) & truth)
    total_s = max(1e-9, time.perf_counter() - t_all)
    latencies.sort()
    recall = hits / max(1, len(queries) * k)
    return IndexBenchmarkResult(
        name=name,
        build_ms=round(build_ms, 2),
        p50_ms=round(_percentile(latencies, 50), 3),
        p95_ms=round(_percentile(latencies, 95), 3),
        p99_ms=round(_percentile(latencies, 99), 3),
        qps=round(len(queries) / total_s, 1),
        recall_at_k=round(recall, 4),
        memory_estimate_bytes=memory_bytes,
    )


def run_benchmark_suite(
    *,
    num_vectors: int = 320,
    dimension: int = 32,
    num_queries: int = 40,
    k: int = 10,
    metric: str = "cosine",
    seed: int = 42,
) -> list[IndexBenchmarkResult]:
    """Run a comparative Recall@K + latency benchmark across Collkal Python indexes."""
    dataset = generate_clustered_vectors(num_vectors, dimension, seed=seed)
    queries = generate_clustered_vectors(num_queries, dimension, seed=seed + 100)
    ids = [f"p-{i}" for i in range(num_vectors)] 
    raw_bytes = num_vectors * dimension * 4

    def flat_search(q: Sequence[float]) -> list[str]:
        scored = [(_compute_distance(list(q), dataset[i], metric), ids[i]) for i in range(num_vectors)]
        scored.sort(key=lambda item: (item[0], item[1]))
        return [pid for _, pid in scored[:k]]

    ground_truth = [set(flat_search(q)) for q in queries]
    results: list[IndexBenchmarkResult] = []

    results.append(
        _profile_queries(
            "Flat (Exact)",
            queries,
            ground_truth,
            flat_search,
            k=k,
            build_ms=0.0,
            memory_bytes=raw_bytes,
        )
    )

    t0 = time.perf_counter()
    hnsw = HNSWIndex(dimension, metric=metric, m=12, ef_construction=100, ef_search=48, seed=seed)
    for pid, vec in zip(ids, dataset):
        hnsw.upsert(pid, vec)
    hnsw_build = (time.perf_counter() - t0) * 1000.0
    results.append(
        _profile_queries(
            "HNSW (M=12, ef=48)",
            queries,
            ground_truth,
            lambda q: [pid for pid, _ in hnsw.search(list(q), k=k)],
            k=k,
            build_ms=hnsw_build,
            memory_bytes=int(raw_bytes * 1.25),
        )
    )

    nlist = recommend_nlist(num_vectors)
    t0 = time.perf_counter()
    ivf = IVFFlatIndex(dimension, metric=metric, nlist=nlist, nprobe=max(2, nlist // 4))
    ivf.train(dataset, seed=seed)
    for pid, vec in zip(ids, dataset):
        ivf.upsert(pid, vec)
    ivf_build = (time.perf_counter() - t0) * 1000.0
    results.append(
        _profile_queries(
            f"IVFFlat (nlist={nlist})",
            queries,
            ground_truth,
            lambda q: [pid for pid, _ in ivf.search(q, k=k)],
            k=k,
            build_ms=ivf_build,
            memory_bytes=raw_bytes + nlist * dimension * 4,
        )
    )

    t0 = time.perf_counter()
    sq8 = ScalarQuantizer8(dimension).fit(dataset)
    sq8_codes = [sq8.encode(v) for v in dataset]
    sq8_build = (time.perf_counter() - t0) * 1000.0
    results.append(
        _profile_queries(
            "SQ8 (INT8 L2)",
            queries,
            ground_truth,
            lambda q: [ids[i] for _, i in sorted(((sq8.distance_l2_sq(q, c), idx) for idx, c in enumerate(sq8_codes)))[:k]],
            k=k,
            build_ms=sq8_build,
            memory_bytes=num_vectors * dimension + dimension * 8, 
        )
    )

    if dimension % 4 == 0:
        subspaces = 4 if dimension < 32 else 8
        k_sub = min(32, max(4, num_vectors // 4))
        t0 = time.perf_counter()
        pq = ProductQuantizer(dimension, subspaces=subspaces, k_sub=k_sub).fit(dataset, max_iters=8, seed=seed)
        pq_codes = [pq.encode(v) for v in dataset]
        pq_build = (time.perf_counter() - t0) * 1000.0
        results.append(
            _profile_queries(
                f"PQ ({subspaces}x{k_sub})",
                queries,
                ground_truth,
                lambda q: [
                    ids[i]
                    for _, i in sorted(
                        (
                            (ProductQuantizer.adc_distance(tbl, c), idx)
                            for tbl in [pq.build_distance_table(q)]
                            for idx, c in enumerate(pq_codes)
                        )
                    )[:k]
                ],
                k=k,
                build_ms=pq_build,
                memory_bytes=num_vectors * subspaces + subspaces * k_sub * (dimension // subspaces) * 4,
            )
        )

    t0 = time.perf_counter()
    bq = BinaryQuantizer(dimension).fit(dataset)
    bq_codes = [bq.encode(v) for v in dataset]
    bq_build = (time.perf_counter() - t0) * 1000.0
    results.append(
        _profile_queries(
            "Binary (Hamming)",
            queries,
            ground_truth,
            lambda q: [ids[i] for _, i in bq.search_codes(q, bq_codes, k=k)],
            k=k,
            build_ms=bq_build,
            memory_bytes=num_vectors * bq.num_bytes,
        )
    )

    return results


def format_benchmark_markdown(results: Sequence[IndexBenchmarkResult]) -> str:
    lines = [
        "| Index | Build (ms) | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Recall@K | Memory (KB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.build_ms:.2f} | {r.p50_ms:.3f} | {r.p95_ms:.3f} | {r.p99_ms:.3f} | "
            f"{r.qps:.1f} | {r.recall_at_k * 100:.1f}% | {r.memory_estimate_bytes / 1024.0:.1f} |"
        )
    return "\n".join(lines)


def benchmark_results_to_json(results: Sequence[IndexBenchmarkResult]) -> list[dict[str, Any]]:
    return [asdict(r) for r in results]
