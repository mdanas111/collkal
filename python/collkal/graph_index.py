"""Vamana/DiskANN-inspired single-layer greedy graph index with alpha pruning.

Uses a medoid entry point, greedy beam search, and DiskANN's RobustPrune
alpha-diversification rule to keep graph degree bounded while preserving
navigability across distant clusters.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Sequence


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _cosine_dist(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return 1.0 - max(-1.0, min(1.0, dot / (na * nb)))


@dataclass(frozen=True)
class VamanaStats:
    """Topology summary of a built Vamana graph."""

    num_nodes: int
    medoid_id: str | None
    total_edges: int
    min_degree: int
    max_degree: int
    avg_degree: float


class VamanaGraphIndex:
    """Single-layer navigable small-world graph built with RobustPrune."""

    def __init__(
        self,
        dimension: int,
        *,
        max_degree: int = 16,
        search_list_size: int = 32,
        alpha: float = 1.2,
        metric: str = "l2",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if max_degree <= 0 or search_list_size <= 0:
            raise ValueError("max_degree and search_list_size must be positive")
        if alpha < 1.0:
            raise ValueError("alpha must be >= 1.0")
        if metric not in ("l2", "cosine"):
            raise ValueError("metric must be 'l2' or 'cosine'")
        self._dimension = dimension
        self._max_degree = max_degree
        self._l_build = search_list_size
        self._alpha = alpha
        self._dist_fn = _euclidean if metric == "l2" else _cosine_dist
        self._vectors: dict[str, list[float]] = {}
        self._adj: dict[str, list[str]] = {}
        self._medoid: str | None = None

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def medoid_id(self) -> str | None:
        return self._medoid

    def neighbors(self, node_id: str) -> tuple[str, ...]:
        return tuple(self._adj.get(node_id, ()))

    def _select_medoid(self) -> str | None:
        if not self._vectors:
            return None
        ids = sorted(self._vectors)
        dim = self._dimension
        centroid = [0.0] * dim
        for doc_id in ids:
            vec = self._vectors[doc_id]
            for d in range(dim):
                centroid[d] += vec[d]
        inv = 1.0 / len(ids)
        centroid = [v * inv for v in centroid]
        return min(ids, key=lambda doc_id: self._dist_fn(self._vectors[doc_id], centroid))

    def _greedy_search(
        self,
        start_id: str,
        query: Sequence[float],
        l_size: int,
    ) -> tuple[list[tuple[float, str]], list[str]]:
        visited: set[str] = {start_id}
        start_dist = self._dist_fn(query, self._vectors[start_id])
        frontier: list[tuple[float, str]] = [(start_dist, start_id)]
        beam: list[tuple[float, str]] = [(start_dist, start_id)]
        trace: list[str] = []

        while frontier:
            cur_dist, cur_id = heapq.heappop(frontier)
            if len(beam) >= l_size and cur_dist > beam[-1][0]:
                break
            trace.append(cur_id)
            for nbr in self._adj.get(cur_id, ()):
                if nbr in visited or nbr not in self._vectors:
                    continue
                visited.add(nbr)
                d = self._dist_fn(query, self._vectors[nbr])
                heapq.heappush(frontier, (d, nbr))
                beam.append((d, nbr))
            beam.sort(key=lambda pair: (pair[0], pair[1]))
            if len(beam) > l_size:
                del beam[l_size:]
        return beam, trace

    def _robust_prune(self, node_id: str, candidate_ids: Sequence[str], alpha: float) -> list[str]:
        node_vec = self._vectors[node_id]
        pool_set = {cid for cid in candidate_ids if cid != node_id and cid in self._vectors}
        ranked = sorted(
            ((self._dist_fn(node_vec, self._vectors[cid]), cid) for cid in pool_set),
            key=lambda pair: (pair[0], pair[1]),
        )
        selected: list[str] = []
        while ranked and len(selected) < self._max_degree:
            best_dist, best_id = ranked.pop(0)
            selected.append(best_id)
            best_vec = self._vectors[best_id]
            next_ranked: list[tuple[float, str]] = []
            for cand_dist, cand_id in ranked:
                between = self._dist_fn(best_vec, self._vectors[cand_id])
                if alpha * between > cand_dist:
                    next_ranked.append((cand_dist, cand_id))
            ranked = next_ranked
        return selected

    def build(self, items: Sequence[tuple[str, Sequence[float]]]) -> VamanaStats:
        """Build the Vamana graph from a sequence of ``(id, vector)`` pairs."""
        self._vectors.clear()
        self._adj.clear()
        for doc_id, vec in items:
            if len(vec) != self._dimension:
                raise ValueError(f"Expected dimension {self._dimension}, got {len(vec)}")
            self._vectors[doc_id] = [float(x) for x in vec]
        if not self._vectors:
            self._medoid = None
            return self.stats()

        ids = sorted(self._vectors)
        self._medoid = self._select_medoid()
        for doc_id in ids:
            # Seed with deterministic ring neighbors so every node is connected initially
            pos = ids.index(doc_id)
            seeds: list[str] = []
            for step in range(1, min(len(ids), self._max_degree + 1)):
                seeds.append(ids[(pos + step) % len(ids)])
            self._adj[doc_id] = seeds

        for alpha in (1.0, self._alpha):
            for doc_id in ids:
                assert self._medoid is not None
                _beam, visited = self._greedy_search(self._medoid, self._vectors[doc_id], self._l_build)
                combined = list(visited) + list(self._adj[doc_id])
                pruned = self._robust_prune(doc_id, combined, alpha)
                self._adj[doc_id] = pruned
                for nbr in pruned:
                    nbr_list = self._adj[nbr]
                    if doc_id not in nbr_list:
                        if len(nbr_list) < self._max_degree:
                            nbr_list.append(doc_id)
                        else:
                            self._adj[nbr] = self._robust_prune(nbr, [*nbr_list, doc_id], alpha)
        return self.stats()

    def search(
        self,
        query: Sequence[float],
        top_k: int = 10,
        *,
        ef_search: int | None = None,
    ) -> list[tuple[str, float]]:
        """Run greedy beam search starting at the graph medoid."""
        if len(query) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(query)}")
        if top_k <= 0 or not self._vectors or self._medoid is None:
            return []
        l_size = max(top_k, ef_search or self._l_build)
        beam, _ = self._greedy_search(self._medoid, [float(x) for x in query], l_size)
        return [(doc_id, dist) for dist, doc_id in beam[:top_k]]

    def stats(self) -> VamanaStats:
        if not self._vectors:
            return VamanaStats(0, None, 0, 0, 0, 0.0)
        degrees = [len(self._adj.get(doc_id, ())) for doc_id in self._vectors]
        total_edges = sum(degrees)
        return VamanaStats(
            num_nodes=len(self._vectors),
            medoid_id=self._medoid,
            total_edges=total_edges,
            min_degree=min(degrees),
            max_degree=max(degrees),
            avg_degree=total_edges / len(self._vectors),
        )
