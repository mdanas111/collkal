"""HNSW graph diagnostics, connectivity analysis, and parameter tuning helpers.

Works on generic adjacency lists (layer -> node_id -> neighbor_ids) so it can
inspect both Collkal's Python HNSW index and snapshots exported by the C++20
or workbench graph visualizer.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class LayerStats:
    """Topology metrics for a single HNSW graph layer."""

    layer: int
    node_count: int
    directed_edges: int
    min_degree: int
    max_degree: int
    avg_degree: float
    isolated_nodes: int
    connected_components: int
    largest_component_ratio: float
    avg_clustering_coefficient: float


@dataclass(frozen=True)
class HnswParameterPlan:
    """Recommended HNSW build and search hyperparameters."""

    m: int
    ef_construction: int
    ef_search: int
    estimated_memory_mb: float
    expected_levels: int
    rationale: str


def build_undirected_adjacency(adj: Mapping[str, Sequence[str]]) -> dict[str, set[str]]:
    """Symmetrize a directed adjacency map into an undirected graph."""
    graph: dict[str, set[str]] = {node: set() for node in adj}
    for src, neighbors in adj.items():
        graph.setdefault(src, set())
        for dst in neighbors:
            if dst == src:
                continue
            graph[src].add(dst)
            graph.setdefault(dst, set()).add(src)
    return graph


def connected_components(adj: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """Compute undirected connected components via BFS."""
    graph = build_undirected_adjacency(adj)
    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(graph):
        if node in visited:
            continue
        comp: list[str] = []
        queue: deque[str] = deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in graph[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(sorted(comp))
    components.sort(key=lambda c: (-len(c), c[0]))
    return components


def shortest_path_bfs(adj: Mapping[str, Sequence[str]], start: str, goal: str) -> list[str]:
    """Find a shortest hop path between ``start`` and ``goal`` using BFS."""
    if start == goal:
        return [start] if start in adj else []
    if start not in adj:
        return []
    visited: set[str] = {start}
    parent: dict[str, str] = {}
    queue: deque[str] = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt in visited:
                continue
            visited.add(nxt)
            parent[nxt] = cur
            if nxt == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return []


def degree_histogram(adj: Mapping[str, Sequence[str]]) -> dict[int, int]:
    """Map out-degree to count of nodes having that degree."""
    hist: dict[int, int] = {}
    for neighbors in adj.values():
        deg = len(neighbors)
        hist[deg] = hist.get(deg, 0) + 1
    return dict(sorted(hist.items()))


def clustering_coefficient(adj: Mapping[str, Sequence[str]]) -> float:
    """Average local clustering coefficient over the undirected graph."""
    graph = build_undirected_adjacency(adj)
    if not graph:
        return 0.0
    total = 0.0
    eligible = 0
    for _node, nbrs in graph.items():
        k = len(nbrs)
        if k < 2:
            continue
        nbr_list = list(nbrs)
        links = 0
        for i in range(k):
            ni = graph.get(nbr_list[i], set())
            for j in range(i + 1, k):
                if nbr_list[j] in ni:
                    links += 1
        total += (2.0 * links) / (k * (k - 1))
        eligible += 1
    return total / eligible if eligible else 0.0


def analyze_layer(layer: int, adj: Mapping[str, Sequence[str]]) -> LayerStats:
    """Compute comprehensive health and topology metrics for one layer."""
    node_count = len(adj)
    if node_count == 0:
        return LayerStats(
            layer=layer,
            node_count=0,
            directed_edges=0,
            min_degree=0,
            max_degree=0,
            avg_degree=0.0,
            isolated_nodes=0,
            connected_components=0,
            largest_component_ratio=0.0,
            avg_clustering_coefficient=0.0,
        )
    degrees = [len(nbrs) for nbrs in adj.values()]
    directed_edges = sum(degrees)
    isolated = sum(1 for d in degrees if d == 0)
    comps = connected_components(adj)
    largest_ratio = len(comps[0]) / node_count if comps else 0.0
    return LayerStats(
        layer=layer,
        node_count=node_count,
        directed_edges=directed_edges,
        min_degree=min(degrees),
        max_degree=max(degrees),
        avg_degree=directed_edges / node_count,
        isolated_nodes=isolated,
        connected_components=len(comps),
        largest_component_ratio=largest_ratio,
        avg_clustering_coefficient=clustering_coefficient(adj),
    )


def analyze_graph_layers(layers: Mapping[int, Mapping[str, Sequence[str]]]) -> list[LayerStats]:
    """Analyze every HNSW layer sorted from base layer 0 upward."""
    return [analyze_layer(lvl, layers[lvl]) for lvl in sorted(layers)]


def estimate_reachable_ratio(adj: Mapping[str, Sequence[str]], entry_node: str) -> float:
    """Fraction of nodes reachable from ``entry_node`` by following out-edges."""
    if not adj or entry_node not in adj:
        return 0.0
    visited: set[str] = {entry_node}
    queue: deque[str] = deque([entry_node])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited and nxt in adj:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) / len(adj)


def recommend_hnsw_params(
    num_vectors: int,
    dimension: int,
    *,
    target_recall: float = 0.95,
    memory_budget_mb: float | None = None,
) -> HnswParameterPlan:
    """Recommend balanced HNSW parameters for a dataset scale and recall goal."""
    if num_vectors < 0:
        raise ValueError("num_vectors must be non-negative")
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if target_recall >= 0.98:
        m = 32
        ef_c = 256
        ef_s = 160
        rationale = "High-recall profile favors denser links (M=32) and wider beams."
    elif target_recall >= 0.92:
        m = 16
        ef_c = 160
        ef_s = 96
        rationale = "Balanced profile offering strong recall and compact memory."
    else:
        m = 12
        ef_c = 100
        ef_s = 48
        rationale = "Throughput-first profile minimizing graph build and RAM overhead."

    vec_bytes = num_vectors * dimension * 4
    link_bytes = num_vectors * m * 2 * 8  # avg bidirectional uint64 links across layers
    est_mb = (vec_bytes + link_bytes) / (1024.0 * 1024.0)

    if memory_budget_mb is not None and est_mb > memory_budget_mb and m > 8:
        m = 8
        link_bytes = num_vectors * m * 2 * 8
        est_mb = (vec_bytes + link_bytes) / (1024.0 * 1024.0)
        rationale += " Reduced M=8 to fit memory budget."

    levels = max(1, int(math.ceil(math.log(max(num_vectors, 2)) / math.log(max(m, 2)))))
    return HnswParameterPlan(
        m=m,
        ef_construction=ef_c,
        ef_search=ef_s,
        estimated_memory_mb=round(est_mb, 3),
        expected_levels=levels,
        rationale=rationale,
    )
