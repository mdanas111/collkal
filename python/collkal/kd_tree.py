"""Exact KD-Tree spatial index for kNN and radius queries in Collkal."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class _KDNode:
    point_id: str
    vector: list[float]
    axis: int
    left: "_KDNode | None" = None
    right: "_KDNode | None" = None


class KDTree:
    """Balanced median-split KD-Tree supporting exact kNN and radius search."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self._root: _KDNode | None = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def build(self, items: Sequence[tuple[str, Sequence[float]]]) -> None:
        records = [(str(pid), [float(x) for x in vec]) for pid, vec in items]
        for pid, vec in records:
            if len(vec) != self.dimension:
                raise ValueError(f"Point '{pid}' has dimension {len(vec)}, expected {self.dimension}")
        self._size = len(records)
        self._root = self._build_recursive(records, depth=0)

    def _build_recursive(self, records: list[tuple[str, list[float]]], depth: int) -> _KDNode | None:
        if not records:
            return None
        axis = depth % self.dimension
        records.sort(key=lambda item: item[1][axis])
        mid = len(records) // 2
        pid, vec = records[mid]
        return _KDNode(
            point_id=pid,
            vector=vec,
            axis=axis,
            left=self._build_recursive(records[:mid], depth + 1),
            right=self._build_recursive(records[mid + 1:], depth + 1),
        )

    @staticmethod
    def _l2_sq(a: Sequence[float], b: Sequence[float]) -> float:
        return sum((x - y) * (x - y) for x, y in zip(a, b))

    def search_knn(self, query: Sequence[float], k: int = 5) -> list[tuple[str, float]]:
        if self._root is None or k <= 0:
            return []
        q = [float(x) for x in query]
        heap: list[tuple[float, str]] = []

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            dist_sq = self._l2_sq(q, node.vector)
            if len(heap) < k:
                heapq.heappush(heap, (-dist_sq, node.point_id))
            elif dist_sq < -heap[0][0]:
                heapq.heapreplace(heap, (-dist_sq, node.point_id))

            diff = q[node.axis] - node.vector[node.axis]
            near, far = (node.left, node.right) if diff <= 0.0 else (node.right, node.left)
            visit(near)
            if len(heap) < k or (diff * diff) <= -heap[0][0]:
                visit(far)

        visit(self._root)
        results = [(pid, math.sqrt(max(0.0, -neg_d))) for neg_d, pid in heap]
        results.sort(key=lambda item: (item[1], item[0]))
        return results

    def search_radius(self, query: Sequence[float], radius: float) -> list[tuple[str, float]]:
        if self._root is None or radius < 0.0:
            return []
        q = [float(x) for x in query]
        rad_sq = radius * radius
        found: list[tuple[float, str]] = []

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            dist_sq = self._l2_sq(q, node.vector)
            if dist_sq <= rad_sq:
                found.append((math.sqrt(dist_sq), node.point_id))
            diff = q[node.axis] - node.vector[node.axis]
            near, far = (node.left, node.right) if diff <= 0.0 else (node.right, node.left)
            visit(near)
            if (diff * diff) <= rad_sq:
                visit(far)

        visit(self._root)
        found.sort(key=lambda item: (item[0], item[1]))
        return found

    def height(self) -> int:
        def _h(node: _KDNode | None) -> int:
            if node is None:
                return 0
            return 1 + max(_h(node.left), _h(node.right))
        return _h(self._root)
