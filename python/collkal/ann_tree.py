"""Random Projection Forest (Annoy-style) approximate nearest neighbor index."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .engine import _compute_distance


@dataclass
class _RPTreeNode:
    is_leaf: bool
    normal: list[float] | None = None
    offset: float = 0.0
    left: "_RPTreeNode | None" = None
    right: "_RPTreeNode | None" = None
    items: list[str] | None = None


class RandomProjectionForest:
    """Multi-tree random hyperplane partition forest for approximate kNN search."""

    def __init__(
        self,
        dimension: int,
        metric: str = "cosine",
        *,
        num_trees: int = 8,
        max_leaf_size: int = 12,
        seed: int = 42,
    ) -> None:
        if dimension <= 0 or num_trees <= 0 or max_leaf_size <= 0:
            raise ValueError("dimension, num_trees, and max_leaf_size must be positive")
        self.dimension = dimension
        self.metric = metric
        self.num_trees = num_trees
        self.max_leaf_size = max_leaf_size
        self.seed = seed
        self._vectors: dict[str, list[float]] = {}
        self._trees: list[_RPTreeNode] = []
        self._built = False

    def __len__(self) -> int:
        return len(self._vectors)

    def add(self, point_id: str, vector: Sequence[float]) -> None:
        if len(vector) != self.dimension:
            raise ValueError(f"Expected vector of length {self.dimension}, got {len(vector)}")
        self._vectors[point_id] = [float(x) for x in vector]
        self._built = False

    def remove(self, point_id: str) -> bool:
        removed = self._vectors.pop(point_id, None) is not None
        if removed:
            self._built = False
        return removed

    def _random_hyperplane(self, ids: list[str], rng: random.Random) -> tuple[list[float], float]:
        if len(ids) >= 2:
            a_id, b_id = rng.sample(ids, 2)
            va, vb = self._vectors[a_id], self._vectors[b_id]
            normal = [xa - xb for xa, xb in zip(va, vb)]
            norm = math.sqrt(sum(x * x for x in normal))
            if norm > 1e-12:
                normal = [x / norm for x in normal]
                midpoint = [0.5 * (xa + xb) for xa, xb in zip(va, vb)]
                offset = sum(n * m for n, m in zip(normal, midpoint))
                return normal, offset
        normal = [rng.gauss(0.0, 1.0) for _ in range(self.dimension)]
        norm = math.sqrt(sum(x * x for x in normal)) or 1.0
        normal = [x / norm for x in normal]
        projections = [sum(n * x for n, x in zip(normal, self._vectors[pid])) for pid in ids]
        projections.sort()
        return normal, projections[len(projections) // 2]

    def _build_node(self, ids: list[str], rng: random.Random, depth: int) -> _RPTreeNode:
        if len(ids) <= self.max_leaf_size or depth >= 20:
            return _RPTreeNode(is_leaf=True, items=list(ids))
        normal, offset = self._random_hyperplane(ids, rng)
        left_ids: list[str] = []
        right_ids: list[str] = []
        for pid in ids:
            vec = self._vectors[pid]
            side = sum(n * x for n, x in zip(normal, vec)) - offset
            if side <= 0.0:
                left_ids.append(pid)
            else:
                right_ids.append(pid)
        if not left_ids or not right_ids:
            mid = len(ids) // 2
            left_ids, right_ids = ids[:mid], ids[mid:]
        return _RPTreeNode(
            is_leaf=False,
            normal=normal,
            offset=offset,
            left=self._build_node(left_ids, rng, depth + 1),
            right=self._build_node(right_ids, rng, depth + 1),
        )

    def build(self) -> None:
        all_ids = list(self._vectors.keys())
        self._trees = []
        if not all_ids:
            self._built = True
            return
        for t in range(self.num_trees):
            rng = random.Random(self.seed + t * 997)
            shuffled = list(all_ids)
            rng.shuffle(shuffled)
            self._trees.append(self._build_node(shuffled, rng, 0))
        self._built = True

    def _collect_candidates(self, query: Sequence[float], max_leaves: int) -> set[str]:
        candidates: set[str] = set()
        for root in self._trees:
            stack: list[tuple[float, _RPTreeNode]] = [(0.0, root)]
            leaves_visited = 0
            while stack and leaves_visited < max_leaves:
                stack.sort(key=lambda item: item[0])
                _, node = stack.pop(0)
                if node.is_leaf:
                    leaves_visited += 1
                    if node.items:
                        candidates.update(node.items)
                    continue
                if node.normal is None or node.left is None or node.right is None:
                    continue
                margin = sum(n * float(q) for n, q in zip(node.normal, query)) - node.offset
                near, far = (node.left, node.right) if margin <= 0.0 else (node.right, node.left)
                stack.append((0.0, near))
                stack.append((abs(margin), far))
        return candidates

    def search(
        self,
        query: Sequence[float],
        *,
        k: int = 10,
        search_k: int | None = None,
        predicate: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        if not self._built:
            self.build()
        if not self._vectors or k <= 0:
            return []
        leaves = max(2, (search_k or k * 4) // max(1, self.num_trees))
        cand_ids = self._collect_candidates(query, max_leaves=leaves)
        qlist = [float(x) for x in query]
        scored: list[tuple[float, str]] = []
        for pid in cand_ids:
            if predicate is not None and not predicate(pid):
                continue
            scored.append((_compute_distance(qlist, self._vectors[pid], self.metric), pid))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [(pid, d) for d, pid in scored[:k]]

    def stats(self) -> dict[str, Any]:
        return {
            "built": self._built,
            "vectors": len(self._vectors),
            "trees": len(self._trees),
            "maxLeafSize": self.max_leaf_size,
            "metric": self.metric,
        }
