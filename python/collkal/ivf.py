"""Pure-Python Inverted File Index (IVFFlat) for Collkal.

Clusters vectors with k-means++ into `nlist` Voronoi cells, then probes the
closest `nprobe` centroids at query time to trade recall for speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .engine import _compute_distance
from .quantization import _kmeans_pp


@dataclass
class IVFStats:
    trained: bool
    nlist: int
    nprobe: int
    total_vectors: int
    non_empty_lists: int
    min_list_size: int
    max_list_size: int
    avg_list_size: float
    imbalance_factor: float


class IVFFlatIndex:
    """In-memory Inverted File (IVFFlat) approximate vector index."""

    def __init__(
        self,
        dimension: int,
        metric: str = "cosine",
        *,
        nlist: int = 16,
        nprobe: int = 4,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if nlist <= 0:
            raise ValueError("nlist must be positive")
        self.dimension = dimension
        self.metric = metric
        self.nlist = nlist
        self.nprobe = max(1, min(nprobe, nlist))
        self.centroids: list[list[float]] = []
        self._lists: list[list[tuple[str, list[float]]]] = []
        self._id_to_list: dict[str, int] = {}
        self.trained = False

    def __len__(self) -> int:
        return len(self._id_to_list)

    def clear(self) -> None:
        self._lists = [[] for _ in self.centroids]
        self._id_to_list.clear()

    def _dist(self, a: Sequence[float], b: Sequence[float]) -> float:
        return _compute_distance(list(a), list(b), self.metric)

    def train(
        self,
        vectors: Sequence[Sequence[float]],
        *,
        max_iters: int = 18,
        seed: int = 42,
    ) -> "IVFFlatIndex":
        if not vectors:
            raise ValueError("Cannot train IVFFlat on empty vector list")
        float_vecs = [list(map(float, v)) for v in vectors]
        k = min(self.nlist, len(float_vecs))
        self.centroids = _kmeans_pp(float_vecs, k, max_iters=max_iters, seed=seed)
        self.nlist = len(self.centroids)
        self.nprobe = max(1, min(self.nprobe, self.nlist))
        self._lists = [[] for _ in range(self.nlist)]
        self._id_to_list.clear()
        self.trained = True
        return self

    def _nearest_centroid(self, vector: Sequence[float]) -> int:
        best_idx = 0
        best_dist = float("inf")
        for idx, centroid in enumerate(self.centroids):
            d = self._dist(vector, centroid)
            if d < best_dist:
                best_dist = d
                best_idx = idx
        return best_idx

    def _probe_centroids(self, query: Sequence[float], nprobe: int) -> list[int]:
        scored = [(self._dist(query, c), idx) for idx, c in enumerate(self.centroids)]
        scored.sort(key=lambda item: (item[0], item[1]))
        return [idx for _, idx in scored[:nprobe]]

    def upsert(self, point_id: str, vector: Sequence[float]) -> int:
        if not self.trained:
            raise RuntimeError("IVFFlatIndex must be trained before upsert()")
        if len(vector) != self.dimension:
            raise ValueError(f"Expected vector dimension {self.dimension}, got {len(vector)}")
        if point_id in self._id_to_list:
            self.remove(point_id)
        vec = list(map(float, vector))
        list_id = self._nearest_centroid(vec)
        self._lists[list_id].append((point_id, vec))
        self._id_to_list[point_id] = list_id
        return list_id

    def remove(self, point_id: str) -> bool:
        list_id = self._id_to_list.pop(point_id, None)
        if list_id is None:
            return False
        bucket = self._lists[list_id]
        self._lists[list_id] = [(pid, vec) for pid, vec in bucket if pid != point_id]
        return True

    def search(
        self,
        query: Sequence[float],
        *,
        k: int = 10,
        nprobe: int | None = None,
        predicate: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        if not self.trained or not self._id_to_list or k <= 0:
            return []
        probes = max(1, min(self.nlist, nprobe if nprobe is not None else self.nprobe))
        probe_ids = self._probe_centroids(query, probes)
        candidates: list[tuple[float, str]] = []
        for cid in probe_ids:
            for pid, vec in self._lists[cid]:
                if predicate is not None and not predicate(pid):
                    continue
                candidates.append((self._dist(query, vec), pid))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [(pid, d) for d, pid in candidates[:k]]

    def rebalance(self, *, max_iters: int = 12, seed: int = 42) -> IVFStats:
        """Retrain centroids on all currently indexed vectors and reassign them."""
        items: list[tuple[str, list[float]]] = []
        for bucket in self._lists:
            items.extend(bucket)
        if not items:
            return self.stats()
        self.train([vec for _, vec in items], max_iters=max_iters, seed=seed)
        for pid, vec in items:
            self.upsert(pid, vec)
        return self.stats()

    def stats(self) -> IVFStats:
        sizes = [len(b) for b in self._lists]
        total = sum(sizes)
        non_empty = sum(1 for s in sizes if s > 0)
        min_sz = min(sizes) if sizes else 0
        max_sz = max(sizes) if sizes else 0
        avg_sz = total / len(sizes) if sizes else 0.0
        # Standard imbalance factor: sum(n_i^2) / (total^2 / nlist)
        if total > 0 and sizes:
            sum_sq = sum(s * s for s in sizes)
            imbalance = (len(sizes) * sum_sq) / (total * total)
        else:
            imbalance = 0.0
        return IVFStats(
            trained=self.trained,
            nlist=self.nlist,
            nprobe=self.nprobe,
            total_vectors=total,
            non_empty_lists=non_empty,
            min_list_size=min_sz,
            max_list_size=max_sz,
            avg_list_size=round(avg_sz, 3),
            imbalance_factor=round(imbalance, 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "metric": self.metric,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "trained": self.trained,
            "centroids": self.centroids,
            "lists": [
                [{"id": pid, "vector": vec} for pid, vec in bucket]
                for bucket in self._lists
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IVFFlatIndex":
        idx = cls(
            dimension=int(data["dimension"]),
            metric=str(data.get("metric", "cosine")),
            nlist=max(1, int(data.get("nlist", 1))),
            nprobe=max(1, int(data.get("nprobe", 1))),
        )
        idx.trained = bool(data.get("trained", False))
        idx.centroids = [[float(x) for x in c] for c in data.get("centroids", [])]
        idx._lists = []
        idx._id_to_list = {}
        for cid, bucket in enumerate(data.get("lists", [])):
            parsed: list[tuple[str, list[float]]] = []
            for entry in bucket:
                pid = str(entry["id"])
                vec = [float(x) for x in entry["vector"]]
                parsed.append((pid, vec))
                idx._id_to_list[pid] = cid
            idx._lists.append(parsed)
        return idx


def recommend_nlist(num_vectors: int) -> int:
    """Heuristic returning a balanced IVF cell count for dataset size N."""
    if num_vectors <= 64:
        return max(1, min(4, num_vectors))
    return max(4, min(4096, int(round(math.sqrt(num_vectors)))))
