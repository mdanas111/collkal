"""Pure-Python HNSW approximate nearest neighbor index for Collkal.

Supports multi-layer navigable small world graph insertion, soft deletion,
beam search with optional metadata predicate, layer statistics, and JSON
snapshot serialization for graph visualization or persistence.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .engine import _compute_distance


@dataclass
class _HNSWNode:
    id: str
    vector: list[float]
    level: int
    deleted: bool = False
    neighbors: list[list[int]] = field(default_factory=list)


class HNSWIndex:
    """Hierarchical Navigable Small World (HNSW) approximate vector index."""

    def __init__(
        self,
        dimension: int,
        metric: str = "cosine",
        *,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.metric = metric
        self.m = max(2, m)
        self.m_max0 = self.m * 2
        self.ef_construction = max(16, ef_construction)
        self.ef_search = max(8, ef_search)
        self._level_mult = 1.0 / math.log(self.m)
        self._rng = random.Random(seed)
        self._nodes: list[_HNSWNode] = []
        self._id_to_slot: dict[str, int] = {}
        self._entry_point: int | None = None
        self._max_level: int = -1

    def __len__(self) -> int:
        return len(self._id_to_slot)

    def clear(self) -> None:
        self._nodes.clear()
        self._id_to_slot.clear()
        self._entry_point = None
        self._max_level = -1

    def _sample_level(self) -> int:
        r = max(1e-9, self._rng.random())
        return int(-math.log(r) * self._level_mult)

    def _dist(self, a: list[float], b: list[float]) -> float:
        return _compute_distance(a, b, self.metric)

    def _greedy_descend(self, query: list[float], curr: int, curr_dist: float, layer: int) -> tuple[int, float]:
        improved = True
        while improved:
            improved = False
            node = self._nodes[curr]
            if layer >= len(node.neighbors):
                break
            for nb in node.neighbors[layer]:
                d = self._dist(query, self._nodes[nb].vector)
                if d < curr_dist:
                    curr, curr_dist = nb, d
                    improved = True
        return curr, curr_dist

    def _search_layer(self, query: list[float], entry: int, ef: int, layer: int) -> list[tuple[float, int]]:
        visited = {entry}
        entry_dist = self._dist(query, self._nodes[entry].vector)
        candidates: list[tuple[float, int]] = [(entry_dist, entry)]
        results: list[tuple[float, int]] = [(-entry_dist, entry)]

        while candidates:
            c_dist, c_slot = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if len(results) >= ef and c_dist > worst_dist:
                break
            node = self._nodes[c_slot]
            if layer >= len(node.neighbors):
                continue
            for nb in node.neighbors[layer]:
                if nb in visited:
                    continue
                visited.add(nb)
                nb_dist = self._dist(query, self._nodes[nb].vector)
                if len(results) < ef or nb_dist < -results[0][0]:
                    heapq.heappush(candidates, (nb_dist, nb))
                    heapq.heappush(results, (-nb_dist, nb))
                    if len(results) > ef:
                        heapq.heappop(results)

        out = [(-neg_d, slot) for neg_d, slot in results]
        out.sort(key=lambda item: (item[0], item[1]))
        return out

    def _select_neighbors_heuristic(
        self,
        base_vec: list[float],
        candidates: list[tuple[float, int]],
        max_deg: int,
    ) -> list[int]:
        """HNSW Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC) with keepPrunedConnections=True."""
        selected: list[int] = []
        discarded: list[int] = []
        for dist_q, cand in candidates:
            if len(selected) >= max_deg:
                break
            cand_vec = self._nodes[cand].vector
            diverse = True
            for chosen in selected:
                if self._dist(cand_vec, self._nodes[chosen].vector) < dist_q:
                    diverse = False
                    break
            if diverse:
                selected.append(cand)
            else:
                discarded.append(cand)
        if len(selected) < max_deg:
            for cand in discarded:
                selected.append(cand)
                if len(selected) >= max_deg:
                    break
        return selected

    def upsert(self, point_id: str, vector: list[float]) -> None:
        if len(vector) != self.dimension:
            raise ValueError(f"Expected vector of length {self.dimension}, got {len(vector)}")
        prev = self._id_to_slot.pop(point_id, None)
        if prev is not None:
            self._nodes[prev].deleted = True

        level = self._sample_level()
        slot = len(self._nodes)
        node = _HNSWNode(
            id=point_id,
            vector=list(vector),
            level=level,
            deleted=False,
            neighbors=[[] for _ in range(level + 1)],
        )
        self._nodes.append(node)
        self._id_to_slot[point_id] = slot

        if self._entry_point is None:
            self._entry_point = slot
            self._max_level = level
            return

        curr = self._entry_point
        curr_dist = self._dist(vector, self._nodes[curr].vector)
        for lc in range(self._max_level, level, -1):
            curr, curr_dist = self._greedy_descend(vector, curr, curr_dist, lc)

        for lc in range(min(level, self._max_level), -1, -1):
            cands = self._search_layer(vector, curr, self.ef_construction, lc)
            max_deg = self.m_max0 if lc == 0 else self.m
            filtered = [(d, c_slot) for d, c_slot in cands if c_slot != slot]
            selected = self._select_neighbors_heuristic(vector, filtered, max_deg)
            node.neighbors[lc] = list(selected)
            for nb in selected:
                links = self._nodes[nb].neighbors[lc]
                if slot not in links:
                    links.append(slot)
                if len(links) > max_deg:
                    nb_vec = self._nodes[nb].vector
                    nb_cands = sorted(
                        ((self._dist(nb_vec, self._nodes[s].vector), s) for s in links),
                        key=lambda item: (item[0], item[1]),
                    )
                    self._nodes[nb].neighbors[lc] = self._select_neighbors_heuristic(nb_vec, nb_cands, max_deg)
            if cands:
                curr = cands[0][1]

        if level > self._max_level:
            self._entry_point = slot
            self._max_level = level

    def remove(self, point_id: str) -> bool:
        slot = self._id_to_slot.pop(point_id, None)
        if slot is None:
            return False
        self._nodes[slot].deleted = True
        return True

    def search(
        self,
        query: list[float],
        *,
        k: int = 10,
        ef: int | None = None,
        predicate: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        if self._entry_point is None or not self._id_to_slot or k <= 0:
            return []
        curr = self._entry_point
        curr_dist = self._dist(query, self._nodes[curr].vector)
        for lc in range(self._max_level, 0, -1):
            curr, curr_dist = self._greedy_descend(query, curr, curr_dist, lc)

        beam = max(k, ef if ef is not None else self.ef_search)
        if predicate is not None:
            beam = min(len(self._nodes), max(beam * 4, k * 8))
        else:
            beam = min(len(self._nodes), beam)

        cands = self._search_layer(query, curr, beam, 0)
        results: list[tuple[str, float]] = []
        for dist, slot in cands:
            node = self._nodes[slot]
            if node.deleted:
                continue
            if predicate is not None and not predicate(node.id):
                continue
            results.append((node.id, dist))
            if len(results) >= k:
                break

        if predicate is not None and len(results) < k:
            exact: list[tuple[float, str]] = []
            for pid, slot in self._id_to_slot.items():
                if not predicate(pid):
                    continue
                exact.append((self._dist(query, self._nodes[slot].vector), pid))
            exact.sort(key=lambda item: (item[0], item[1]))
            return [(pid, d) for d, pid in exact[:k]]
        return results

    def stats(self) -> dict[str, Any]:
        level_counts: dict[int, int] = {}
        edge_counts: dict[int, int] = {}
        for node in self._nodes:
            if node.deleted:
                continue
            level_counts[node.level] = level_counts.get(node.level, 0) + 1
            for layer, links in enumerate(node.neighbors):
                edge_counts[layer] = edge_counts.get(layer, 0) + len(links)
        return {
            "liveNodes": len(self._id_to_slot),
            "totalSlots": len(self._nodes),
            "deletedSlots": len(self._nodes) - len(self._id_to_slot),
            "maxLevel": self._max_level,
            "m": self.m,
            "efConstruction": self.ef_construction,
            "efSearch": self.ef_search,
            "levelCounts": dict(sorted(level_counts.items())),
            "edgesPerLayer": dict(sorted(edge_counts.items())),
        }

    def export_graph_snapshot(self, max_nodes: int = 120) -> dict[str, Any]:
        live_slots = [slot for slot in self._id_to_slot.values()][:max_nodes]
        allowed = set(live_slots)
        nodes = [
            {
                "id": self._nodes[s].id,
                "level": self._nodes[s].level,
                "isEntry": s == self._entry_point,
                "degree": len(self._nodes[s].neighbors[0]) if self._nodes[s].neighbors else 0,
            }
            for s in live_slots
        ]
        edges: list[dict[str, Any]] = []
        seen: set[tuple[int, int, int]] = set()
        for s in live_slots:
            n = self._nodes[s]
            for layer, links in enumerate(n.neighbors):
                for nb in links:
                    if nb not in allowed:
                        continue
                    key = (min(s, nb), max(s, nb), layer)
                    if key in seen:
                        continue
                    seen.add(key)
                    edges.append({"source": n.id, "target": self._nodes[nb].id, "layer": layer})
        return {
            "index": "hnsw",
            "maxLevel": self._max_level,
            "entryPoint": self._nodes[self._entry_point].id if self._entry_point is not None else None,
            "nodes": nodes,
            "edges": edges,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "metric": self.metric,
            "m": self.m,
            "efConstruction": self.ef_construction,
            "efSearch": self.ef_search,
            "maxLevel": self._max_level,
            "entryPoint": self._entry_point,
            "nodes": [
                {
                    "id": n.id,
                    "vector": n.vector,
                    "level": n.level,
                    "deleted": n.deleted,
                    "neighbors": n.neighbors,
                }
                for n in self._nodes
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HNSWIndex":
        idx = cls(
            dimension=int(data["dimension"]),
            metric=str(data.get("metric", "cosine")),
            m=int(data.get("m", 16)),
            ef_construction=int(data.get("efConstruction", 200)),
            ef_search=int(data.get("efSearch", 64)),
        )
        idx._max_level = int(data.get("maxLevel", -1))
        idx._entry_point = data.get("entryPoint")
        idx._nodes = [
            _HNSWNode(
                id=str(raw["id"]),
                vector=[float(x) for x in raw["vector"]],
                level=int(raw["level"]),
                deleted=bool(raw.get("deleted", False)),
                neighbors=[[int(x) for x in layer] for layer in raw.get("neighbors", [])],
            )
            for raw in data.get("nodes", [])
        ]
        idx._id_to_slot = {n.id: slot for slot, n in enumerate(idx._nodes) if not n.deleted}
        return idx
