"""Consistent hashing ring, replica placement, and scatter-gather merging.

Provides deterministic shard routing with virtual nodes, minimal key churn
on membership changes, rebalancing plans, and fan-out top-K result merging.
"""

from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")


def _ring_hash(key: str) -> int:
    """Stable 64-bit hash derived from BLAKE2b."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


@dataclass(frozen=True)
class ShardPlacement:
    """Primary and replica shard assignment for a routing key."""

    key: str
    token: int
    primary: str
    replicas: tuple[str, ...]


@dataclass(frozen=True)
class RebalancePlan:
    """Summary of key migrations between two shard topologies."""

    total_keys: int
    moved_keys: int
    churn_ratio: float
    migrations: dict[tuple[str, str], int]


class HashRing:
    """Consistent hashing ring with configurable virtual nodes per shard."""

    def __init__(
        self,
        nodes: Iterable[str] = (),
        vnodes_per_node: int = 64,
    ) -> None:
        if vnodes_per_node <= 0:
            raise ValueError("vnodes_per_node must be positive")
        self._vnodes_per_node = vnodes_per_node
        self._nodes: set[str] = set()
        self._tokens: list[int] = []
        self._owners: list[str] = []
        for node in nodes:
            self.add_node(node)

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(self._nodes))

    def __len__(self) -> int:
        return len(self._nodes)

    def add_node(self, node_id: str) -> None:
        """Add a shard node and its virtual tokens to the ring."""
        if node_id in self._nodes:
            return
        self._nodes.add(node_id)
        for idx in range(self._vnodes_per_node):
            token = _ring_hash(f"{node_id}#{idx}")
            pos = bisect.bisect_left(self._tokens, token)
            self._tokens.insert(pos, token)
            self._owners.insert(pos, node_id)

    def remove_node(self, node_id: str) -> None:
        """Remove a shard node and all of its virtual tokens."""
        if node_id not in self._nodes:
            return
        self._nodes.remove(node_id)
        kept_tokens: list[int] = []
        kept_owners: list[str] = []
        for tok, owner in zip(self._tokens, self._owners):
            if owner != node_id:
                kept_tokens.append(tok)
                kept_owners.append(owner)
        self._tokens = kept_tokens
        self._owners = kept_owners

    def locate(self, key: str, replication_factor: int = 1) -> ShardPlacement:
        """Assign a key to a primary shard and ``replication_factor - 1`` replicas."""
        if not self._nodes:
            raise RuntimeError("HashRing has no active shard nodes")
        if replication_factor <= 0:
            raise ValueError("replication_factor must be positive")
        target_count = min(replication_factor, len(self._nodes))
        token = _ring_hash(key)
        pos = bisect.bisect_left(self._tokens, token)
        chosen: list[str] = []
        seen: set[str] = set()
        total = len(self._tokens)
        offset = 0
        while len(chosen) < target_count and offset < total:
            owner = self._owners[(pos + offset) % total]
            if owner not in seen:
                seen.add(owner)
                chosen.append(owner)
            offset += 1
        return ShardPlacement(
            key=key,
            token=token,
            primary=chosen[0],
            replicas=tuple(chosen[1:]),
        )

    def route_batch(self, keys: Sequence[str]) -> dict[str, list[str]]:
        """Group keys by their assigned primary shard."""
        buckets: dict[str, list[str]] = {node: [] for node in self._nodes}
        for key in keys:
            placement = self.locate(key, replication_factor=1)
            buckets[placement.primary].append(key)
        return buckets

    def distribution_stats(self, sample_keys: Sequence[str]) -> dict[str, object]:
        """Measure key balance across shards for a representative key sample."""
        if not self._nodes:
            return {"nodes": 0, "keys": 0, "imbalance_ratio": 0.0, "counts": {}}
        buckets = self.route_batch(sample_keys)
        counts = {node: len(keys) for node, keys in sorted(buckets.items())}
        vals = list(counts.values())
        avg = sum(vals) / len(vals) if vals else 0.0
        imbalance = (max(vals) / avg) if avg > 0.0 else 0.0
        return {
            "nodes": len(self._nodes),
            "keys": len(sample_keys),
            "min": min(vals) if vals else 0,
            "max": max(vals) if vals else 0,
            "mean": round(avg, 2),
            "imbalance_ratio": round(imbalance, 4),
            "counts": counts,
        }


def plan_rebalance(
    old_ring: HashRing,
    new_ring: HashRing,
    keys: Sequence[str],
) -> RebalancePlan:
    """Compute which shard pairs will exchange keys after a topology change."""
    migrations: dict[tuple[str, str], int] = {}
    moved = 0
    for key in keys:
        src = old_ring.locate(key).primary
        dst = new_ring.locate(key).primary
        if src != dst:
            moved += 1
            pair = (src, dst)
            migrations[pair] = migrations.get(pair, 0) + 1
    churn = moved / len(keys) if keys else 0.0
    return RebalancePlan(
        total_keys=len(keys),
        moved_keys=moved,
        churn_ratio=churn,
        migrations=migrations,
    )


def merge_ranked_shards(
    shard_results: Sequence[Sequence[T]],
    *,
    key_fn: Callable[[T], str],
    score_fn: Callable[[T], float],
    top_k: int,
    descending: bool = True,
) -> list[T]:
    """Merge sorted/unsorted results from multiple shards into a global top-K.

    Deduplicates replicated records by keeping the best score per item id.
    """
    if top_k <= 0:
        return []
    best_by_id: dict[str, tuple[float, T]] = {}
    for results in shard_results:
        for item in results:
            item_id = key_fn(item)
            score = float(score_fn(item))
            prev = best_by_id.get(item_id)
            if prev is None:
                best_by_id[item_id] = (score, item)
            else:
                if (descending and score > prev[0]) or (not descending and score < prev[0]):
                    best_by_id[item_id] = (score, item)
    ordered = sorted(best_by_id.values(), key=lambda pair: pair[0], reverse=descending)
    return [item for _, item in ordered[:top_k]]


class ShardedRouter:
    """High-level coordinator routing documents and scatter-gather queries."""

    def __init__(
        self,
        shards: Sequence[str],
        *,
        vnodes_per_node: int = 64,
        replication_factor: int = 1,
    ) -> None:
        self._ring = HashRing(shards, vnodes_per_node=vnodes_per_node)
        self._replication_factor = max(1, replication_factor)

    @property
    def ring(self) -> HashRing:
        return self._ring

    def write_targets(self, doc_id: str) -> tuple[str, ...]:
        """Return primary followed by replica shard IDs for a document write."""
        p = self._ring.locate(doc_id, replication_factor=self._replication_factor)
        return (p.primary, *p.replicas)

    def read_shards(self, shard_subset: Sequence[str] | None = None) -> tuple[str, ...]:
        """Return target shards for a scatter-gather vector query."""
        if shard_subset is not None:
            active = set(self._ring.nodes)
            return tuple(s for s in shard_subset if s in active)
        return self._ring.nodes

    def scatter_gather(
        self,
        query_fn: Callable[[str], Sequence[T]],
        *,
        key_fn: Callable[[T], str],
        score_fn: Callable[[T], float],
        top_k: int,
        descending: bool = True,
    ) -> list[T]:
        """Execute ``query_fn(shard_id)`` across every shard and merge results."""
        per_shard = [query_fn(shard) for shard in self.read_shards()]
        return merge_ranked_shards(
            per_shard,
            key_fn=key_fn,
            score_fn=score_fn,
            top_k=top_k,
            descending=descending,
        )
