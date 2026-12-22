"""Thread-safe exact LRU/TTL cache and approximate semantic query cache.

Reduces repeated vector search latency by memoizing exact filter+query keys
and optionally serving cached results when an incoming query embedding falls
above a configurable cosine similarity threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Generic, Sequence, TypeVar

V = TypeVar("V")


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of cache hit/miss and eviction counters."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    capacity: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


@dataclass
class _LruEntry(Generic[V]):
    value: V
    expires_at: float | None


class LRUTTLCache(Generic[V]):
    """Thread-safe LRU cache with optional per-entry TTL expiration."""

    def __init__(
        self,
        capacity: int = 1024,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, _LruEntry[V]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def get(self, key: str, default: V | None = None) -> V | None:
        """Fetch an entry and promote it to most-recently-used."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return default
            now = self._clock()
            if entry.expires_at is not None and now >= entry.expires_at:
                del self._entries[key]
                self._expirations += 1
                self._misses += 1
                return default
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.value

    def put(self, key: str, value: V, ttl_seconds: float | None = None) -> None:
        """Insert or update a cached value."""
        effective_ttl = self._ttl if ttl_seconds is None else ttl_seconds
        expires_at = (self._clock() + effective_ttl) if effective_ttl is not None else None
        with self._lock:
            if key in self._entries:
                self._entries[key] = _LruEntry(value=value, expires_at=expires_at)
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
                self._evictions += 1
            self._entries[key] = _LruEntry(value=value, expires_at=expires_at)

    def invalidate(self, key: str) -> bool:
        """Remove a specific key; return True if present."""
        with self._lock:
            return self._entries.pop(key, None) is not None

    def invalidate_prefix(self, prefix: str) -> int:
        """Remove all keys starting with ``prefix``; return count removed."""
        with self._lock:
            targets = [k for k in self._entries if k.startswith(prefix)]
            for key in targets:
                del self._entries[key]
            return len(targets)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._entries.clear()

    def prune_expired(self) -> int:
        """Actively purge expired entries and return the number removed."""
        now = self._clock()
        with self._lock:
            expired = [
                k for k, entry in self._entries.items() if entry.expires_at is not None and now >= entry.expires_at
            ]
            for key in expired:
                del self._entries[key]
            self._expirations += len(expired)
            return len(expired)

    def stats(self) -> CacheStats:
        """Return a snapshot of current cache metrics."""
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                capacity=self._capacity,
            )


def make_query_cache_key(
    collection: str,
    query_vector: Sequence[float] | None = None,
    query_text: str | None = None,
    top_k: int = 10,
    where: dict[str, Any] | None = None,
    mode: str = "vector",
) -> str:
    """Build a deterministic SHA-256 cache key for a Collkal search request."""
    canonical = {
        "collection": collection,
        "mode": mode,
        "top_k": top_k,
        "where": where or {},
        "text": query_text or "",
        "vector": [round(float(x), 6) for x in query_vector] if query_vector is not None else None,
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return f"{collection}:{digest[:24]}"


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    inv = 1.0 / norm
    return [float(x) * inv for x in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class _SemanticEntry(Generic[V]):
    key: str
    namespace: str
    unit_vector: list[float]
    value: V
    expires_at: float | None


class SemanticQueryCache(Generic[V]):
    """Cache returning stored answers for semantically close query vectors.

    Entries are partitioned by ``namespace`` (e.g. collection + serialized
    filter) so semantic hits never cross tenant or filter boundaries.
    """

    def __init__(
        self,
        capacity: int = 256,
        similarity_threshold: float = 0.96,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not (-1.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in [-1, 1]")
        self._capacity = capacity
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, _SemanticEntry[V]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def lookup(self, namespace: str, vector: Sequence[float]) -> tuple[V | None, float]:
        """Return ``(value, similarity)`` for the closest entry >= threshold."""
        q = _normalize(vector)
        now = self._clock()
        best_key: str | None = None
        best_sim = -2.0
        with self._lock:
            expired: list[str] = []
            for key, entry in self._entries.items():
                if entry.expires_at is not None and now >= entry.expires_at:
                    expired.append(key)
                    continue
                if entry.namespace != namespace or len(entry.unit_vector) != len(q):
                    continue
                sim = _dot(q, entry.unit_vector)
                if sim > best_sim:
                    best_sim = sim
                    best_key = key
            for key in expired:
                del self._entries[key]
                self._expirations += 1

            if best_key is not None and best_sim >= self._threshold:
                entry = self._entries[best_key]
                self._entries.move_to_end(best_key)
                self._hits += 1
                return entry.value, best_sim
            self._misses += 1
            return None, max(best_sim, -1.0) if best_sim > -2.0 else 0.0

    def store(
        self,
        key: str,
        namespace: str,
        vector: Sequence[float],
        value: V,
        ttl_seconds: float | None = None,
    ) -> None:
        """Insert or update a semantic cache entry."""
        effective_ttl = self._ttl if ttl_seconds is None else ttl_seconds
        expires_at = (self._clock() + effective_ttl) if effective_ttl is not None else None
        unit = _normalize(vector)
        with self._lock:
            if key in self._entries:
                self._entries[key] = _SemanticEntry(key, namespace, unit, value, expires_at)
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
                self._evictions += 1
            self._entries[key] = _SemanticEntry(key, namespace, unit, value, expires_at)

    def invalidate_namespace(self, namespace: str) -> int:
        """Evict every cached entry belonging to ``namespace``."""
        with self._lock:
            targets = [k for k, entry in self._entries.items() if entry.namespace == namespace]
            for key in targets:
                del self._entries[key]
            return len(targets)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                capacity=self._capacity,
            )
