"""Immutable collection versioning, commit diffs, tags, and rollback planning.

Tracks content-addressed snapshots of point states across commits so users can
inspect added/updated/deleted vectors, tag milestones, and roll back cleanly.
"""

from __future__ import annotations

import hashlib
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


def _point_digest(point_id: str, vector: Sequence[float], metadata: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(point_id.encode("utf-8"))
    h.update(b"\x00")
    if vector:
        h.update(struct.pack(f"<{len(vector)}f", *(float(x) for x in vector)))
    h.update(repr(sorted(metadata.items())).encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class VersionDiff:
    """Record-level diff between two collection commits."""

    from_version: str
    to_version: str
    added: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.updated or self.deleted)

    @property
    def total_changes(self) -> int:
        return len(self.added) + len(self.updated) + len(self.deleted)


@dataclass(frozen=True)
class VersionCommit:
    """Single immutable commit capturing point digests for a collection."""

    version_id: str
    parent_id: str | None
    message: str
    timestamp: float
    point_digests: dict[str, str]
    tags: tuple[str, ...] = ()

    @property
    def point_count(self) -> int:
        return len(self.point_digests)


@dataclass
class VersionHistory:
    """In-memory linear/branching version log for a Collkal collection."""

    collection_name: str
    commits: dict[str, VersionCommit] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    head: str | None = None
    _seq: int = 0

    def commit(
        self,
        points: Sequence[tuple[str, Sequence[float], Mapping[str, Any]]],
        *,
        message: str = "",
        parent_id: str | None = None,
        tag: str | None = None,
    ) -> VersionCommit:
        """Record a new version snapshot of the given collection points."""
        self._seq += 1
        digests = {
            pid: _point_digest(pid, vec, meta)
            for pid, vec, meta in points
        }
        digest_hash = hashlib.sha256(repr(sorted(digests.items())).encode("utf-8")).hexdigest()[:8]
        version_id = f"v{self._seq:04d}-{digest_hash}"
        resolved_parent = self.head if parent_id is None else parent_id
        tag_tuple = (tag,) if tag else ()
        entry = VersionCommit(
            version_id=version_id,
            parent_id=resolved_parent,
            message=message,
            timestamp=time.time(),
            point_digests=digests,
            tags=tag_tuple,
        )
        self.commits[version_id] = entry
        if tag:
            self.tags[tag] = version_id
        self.head = version_id
        return entry

    def resolve(self, ref: str) -> VersionCommit:
        """Resolve a commit by exact ``version_id`` or named tag."""
        if ref in self.commits:
            return self.commits[ref]
        if ref in self.tags:
            return self.commits[self.tags[ref]]
        raise KeyError(f"Unknown version or tag: {ref}")

    def tag(self, tag_name: str, ref: str | None = None) -> None:
        """Assign a human-readable tag to a commit (defaults to HEAD)."""
        target = self.resolve(ref) if ref is not None else self.resolve(self.head or "")
        self.tags[tag_name] = target.version_id

    def diff(self, from_ref: str, to_ref: str) -> VersionDiff:
        """Compute added, updated, and deleted IDs between two commits."""
        a = self.resolve(from_ref)
        b = self.resolve(to_ref)
        keys_a = set(a.point_digests)
        keys_b = set(b.point_digests)
        added = tuple(sorted(keys_b - keys_a))
        deleted = tuple(sorted(keys_a - keys_b))
        updated = tuple(
            sorted(k for k in (keys_a & keys_b) if a.point_digests[k] != b.point_digests[k])
        )
        return VersionDiff(
            from_version=a.version_id,
            to_version=b.version_id,
            added=added,
            updated=updated,
            deleted=deleted,
        )

    def rollback_plan(self, target_ref: str) -> dict[str, object]:
        """Describe point IDs to remove or restore when rolling back HEAD."""
        if self.head is None:
            raise RuntimeError("No commits exist yet")
        current = self.resolve(self.head)
        target = self.resolve(target_ref)
        diff = self.diff(current.version_id, target.version_id)
        return {
            "from": current.version_id,
            "to": target.version_id,
            "restore_ids": list(diff.added + diff.updated),
            "delete_ids": list(diff.deleted),
            "total_ops": diff.total_changes,
        }

    def lineage(self, ref: str | None = None) -> list[VersionCommit]:
        """Walk parent pointers from ``ref`` (or HEAD) back to the initial commit."""
        cur_id = self.head if ref is None else self.resolve(ref).version_id
        chain: list[VersionCommit] = []
        seen: set[str] = set()
        while cur_id is not None and cur_id not in seen:
            seen.add(cur_id)
            commit = self.commits.get(cur_id)
            if commit is None:
                break
            chain.append(commit)
            cur_id = commit.parent_id
        return chain
