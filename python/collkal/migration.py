"""Collection migration, dimension adaptation, and checksum verification tools.

Enables upgrading embedding dimensions (zero-pad, truncate, or PCA reduce),
planning schema/metric migrations, and verifying integrity across snapshots.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .linalg import column_means, covariance_matrix, top_eigenpairs


@dataclass(frozen=True)
class CollectionSpec:
    """Target structural specification for a migrated collection."""

    name: str
    dimension: int
    metric: str
    schema_version: int = 1


@dataclass(frozen=True)
class MigrationPlan:
    """Computed action plan to migrate from ``source`` to ``target``."""

    source: CollectionSpec
    target: CollectionSpec
    requires_reembed: bool
    dimension_action: str  # "none" | "pad" | "truncate" | "pca"
    metric_changed: bool
    schema_bumped: bool
    warnings: tuple[str, ...]


def plan_migration(
    source: CollectionSpec,
    target: CollectionSpec,
    *,
    prefer_pca: bool = False,
) -> MigrationPlan:
    """Inspect source and target specs and produce a safe migration plan."""
    warnings: list[str] = []
    if source.dimension == target.dimension:
        dim_action = "none"
    elif target.dimension > source.dimension:
        dim_action = "pad"
        warnings.append("Zero-padding expands vectors without adding semantic information; consider re-embedding.")
    else:
        dim_action = "pca" if prefer_pca else "truncate"
        if dim_action == "truncate":
            warnings.append("Truncating trailing dimensions discards variance; PCA or re-embedding is recommended.")
    metric_changed = source.metric != target.metric
    if metric_changed:
        warnings.append(f"Metric changed from {source.metric} to {target.metric}; neighbor rankings will shift.")
    schema_bumped = target.schema_version != source.schema_version
    requires_reembed = dim_action != "none" or metric_changed
    return MigrationPlan(
        source=source,
        target=target,
        requires_reembed=requires_reembed,
        dimension_action=dim_action,
        metric_changed=metric_changed,
        schema_bumped=schema_bumped,
        warnings=tuple(warnings),
    )


def adapt_vectors(
    vectors: Sequence[Sequence[float]],
    target_dim: int,
    *,
    method: str = "auto",
) -> list[list[float]]:
    """Resize vectors to ``target_dim`` using zero-pad, truncate, or PCA."""
    if target_dim <= 0:
        raise ValueError("target_dim must be positive")
    if not vectors:
        return []
    src_dim = len(vectors[0])
    for v in vectors:
        if len(v) != src_dim:
            raise ValueError("All vectors must share the same source dimension")
    if src_dim == target_dim:
        return [[float(x) for x in v] for v in vectors]

    resolved = method
    if resolved == "auto":
        resolved = "pad" if target_dim > src_dim else "pca"

    if resolved == "pad":
        if target_dim < src_dim:
            raise ValueError("pad requires target_dim >= source_dim")
        pad = [0.0] * (target_dim - src_dim)
        return [[float(x) for x in v] + pad for v in vectors]

    if resolved == "truncate":
        if target_dim > src_dim:
            raise ValueError("truncate requires target_dim <= source_dim")
        return [[float(x) for x in v[:target_dim]] for v in vectors]

    if resolved == "pca":
        if target_dim > src_dim:
            raise ValueError("pca requires target_dim <= source_dim")
        if len(vectors) < 2:
            return [[float(x) for x in v[:target_dim]] for v in vectors]
        rows = [[float(x) for x in v] for v in vectors]
        means = column_means(rows)
        centered = [[row[c] - means[c] for c in range(src_dim)] for row in rows]
        cov = covariance_matrix(centered, ddof=1)
        pairs = top_eigenpairs(cov, num_components=target_dim)
        out: list[list[float]] = []
        for row in centered:
            out.append([sum(row[c] * eigvec[c] for c in range(src_dim)) for _, eigvec in pairs])
        return out

    raise ValueError(f"Unsupported adaptation method: {method}")


def collection_checksum(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    metadata: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest across sorted collection records."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    if metadata is not None and len(metadata) != len(ids):
        raise ValueError("metadata length must match ids length")
    hasher = hashlib.sha256()
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    for idx in order:
        hasher.update(ids[idx].encode("utf-8"))
        hasher.update(b"\x00")
        vec = vectors[idx]
        if vec:
            hasher.update(struct.pack(f"<{len(vec)}f", *(float(x) for x in vec)))
        if metadata is not None:
            meta_str = repr(sorted(metadata[idx].items()))
            hasher.update(meta_str.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def migrate_records(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    metadata: Sequence[Mapping[str, Any]],
    plan: MigrationPlan,
    *,
    meta_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[str], list[list[float]], list[dict[str, Any]]]:
    """Apply a ``MigrationPlan`` to an in-memory collection snapshot."""
    if len(ids) != len(vectors) or len(ids) != len(metadata):
        raise ValueError("ids, vectors, and metadata must have equal length")
    if plan.dimension_action == "none":
        new_vecs = [[float(x) for x in v] for v in vectors]
    else:
        new_vecs = adapt_vectors(vectors, plan.target.dimension, method=plan.dimension_action)
    new_meta = [
        meta_transform(dict(m)) if meta_transform else dict(m)
        for m in metadata
    ]
    return list(ids), new_vecs, new_meta
