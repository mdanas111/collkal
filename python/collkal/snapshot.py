"""Snapshot export, validation, restoration, and JSONL backup utilities."""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path
from typing import Any, Mapping

from .engine import CollkalCollection, CollkalDatabase, CollkalError, Point

SNAPSHOT_FORMAT = "collkal-snapshot-v1"
SUPPORTED_METRICS = {"l2", "l2Squared", "innerProduct", "cosine"}


def _snapshot_checksum(points: list[dict[str, Any]]) -> str:
    canonical = json.dumps(points, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}"


def export_collection_snapshot(collection: CollkalCollection) -> dict[str, Any]:
    """Serialize a live CollkalCollection into a portable collkal-snapshot-v1 dict."""
    points: list[dict[str, Any]] = []
    for pid in sorted(collection.id_index.keys()):
        found = collection._lookup_live(pid)
        if not found:
            continue
        vec, payload, _ = found
        points.append({"id": pid, "vector": vec, "payload": payload})
    return {
        "format": SNAPSHOT_FORMAT,
        "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checksumCrc32": _snapshot_checksum(points),
        "collection": {
            "name": collection.name,
            "dimension": collection.dimension,
            "metric": collection.metric,
            "index": "flat",
            "normalizeVectors": collection.normalize_vectors,
        },
        "points": points,
    }


def save_snapshot(collection: CollkalCollection, output_path: str | Path) -> Path:
    """Write a collection snapshot JSON file to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    snap = export_collection_snapshot(collection)
    target.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return target


def validate_snapshot(snapshot: Mapping[str, Any], *, verify_checksum: bool = True) -> dict[str, Any]:
    """Validate snapshot schema, dimensions, metric, and optional CRC-32 checksum."""
    if snapshot.get("format") != SNAPSHOT_FORMAT:
        raise CollkalError("invalidSnapshot", f"Unsupported snapshot format: {snapshot.get('format')}")
    coll = snapshot.get("collection")
    if not isinstance(coll, Mapping):
        raise CollkalError("invalidSnapshot", "Snapshot missing 'collection' metadata")
    name = str(coll.get("name", "")).strip()
    if not name:
        raise CollkalError("invalidSnapshot", "Snapshot collection name is empty")
    dim = int(coll.get("dimension", 0))
    if dim <= 0:
        raise CollkalError("invalidSnapshot", "Snapshot dimension must be >= 1")
    metric = str(coll.get("metric", "cosine"))
    if metric not in SUPPORTED_METRICS:
        raise CollkalError("invalidSnapshot", f"Unsupported metric in snapshot: {metric}")

    points = snapshot.get("points")
    if not isinstance(points, list):
        raise CollkalError("invalidSnapshot", "Snapshot 'points' must be a list")
    for idx, pt in enumerate(points):
        if not isinstance(pt, Mapping) or not pt.get("id"):
            raise CollkalError("invalidSnapshot", f"Invalid point at index {idx}")
        vec = pt.get("vector")
        if not isinstance(vec, list) or len(vec) != dim:
            raise CollkalError("invalidSnapshot", f"Vector dimension mismatch at index {idx}")

    stored_crc = snapshot.get("checksumCrc32")
    if verify_checksum and stored_crc:
        actual_crc = _snapshot_checksum(points)
        if actual_crc != str(stored_crc).lower():
            raise CollkalError(
                "corrupted",
                f"Snapshot CRC-32 mismatch: expected {stored_crc}, computed {actual_crc}",
            )

    return {
        "valid": True,
        "name": name,
        "dimension": dim,
        "metric": metric,
        "pointCount": len(points),
        "checksumVerified": bool(verify_checksum and stored_crc),
    }


def restore_collection_snapshot(
    db: CollkalDatabase,
    snapshot: Mapping[str, Any],
    *,
    override_name: str | None = None,
    seal_after: bool = True,
    verify_checksum: bool = True,
) -> CollkalCollection:
    """Create and populate a collection inside db from a validated snapshot."""
    info = validate_snapshot(snapshot, verify_checksum=verify_checksum)
    coll_meta = snapshot["collection"]
    target_name = override_name or info["name"]
    coll = db.create_collection(
        name=target_name,
        dimension=info["dimension"],
        metric=info["metric"],
        normalize_vectors=bool(coll_meta.get("normalizeVectors", True)),
    )
    pts = [
        Point(
            id=str(p["id"]),
            vector=[float(x) for x in p["vector"]],
            payload=dict(p.get("payload") or {}),
        )
        for p in snapshot["points"]
    ]
    if pts:
        coll.upsert(pts)
    if seal_after and pts:
        coll.seal()
    return coll


def load_snapshot(db: CollkalDatabase, input_path: str | Path, **kwargs: Any) -> CollkalCollection:
    """Load a snapshot JSON file from disk and restore it into db."""
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    return restore_collection_snapshot(db, data, **kwargs)


def export_jsonl(collection: CollkalCollection, output_path: str | Path) -> int:
    """Stream collection points to a newline-delimited JSONL backup file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(target, "w", encoding="utf-8") as fh:
        for pid in sorted(collection.id_index.keys()):
            found = collection._lookup_live(pid)
            if not found:
                continue
            vec, payload, _ = found
            fh.write(json.dumps({"id": pid, "vector": vec, "payload": payload}) + "\n")
            count += 1
    return count


def import_jsonl(collection: CollkalCollection, input_path: str | Path, *, batch_size: int = 256) -> int:
    """Restore points from a JSONL file in bounded batches."""
    batch: list[Point] = []
    imported = 0
    with open(input_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            batch.append(
                Point(
                    id=str(rec["id"]),
                    vector=[float(x) for x in rec["vector"]],
                    payload=dict(rec.get("payload") or {}),
                )
            )
            if len(batch) >= batch_size:
                collection.upsert(batch)
                imported += len(batch)
                batch.clear()
    if batch:
        collection.upsert(batch)
        imported += len(batch)
    return imported
