"""On-disk integrity diagnostics ('doctor') and storage auditing for Collkal."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .engine import CollkalError, _canonical_wal_crc, _verify_json_crc


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    scope: str
    message: str


@dataclass
class SegmentReport:
    segment_id: int
    row_count: int
    vector_bytes: int
    crc_valid: bool
    tombstones: int
    referenced_in_manifest: bool


@dataclass
class CollectionReport:
    name: str
    dimension: int
    metric: str
    manifest_generation: int
    wal_records: int
    wal_corrupt_lines: int
    total_bytes: int
    segments: list[SegmentReport] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


@dataclass
class DoctorReport:
    root: str
    healthy: bool
    total_bytes: int
    collections: list[CollectionReport] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "healthy": self.healthy,
            "totalBytes": self.total_bytes,
            "issues": [vars(i) for i in self.issues],
            "collections": [
                {
                    "name": c.name,
                    "dimension": c.dimension,
                    "metric": c.metric,
                    "manifestGeneration": c.manifest_generation,
                    "walRecords": c.wal_records,
                    "walCorruptLines": c.wal_corrupt_lines,
                    "totalBytes": c.total_bytes,
                    "segments": [vars(s) for s in c.segments],
                    "issues": [vars(i) for i in c.issues],
                }
                for c in self.collections
            ],
        }


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _verify_vectors_crc(vectors_path: Path, expected_crc: int, expected_floats: int) -> bool:
    if not vectors_path.exists():
        return False
    raw = vectors_path.read_bytes()
    if len(raw) != expected_floats * 4 + 4:
        return False
    data = raw[:-4]
    trailer = struct.unpack("<I", raw[-4:])[0]
    actual = zlib.crc32(data) & 0xFFFFFFFF
    return actual == trailer and actual == (expected_crc & 0xFFFFFFFF)


def inspect_collection(coll_dir: Path) -> CollectionReport:
    """Audit a single collection directory for WAL/segment/manifest integrity."""
    issues: list[Issue] = []
    meta_path = coll_dir / "COLL_META.json"
    if not meta_path.exists():
        return CollectionReport(
            name=coll_dir.name,
            dimension=0,
            metric="unknown",
            manifest_generation=0,
            wal_records=0,
            wal_corrupt_lines=0,
            total_bytes=_dir_size(coll_dir),
            issues=[Issue("error", coll_dir.name, "Missing COLL_META.json")],
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = meta.get("config", {})
    dim = int(cfg.get("dimension", 0))
    metric = str(cfg.get("metric", "unknown"))

    manifest_path = coll_dir / "MANIFEST.json"
    manifest_ids: list[int] = []
    generation = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_ids = [int(x) for x in manifest.get("segmentIds", [])]
        generation = int(manifest.get("generation", 0))

    wal_path = coll_dir / "wal" / "wal.log"
    wal_ok = 0
    wal_bad = 0
    if wal_path.exists():
        for line_no, line in enumerate(wal_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                if not isinstance(rec, dict) or rec.get("kind") == "corruptedTail":
                    wal_bad += 1
                    continue
                stored_crc = rec.get("crc32")
                if stored_crc is not None:
                    expected_crc = int(stored_crc) & 0xFFFFFFFF
                    if _canonical_wal_crc(rec) != expected_crc:
                        wal_bad += 1
                        issues.append(
                            Issue("error", f"{coll_dir.name}/wal:{line_no}", f"WAL CRC-32 mismatch on line {line_no}")
                        )
                        continue
                wal_ok += 1
            except json.JSONDecodeError:
                wal_bad += 1
        if wal_bad > 0:
            issues.append(Issue("warning", f"{coll_dir.name}/wal", f"Found {wal_bad} malformed or corrupted WAL record(s)"))

    seg_reports: list[SegmentReport] = []
    segs_dir = coll_dir / "segments"
    manifest_set = set(manifest_ids)

    for seg_id in manifest_ids:
        sdir = segs_dir / f"seg-{seg_id:06d}"
        smeta_path = sdir / "SEGMENT_META.json"
        if not smeta_path.exists():
            issues.append(Issue("error", f"{coll_dir.name}/seg-{seg_id:06d}", "Missing SEGMENT_META.json"))
            continue
        smeta = json.loads(smeta_path.read_text(encoding="utf-8"))
        row_count = int(smeta.get("rowCount", 0))
        expected_crc = int(smeta.get("vectorsCrc32", 0))
        vpath = sdir / "VECTORS.bin"
        crc_ok = _verify_vectors_crc(vpath, expected_crc, row_count * dim)
        if not crc_ok:
            issues.append(Issue("error", f"{coll_dir.name}/seg-{seg_id:06d}", "VECTORS.bin CRC-32 verification failed"))
        for fname, crc_key in (
            ("IDS.json", "idsCrc32"),
            ("PAYLOAD.json", "payloadsCrc32"),
            ("TOMBSTONES.json", "tombstonesCrc32"),
        ):
            fpath = sdir / fname
            if fpath.exists() and smeta.get(crc_key) is not None:
                try:
                    raw_text = fpath.read_text(encoding="utf-8")
                    parsed = json.loads(raw_text)
                    _verify_json_crc(raw_text, parsed, smeta.get(crc_key), f"seg-{seg_id:06d}/{fname}")
                except (json.JSONDecodeError, CollkalError):
                    crc_ok = False
                    issues.append(Issue("error", f"{coll_dir.name}/seg-{seg_id:06d}/{fname}", f"{fname} CRC-32 verification failed"))
        tomb_path = sdir / "TOMBSTONES.json"
        tomb_count = len(json.loads(tomb_path.read_text(encoding="utf-8"))) if tomb_path.exists() else 0
        seg_reports.append(
            SegmentReport(
                segment_id=seg_id,
                row_count=row_count,
                vector_bytes=vpath.stat().st_size if vpath.exists() else 0,
                crc_valid=crc_ok,
                tombstones=tomb_count,
                referenced_in_manifest=True,
            )
        )

    if segs_dir.exists():
        for child in sorted(segs_dir.iterdir()):
            if child.is_dir() and child.name.startswith("seg-"):
                try:
                    sid = int(child.name.split("-", 1)[1])
                except ValueError:
                    continue
                if sid not in manifest_set:
                    issues.append(
                        Issue("warning", f"{coll_dir.name}/{child.name}", "Orphan segment directory not in MANIFEST.json")
                    )

    for tmp_file in coll_dir.rglob("*.tmp*"):
        issues.append(Issue("warning", str(tmp_file.relative_to(coll_dir)), "Leftover temporary publish file"))

    return CollectionReport(
        name=str(cfg.get("name", coll_dir.name)),
        dimension=dim,
        metric=metric,
        manifest_generation=generation,
        wal_records=wal_ok,
        wal_corrupt_lines=wal_bad,
        total_bytes=_dir_size(coll_dir),
        segments=seg_reports,
        issues=issues,
    )


def run_doctor(root_path: str | Path) -> DoctorReport:
    """Run a full integrity audit across an entire Collkal database directory."""
    root = Path(root_path).resolve()
    issues: list[Issue] = []
    if not root.exists():
        return DoctorReport(
            root=str(root),
            healthy=False,
            total_bytes=0,
            issues=[Issue("error", str(root), "Database root directory does not exist")],
        )
    if not (root / "DB_META.json").exists():
        issues.append(Issue("error", "DB_META.json", "Missing DB_META.json"))
    if not (root / "CATALOG.json").exists():
        issues.append(Issue("error", "CATALOG.json", "Missing CATALOG.json"))

    collections: list[CollectionReport] = []
    colls_dir = root / "collections"
    if colls_dir.exists():
        for entry in sorted(colls_dir.iterdir()):
            if entry.is_dir():
                collections.append(inspect_collection(entry))

    has_error = any(i.severity == "error" for i in issues) or any(
        i.severity == "error" for c in collections for i in c.issues
    )
    return DoctorReport(
        root=str(root),
        healthy=not has_error,
        total_bytes=_dir_size(root),
        collections=collections,
        issues=issues,
    )
