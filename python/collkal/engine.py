"""Pure-Python Collkal in-process vector storage engine.

Binary-compatible with Collkal's VECTORS.bin (Float32LE + 4-byte IEEE CRC-32 trailer),
atomic JSON metadata, write-ahead log (WAL) replay, segment sealing, compaction,
metadata filtering, and local semantic text embeddings.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

STORAGE_FORMAT_VERSION = 1
PYTHON_ENGINE_FORMAT = "python-json-v1"
DEFAULT_MUTABLE_MAX_POINTS = 10000
SUPPORTED_INDICES = ("flat", "hnsw")
DEFAULT_HNSW_CONFIG = {"m": 16, "efConstruction": 200, "efSearch": 48}
SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
CPP_WAL_LINE_RE = re.compile(r"^\d+\|[UD]\t")
STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
    "were", "has", "have", "had", "not", "but", "can", "will", "all", "any",
    "use", "using", "used", "how", "does", "what", "when", "where", "why",
}


class CollkalError(Exception):
    """Structured error raised by Collkal engine operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Point:
    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredPoint:
    id: str
    distance: float
    payload: dict[str, Any] | None = None
    vector: list[float] | None = None
    source: str = "mutable"


def _crc32_str(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _crc32_bytes(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def embed_text(text: str, dimension: int = 64) -> list[float]:
    """Deterministic local feature-hashing text embedder (L2-normalized)."""
    vec = [0.0] * dimension
    cleaned = re.sub(r"[^a-z0-9\s-]", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) >= 2 and t not in STOP_WORDS]

    def add_feature(feat: str, weight: float) -> None:
        h = _crc32_str(feat)
        bucket = h % dimension
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    for i, tok in enumerate(tokens):
        add_feature(f"w:{tok}", 2.4)
        if len(tok) >= 5:
            add_feature(f"p:{tok[:5]}", 1.4)
        if len(tok) >= 3:
            for c in range(len(tok) - 2):
                add_feature(f"c3:{tok[c:c + 3]}", 0.45)
        if i + 1 < len(tokens):
            add_feature(f"bg:{tok}_{tokens[i + 1]}", 1.2)

    norm_sq = sum(x * x for x in vec)
    if norm_sq == 0.0:
        vec[0] = 1.0
        return vec
    inv = 1.0 / math.sqrt(norm_sq)
    return [x * inv for x in vec]


def _validate_finite_vector(vector: list[float], label: str = "vector") -> list[float]:
    out: list[float] = []
    for x in vector:
        fx = float(x)
        if not math.isfinite(fx):
            raise CollkalError("invalidArgument", f"Non-finite value ({fx}) in {label} is not allowed")
        out.append(fx)
    return out


def _normalize_vector(vector: list[float]) -> list[float]:
    vec = _validate_finite_vector(vector)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0 or not math.isfinite(norm):
        raise CollkalError("zeroVectorNotAllowed", "Zero vector cannot be L2-normalized")
    return [x / norm for x in vec]


def _compute_distance(a: list[float], b: list[float], metric: str) -> float:
    if metric == "l2":
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    if metric == "l2Squared":
        return sum((x - y) ** 2 for x, y in zip(a, b))
    if metric == "innerProduct":
        return -sum(x * y for x, y in zip(a, b))
    if metric == "cosine":
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        denom = na * nb
        if denom == 0.0:
            return 1.0
        return 1.0 - (dot / denom)
    raise CollkalError("invalidArgument", f"Unsupported metric: {metric}")


def _matches_filter(payload: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    conditions = flt.get("conditions") or []
    if not conditions:
        return True

    def check(cond: dict[str, Any]) -> bool:
        field_name = str(cond.get("field", ""))
        op = str(cond.get("op", "eq"))
        target = cond.get("value")
        actual = payload.get(field_name)

        if op == "eq":
            return actual is not None and str(actual).lower() == str(target).lower()
        if op == "neq":
            return actual is None or str(actual).lower() != str(target).lower()
        if op in ("gt", "gte", "lt", "lte"):
            if actual is None:
                return False
            try:
                av, tv = float(actual), float(target)
            except (TypeError, ValueError):
                return False
            if op == "gt":
                return av > tv
            if op == "gte":
                return av >= tv
            if op == "lt":
                return av < tv
            return av <= tv
        if op == "contains":
            if actual is None:
                return False
            needle = str(target).lower()
            if isinstance(actual, list):
                return any(needle in str(item).lower() for item in actual)
            return needle in str(actual).lower()
        if op == "in":
            if actual is None:
                return False
            items = (
                [str(v).lower() for v in target]
                if isinstance(target, list)
                else [v.strip().lower() for v in str(target).split(",") if v.strip()]
            )
            if isinstance(actual, list):
                return any(str(item).lower() in items for item in actual)
            return str(actual).lower() in items
        return False

    combinator = flt.get("combinator", "and")
    if combinator == "or":
        return any(check(c) for c in conditions)
    return all(check(c) for c in conditions)


def _fsync_dir(dir_path: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_text_atomic(path: Path, text: str, sync: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        os.replace(tmp, path)
        if sync:
            _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_json_atomic(path: Path, data: Any, sync: bool = True) -> None:
    _write_text_atomic(path, json.dumps(data, indent=2), sync=sync)


def _append_wal_lines(path: Path, lines: list[str], sync: bool = True) -> None:
    if not lines:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    payload = "".join(f"{line}\n" for line in lines)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        if sync:
            os.fsync(fh.fileno())
    if sync and not existed:
        _fsync_dir(path.parent)


def _replace_wal_atomic(path: Path, lines: list[str], sync: bool = True) -> None:
    text = ("".join(f"{line}\n" for line in lines)) if lines else ""
    _write_text_atomic(path, text, sync=sync)


def _fsync_file(path: Path) -> None:
    if not path.exists():
        return
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())


def _canonical_wal_crc(rec: dict[str, Any]) -> int:
    body = {k: v for k, v in rec.items() if k != "crc32"}
    return _crc32_str(json.dumps(body, sort_keys=True))


def _verify_json_crc(raw_text: str, parsed: Any, expected_crc: Any, label: str) -> None:
    if expected_crc is None:
        return
    expected = int(expected_crc) & 0xFFFFFFFF
    candidates = {
        _crc32_str(raw_text),
        _crc32_str(json.dumps(parsed)),
        _crc32_str(json.dumps(parsed, separators=(",", ":"))),
        _crc32_str(json.dumps(parsed, indent=2)),
    }
    if expected not in candidates:
        raise CollkalError("corrupted", f"CRC-32 mismatch on {label}")


def _write_vectors_bin_atomic(path: Path, flat_floats: list[float]) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack(f"<{len(flat_floats)}f", *flat_floats) if flat_floats else b""
    crc = _crc32_bytes(raw)
    payload = raw + struct.pack("<I", crc)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return crc, len(payload)


def _read_vectors_bin(path: Path, expected_crc: int, expected_floats: int) -> list[float]:
    if not path.exists():
        raise CollkalError("corrupted", f"Missing segment binary file: {path}")
    raw = path.read_bytes()
    expected_bytes = expected_floats * 4 + 4
    if len(raw) != expected_bytes:
        raise CollkalError("corrupted", f"Size mismatch on {path}: {len(raw)} vs {expected_bytes}")
    data = raw[:-4]
    trailer_crc = struct.unpack("<I", raw[-4:])[0]
    actual_crc = _crc32_bytes(data)
    if actual_crc != trailer_crc or actual_crc != (expected_crc & 0xFFFFFFFF):
        raise CollkalError("corrupted", f"CRC-32 mismatch on {path}")
    if expected_floats == 0:
        return []
    return list(struct.unpack(f"<{expected_floats}f", data))


class CollkalCollection:
    """In-process vector collection with WAL durability, binary segments, and compaction."""

    def __init__(
        self,
        root: Path,
        name: str,
        dimension: int,
        metric: str = "cosine",
        normalize_vectors: bool = True,
        durability: str = "strict",
        next_segment_id: int = 1,
        mutable_segment_max_points: int = DEFAULT_MUTABLE_MAX_POINTS,
        index: str = "flat",
        hnsw: dict[str, int] | None = None,
    ) -> None:
        if not SAFE_NAME_RE.match(name) or ".." in name:
            raise CollkalError("invalidArgument", f"Unsafe collection name: {name}")
        if index not in SUPPORTED_INDICES:
            raise CollkalError("invalidArgument", f"Unsupported index: {index}")
        self.root = root
        self.name = name
        self.dimension = dimension
        self.metric = metric
        self.index = index
        raw_hnsw = hnsw or {}
        self.hnsw_config: dict[str, int] = {
            "m": max(2, int(raw_hnsw.get("m", DEFAULT_HNSW_CONFIG["m"]))),
            "efConstruction": max(16, int(raw_hnsw.get("efConstruction", DEFAULT_HNSW_CONFIG["efConstruction"]))),
            "efSearch": max(8, int(raw_hnsw.get("efSearch", DEFAULT_HNSW_CONFIG["efSearch"]))),
        }
        self.normalize_vectors = normalize_vectors
        self.durability = durability
        self.next_segment_id = next_segment_id
        self.mutable_segment_max_points = max(0, int(mutable_segment_max_points))

        self.dir = root / "collections" / name
        self.wal_path = self.dir / "wal" / "wal.log"
        self.manifest_path = self.dir / "MANIFEST.json"
        self.meta_path = self.dir / "COLL_META.json"

        self.sealed: list[dict[str, Any]] = []
        self.mutable: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.id_index: dict[str, tuple[str, int, int]] = {}
        self.epoch_tombstones: set[str] = set()
        self.wal_lines: list[str] = []
        self.manifest: dict[str, Any] = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "generation": 0,
            "segmentIds": [],
            "walEpoch": 0,
        }
        self._hnsw: Any = None

        self._load_sealed()
        self._replay_wal()
        if self.index == "hnsw":
            self._rebuild_hnsw()

    def _rebuild_hnsw(self) -> None:
        from .hnsw import HNSWIndex

        idx = HNSWIndex(
            self.dimension,
            metric=self.metric,
            m=self.hnsw_config["m"],
            ef_construction=self.hnsw_config["efConstruction"],
            ef_search=self.hnsw_config["efSearch"],
        )
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                idx.upsert(pid, found[0])
        self._hnsw = idx

    def hnsw_stats(self) -> dict[str, Any] | None:
        if self._hnsw is None:
            return None
        return self._hnsw.stats()

    def _seg_dir(self, seg_id: int) -> Path:
        return self.dir / "segments" / f"seg-{seg_id:06d}"

    def _load_sealed(self) -> None:
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        for seg_id in self.manifest.get("segmentIds", []):
            sdir = self._seg_dir(seg_id)
            if (sdir / "IDS.bin").exists() and not (sdir / "IDS.json").exists():
                raise CollkalError(
                    "incompatibleFormat",
                    f"Segment seg-{seg_id:06d} uses the C++ line-oriented format (IDS.bin), "
                    "which cannot be opened by the Python JSON segment reader.",
                )
            meta = json.loads((sdir / "SEGMENT_META.json").read_text(encoding="utf-8"))
            ids_raw = (sdir / "IDS.json").read_text(encoding="utf-8")
            pay_raw = (sdir / "PAYLOAD.json").read_text(encoding="utf-8")
            tomb_raw = (sdir / "TOMBSTONES.json").read_text(encoding="utf-8")

            ids = json.loads(ids_raw)
            payloads = json.loads(pay_raw)
            tombstones = json.loads(tomb_raw)

            _verify_json_crc(ids_raw, ids, meta.get("idsCrc32"), f"seg-{seg_id:06d}/IDS.json")
            _verify_json_crc(pay_raw, payloads, meta.get("payloadsCrc32"), f"seg-{seg_id:06d}/PAYLOAD.json")
            _verify_json_crc(tomb_raw, tombstones, meta.get("tombstonesCrc32"), f"seg-{seg_id:06d}/TOMBSTONES.json")

            vectors = _read_vectors_bin(
                sdir / "VECTORS.bin",
                meta["vectorsCrc32"],
                meta["rowCount"] * self.dimension,
            )
            self.sealed.append(
                {
                    "id": seg_id,
                    "ids": ids,
                    "vectors": vectors,
                    "payloads": payloads,
                    "tombstones": tombstones,
                    "meta": meta,
                }
            )
            for row, pid in enumerate(ids):
                self.id_index[pid] = ("sealed", seg_id, row)
            for tid in tombstones:
                self.id_index.pop(tid, None)
            if seg_id >= self.next_segment_id:
                self.next_segment_id = seg_id + 1

    def _replay_wal(self) -> None:
        if not self.wal_path.exists():
            return
        raw_content = self.wal_path.read_text(encoding="utf-8")
        raw_lines = raw_content.splitlines(keepends=True)
        valid: list[dict[str, Any]] = []
        valid_lines: list[str] = []
        truncated = False
        non_empty_seen = 0

        for idx, raw_line in enumerate(raw_lines):
            has_newline = raw_line.endswith("\n") or raw_line.endswith("\r")
            line = raw_line.strip()
            if not line:
                continue
            non_empty_seen += 1
            if CPP_WAL_LINE_RE.match(line):
                raise CollkalError(
                    "incompatibleFormat",
                    "WAL uses the C++ TSV format; refusing to truncate or load it from the Python engine.",
                )
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                is_last = idx == len(raw_lines) - 1
                if is_last or not has_newline:
                    truncated = True
                    break
                raise CollkalError("corrupted", f"Corrupted WAL record on line {idx + 1}")
            if not isinstance(rec, dict):
                if idx == len(raw_lines) - 1:
                    truncated = True
                    break
                raise CollkalError("corrupted", f"Invalid WAL record type on line {idx + 1}")
            if rec.get("kind") == "corruptedTail":
                truncated = True
                break
            stored_crc = rec.get("crc32")
            if stored_crc is not None:
                expected_crc = int(stored_crc) & 0xFFFFFFFF
                if _canonical_wal_crc(rec) != expected_crc:
                    raise CollkalError("corrupted", f"WAL CRC-32 mismatch on line {idx + 1}")
            valid.append(rec)
            valid_lines.append(line)

        if truncated:
            _replace_wal_atomic(self.wal_path, valid_lines, sync=True)

        self.wal_lines = valid_lines
        for rec in valid:
            kind = rec.get("kind")
            if kind == "upsert":
                pid = rec["id"]
                vec = _validate_finite_vector(list(rec["vector"]), f"WAL upsert '{pid}'")
                self.mutable[pid] = (vec, dict(rec.get("payload", {})))
                self.id_index[pid] = ("mutable", 0, 0)
                self.epoch_tombstones.discard(pid)
            elif kind == "delete":
                for pid in rec.get("ids", []):
                    self._apply_delete_mem(pid)

    def _write_wal(self, lines: list[str], sync: bool) -> None:
        _replace_wal_atomic(self.wal_path, lines, sync=sync)

    def _append_wal(self, new_lines: list[str], sync: bool) -> None:
        _append_wal_lines(self.wal_path, new_lines, sync=sync)

    def fsync_wal(self) -> None:
        _fsync_file(self.wal_path)

    def _apply_delete_mem(self, pid: str) -> None:
        self.id_index.pop(pid, None)
        self.mutable.pop(pid, None)
        if self._hnsw is not None:
            self._hnsw.remove(pid)
        if any(pid in seg["ids"] for seg in self.sealed):
            self.epoch_tombstones.add(pid)

    def upsert(self, points: list[Point]) -> None:
        if not points:
            return
        now_ms = int(time.time() * 1000)
        new_lines: list[str] = []
        staged: list[tuple[str, list[float], dict[str, Any]]] = []
        for pt in points:
            if not pt.id:
                raise CollkalError("invalidPointID", "Point ID cannot be empty")
            if len(pt.vector) != self.dimension:
                raise CollkalError(
                    "invalidDimension",
                    f"Expected dimension {self.dimension}, got {len(pt.vector)}",
                )
            finite = _validate_finite_vector(pt.vector, f"point '{pt.id}'")
            vec = _normalize_vector(finite) if self.normalize_vectors else finite
            rec = {
                "kind": "upsert",
                "id": pt.id,
                "vector": vec,
                "payload": pt.payload,
                "timestamp": now_ms,
            }
            rec["crc32"] = _canonical_wal_crc(rec)
            new_lines.append(json.dumps(rec))
            staged.append((pt.id, vec, dict(pt.payload)))

        self._append_wal(new_lines, sync=(self.durability == "strict"))
        self.wal_lines.extend(new_lines)
        for pid, vec, pay in staged:
            self.mutable[pid] = (vec, pay)
            self.id_index[pid] = ("mutable", 0, 0)
            self.epoch_tombstones.discard(pid)
            if self._hnsw is not None:
                self._hnsw.upsert(pid, vec)

        if self.mutable_segment_max_points > 0 and len(self.mutable) >= self.mutable_segment_max_points:
            self.seal()

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        rec = {
            "kind": "delete",
            "ids": list(ids),
            "timestamp": int(time.time() * 1000),
        }
        rec["crc32"] = _canonical_wal_crc(rec)
        line = json.dumps(rec)
        self._append_wal([line], sync=(self.durability == "strict"))
        self.wal_lines.append(line)
        for pid in ids:
            self._apply_delete_mem(pid)

    def _lookup_live(self, pid: str) -> tuple[list[float], dict[str, Any], str] | None:
        loc = self.id_index.get(pid)
        if not loc:
            return None
        kind, seg_id, row = loc
        if kind == "mutable":
            vec, pay = self.mutable[pid]
            return vec, pay, "mutable"
        for seg in self.sealed:
            if seg["id"] == seg_id:
                off = row * self.dimension
                return (
                    seg["vectors"][off:off + self.dimension],
                    seg["payloads"][row],
                    f"seg-{seg_id:06d}",
                )
        return None

    def count(self) -> int:
        return len(self.id_index)

    def search(
        self,
        vector: list[float] | None = None,
        *,
        text: str | None = None,
        k: int = 5,
        with_payload: bool = True,
        with_vector: bool = False,
        metadata_filter: dict[str, Any] | None = None,
        ef: int | None = None,
    ) -> list[ScoredPoint]:
        if vector is None:
            if not text:
                raise CollkalError("invalidArgument", "Provide either vector or text query")
            query = embed_text(text, self.dimension)
        else:
            if len(vector) != self.dimension:
                raise CollkalError(
                    "invalidDimension",
                    f"Expected query dimension {self.dimension}, got {len(vector)}",
                )
            finite = _validate_finite_vector(vector, "query vector")
            query = _normalize_vector(finite) if self.normalize_vectors else finite

        if self._hnsw is not None:
            has_filter = bool(metadata_filter and metadata_filter.get("conditions"))

            def _pred(pid: str) -> bool:
                found = self._lookup_live(pid)
                return bool(found and _matches_filter(found[1], metadata_filter))

            raw_hits = self._hnsw.search(
                query,
                k=k,
                ef=ef,
                predicate=_pred if has_filter else None,
            )
            hits: list[ScoredPoint] = []
            for pid, dist in raw_hits:
                found = self._lookup_live(pid)
                if not found:
                    continue
                vec, pay, src = found
                hits.append(
                    ScoredPoint(
                        id=pid,
                        distance=dist,
                        payload=pay if with_payload else None,
                        vector=vec if with_vector else None,
                        source=f"{src}:hnsw",
                    )
                )
            return hits

        hits = []
        for pid in self.id_index:
            found = self._lookup_live(pid)
            if not found:
                continue
            vec, pay, src = found
            if not _matches_filter(pay, metadata_filter):
                continue
            dist = _compute_distance(query, vec, self.metric)
            hits.append(
                ScoredPoint(
                    id=pid,
                    distance=dist,
                    payload=pay if with_payload else None,
                    vector=vec if with_vector else None,
                    source=src,
                )
            )
        hits.sort(key=lambda h: (h.distance, h.id))
        return hits[:k]

    def seal(self) -> bool:
        if not self.mutable and not self.epoch_tombstones:
            return False

        seg_id = self.next_segment_id
        self.next_segment_id += 1
        self._persist_meta()

        rows = sorted(self.mutable.items(), key=lambda kv: kv[0])
        ids = [pid for pid, _ in rows]
        flat: list[float] = []
        payloads: list[dict[str, Any]] = []
        for _, (vec, pay) in rows:
            flat.extend(vec)
            payloads.append(pay)
        tombstones = sorted(self.epoch_tombstones)

        sdir = self._seg_dir(seg_id)
        vec_crc, vec_bytes = _write_vectors_bin_atomic(sdir / "VECTORS.bin", flat)
        ids_text = json.dumps(ids, indent=2)
        pay_text = json.dumps(payloads, indent=2)
        tomb_text = json.dumps(tombstones, indent=2)
        _write_text_atomic(sdir / "IDS.json", ids_text)
        _write_text_atomic(sdir / "PAYLOAD.json", pay_text)
        _write_text_atomic(sdir / "TOMBSTONES.json", tomb_text)

        meta = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "engineFormat": PYTHON_ENGINE_FORMAT,
            "segmentId": seg_id,
            "dimension": self.dimension,
            "rowCount": len(ids),
            "index": self.index,
            "vectorsCrc32": vec_crc,
            "idsCrc32": _crc32_str(ids_text),
            "payloadsCrc32": _crc32_str(pay_text),
            "tombstonesCrc32": _crc32_str(tomb_text),
            "vectorBytes": vec_bytes,
        }
        _write_json_atomic(sdir / "SEGMENT_META.json", meta)

        self.manifest["generation"] += 1
        self.manifest["segmentIds"].append(seg_id)
        self.manifest["walEpoch"] += 1
        _write_json_atomic(self.manifest_path, self.manifest)

        self.wal_lines = []
        _replace_wal_atomic(self.wal_path, [], sync=True)

        self.sealed.append(
            {
                "id": seg_id,
                "ids": ids,
                "vectors": flat,
                "payloads": payloads,
                "tombstones": tombstones,
                "meta": meta,
            }
        )
        for row, pid in enumerate(ids):
            self.id_index[pid] = ("sealed", seg_id, row)
        for tid in tombstones:
            self.id_index.pop(tid, None)
        self.mutable.clear()
        self.epoch_tombstones.clear()
        return True

    def compact(self) -> dict[str, Any]:
        if self.mutable or self.epoch_tombstones:
            self.seal()
        old_ids = [s["id"] for s in self.sealed]
        rows_before = sum(len(s["ids"]) for s in self.sealed)
        if not self.sealed:
            return {"compacted": False, "rowsBefore": 0, "rowsAfter": 0}

        live_rows: list[tuple[str, list[float], dict[str, Any]]] = []
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                live_rows.append((pid, found[0], found[1]))

        new_seg_id = self.next_segment_id
        self.next_segment_id += 1
        self._persist_meta()

        ids = [r[0] for r in live_rows]
        flat: list[float] = []
        payloads: list[dict[str, Any]] = []
        for _, vec, pay in live_rows:
            flat.extend(vec)
            payloads.append(pay)

        sdir = self._seg_dir(new_seg_id)
        vec_crc, vec_bytes = _write_vectors_bin_atomic(sdir / "VECTORS.bin", flat)
        ids_text = json.dumps(ids, indent=2)
        pay_text = json.dumps(payloads, indent=2)
        tomb_text = json.dumps([], indent=2)
        _write_text_atomic(sdir / "IDS.json", ids_text)
        _write_text_atomic(sdir / "PAYLOAD.json", pay_text)
        _write_text_atomic(sdir / "TOMBSTONES.json", tomb_text)

        meta = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "engineFormat": PYTHON_ENGINE_FORMAT,
            "segmentId": new_seg_id,
            "dimension": self.dimension,
            "rowCount": len(ids),
            "index": self.index,
            "vectorsCrc32": vec_crc,
            "idsCrc32": _crc32_str(ids_text),
            "payloadsCrc32": _crc32_str(pay_text),
            "tombstonesCrc32": _crc32_str(tomb_text),
            "vectorBytes": vec_bytes,
        }
        _write_json_atomic(sdir / "SEGMENT_META.json", meta)

        self.manifest["generation"] += 1
        self.manifest["segmentIds"] = [new_seg_id] if ids else []
        self.manifest["walEpoch"] += 1
        _write_json_atomic(self.manifest_path, self.manifest)

        for oid in old_ids:
            shutil.rmtree(self._seg_dir(oid), ignore_errors=True)

        self.sealed = (
            [
                {
                    "id": new_seg_id,
                    "ids": ids,
                    "vectors": flat,
                    "payloads": payloads,
                    "tombstones": [],
                    "meta": meta,
                }
            ]
            if ids
            else []
        )
        for row, pid in enumerate(ids):
            self.id_index[pid] = ("sealed", new_seg_id, row)
        if self.index == "hnsw":
            self._rebuild_hnsw()

        return {
            "compacted": True,
            "previousSegmentIds": old_ids,
            "newSegmentId": new_seg_id if ids else None,
            "rowsBefore": rows_before,
            "rowsAfter": len(ids),
            "vectorBytes": vec_bytes,
        }

    def _persist_meta(self) -> None:
        cfg: dict[str, Any] = {
            "name": self.name,
            "dimension": self.dimension,
            "metric": self.metric,
            "index": self.index,
            "normalizeVectors": self.normalize_vectors,
        }
        if self.index == "hnsw":
            cfg["hnsw"] = dict(self.hnsw_config)
        _write_json_atomic(
            self.meta_path,
            {
                "formatVersion": STORAGE_FORMAT_VERSION,
                "config": cfg,
                "nextSegmentId": self.next_segment_id,
                "nextRowId": 1,
            },
        )


class CollkalDatabase:
    """Multi-collection embedded vector database for Python."""

    def __init__(
        self,
        root_path: str | Path,
        durability: str = "strict",
        mutable_segment_max_points: int = DEFAULT_MUTABLE_MAX_POINTS,
    ) -> None:
        self.root = Path(root_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.durability = durability
        self.mutable_segment_max_points = max(0, int(mutable_segment_max_points))
        self.db_meta_path = self.root / "DB_META.json"
        self.catalog_path = self.root / "CATALOG.json"
        self._lock_path = self.root / ".collkal.lock"
        self._lock_fd: int | None = None
        self._collections: dict[str, CollkalCollection] = {}
        self._closed = False

        self._acquire_lock()
        try:
            if self.db_meta_path.exists() and self.catalog_path.exists():
                db_meta = json.loads(self.db_meta_path.read_text(encoding="utf-8"))
                fmt = db_meta.get("engineFormat")
                if fmt and fmt != PYTHON_ENGINE_FORMAT:
                    raise CollkalError(
                        "incompatibleFormat",
                        f"Database uses '{fmt}' format; refusing to open with '{PYTHON_ENGINE_FORMAT}' engine.",
                    )
                catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
                if isinstance(catalog.get("collections"), list):
                    raise CollkalError(
                        "incompatibleFormat",
                        "CATALOG.json uses the C++ array format; refusing to open with the Python engine.",
                    )
                self.durability = db_meta.get("config", {}).get("durability", durability)
                for name in catalog.get("collections", {}):
                    meta = json.loads(
                        (self.root / "collections" / name / "COLL_META.json").read_text(encoding="utf-8")
                    )
                    cfg = meta["config"]
                    self._collections[name] = CollkalCollection(
                        root=self.root,
                        name=name,
                        dimension=cfg["dimension"],
                        metric=cfg["metric"],
                        normalize_vectors=cfg.get("normalizeVectors", True),
                        durability=self.durability,
                        next_segment_id=meta.get("nextSegmentId", 1),
                        mutable_segment_max_points=self.mutable_segment_max_points,
                        index=cfg.get("index", "flat"),
                        hnsw=cfg.get("hnsw"),
                    )
            else:
                _write_json_atomic(
                    self.db_meta_path,
                    {
                        "formatVersion": STORAGE_FORMAT_VERSION,
                        "engineFormat": PYTHON_ENGINE_FORMAT,
                        "config": {
                            "durability": self.durability,
                            "compute": "cpu",
                            "mutableSegmentMaxPoints": self.mutable_segment_max_points,
                        },
                    },
                )
                _write_json_atomic(
                    self.catalog_path,
                    {
                        "formatVersion": STORAGE_FORMAT_VERSION,
                        "engineFormat": PYTHON_ENGINE_FORMAT,
                        "collections": {},
                    },
                )
        except Exception:
            self._release_lock()
            raise

    def _acquire_lock(self) -> None:
        if fcntl is None:
            return
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise CollkalError("locked", f"Database at '{self.root}' is already open by another writer") from exc
        self._lock_fd = fd

    def _release_lock(self) -> None:
        if self._lock_fd is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        finally:
            try:
                os.close(self._lock_fd)
            finally:
                self._lock_fd = None

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        normalize_vectors: bool = True,
        *,
        index: str = "flat",
        hnsw: dict[str, int] | None = None,
    ) -> CollkalCollection:
        if self._closed:
            raise CollkalError("closed", "Database is closed")
        if name in self._collections:
            raise CollkalError("collectionExists", f"Collection '{name}' already exists")
        coll = CollkalCollection(
            root=self.root,
            name=name,
            dimension=dimension,
            metric=metric,
            normalize_vectors=normalize_vectors,
            durability=self.durability,
            mutable_segment_max_points=self.mutable_segment_max_points,
            index=index,
            hnsw=hnsw,
        )
        coll._persist_meta()
        self._collections[name] = coll

        catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        catalog["collections"][name] = f"collections/{name}"
        _write_json_atomic(self.catalog_path, catalog)
        return coll

    def collection(self, name: str) -> CollkalCollection:
        if self._closed:
            raise CollkalError("closed", "Database is closed")
        if name not in self._collections:
            raise CollkalError("collectionNotFound", f"Collection '{name}' not found")
        return self._collections[name]

    def list_collections(self) -> list[str]:
        if self._closed:
            raise CollkalError("closed", "Database is closed")
        return sorted(self._collections.keys())

    def close(self) -> None:
        if self._closed:
            return
        try:
            for coll in self._collections.values():
                coll.fsync_wal()
        finally:
            self._collections.clear()
            self._closed = True
            self._release_lock()
