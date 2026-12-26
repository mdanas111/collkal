"""Full-contract Python 3 workbench server backing Collkal's React UI.

Implements the complete REST contract expected by `src/api.ts` over stdlib
`ThreadingHTTPServer`, using Collkal's Python engine (WAL, CRC-32 binary
segments, HNSW graph visualization, BM25+RRF hybrid search, snapshot export
and restore, benchmarks, crash-recovery tests, and QuickStart runners).
"""

from __future__ import annotations

import hmac
import json
import math
import os
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from .bm25 import rank_bm25, reciprocal_rank_fusion
from .clustering import project_pca_2d
from .diagnostics import inspect_collection
from .engine import (
    CPP_WAL_LINE_RE,
    DEFAULT_MUTABLE_MAX_POINTS,
    PYTHON_ENGINE_FORMAT,
    STORAGE_FORMAT_VERSION,
    CollkalError,
    _append_wal_lines,
    _canonical_wal_crc,
    _compute_distance,
    _crc32_str,
    _fsync_file,
    _matches_filter,
    _normalize_vector,
    _read_vectors_bin,
    _replace_wal_atomic,
    _validate_finite_vector,
    _verify_json_crc,
    _write_json_atomic,
    _write_text_atomic,
    _write_vectors_bin_atomic,
    embed_text,
)
from .gpu import detect_gpu_backend
from .hnsw import HNSWIndex
from .lab import LabService
from .schema import _infer_type_name, infer_schema

MAX_BENCHMARK_HISTORY = 30

SUPPORTED_METRICS = {"l2", "l2Squared", "innerProduct", "cosine"}
SUPPORTED_INDICES = {"flat", "hnsw"}
SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


def _to_payload_map(plain: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(plain, dict):
        return out
    for k, v in plain.items():
        if v is None:
            out[k] = {"type": "null"}
        elif isinstance(v, bool):
            out[k] = {"type": "bool", "value": v}
        elif isinstance(v, int):
            out[k] = {"type": "int", "value": v}
        elif isinstance(v, float):
            out[k] = {"type": "double", "value": v}
        elif isinstance(v, str):
            out[k] = {"type": "string", "value": v}
        elif isinstance(v, list) and all(isinstance(i, str) for i in v):
            out[k] = {"type": "strings", "value": v}
        else:
            out[k] = {"type": "string", "value": json.dumps(v)}
    return out


def _to_plain_payload(payload_map: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(payload_map, dict):
        return out
    for k, v in payload_map.items():
        if isinstance(v, dict) and "type" in v:
            out[k] = None if v["type"] == "null" else v.get("value")
        else:
            out[k] = v
    return out


def _matches_workbench_filter(payload_map: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    return _matches_filter(_to_plain_payload(payload_map), flt)


def _format_hex_crc(crc: int) -> str:
    return f"0x{crc & 0xFFFFFFFF:08X}"


def _now_ms() -> int:
    return int(time.time() * 1000)


class WorkbenchCollection:
    """Collection matching Collkal's exact on-disk segment/WAL format and UI snapshot schema."""

    def __init__(
        self,
        root: Path,
        config: dict[str, Any],
        durability: str,
        next_segment_id: int = 1,
        mutable_segment_max_points: int = DEFAULT_MUTABLE_MAX_POINTS,
    ) -> None:
        name = str(config.get("name", "")).strip()
        if not SAFE_NAME_RE.match(name) or ".." in name:
            raise CollkalError("invalidArgument", f"Unsafe collection name: {name}")
        dim = int(config.get("dimension", 0))
        if dim <= 0:
            raise CollkalError("invalidArgument", "Dimension must be >= 1")
        metric = str(config.get("metric", "cosine"))
        if metric not in SUPPORTED_METRICS:
            raise CollkalError("invalidArgument", f"Invalid metric: {metric}")
        index_type = str(config.get("index", "flat"))
        if index_type not in SUPPORTED_INDICES:
            raise CollkalError("invalidArgument", f"Invalid index: {index_type}")

        hnsw_raw = config.get("hnsw") or {}
        hnsw_params = {
            "m": max(2, int(hnsw_raw.get("m", 16))),
            "efConstruction": max(16, int(hnsw_raw.get("efConstruction", 100))),
            "efSearch": max(8, int(hnsw_raw.get("efSearch", 64))),
        }

        self.root = root
        self.name = name
        self.config: dict[str, Any] = {
            "name": name,
            "dimension": dim,
            "metric": metric,
            "index": index_type,
            "normalizeVectors": bool(config.get("normalizeVectors", True)),
            "hnsw": hnsw_params,
        }
        self.durability = durability
        self.next_segment_id = max(1, int(next_segment_id))
        self.mutable_segment_max_points = max(0, int(mutable_segment_max_points))
        self.dir = root / "collections" / name
        self.wal_path = self.dir / "wal" / "wal.log"
        self.manifest_path = self.dir / "MANIFEST.json"
        self.meta_path = self.dir / "COLL_META.json"

        self.sealed: list[dict[str, Any]] = []
        self.mutable: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.id_index: dict[str, tuple[str, int, int]] = {}
        self.epoch_tombstones: set[str] = set()
        self.wal_records: list[dict[str, Any]] = []
        self.manifest: dict[str, Any] = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "generation": 0,
            "segmentIds": [],
            "walEpoch": 0,
        }
        self.recovery: dict[str, Any] = {
            "truncatedTornTail": False,
            "replayedRecords": 0,
            "loadedSegments": 0,
            "verifiedChecksums": 0,
        }
        self.hnsw: HNSWIndex | None = (
            HNSWIndex(
                dim,
                metric=metric,
                m=hnsw_params["m"],
                ef_construction=hnsw_params["efConstruction"],
                ef_search=hnsw_params["efSearch"],
            )
            if index_type == "hnsw"
            else None
        )

        self._load_sealed()
        self._replay_wal()
        if self.hnsw is not None:
            self._rebuild_hnsw()

    def _seg_dir(self, seg_id: int) -> Path:
        return self.dir / "segments" / f"seg-{seg_id:06d}"

    def _persist_meta(self) -> None:
        _write_json_atomic(
            self.meta_path,
            {
                "formatVersion": STORAGE_FORMAT_VERSION,
                "engineFormat": PYTHON_ENGINE_FORMAT,
                "config": self.config,
                "nextSegmentId": self.next_segment_id,
                "nextRowId": 1,
            },
        )

    def _append_wal(self, new_lines: list[str], sync: bool) -> None:
        _append_wal_lines(self.wal_path, new_lines, sync=sync)

    def _replace_wal(self, sync: bool) -> None:
        _replace_wal_atomic(self.wal_path, [json.dumps(r) for r in self.wal_records], sync=sync)

    def fsync_wal(self) -> None:
        _fsync_file(self.wal_path)

    def _load_sealed(self) -> None:
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest_ids = [int(x) for x in self.manifest.get("segmentIds", [])]
        manifest_set = set(manifest_ids)

        segs_dir = self.dir / "segments"
        if segs_dir.exists():
            for child in list(segs_dir.iterdir()):
                if child.is_dir() and child.name.startswith("seg-"):
                    try:
                        sid = int(child.name.split("-", 1)[1])
                    except ValueError:
                        continue
                    if sid not in manifest_set:
                        shutil.rmtree(child, ignore_errors=True)

        dim = self.config["dimension"]
        for seg_id in manifest_ids:
            sdir = self._seg_dir(seg_id)
            if (sdir / "IDS.bin").exists() and not (sdir / "IDS.json").exists():
                raise CollkalError(
                    "incompatibleFormat",
                    f"Segment seg-{seg_id:06d} uses C++ IDS.bin format; refusing to open from Python workbench.",
                )
            meta = json.loads((sdir / "SEGMENT_META.json").read_text(encoding="utf-8"))
            ids_raw = (sdir / "IDS.json").read_text(encoding="utf-8")
            pay_raw = (sdir / "PAYLOAD.json").read_text(encoding="utf-8")
            tomb_raw = (sdir / "TOMBSTONES.json").read_text(encoding="utf-8")
            ids = json.loads(ids_raw)
            payloads_raw = json.loads(pay_raw)
            tombstones = json.loads(tomb_raw)

            _verify_json_crc(ids_raw, ids, meta.get("idsCrc32"), f"seg-{seg_id:06d}/IDS.json")
            _verify_json_crc(pay_raw, payloads_raw, meta.get("payloadsCrc32"), f"seg-{seg_id:06d}/PAYLOAD.json")
            _verify_json_crc(tomb_raw, tombstones, meta.get("tombstonesCrc32"), f"seg-{seg_id:06d}/TOMBSTONES.json")

            vectors = _read_vectors_bin(sdir / "VECTORS.bin", meta["vectorsCrc32"], meta["rowCount"] * dim)
            payloads = [_to_payload_map(_to_plain_payload(p)) for p in payloads_raw]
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
            self.recovery["loadedSegments"] += 1
            self.recovery["verifiedChecksums"] += 4

    def _verify_wal_record_crc(self, rec: dict[str, Any], line_no: int) -> None:
        stored = rec.get("crc32")
        if stored is None:
            return
        expected = int(stored) & 0xFFFFFFFF
        kind = rec.get("kind")
        candidates: set[int] = {_canonical_wal_crc(rec)}
        if kind == "upsert" and "id" in rec and "vector" in rec:
            candidates.add(_crc32_str(json.dumps({"id": rec["id"], "vector": rec["vector"]}, sort_keys=True)))
        elif kind == "delete" and "ids" in rec:
            candidates.add(_crc32_str(json.dumps(rec["ids"])))
        if expected not in candidates:
            raise CollkalError("corrupted", f"WAL CRC-32 mismatch on line {line_no}")

    def _replay_wal(self) -> None:
        if not self.wal_path.exists():
            return
        raw_lines = self.wal_path.read_text(encoding="utf-8").splitlines(keepends=True)
        valid: list[dict[str, Any]] = []
        truncated = False
        for idx, raw_line in enumerate(raw_lines):
            has_nl = raw_line.endswith("\n") or raw_line.endswith("\r")
            s = raw_line.strip()
            if not s:
                continue
            if CPP_WAL_LINE_RE.match(s):
                raise CollkalError(
                    "incompatibleFormat",
                    "WAL uses C++ TSV format; refusing to truncate or open from Python workbench.",
                )
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                if idx == len(raw_lines) - 1 or not has_nl:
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
            self._verify_wal_record_crc(rec, idx + 1)
            valid.append(rec)

        self.wal_records = valid
        if truncated:
            self.recovery["truncatedTornTail"] = True
            self._replace_wal(sync=True)

        for rec in valid:
            kind = rec.get("kind")
            if kind == "upsert":
                pid = str(rec["id"])
                vec = _validate_finite_vector(list(rec["vector"]), f"WAL upsert '{pid}'")
                pay = _to_payload_map(_to_plain_payload(rec.get("payload")))
                self.mutable[pid] = (vec, pay)
                self.id_index[pid] = ("mutable", 0, 0)
                self.epoch_tombstones.discard(pid)
                self.recovery["replayedRecords"] += 1
            elif kind == "delete":
                for pid in rec.get("ids", []):
                    self._apply_delete_mem(str(pid))
                self.recovery["replayedRecords"] += 1
            elif kind == "checkpointMark":
                self.recovery["replayedRecords"] += 1

    def _apply_delete_mem(self, pid: str) -> None:
        self.id_index.pop(pid, None)
        self.mutable.pop(pid, None)
        if self.hnsw is not None:
            self.hnsw.remove(pid)
        if any(pid in seg["ids"] for seg in self.sealed):
            self.epoch_tombstones.add(pid)

    def _lookup_live(self, pid: str) -> tuple[list[float], dict[str, Any], str] | None:
        loc = self.id_index.get(pid)
        if not loc:
            return None
        kind, seg_id, row = loc
        if kind == "mutable":
            vec, pay = self.mutable[pid]
            return vec, pay, "mutable"
        dim = self.config["dimension"]
        for seg in self.sealed:
            if seg["id"] == seg_id:
                off = row * dim
                return seg["vectors"][off:off + dim], seg["payloads"][row], f"seg-{seg_id:06d}"
        return None

    def _rebuild_hnsw(self) -> None:
        if self.hnsw is None:
            return
        self.hnsw.clear()
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                self.hnsw.upsert(pid, found[0])

    def count(self) -> int:
        return len(self.id_index)

    def upsert(self, points: list[dict[str, Any]]) -> None:
        dim = self.config["dimension"]
        do_norm = self.config["normalizeVectors"]
        now = _now_ms()
        sync = self.durability == "strict"

        new_recs: list[dict[str, Any]] = []
        new_lines: list[str] = []
        staged: list[tuple[str, list[float], dict[str, Any]]] = []

        for pt in points:
            pid = str(pt.get("id", "")).strip()
            if not pid:
                raise CollkalError("invalidPointID", "Point ID cannot be empty")
            raw_vec = pt.get("vector")
            if raw_vec is None and isinstance(pt.get("text"), str):
                raw_vec = embed_text(pt["text"], dim)
            if not isinstance(raw_vec, list) or len(raw_vec) != dim:
                raise CollkalError("invalidDimension", f"Point '{pid}' must have vector of dimension {dim}")
            vec = _validate_finite_vector(raw_vec, f"point '{pid}'")
            if do_norm:
                vec = _normalize_vector(vec)
            pay = _to_payload_map(_to_plain_payload(pt.get("payload")))

            rec = {
                "kind": "upsert",
                "id": pid,
                "vector": vec,
                "payload": pay,
                "synced": sync,
                "timestamp": now,
            }
            rec["crc32"] = _canonical_wal_crc(rec)
            new_recs.append(rec)
            new_lines.append(json.dumps(rec))
            staged.append((pid, vec, pay))

        self._append_wal(new_lines, sync=sync)
        self.wal_records.extend(new_recs)
        for pid, vec, pay in staged:
            self.mutable[pid] = (vec, pay)
            self.id_index[pid] = ("mutable", 0, 0)
            self.epoch_tombstones.discard(pid)
            if self.hnsw is not None:
                self.hnsw.upsert(pid, vec)

        if self.mutable_segment_max_points > 0 and len(self.mutable) >= self.mutable_segment_max_points:
            self.seal()

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        sync = self.durability == "strict"
        rec = {
            "kind": "delete",
            "ids": [str(x) for x in ids],
            "synced": sync,
            "timestamp": _now_ms(),
        }
        rec["crc32"] = _canonical_wal_crc(rec)
        self._append_wal([json.dumps(rec)], sync=sync)
        self.wal_records.append(rec)
        for pid in ids:
            self._apply_delete_mem(str(pid))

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
        ids_json = json.dumps(ids, indent=2)
        pay_json = json.dumps(payloads, indent=2)
        tomb_json = json.dumps(tombstones, indent=2)
        _write_text_atomic(sdir / "IDS.json", ids_json)
        _write_text_atomic(sdir / "PAYLOAD.json", pay_json)
        _write_text_atomic(sdir / "TOMBSTONES.json", tomb_json)

        meta = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "engineFormat": PYTHON_ENGINE_FORMAT,
            "segmentId": seg_id,
            "dimension": self.config["dimension"],
            "rowCount": len(ids),
            "index": self.config["index"],
            "vectorsCrc32": vec_crc,
            "idsCrc32": _crc32_str(ids_json),
            "payloadsCrc32": _crc32_str(pay_json),
            "tombstonesCrc32": _crc32_str(tomb_json),
            "vectorBytes": vec_bytes,
        }
        _write_json_atomic(sdir / "SEGMENT_META.json", meta)

        self.manifest["generation"] += 1
        self.manifest["segmentIds"].append(seg_id)
        self.manifest["walEpoch"] += 1
        _write_json_atomic(self.manifest_path, self.manifest)

        self.wal_records = []
        self._replace_wal(sync=True)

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
        t0 = time.perf_counter()
        if self.mutable or self.epoch_tombstones:
            self.seal()
        if not self.sealed:
            return {
                "compacted": False,
                "previousSegmentIds": [],
                "newSegmentId": None,
                "rowsBefore": 0,
                "rowsAfter": 0,
                "tombstonesRemoved": 0,
                "bytesBefore": 0,
                "bytesAfter": 0,
                "elapsedMs": 0.0,
            }

        old_ids = [s["id"] for s in self.sealed]
        rows_before = sum(len(s["ids"]) for s in self.sealed)
        bytes_before = sum(int(s["meta"].get("vectorBytes", 0)) for s in self.sealed)
        tombs_before = sum(len(s["tombstones"]) for s in self.sealed)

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
        ids_json = json.dumps(ids, indent=2)
        pay_json = json.dumps(payloads, indent=2)
        tomb_json = json.dumps([], indent=2)
        _write_text_atomic(sdir / "IDS.json", ids_json)
        _write_text_atomic(sdir / "PAYLOAD.json", pay_json)
        _write_text_atomic(sdir / "TOMBSTONES.json", tomb_json)

        meta = {
            "formatVersion": STORAGE_FORMAT_VERSION,
            "engineFormat": PYTHON_ENGINE_FORMAT,
            "segmentId": new_seg_id,
            "dimension": self.config["dimension"],
            "rowCount": len(ids),
            "index": self.config["index"],
            "vectorsCrc32": vec_crc,
            "idsCrc32": _crc32_str(ids_json),
            "payloadsCrc32": _crc32_str(pay_json),
            "tombstonesCrc32": _crc32_str(tomb_json),
            "vectorBytes": vec_bytes,
        }
        _write_json_atomic(sdir / "SEGMENT_META.json", meta)

        self.manifest["generation"] += 1
        self.manifest["segmentIds"] = [new_seg_id] if ids else []
        self.manifest["walEpoch"] += 1
        _write_json_atomic(self.manifest_path, self.manifest)

        for oid in old_ids:
            if oid != new_seg_id:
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
        if self.hnsw is not None:
            self._rebuild_hnsw()

        return {
            "compacted": True,
            "previousSegmentIds": old_ids,
            "newSegmentId": new_seg_id if ids else None,
            "rowsBefore": rows_before,
            "rowsAfter": len(ids),
            "tombstonesRemoved": max(tombs_before, rows_before - len(ids)),
            "bytesBefore": bytes_before,
            "bytesAfter": vec_bytes,
            "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def inject_torn_wal(self) -> None:
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.wal_path, "a", encoding="utf-8") as fh:
            fh.write('{"kind":"corruptedTail","rawBytes":"<<PARTIAL_FRAME_0xDEAD')
            fh.flush()
            os.fsync(fh.fileno())
        self.wal_records.append(
            {"kind": "corruptedTail", "rawBytes": "<<PARTIAL_FRAME_0xDEAD", "timestamp": _now_ms()}
        )

    def search(
        self,
        *,
        vector: list[float] | None,
        text: str | None,
        k: int,
        with_payload: bool,
        with_vector: bool,
        ef: int | None,
        flt: dict[str, Any] | None,
        mode: str,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dim = self.config["dimension"]
        if vector is not None:
            if len(vector) != dim:
                raise CollkalError("invalidDimension", f"Expected query dimension {dim}, got {len(vector)}")
            qvec = _validate_finite_vector(vector, "query vector")
            if self.config["normalizeVectors"]:
                qvec = _normalize_vector(qvec)
        elif text and text.strip():
            qvec = embed_text(text, dim)
        elif mode == "bm25":
            qvec = [1.0 if i == 0 else 0.0 for i in range(dim)]
        else:
            raise CollkalError("invalidArgument", "Provide either vector or non-empty text query")

        has_filter = bool(flt and flt.get("conditions"))
        filtered_docs: dict[str, dict[str, Any]] = {}
        filtered_count = 0
        for pid in self.id_index:
            found = self._lookup_live(pid)
            if not found:
                continue
            if has_filter and not _matches_workbench_filter(found[1], flt):
                filtered_count += 1
                continue
            filtered_docs[pid] = _to_plain_payload(found[1])

        def build_hit(pid: str, dist: float, src: str) -> dict[str, Any]:
            found = self._lookup_live(pid)
            hit: dict[str, Any] = {"id": pid, "distance": dist, "source": src}
            if found:
                if with_payload:
                    hit["payload"] = found[1]
                if with_vector:
                    hit["vector"] = found[0]
            return hit

        if mode == "bm25":
            bhits = rank_bm25(filtered_docs, str(text or ""), k=k)
            hits = [build_hit(h.id, 1.0 / (1.0 + h.score), "bm25") for h in bhits]
            return {
                "hits": hits,
                "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 3),
                "indexUsed": self.config["index"],
                "searchMode": "bm25",
                "evaluatedCount": len(filtered_docs),
                "filteredCount": filtered_count,
                "queryVector": qvec,
            }

        target_k = k * 3 if mode == "hybrid" else k
        if self.hnsw is not None:
            raw_hits = self.hnsw.search(
                qvec,
                k=target_k,
                ef=ef,
                predicate=(lambda pid: pid in filtered_docs) if has_filter else None,
            )
            vec_ranked = [(pid, dist, f"{(self._lookup_live(pid) or ([], {}, 'mutable'))[2]}:hnsw") for pid, dist in raw_hits]
        else:
            scored: list[tuple[float, str, str]] = []
            for pid in filtered_docs:
                found = self._lookup_live(pid)
                if not found:
                    continue
                scored.append((_compute_distance(qvec, found[0], self.config["metric"]), pid, found[2]))
            scored.sort(key=lambda item: (item[0], item[1]))
            vec_ranked = [(pid, dist, src) for dist, pid, src in scored[:target_k]]

        if mode == "hybrid" and text and text.strip():
            bhits = rank_bm25(filtered_docs, text, k=target_k)
            fused = reciprocal_rank_fusion(
                [(pid, dist) for pid, dist, _ in vec_ranked],
                [(h.id, h.score) for h in bhits],
                top_k=k,
            )
            src_lookup = {pid: src for pid, _, src in vec_ranked}
            hits = [
                build_hit(
                    fh.id,
                    fh.vector_distance if fh.vector_distance is not None else max(0.0, 1.0 - fh.rrf_score),
                    f"{src_lookup.get(fh.id, 'bm25')}:rrf",
                )
                for fh in fused
            ]
        else:
            hits = [build_hit(pid, dist, src) for pid, dist, src in vec_ranked[:k]]

        return {
            "hits": hits,
            "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 3),
            "indexUsed": self.config["index"],
            "searchMode": mode,
            "evaluatedCount": len(filtered_docs),
            "filteredCount": filtered_count,
            "queryVector": qvec,
        }

    def list_live_points(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                out.append({"id": pid, "vector": found[0], "payload": found[1], "source": found[2]})
        return out

    def get_hnsw_graph_snapshot(self, max_nodes: int = 120) -> dict[str, Any]:
        params = self.config["hnsw"]
        if self.hnsw is None:
            return {
                "collection": self.name,
                "indexType": "flat",
                "maxLevel": 0,
                "entryPointId": None,
                "m": params["m"],
                "efConstruction": params["efConstruction"],
                "efSearch": params["efSearch"],
                "nodes": [],
                "edges": [],
            }

        snap = self.hnsw.export_graph_snapshot(max_nodes=max_nodes)
        live_nodes = snap["nodes"]
        vecs: list[list[float]] = []
        for n in live_nodes:
            found = self._lookup_live(n["id"])
            vecs.append(found[0] if found else [0.0] * self.config["dimension"])
        coords = project_pca_2d(vecs) if vecs else []
        xs = [c[0] for c in coords] or [0.0]
        ys = [c[1] for c in coords] or [0.0]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = (max_x - min_x) or 1.0
        span_y = (max_y - min_y) or 1.0

        nodes_out: list[dict[str, Any]] = []
        for i, n in enumerate(live_nodes):
            found = self._lookup_live(n["id"])
            plain = _to_plain_payload(found[1]) if found else {}
            label = str(plain.get("title") or n["id"])
            cx, cy = coords[i] if i < len(coords) else (0.0, 0.0)
            nodes_out.append(
                {
                    "id": n["id"],
                    "level": n["level"],
                    "x": (cx - min_x) / span_x,
                    "y": (cy - min_y) / span_y,
                    "isEntryPoint": bool(n["isEntry"]),
                    "label": label,
                }
            )
        edges_out = [
            {"from": e["source"], "to": e["target"], "layer": e["layer"]}
            for e in snap["edges"]
        ]
        return {
            "collection": self.name,
            "indexType": "hnsw",
            "maxLevel": snap["maxLevel"],
            "entryPointId": snap["entryPoint"],
            "m": params["m"],
            "efConstruction": params["efConstruction"],
            "efSearch": params["efSearch"],
            "nodes": nodes_out,
            "edges": edges_out,
        }

    def export_snapshot(self) -> dict[str, Any]:
        points = []
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                points.append({"id": pid, "vector": found[0], "payload": _to_plain_payload(found[1])})
        return {
            "format": "collkal-snapshot-v1",
            "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": self.config,
            "points": points,
        }

    def infer_payload_schema(self, required_ratio: float = 0.99) -> dict[str, Any]:
        samples: list[dict[str, Any]] = []
        for pid in sorted(self.id_index.keys()):
            found = self._lookup_live(pid)
            if found:
                samples.append(_to_plain_payload(found[1]))

        inferred = infer_schema(self.name, samples, required_ratio=required_ratio)
        total = len(samples)
        all_keys: set[str] = set()
        present_counts: dict[str, int] = {}
        null_keys: set[str] = set()
        observed_types: dict[str, set[str]] = {}
        sample_values: dict[str, list[str]] = {}

        for doc in samples:
            for key, value in doc.items():
                all_keys.add(key)
                if value is None:
                    null_keys.add(key)
                    continue
                present_counts[key] = present_counts.get(key, 0) + 1
                observed_types.setdefault(key, set()).add(_infer_type_name(value))
                preview_list = sample_values.setdefault(key, [])
                if len(preview_list) < 3:
                    preview = json.dumps(value) if not isinstance(value, str) else value
                    if len(preview) > 64:
                        preview = preview[:61] + "..."
                    if preview not in preview_list:
                        preview_list.append(preview)

        fields: list[dict[str, Any]] = []
        for key in sorted(all_keys):
            spec = inferred.fields.get(key)
            cnt = present_counts.get(key, 0)
            fields.append(
                {
                    "name": key,
                    "type": spec.field_type if spec else "null",
                    "required": bool(spec.required) if spec else False,
                    "presentCount": cnt,
                    "coveragePct": round((cnt / total) * 100.0, 1) if total > 0 else 0.0,
                    "observedTypes": sorted(observed_types.get(key, set())),
                    "hasNulls": key in null_keys,
                    "sampleValues": sample_values.get(key, []),
                }
            )

        return {
            "collection": self.name,
            "totalPoints": total,
            "requiredRatio": required_ratio,
            "fieldCount": len(fields),
            "fields": fields,
        }

    def run_wal_doctor(self) -> dict[str, Any]:
        report = inspect_collection(self.dir)
        has_error = any(i.severity == "error" for i in report.issues)
        has_warning = any(i.severity == "warning" for i in report.issues)
        return {
            "collection": self.name,
            "healthy": not has_error,
            "status": "error" if has_error else ("warning" if has_warning else "healthy"),
            "manifestGeneration": report.manifest_generation,
            "walRecords": report.wal_records,
            "walCorruptLines": report.wal_corrupt_lines,
            "totalBytes": report.total_bytes,
            "segments": [
                {
                    "segmentId": s.segment_id,
                    "rowCount": s.row_count,
                    "vectorBytes": s.vector_bytes,
                    "crcValid": s.crc_valid,
                    "tombstones": s.tombstones,
                    "referencedInManifest": s.referenced_in_manifest,
                }
                for s in report.segments
            ],
            "issues": [
                {"severity": i.severity, "scope": i.scope, "message": i.message}
                for i in report.issues
            ],
            "checkedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def get_snapshot(self) -> dict[str, Any]:
        sealed_snaps = []
        tombs = set(self.epoch_tombstones)
        for seg in self.sealed:
            live_rows = sum(
                1
                for r, pid in enumerate(seg["ids"])
                if self.id_index.get(pid) == ("sealed", seg["id"], r)
            )
            tombs.update(seg["tombstones"])
            sealed_snaps.append(
                {
                    "id": seg["id"],
                    "rowCount": len(seg["ids"]),
                    "liveRowCount": live_rows,
                    "tombstones": seg["tombstones"],
                    "meta": seg["meta"],
                }
            )
        unsynced = sum(1 for r in self.wal_records if r.get("kind") != "corruptedTail" and not r.get("synced", True))
        snap: dict[str, Any] = {
            "name": self.name,
            "config": self.config,
            "durability": self.durability,
            "liveCount": self.count(),
            "tombstoneCount": len(tombs),
            "mutableCount": len(self.mutable),
            "sealedSegments": sealed_snaps,
            "manifest": self.manifest,
            "walRecords": self.wal_records,
            "unsyncedWalCount": unsynced,
            "nextSegmentId": self.next_segment_id,
            "hasUnsealedData": bool(self.mutable or self.epoch_tombstones),
            "recoveryReport": self.recovery,
        }
        if self.hnsw is not None:
            st = self.hnsw.stats()
            snap["hnswStats"] = {
                "nodeCount": st["liveNodes"],
                "maxLevel": st["maxLevel"],
                "m": st["m"],
                "efConstruction": st["efConstruction"],
                "efSearch": st["efSearch"],
            }
        return snap


class WorkbenchDatabase:
    def __init__(self, root: Path, durability: str = "strict") -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "collections").mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
        self.db_meta_path = self.root / "DB_META.json"
        self.catalog_path = self.root / "CATALOG.json"
        self._lock_path = self.root / ".collkal.lock"
        self._lock_fd: int | None = None
        self.config: dict[str, Any] = {
            "durability": durability,
            "compute": "cpu",
            "mutableSegmentMaxPoints": 10000,
            "mutableSegmentMaxBytes": 64 * 1024 * 1024,
            "tombstoneRatioCompact": 0.2,
        }
        self._collections: dict[str, WorkbenchCollection] = {}

        self._acquire_lock()
        try:
            if self.db_meta_path.exists() and self.catalog_path.exists():
                meta = json.loads(self.db_meta_path.read_text(encoding="utf-8"))
                fmt = meta.get("engineFormat")
                if fmt and fmt != PYTHON_ENGINE_FORMAT:
                    raise CollkalError(
                        "incompatibleFormat",
                        f"Database uses '{fmt}' format; refusing to open from Python workbench.",
                    )
                if isinstance(meta.get("config"), dict):
                    self.config.update(meta["config"])
                catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
                if isinstance(catalog.get("collections"), list):
                    raise CollkalError(
                        "incompatibleFormat",
                        "CATALOG.json uses C++ array format; refusing to open from Python workbench.",
                    )
                for name in catalog.get("collections", {}):
                    cmeta_path = self.root / "collections" / name / "COLL_META.json"
                    if not cmeta_path.exists():
                        continue
                    cmeta = json.loads(cmeta_path.read_text(encoding="utf-8"))
                    self._collections[name] = WorkbenchCollection(
                        self.root,
                        cmeta["config"],
                        self.config["durability"],
                        next_segment_id=int(cmeta.get("nextSegmentId", 1)),
                        mutable_segment_max_points=int(self.config.get("mutableSegmentMaxPoints", 10000)),
                    )
            else:
                self._persist_db_meta()
                self._persist_catalog()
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

    def close(self) -> None:
        try:
            for coll in self._collections.values():
                coll.fsync_wal()
        finally:
            self._collections.clear()
            self._release_lock()

    def _persist_db_meta(self) -> None:
        _write_json_atomic(
            self.db_meta_path,
            {
                "formatVersion": STORAGE_FORMAT_VERSION,
                "engineFormat": PYTHON_ENGINE_FORMAT,
                "config": self.config,
            },
        )

    def _persist_catalog(self) -> None:
        _write_json_atomic(
            self.catalog_path,
            {
                "formatVersion": STORAGE_FORMAT_VERSION,
                "collections": {name: f"collections/{name}" for name in sorted(self._collections)},
            },
        )

    def create_collection(self, cfg: dict[str, Any]) -> WorkbenchCollection:
        name = str(cfg.get("name", "")).strip()
        if name in self._collections:
            raise CollkalError("collectionExists", f"Collection '{name}' already exists")
        coll = WorkbenchCollection(self.root, cfg, self.config["durability"])
        coll._persist_meta()
        self._collections[name] = coll
        self._persist_catalog()
        return coll

    def drop_collection(self, name: str) -> None:
        if name not in self._collections:
            raise CollkalError("collectionNotFound", f"Collection '{name}' not found")
        del self._collections[name]
        shutil.rmtree(self.root / "collections" / name, ignore_errors=True)
        self._persist_catalog()

    def collection(self, name: str) -> WorkbenchCollection:
        if name not in self._collections:
            raise CollkalError("collectionNotFound", f"Collection '{name}' not found")
        return self._collections[name]

    def list_collections(self) -> list[str]:
        return sorted(self._collections.keys())

    def checkpoint(self) -> None:
        for coll in self._collections.values():
            if coll.mutable or coll.epoch_tombstones:
                coll.seal()

    def update_durability(self, level: str) -> None:
        self.config["durability"] = level
        self._persist_db_meta()

    def runtime_info(self) -> dict[str, Any]:
        rss_mb = 0.0
        try:
            import resource
            rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        except Exception:
            rss_mb = 0.0
        return {
            "nodeVersion": f"Python {platform.python_version()}",
            "platform": sys.platform,
            "arch": platform.machine(),
            "pid": os.getpid(),
            "storageRoot": str(self.root),
            "uptimeSeconds": round(time.time() - self.started_at, 1),
            "rssMB": rss_mb,
        }

    def list_disk_files(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.name == ".collkal.lock":
                continue
            rel = str(path.relative_to(self.root))
            size = path.stat().st_size
            is_bin = path.suffix.lower() == ".bin"
            if is_bin:
                preview = f"Binary Float32LE ({size} bytes)"
                if size >= 4:
                    with open(path, "rb") as fh:
                        fh.seek(size - 4)
                        crc = struct.unpack("<I", fh.read(4))[0]
                    preview += f" • Trailer CRC-32: {_format_hex_crc(crc)}"
                content = preview
            else:
                # Never expose raw file contents in /api/state or mutation responses (audit C4).
                content = f"{path.suffix.lstrip('.').upper() or 'DATA'} file ({size} bytes) — contents omitted from state response."
            entries.append({"path": rel, "bytes": size, "isBinary": is_bin, "content": content})
        return entries

    def state_response(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "storagePath": str(self.root),
            "runtime": self.runtime_info(),
            "collections": [self._collections[n].get_snapshot() for n in self.list_collections()],
            "diskFiles": self.list_disk_files(),
        }


def seed_initial_collections(db: WorkbenchDatabase) -> None:
    if db.list_collections():
        return
    kb = db.create_collection(
        {
            "name": "knowledge-base",
            "dimension": 64,
            "metric": "cosine",
            "index": "hnsw",
            "normalizeVectors": True,
            "hnsw": {"m": 16, "efConstruction": 100, "efSearch": 64},
        }
    )
    docs = [
        ("wal-recovery", "WAL Crash Recovery & Durability", "storage", 2026, "Append-only write-ahead log with CRC-32 checksums truncates torn tails automatically on reopen."),
        ("compaction-tombstones", "Segment Compaction & Tombstones", "storage", 2026, "Compaction merges multiple sealed VECTORS.bin segments, drops tombstones, and atomically publishes MANIFEST.json."),
        ("hnsw-layers", "HNSW Multi-Layer Graph Search", "search", 2026, "Hierarchical Navigable Small World graph descends from sparse upper layers into dense layer 0 beam search."),
        ("hybrid-rrf", "Hybrid Vector + BM25 RRF Search", "search", 2026, "Reciprocal Rank Fusion combines dense cosine similarity with exact Okapi BM25 keyword rankings locally."),
        ("sq8-quantization", "Scalar Quantization (SQ8)", "compression", 2026, "Affine uint8 per-dimension quantization cuts vector memory by 4x with minimal recall loss."),
        ("pq-adc", "Product Quantization & ADC Tables", "compression", 2026, "Product Quantization splits vectors into subspaces trained via k-means++ and scores queries via lookup tables."),
        ("ivf-flat", "IVFFlat Inverted File Index", "search", 2026, "Voronoi cell partitioning with configurable nlist and nprobe balances query speed against recall."),
        ("metadata-filters", "Metadata Payload Filtering", "query", 2026, "Structured AND/OR filters support eq, neq, gt, gte, lt, lte, contains, and in predicates."),
        ("snapshots-backup", "Collection Snapshots & Restore", "operations", 2026, "Portable collkal-snapshot-v1 JSON bundles export vectors, payloads, and config for backup and restore."),
        ("gpu-acceleration", "WebGPU, CUDA & Metal Compute", "performance", 2026, "Automatic GPU backend dispatch accelerates batch distance scans with transparent CPU fallback."),
        ("chunking-ingest", "Bulk JSON, CSV & Markdown Chunking", "ingestion", 2026, "Heading-aware Markdown splitting and sliding-window chunking prepare local documents for upsert."),
        ("c-abi-ffi", "C++20 Engine & C ABI Bindings", "runtime", 2026, "Header-only C++20 engine exposes a clean C ABI for Python ctypes, Rust, Go, and embedded systems."),
    ]
    kb.upsert(
        [
            {
                "id": did,
                "text": f"{title} {text}",
                "payload": {"title": title, "category": cat, "year": year, "text": text},
            }
            for did, title, cat, year, text in docs
        ]
    )
    kb.seal()

    demo = db.create_collection(
        {
            "name": "demo-3d",
            "dimension": 3,
            "metric": "cosine",
            "index": "hnsw",
            "normalizeVectors": True,
            "hnsw": {"m": 4, "efConstruction": 64, "efSearch": 32},
        }
    )
    demo.upsert(
        [
            {"id": "axis-x", "vector": [1.0, 0.0, 0.0], "payload": {"label": "X Basis", "group": "basis"}},
            {"id": "axis-y", "vector": [0.0, 1.0, 0.0], "payload": {"label": "Y Basis", "group": "basis"}},
            {"id": "axis-z", "vector": [0.0, 0.0, 1.0], "payload": {"label": "Z Basis", "group": "basis"}},
            {"id": "diag-xy", "vector": [0.7, 0.7, 0.05], "payload": {"label": "XY Diagonal", "group": "mix"}},
        ]
    )
    demo.seal()


def _run_workbench_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    count = max(32, min(5000, int(cfg.get("vectorCount", 500))))
    dim = max(2, min(256, int(cfg.get("dimension", 32))))
    queries = max(5, min(100, int(cfg.get("queries", 20))))
    k = max(1, min(50, int(cfg.get("k", 10))))
    metric = str(cfg.get("metric", "cosine"))
    m = max(4, min(64, int(cfg.get("m", 16))))
    ef_c = max(16, min(400, int(cfg.get("efConstruction", 100))))
    ef_s = max(8, min(256, int(cfg.get("efSearch", 48))))

    rng = random.Random(42)
    def rand_vec() -> list[float]:
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    data = [rand_vec() for _ in range(count)]
    qvecs = [rand_vec() for _ in range(queries)]
    ids = [f"p-{i}" for i in range(count)]

    t_build = time.perf_counter()
    hnsw = HNSWIndex(dim, metric=metric, m=m, ef_construction=ef_c, ef_search=ef_s, seed=42)
    for pid, vec in zip(ids, data):
        hnsw.upsert(pid, vec)
    build_ms = (time.perf_counter() - t_build) * 1000.0

    flat_lats: list[float] = []
    hnsw_lats: list[float] = []
    hits = 0
    for q in qvecs:
        t0 = time.perf_counter()
        exact = sorted(range(count), key=lambda i: _compute_distance(q, data[i], metric))[:k]
        flat_lats.append((time.perf_counter() - t0) * 1000.0)
        truth = {ids[i] for i in exact}

        t1 = time.perf_counter()
        approx = hnsw.search(q, k=k, ef=ef_s)
        hnsw_lats.append((time.perf_counter() - t1) * 1000.0)
        hits += len({pid for pid, _ in approx} & truth)

    flat_lats.sort()
    hnsw_lats.sort()

    def _pct(values: list[float], p: float) -> float:
        idx = (len(values) - 1) * (p / 100.0)
        lo = int(math.floor(idx))
        hi = min(len(values) - 1, int(math.ceil(idx)))
        if lo == hi:
            return values[lo]
        frac = idx - lo
        return values[lo] + (values[hi] - values[lo]) * frac

    flat_avg = sum(flat_lats) / len(flat_lats)
    hnsw_avg = sum(hnsw_lats) / len(hnsw_lats)
    return {
        "config": {
            "vectorCount": count,
            "dimension": dim,
            "queries": queries,
            "k": k,
            "metric": metric,
            "m": m,
            "efConstruction": ef_c,
            "efSearch": ef_s,
        },
        "hnswBuildMs": round(build_ms, 2),
        "flatAvgMs": round(flat_avg, 3),
        "flatP50Ms": round(_pct(flat_lats, 50.0), 3),
        "flatP95Ms": round(_pct(flat_lats, 95.0), 3),
        "flatP99Ms": round(_pct(flat_lats, 99.0), 3),
        "flatQps": round(1000.0 / max(1e-6, flat_avg), 1),
        "hnswAvgMs": round(hnsw_avg, 3),
        "hnswP50Ms": round(_pct(hnsw_lats, 50.0), 3),
        "hnswP95Ms": round(_pct(hnsw_lats, 95.0), 3),
        "hnswP99Ms": round(_pct(hnsw_lats, 99.0), 3),
        "hnswQps": round(1000.0 / max(1e-6, hnsw_avg), 1),
        "speedup": round(flat_avg / max(1e-6, hnsw_avg), 2),
        "recallAtK": round(hits / max(1, queries * k), 4),
        "memoryEstimateKB": round((count * dim * 4 * 1.25) / 1024.0, 1),
        "nodeVersion": f"Python {platform.python_version()}",
    }


def _benchmark_history_path(root: Path) -> Path:
    return root / "BENCHMARK_HISTORY.json"


def _load_benchmark_history(root: Path) -> dict[str, Any]:
    hpath = _benchmark_history_path(root)
    if not hpath.exists():
        return {"nextRunNumber": 1, "history": []}
    try:
        raw = json.loads(hpath.read_text(encoding="utf-8"))
        history = raw.get("history", []) if isinstance(raw, dict) else []
        if not isinstance(history, list):
            history = []
        next_num = int(raw.get("nextRunNumber", len(history) + 1)) if isinstance(raw, dict) else len(history) + 1
        return {"nextRunNumber": max(1, next_num), "history": history[:MAX_BENCHMARK_HISTORY]}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {"nextRunNumber": 1, "history": []}


def _append_benchmark_history(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    store = _load_benchmark_history(root)
    run_number = int(store["nextRunNumber"])
    entry = {
        **result,
        "runNumber": run_number,
        "timestamp": time.strftime("%H:%M:%S"),
        "recordedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    updated = [entry, *store["history"]][:MAX_BENCHMARK_HISTORY]
    _write_json_atomic(
        _benchmark_history_path(root),
        {"nextRunNumber": run_number + 1, "history": updated},
    )
    return entry


def _clear_benchmark_history(root: Path) -> None:
    _write_json_atomic(
        _benchmark_history_path(root),
        {"nextRunNumber": 1, "history": []},
    )


def serve_workbench(root_path: str | Path, *, host: str = "127.0.0.1", port: int = 0) -> None:
    root = Path(root_path).resolve()
    state_lock = threading.Lock()
    db_holder: dict[str, WorkbenchDatabase] = {"db": WorkbenchDatabase(root)}
    lab_service = LabService(root)
    seed_initial_collections(db_holder["db"])
    repo_root = Path(__file__).resolve().parents[2]

    required_token = os.environ.get("COLLKAL_WORKBENCH_TOKEN", "").strip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, data: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self, *, path: str, method: str) -> bool:
            if path == "/api/health" and method == "GET":
                return True
            if required_token:
                auth = (self.headers.get("Authorization") or "").strip()
                bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                hdr_tok = (self.headers.get("X-Collkal-Token") or "").strip()
                supplied = bearer or hdr_tok
                if not supplied or not hmac.compare_digest(supplied, required_token):
                    self._send(401, {"error": "Authentication token required", "code": "unauthorized"})
                    return False
            if method in ("POST", "PUT", "PATCH", "DELETE"):
                origin = (self.headers.get("Origin") or "").strip()
                if origin:
                    origin_host = urlparse(origin).netloc.lower()
                    fwd_host = (self.headers.get("X-Forwarded-Host") or "").split(",", 1)[0].strip().lower()
                    expected_host = fwd_host or (self.headers.get("Host") or "").strip().lower()
                    if not origin_host or not expected_host or origin_host != expected_host:
                        self._send(403, {"error": "Cross-origin request blocked", "code": "forbiddenOrigin"})
                        return False
            if method in ("POST", "PUT", "PATCH"):
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    ct = (self.headers.get("Content-Type") or "").lower()
                    if not ct.startswith("application/json"):
                        self._send(415, {"error": "Content-Type must be application/json", "code": "unsupportedMediaType"})
                        return False
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, CollkalError):
                status_map = {
                    "collectionNotFound": 404,
                    "collectionExists": 409,
                    "corrupted": 500,
                    "incompatibleFormat": 409,
                    "locked": 423,
                    "closed": 409,
                }
                self._send(status_map.get(exc.code, 400), {"error": str(exc), "code": exc.code})
                return
            self._send(500, {"error": str(exc)})

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path).rstrip("/") or "/"
            if not self._authorized(path=path, method="GET"):
                return
            qs = parse_qs(parsed.query)
            try:
                with state_lock:
                    db = db_holder["db"]
                    if path == "/api/health":
                        self._send(200, {"ok": True, "runtime": db.runtime_info()})
                        return
                    if path == "/api/compute":
                        info = detect_gpu_backend()
                        cuda_ok = shutil.which("nvcc") is not None
                        self._send(
                            200,
                            {
                                "cpuModel": platform.processor() or f"{platform.machine()} CPU",
                                "cpuCores": os.cpu_count() or 1,
                                "cudaCompilerAvailable": cuda_ok,
                                "pythonBackend": info.backend,
                                "pythonDeviceName": info.device_name,
                                "pythonGpuAvailable": info.gpu_available,
                                "pythonReason": info.reason,
                            },
                        )
                        return
                    if path == "/api/state":
                        self._send(200, db.state_response())
                        return
                    if path == "/api/collections":
                        self._send(200, {"collections": [db.collection(n).get_snapshot() for n in db.list_collections()]})
                        return
                    m = re.match(r"^/api/collections/([^/]+)/points$", path)
                    if m:
                        c = db.collection(m.group(1))
                        self._send(200, {"collection": c.name, "points": c.list_live_points(), "snapshot": c.get_snapshot()})
                        return
                    m = re.match(r"^/api/collections/([^/]+)/hnsw-graph$", path)
                    if m:
                        c = db.collection(m.group(1))
                        max_nodes = max(8, min(250, int(qs.get("maxNodes", ["120"])[0])))
                        self._send(200, c.get_hnsw_graph_snapshot(max_nodes))
                        return
                    m = re.match(r"^/api/collections/([^/]+)/export$", path)
                    if m:
                        c = db.collection(m.group(1))
                        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", c.name)
                        self._send(
                            200,
                            c.export_snapshot(),
                            {"Content-Disposition": f'attachment; filename="{safe}-snapshot.json"'},
                        )
                        return
                    if path == "/api/benchmark/history":
                        self._send(200, _load_benchmark_history(root))
                        return
                    m = re.match(r"^/api/collections/([^/]+)/schema$", path)
                    if m:
                        c = db.collection(m.group(1))
                        self._send(200, c.infer_payload_schema())
                        return
                    m = re.match(r"^/api/collections/([^/]+)/wal-doctor$", path)
                    if m:
                        c = db.collection(m.group(1))
                        self._send(200, c.run_wal_doctor())
                        return
                    m = re.match(r"^/api/collections/([^/]+)/lab/versions$", path)
                    if m:
                        c = db.collection(m.group(1))
                        self._send(200, lab_service.list_versions(c))
                        return
                    m = re.match(r"^/api/collections/([^/]+)/lab/versions/diff$", path)
                    if m:
                        c = db.collection(m.group(1))
                        from_ref = str(qs.get("from", [""])[0])
                        to_ref = str(qs.get("to", [""])[0])
                        self._send(200, lab_service.diff_versions(c, from_ref, to_ref))
                        return
                self._send(404, {"error": f"Unknown route: {path}"})
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

        def do_DELETE(self) -> None:  # noqa: N802
            path = unquote(urlparse(self.path).path).rstrip("/") or "/"
            if not self._authorized(path=path, method="DELETE"):
                return
            try:
                with state_lock:
                    db = db_holder["db"]
                    if path == "/api/benchmark/history":
                        _clear_benchmark_history(root)
                        self._send(200, {"cleared": True, "history": []})
                        return
                    m = re.match(r"^/api/collections/([^/]+)$", path)
                    if m:
                        name = m.group(1)
                        db.drop_collection(name)
                        self._send(200, {"dropped": name, "state": db.state_response()})
                        return
                self._send(404, {"error": f"Unknown route: {path}"})
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            path = unquote(urlparse(self.path).path).rstrip("/") or "/"
            if not self._authorized(path=path, method="POST"):
                return
            try:
                body = self._read_json()
                if path == "/api/benchmark":
                    bench = _run_workbench_benchmark(body)
                    with state_lock:
                        entry = _append_benchmark_history(root, bench)
                    self._send(200, entry)
                    return
                if path == "/api/quickstart":
                    with tempfile.TemporaryDirectory() as tmp:
                        qdb = WorkbenchDatabase(Path(tmp), durability="strict")
                        docs = qdb.create_collection({"name": "documents", "dimension": 3, "metric": "cosine", "index": "flat", "normalizeVectors": True})
                        docs.upsert([
                            {"id": "intro", "vector": [1, 0, 0], "payload": {"title": "Introduction"}},
                            {"id": "guide", "vector": [0.9, 0.1, 0], "payload": {"title": "User Guide"}},
                            {"id": "api", "vector": [0, 1, 0], "payload": {"title": "API Reference"}},
                        ])
                        res = docs.search(vector=[1, 0.05, 0], text=None, k=2, with_payload=True, with_vector=False, ef=None, flt=None, mode="vector")
                        docs.seal()
                        lines = [
                            f"Python {platform.python_version()} (Collkal Unified Backend)",
                            'Created collection "documents" (dim=3, metric=cosine, index=flat).',
                            "Upserted 3 points into WAL and sealed binary VECTORS.bin + CRC-32.",
                        ]
                        for h in res["hits"]:
                            lines.append(f"  {h['id']}  distance={h['distance']:.6f}")
                        self._send(200, {"lines": lines})
                    return
                if path == "/api/quickstart/python":
                    proc = subprocess.run(
                        [sys.executable, str(repo_root / "python" / "examples" / "quickstart.py")],
                        cwd=str(repo_root),
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    out = "\n".join(x for x in (proc.stdout, proc.stderr) if x).strip()
                    self._send(200, {"lines": out.splitlines() or ["Python QuickStart completed."]})
                    return
                if path == "/api/quickstart/cpp":
                    with tempfile.TemporaryDirectory() as tmp:
                        bin_path = Path(tmp) / "CollkalExample"
                        cxx = os.environ.get("CXX", "g++")
                        c = subprocess.run(
                            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", f"-I{repo_root / 'cpp' / 'include'}", str(repo_root / "cpp" / "examples" / "quickstart.cpp"), "-o", str(bin_path)],
                            capture_output=True,
                            text=True,
                            timeout=20,
                        )
                        if c.returncode != 0:
                            raise RuntimeError(c.stderr or c.stdout)
                        r = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=10)
                        out = "\n".join(x for x in (r.stdout, r.stderr) if x).strip()
                        self._send(200, {"lines": out.splitlines() or ["C++20 QuickStart completed."]})
                    return

                with state_lock:
                    db = db_holder["db"]
                    if path == "/api/collections":
                        created = db.create_collection(body)
                        self._send(201, {"collection": created.get_snapshot(), "state": db.state_response()})
                        return
                    if path == "/api/collections/import":
                        if body.get("format") != "collkal-snapshot-v1" or not isinstance(body.get("config"), dict):
                            raise CollkalError("invalidArgument", "Invalid Collkal snapshot (expected collkal-snapshot-v1)")
                        cfg = dict(body["config"])
                        if body.get("overrideName"):
                            cfg["name"] = str(body["overrideName"]).strip()
                        created = db.create_collection(cfg)
                        pts = body.get("points") or []
                        if pts:
                            created.upsert(pts)
                        self._send(201, {"collection": created.get_snapshot(), "restoredPoints": len(pts), "state": db.state_response()})
                        return
                    if path == "/api/database/checkpoint":
                        db.checkpoint()
                        self._send(200, {"ok": True, "state": db.state_response()})
                        return
                    if path == "/api/database/reopen":
                        db_holder["db"].close()
                        db_holder["db"] = WorkbenchDatabase(root)
                        self._send(200, {"reopened": True, "state": db_holder["db"].state_response()})
                        return
                    if path == "/api/database/durability":
                        lvl = str(body.get("durability", ""))
                        if lvl not in ("relaxed", "balanced", "strict"):
                            raise CollkalError("invalidArgument", "Durability must be relaxed, balanced, or strict")
                        db.update_durability(lvl)
                        db.close()
                        db_holder["db"] = WorkbenchDatabase(root)
                        self._send(200, {"durability": lvl, "state": db_holder["db"].state_response()})
                        return

                    m = re.match(r"^/api/collections/([^/]+)/(upsert|delete|search|seal|compact|torn-wal)$", path)
                    if m:
                        coll = db.collection(m.group(1))
                        action = m.group(2)
                        if action == "upsert":
                            pts = body.get("points") or []
                            if not pts:
                                raise CollkalError("invalidArgument", "Non-empty points array required")
                            coll.upsert(pts)
                            self._send(200, {"upserted": len(pts), "points": coll.list_live_points(), "state": db.state_response()})
                            return
                        if action == "delete":
                            ids = [str(x) for x in (body.get("ids") or [])]
                            coll.delete(ids)
                            self._send(200, {"deleted": len(ids), "points": coll.list_live_points(), "state": db.state_response()})
                            return
                        if action == "search":
                            mode = str(body.get("mode", "vector"))
                            if mode not in ("vector", "bm25", "hybrid"):
                                mode = "vector"
                            res = coll.search(
                                vector=body.get("vector"),
                                text=body.get("text"),
                                k=max(1, int(body.get("k", 5))),
                                with_payload=bool(body.get("withPayload", True)),
                                with_vector=bool(body.get("withVector", False)),
                                ef=int(body["ef"]) if isinstance(body.get("ef"), (int, float)) else None,
                                flt=body.get("filter"),
                                mode=mode,
                            )
                            self._send(200, res)
                            return
                        if action == "seal":
                            sealed = coll.seal()
                            self._send(200, {"sealed": sealed, "points": coll.list_live_points(), "state": db.state_response()})
                            return
                        if action == "compact":
                            rep = coll.compact()
                            self._send(200, {"report": rep, "points": coll.list_live_points(), "state": db.state_response()})
                            return
                        if action == "torn-wal":
                            coll.inject_torn_wal()
                            self._send(200, {"injected": True, "state": db.state_response()})
                            return
                    m = re.match(r"^/api/collections/([^/]+)/lab/(tuner|codecs|anomalies|plan|versions/commit|versions/rollback)$", path)
                    if m:
                        coll = db.collection(m.group(1))
                        action = m.group(2)
                        if action == "tuner":
                            self._send(200, lab_service.run_tuner(coll, body))
                            return
                        if action == "codecs":
                            self._send(200, lab_service.run_codec_comparison(coll))
                            return
                        if action == "anomalies":
                            self._send(200, lab_service.run_anomaly_scan(coll, body))
                            return
                        if action == "plan":
                            self._send(200, lab_service.run_plan_and_cache(coll, body))
                            return
                        if action == "versions/commit":
                            self._send(201, lab_service.commit_version(coll, body))
                            return
                        if action == "versions/rollback":
                            target_ref = str(body.get("targetRef") or "")
                            res = lab_service.rollback_version(coll, target_ref)
                            res["state"] = db.state_response()
                            self._send(200, res)
                            return
                self._send(404, {"error": f"Unknown route: {path}"})
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

    server = ThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_address[1]
    print(f"COLLKAL_WORKBENCH_PORT={actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with state_lock:
            db_holder["db"].close()
        server.server_close()
