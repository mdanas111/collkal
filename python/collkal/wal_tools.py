"""Write-Ahead Log (WAL) inspection, verification, and repair utilities.

Supports Collkal's binary framed WAL format (magic + version + op + length +
payload + CRC-32 trailer) as well as diagnostic helpers for torn-tail
detection, safe truncation planning, compaction cost modeling, and hex dumps.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

WAL_MAGIC = b"CKWL"
WAL_VERSION = 1
WAL_HEADER_FMT = "<4sBBHI"
WAL_HEADER_SIZE = struct.calcsize(WAL_HEADER_FMT)
WAL_CRC_SIZE = 4

OP_UPSERT = 1
OP_DELETE = 2
OP_CHECKPOINT = 3
OP_METADATA = 4

OP_NAMES: dict[int, str] = {
    OP_UPSERT: "UPSERT",
    OP_DELETE: "DELETE",
    OP_CHECKPOINT: "CHECKPOINT",
    OP_METADATA: "METADATA",
}


@dataclass(frozen=True)
class WalFrame:
    """Single decoded WAL frame."""

    index: int
    offset: int
    length: int
    version: int
    op: int
    flags: int
    payload: bytes
    expected_crc: int
    actual_crc: int

    @property
    def op_name(self) -> str:
        return OP_NAMES.get(self.op, f"UNKNOWN({self.op})")

    @property
    def crc_valid(self) -> bool:
        return self.expected_crc == self.actual_crc

    def decode_json(self) -> dict[str, object]:
        """Parse frame payload as UTF-8 JSON object."""
        data = json.loads(self.payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("WAL JSON payload must be an object")
        return data


@dataclass(frozen=True)
class WalScanResult:
    """Outcome of scanning a WAL buffer or file."""

    total_bytes: int
    valid_bytes: int
    frames: tuple[WalFrame, ...]
    corrupt_offset: int | None
    corrupt_reason: str | None

    @property
    def is_clean(self) -> bool:
        return self.corrupt_offset is None and self.valid_bytes == self.total_bytes

    @property
    def trailing_bytes(self) -> int:
        return max(0, self.total_bytes - self.valid_bytes)


@dataclass(frozen=True)
class RepairPlan:
    """Recommended non-destructive repair action for a WAL file."""

    action: Literal["none", "truncate", "quarantine"]
    truncate_to: int
    bytes_dropped: int
    valid_frames: int
    reason: str


@dataclass(frozen=True)
class CompactionEstimate:
    """Estimated benefits and I/O cost of compacting live vs. tombstone ops."""

    total_records: int
    live_ids: int
    tombstones: int
    overwritten_versions: int
    dead_ratio: float
    estimated_bytes_before: int
    estimated_bytes_after: int
    reclaimed_bytes: int
    recommended: bool


def encode_frame(op: int, payload: bytes | dict[str, object], flags: int = 0, version: int = WAL_VERSION) -> bytes:
    """Encode a WAL frame with header, payload, and CRC-32 trailer."""
    if isinstance(payload, dict):
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    else:
        raw = bytes(payload)
    if op < 0 or op > 255:
        raise ValueError("op must fit in uint8")
    if version < 0 or version > 255:
        raise ValueError("version must fit in uint8")
    if flags < 0 or flags > 65535:
        raise ValueError("flags must fit in uint16")
    header = struct.pack(WAL_HEADER_FMT, WAL_MAGIC, version, op, flags, len(raw))
    body = header + raw
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def encode_frames(records: Sequence[tuple[int, bytes | dict[str, object]]]) -> bytes:
    """Encode a sequence of ``(op, payload)`` records into a WAL byte stream."""
    chunks = [encode_frame(op, payload) for op, payload in records]
    return b"".join(chunks)


def scan_wal_bytes(data: bytes) -> WalScanResult:
    """Scan a WAL byte buffer frame-by-frame, stopping at the first fault."""
    total = len(data)
    offset = 0
    index = 0
    frames: list[WalFrame] = []

    while offset < total:
        remaining = total - offset
        if remaining < WAL_HEADER_SIZE:
            return WalScanResult(
                total_bytes=total,
                valid_bytes=offset,
                frames=tuple(frames),
                corrupt_offset=offset,
                corrupt_reason="truncated_header",
            )
        magic, version, op, flags, payload_len = struct.unpack_from(WAL_HEADER_FMT, data, offset)
        if magic != WAL_MAGIC:
            return WalScanResult(
                total_bytes=total,
                valid_bytes=offset,
                frames=tuple(frames),
                corrupt_offset=offset,
                corrupt_reason="invalid_magic",
            )
        if version != WAL_VERSION:
            return WalScanResult(
                total_bytes=total,
                valid_bytes=offset,
                frames=tuple(frames),
                corrupt_offset=offset,
                corrupt_reason=f"unsupported_version:{version}",
            )
        frame_len = WAL_HEADER_SIZE + payload_len + WAL_CRC_SIZE
        if remaining < frame_len:
            return WalScanResult(
                total_bytes=total,
                valid_bytes=offset,
                frames=tuple(frames),
                corrupt_offset=offset,
                corrupt_reason="truncated_payload",
            )
        body = data[offset : offset + WAL_HEADER_SIZE + payload_len]
        payload = data[offset + WAL_HEADER_SIZE : offset + WAL_HEADER_SIZE + payload_len]
        (expected_crc,) = struct.unpack_from("<I", data, offset + WAL_HEADER_SIZE + payload_len)
        actual_crc = zlib.crc32(body) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            return WalScanResult(
                total_bytes=total,
                valid_bytes=offset,
                frames=tuple(frames),
                corrupt_offset=offset,
                corrupt_reason="crc_mismatch",
            )
        frames.append(
            WalFrame(
                index=index,
                offset=offset,
                length=frame_len,
                version=version,
                op=op,
                flags=flags,
                payload=payload,
                expected_crc=expected_crc,
                actual_crc=actual_crc,
            )
        )
        offset += frame_len
        index += 1

    return WalScanResult(
        total_bytes=total,
        valid_bytes=offset,
        frames=tuple(frames),
        corrupt_offset=None,
        corrupt_reason=None,
    )


def scan_wal_file(path: str | Path) -> WalScanResult:
    """Read and validate a WAL file from disk."""
    raw = Path(path).read_bytes()
    return scan_wal_bytes(raw)


def plan_repair(scan: WalScanResult) -> RepairPlan:
    """Build a safe repair plan from a WAL scan outcome."""
    if scan.is_clean:
        return RepairPlan(
            action="none",
            truncate_to=scan.total_bytes,
            bytes_dropped=0,
            valid_frames=len(scan.frames),
            reason="WAL is clean; no repair needed",
        )
    if scan.corrupt_offset == 0 and not scan.frames:
        return RepairPlan(
            action="quarantine",
            truncate_to=0,
            bytes_dropped=scan.total_bytes,
            valid_frames=0,
            reason=f"Corruption at byte 0 ({scan.corrupt_reason}); quarantine file for inspection",
        )
    return RepairPlan(
        action="truncate",
        truncate_to=scan.valid_bytes,
        bytes_dropped=scan.trailing_bytes,
        valid_frames=len(scan.frames),
        reason=f"Truncate torn tail at byte {scan.valid_bytes} ({scan.corrupt_reason})",
    )


def apply_repair(path: str | Path, backup: bool = True) -> RepairPlan:
    """Scan a WAL file and truncate trailing corruption atomically if needed."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    scan = scan_wal_bytes(raw)
    plan = plan_repair(scan)
    if plan.action == "none":
        return plan
    if backup:
        backup_path = file_path.with_suffix(file_path.suffix + ".bak")
        backup_path.write_bytes(raw)
    if plan.action == "truncate":
        tmp_path = file_path.with_suffix(file_path.suffix + ".repaired")
        tmp_path.write_bytes(raw[: plan.truncate_to])
        tmp_path.replace(file_path)
    return plan


def simulate_torn_tail(data: bytes, drop_bytes: int = 5) -> bytes:
    """Simulate a crash-induced partial write by trimming trailing bytes."""
    if drop_bytes < 0:
        raise ValueError("drop_bytes must be non-negative")
    if drop_bytes >= len(data):
        return b""
    return data[: len(data) - drop_bytes]


def simulate_bit_flip(data: bytes, offset: int, mask: int = 0x01) -> bytes:
    """Flip bits at ``offset`` to test CRC-32 corruption detection."""
    if not (0 <= offset < len(data)):
        raise IndexError("offset out of bounds")
    buf = bytearray(data)
    buf[offset] ^= mask & 0xFF
    return bytes(buf)


def estimate_compaction(
    scan: WalScanResult,
    avg_vector_bytes: int = 1536,
    dead_ratio_threshold: float = 0.25,
) -> CompactionEstimate:
    """Estimate reclaimed disk space if the WAL frames are compacted."""
    latest: dict[str, int] = {}
    size_by_id: dict[str, int] = {}
    overwritten = 0
    total_ops = 0

    for frame in scan.frames:
        if frame.op not in (OP_UPSERT, OP_DELETE):
            continue
        try:
            obj = frame.decode_json()
        except Exception:
            continue
        doc_id = str(obj.get("id", ""))
        if not doc_id:
            continue
        total_ops += 1
        if doc_id in latest:
            overwritten += 1
        latest[doc_id] = frame.op
        size_by_id[doc_id] = max(frame.length, avg_vector_bytes if frame.op == OP_UPSERT else 64)

    live_ids = sum(1 for op in latest.values() if op == OP_UPSERT)
    tombstones = sum(1 for op in latest.values() if op == OP_DELETE)
    dead_ops = total_ops - live_ids
    dead_ratio = dead_ops / total_ops if total_ops > 0 else 0.0
    bytes_before = sum(
        max(f.length, avg_vector_bytes if f.op == OP_UPSERT else 64)
        for f in scan.frames
        if f.op in (OP_UPSERT, OP_DELETE)
    )
    bytes_after = sum(size_by_id[doc_id] for doc_id, op in latest.items() if op == OP_UPSERT)
    reclaimed = max(0, bytes_before - bytes_after)
    return CompactionEstimate(
        total_records=total_ops,
        live_ids=live_ids,
        tombstones=tombstones,
        overwritten_versions=overwritten,
        dead_ratio=dead_ratio,
        estimated_bytes_before=bytes_before,
        estimated_bytes_after=bytes_after,
        reclaimed_bytes=reclaimed,
        recommended=dead_ratio >= dead_ratio_threshold and reclaimed > 0,
    )


def wal_summary(scan: WalScanResult) -> dict[str, object]:
    """Return a concise diagnostic dictionary describing a WAL scan."""
    op_counts: dict[str, int] = {}
    for frame in scan.frames:
        op_counts[frame.op_name] = op_counts.get(frame.op_name, 0) + 1
    return {
        "total_bytes": scan.total_bytes,
        "valid_bytes": scan.valid_bytes,
        "trailing_bytes": scan.trailing_bytes,
        "frame_count": len(scan.frames),
        "is_clean": scan.is_clean,
        "corrupt_offset": scan.corrupt_offset,
        "corrupt_reason": scan.corrupt_reason,
        "op_counts": op_counts,
    }


def hexdump(data: bytes, offset: int = 0, length: int = 128, width: int = 16) -> str:
    """Format a slice of bytes as a classic offset/hex/ASCII dump."""
    if width <= 0:
        raise ValueError("width must be positive")
    start = max(0, offset)
    end = min(len(data), start + max(0, length))
    lines: list[str] = []
    for pos in range(start, end, width):
        chunk = data[pos : pos + width]
        hex_part = " ".join(f"{b:02x}" for b in chunk).ljust(width * 3 - 1)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{pos:08x}  {hex_part}  |{ascii_part}|")
    return "\n".join(lines)
