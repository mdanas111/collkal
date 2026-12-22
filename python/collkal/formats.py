"""Vector interchange format readers and writers for Collkal.

Supports standard ANN benchmark binary formats (``.fvecs``, ``.ivecs``,
``.bvecs``), raw Float32LE matrices, CSV/TSV embedding exports, and Collkal's
self-contained ``.ckl`` CRC-32 verified binary bundle.
"""

from __future__ import annotations

import csv
import io
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

CKL_MAGIC = b"CKLB"
CKL_VERSION = 1
CKL_HEADER_FMT = "<4sHHII"  # magic, version, flags, meta_len, count
CKL_HEADER_SIZE = struct.calcsize(CKL_HEADER_FMT)


def encode_fvecs(vectors: Sequence[Sequence[float]]) -> bytes:
    """Serialize float vectors into the standard ``.fvecs`` binary format."""
    chunks: list[bytes] = []
    expected_dim: int | None = None
    for vec in vectors:
        dim = len(vec)
        if expected_dim is None:
            expected_dim = dim
        elif dim != expected_dim:
            raise ValueError(f"Inconsistent vector dimension: expected {expected_dim}, got {dim}")
        chunks.append(struct.pack(f"<i{dim}f", dim, *(float(x) for x in vec)))
    return b"".join(chunks)


def decode_fvecs(data: bytes) -> list[list[float]]:
    """Deserialize ``.fvecs`` bytes into a list of float vectors."""
    vectors: list[list[float]] = []
    offset = 0
    total = len(data)
    while offset < total:
        if offset + 4 > total:
            raise ValueError("Truncated fvecs dimension prefix")
        (dim,) = struct.unpack_from("<i", data, offset)
        offset += 4
        if dim < 0:
            raise ValueError(f"Invalid negative fvecs dimension: {dim}")
        byte_len = dim * 4
        if offset + byte_len > total:
            raise ValueError("Truncated fvecs payload")
        vals = struct.unpack_from(f"<{dim}f", data, offset) if dim else ()
        vectors.append(list(vals))
        offset += byte_len
    return vectors


def encode_ivecs(rows: Sequence[Sequence[int]]) -> bytes:
    """Serialize integer neighbor-ID rows into the standard ``.ivecs`` format."""
    chunks: list[bytes] = []
    for row in rows:
        dim = len(row)
        chunks.append(struct.pack(f"<i{dim}i", dim, *(int(x) for x in row)))
    return b"".join(chunks)


def decode_ivecs(data: bytes) -> list[list[int]]:
    """Deserialize ``.ivecs`` bytes into rows of integer IDs."""
    rows: list[list[int]] = []
    offset = 0
    total = len(data)
    while offset < total:
        if offset + 4 > total:
            raise ValueError("Truncated ivecs dimension prefix")
        (dim,) = struct.unpack_from("<i", data, offset)
        offset += 4
        if dim < 0:
            raise ValueError(f"Invalid negative ivecs dimension: {dim}")
        byte_len = dim * 4
        if offset + byte_len > total:
            raise ValueError("Truncated ivecs payload")
        vals = struct.unpack_from(f"<{dim}i", data, offset) if dim else ()
        rows.append(list(vals))
        offset += byte_len
    return rows


def encode_bvecs(vectors: Sequence[Sequence[int]]) -> bytes:
    """Serialize unsigned byte vectors into the standard ``.bvecs`` format."""
    chunks: list[bytes] = []
    for vec in vectors:
        dim = len(vec)
        byte_vals = bytes(max(0, min(255, int(v))) for v in vec)
        chunks.append(struct.pack("<i", dim) + byte_vals)
    return b"".join(chunks)


def decode_bvecs(data: bytes) -> list[list[int]]:
    """Deserialize ``.bvecs`` bytes into lists of ``0..255`` integers."""
    vectors: list[list[int]] = []
    offset = 0
    total = len(data)
    while offset < total:
        if offset + 4 > total:
            raise ValueError("Truncated bvecs dimension prefix")
        (dim,) = struct.unpack_from("<i", data, offset)
        offset += 4
        if dim < 0:
            raise ValueError(f"Invalid negative bvecs dimension: {dim}")
        if offset + dim > total:
            raise ValueError("Truncated bvecs payload")
        vectors.append(list(data[offset : offset + dim]))
        offset += dim
    return vectors


def encode_raw_f32le(vectors: Sequence[Sequence[float]]) -> tuple[bytes, int, int]:
    """Pack a rectangular matrix into contiguous little-endian float32 bytes."""
    if not vectors:
        return b"", 0, 0
    dim = len(vectors[0])
    flat: list[float] = []
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"Expected vector dimension {dim}, got {len(vec)}")
        flat.extend(float(x) for x in vec)
    return struct.pack(f"<{len(flat)}f", *flat), len(vectors), dim


def decode_raw_f32le(data: bytes, dim: int) -> list[list[float]]:
    """Unpack contiguous Float32LE matrix bytes given row dimension ``dim``."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    if len(data) % 4 != 0:
        raise ValueError("Byte length must be a multiple of 4")
    total_floats = len(data) // 4
    if total_floats % dim != 0:
        raise ValueError("Total float count is not divisible by dim")
    rows = total_floats // dim
    flat = struct.unpack(f"<{total_floats}f", data)
    return [list(flat[i * dim : (i + 1) * dim]) for i in range(rows)]


def export_csv(
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    metadata: Sequence[Mapping[str, Any]] | None = None,
    *,
    delimiter: str = ",",
) -> str:
    """Serialize IDs, embeddings, and optional JSON metadata as CSV/TSV."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    if metadata is not None and len(metadata) != len(ids):
        raise ValueError("metadata length must match ids length")
    dim = len(vectors[0]) if vectors else 0
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter)
    header = ["id"] + [f"v{i}" for i in range(dim)]
    if metadata is not None:
        header.append("metadata")
    writer.writerow(header)
    for idx, (doc_id, vec) in enumerate(zip(ids, vectors)):
        if len(vec) != dim:
            raise ValueError(f"Inconsistent vector dimension at row {idx}")
        row: list[Any] = [doc_id] + [f"{float(x):.6g}" for x in vec]
        if metadata is not None:
            row.append(json.dumps(dict(metadata[idx]), separators=(",", ":"), sort_keys=True))
        writer.writerow(row)
    return buf.getvalue()


def import_csv(
    text: str,
    *,
    delimiter: str = ",",
) -> tuple[list[str], list[list[float]], list[dict[str, Any]]]:
    """Parse embeddings exported by ``export_csv``."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = next(reader, None)
    if not header:
        return [], [], []
    if header[0] != "id":
        raise ValueError("CSV header must start with 'id'")
    has_meta = header[-1] == "metadata"
    vec_end = len(header) - 1 if has_meta else len(header)
    ids: list[str] = []
    vectors: list[list[float]] = []
    metas: list[dict[str, Any]] = []
    for row in reader:
        if not row:
            continue
        ids.append(row[0])
        vectors.append([float(x) for x in row[1:vec_end]])
        if has_meta:
            raw_meta = row[-1].strip()
            metas.append(json.loads(raw_meta) if raw_meta else {})
        else:
            metas.append({})
    return ids, vectors, metas


@dataclass(frozen=True)
class CklBundle:
    """In-memory representation of a ``.ckl`` CRC-32 verified binary bundle."""

    name: str
    metric: str
    dimension: int
    ids: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    metadata: tuple[dict[str, Any], ...]


def encode_ckl_bundle(
    name: str,
    metric: str,
    ids: Sequence[str],
    vectors: Sequence[Sequence[float]],
    metadata: Sequence[Mapping[str, Any]] | None = None,
) -> bytes:
    """Pack a collection into a single CRC-32 protected ``.ckl`` binary blob."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have equal length")
    if metadata is not None and len(metadata) != len(ids):
        raise ValueError("metadata length must match ids length")
    dim = len(vectors[0]) if vectors else 0
    raw_vecs, count, _ = encode_raw_f32le(vectors)
    manifest = {
        "name": name,
        "metric": metric,
        "dimension": dim,
        "count": count,
        "ids": list(ids),
        "metadata": [dict(m) for m in metadata] if metadata is not None else [{} for _ in ids],
    }
    meta_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    header = struct.pack(CKL_HEADER_FMT, CKL_MAGIC, CKL_VERSION, 0, len(meta_bytes), count)
    body = header + meta_bytes + raw_vecs
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_ckl_bundle(data: bytes) -> CklBundle:
    """Decode and verify a ``.ckl`` binary collection bundle."""
    if len(data) < CKL_HEADER_SIZE + 4:
        raise ValueError("Bundle too short")
    body = data[:-4]
    (expected_crc,) = struct.unpack_from("<I", data, len(data) - 4)
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise ValueError("CKL bundle CRC-32 checksum mismatch")
    magic, version, _flags, meta_len, count = struct.unpack_from(CKL_HEADER_FMT, body, 0)
    if magic != CKL_MAGIC:
        raise ValueError("Invalid CKL bundle magic")
    if version != CKL_VERSION:
        raise ValueError(f"Unsupported CKL version: {version}")
    meta_start = CKL_HEADER_SIZE
    meta_end = meta_start + meta_len
    if meta_end > len(body):
        raise ValueError("Truncated CKL manifest")
    manifest = json.loads(body[meta_start:meta_end].decode("utf-8"))
    dim = int(manifest["dimension"])
    raw_vecs = body[meta_end:]
    if count == 0:
        vectors: list[list[float]] = []
    else:
        vectors = decode_raw_f32le(raw_vecs, dim)
        if len(vectors) != count:
            raise ValueError("CKL vector count does not match header")
    ids = tuple(str(x) for x in manifest["ids"])
    metas = tuple(dict(m) for m in manifest["metadata"])
    if len(ids) != count or len(metas) != count:
        raise ValueError("CKL manifest length mismatch")
    return CklBundle(
        name=str(manifest["name"]),
        metric=str(manifest["metric"]),
        dimension=dim,
        ids=ids,
        vectors=tuple(tuple(v) for v in vectors),
        metadata=metas,
    )


def save_ckl_file(path: str | Path, bundle: CklBundle) -> int:
    """Write a ``CklBundle`` to disk and return byte count written."""
    raw = encode_ckl_bundle(
        bundle.name,
        bundle.metric,
        bundle.ids,
        bundle.vectors,
        bundle.metadata,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return len(raw)


def load_ckl_file(path: str | Path) -> CklBundle:
    """Read and validate a ``CklBundle`` from disk."""
    return decode_ckl_bundle(Path(path).read_bytes())
