"""Document chunking and bulk ingestion utilities for Python Collkal.

Supports Markdown heading-aware splitting, recursive character splitting,
sentence-boundary splitting, JSON array/JSONL loaders, CSV ingestion,
content-hash deduplication, and batch conversion into embedded Point objects.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .engine import Point, embed_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class DocumentChunk:
    id: str
    text: str
    source: str = ""
    heading: str = ""
    chunk_index: int = 0
    char_start: int = 0
    char_end: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]

    def to_payload(self) -> dict[str, Any]:
        payload = dict(self.metadata)
        payload["text"] = self.text
        if self.source:
            payload["source"] = self.source
        if self.heading:
            payload["heading"] = self.heading
        payload["chunkIndex"] = self.chunk_index
        payload["charLength"] = len(self.text)
        payload["contentHash"] = self.content_hash
        return payload


def parse_frontmatter(markdown: str) -> tuple[dict[str, str], str]:
    """Parse simple key: value YAML frontmatter from the start of a Markdown doc."""
    match = _FRONTMATTER_RE.match(markdown)
    if not match:
        return {}, markdown
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        k = key.strip()
        v = value.strip().strip("\"'")
        if k:
            meta[k] = v
    return meta, markdown[match.end():]


def sliding_window_chunks(
    text: str,
    *,
    chunk_size: int = 600,
    overlap: int = 100,
    prefix: str = "doc",
    source: str = "",
    heading: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping character windows aligned to whitespace when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    normalized = text.strip()
    if not normalized:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            ws = normalized.rfind(" ", start + chunk_size // 2, end)
            if ws > start:
                end = ws
        slice_text = normalized[start:end].strip()
        if slice_text:
            chunks.append(
                DocumentChunk(
                    id=f"{prefix}-{idx}",
                    text=slice_text,
                    source=source,
                    heading=heading,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                    metadata=dict(metadata or {}),
                )
            )
            idx += 1
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_sentences(
    text: str,
    *,
    max_chars: int = 600,
    overlap_sentences: int = 1,
    prefix: str = "sent",
    source: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Group sentences into bounded chunks with optional trailing sentence overlap."""
    sentences = [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]
    if not sentences:
        return []
    chunks: list[DocumentChunk] = []
    buf: list[str] = []
    buf_len = 0
    idx = 0
    for sent in sentences:
        added = len(sent) + (1 if buf else 0)
        if buf and buf_len + added > max_chars:
            body = " ".join(buf)
            chunks.append(
                DocumentChunk(
                    id=f"{prefix}-{idx}",
                    text=body,
                    source=source,
                    chunk_index=idx,
                    metadata=dict(metadata or {}),
                )
            )
            idx += 1
            if overlap_sentences > 0:
                buf = buf[-overlap_sentences:]
                buf_len = sum(len(s) for s in buf) + max(0, len(buf) - 1)
            else:
                buf = []
                buf_len = 0
        buf.append(sent)
        buf_len += len(sent) + (1 if len(buf) > 1 else 0)
    if buf:
        chunks.append(
            DocumentChunk(
                id=f"{prefix}-{idx}",
                text=" ".join(buf),
                source=source,
                chunk_index=idx,
                metadata=dict(metadata or {}),
            )
        )
    return chunks


def chunk_markdown(
    markdown: str,
    *,
    chunk_size: int = 700,
    overlap: int = 100,
    prefix: str = "md",
    source: str = "",
    extra_metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split Markdown by headings while keeping oversized sections chunked via sliding window."""
    frontmatter, body = parse_frontmatter(markdown)
    base_meta: dict[str, Any] = dict(frontmatter)
    if extra_metadata:
        base_meta.update(extra_metadata)

    matches = list(_HEADING_RE.finditer(body))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections.append(("", body.strip()))
    else:
        preamble = body[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))
        for i, m in enumerate(matches):
            heading = m.group(2).strip()
            sec_start = m.end()
            sec_end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            content = body[sec_start:sec_end].strip()
            if content:
                sections.append((heading, content))

    chunks: list[DocumentChunk] = []
    global_idx = 0
    for heading, content in sections:
        if len(content) <= chunk_size:
            chunks.append(
                DocumentChunk(
                    id=f"{prefix}-{global_idx}",
                    text=content,
                    source=source,
                    heading=heading,
                    chunk_index=global_idx,
                    metadata=dict(base_meta),
                )
            )
            global_idx += 1
        else:
            sub = sliding_window_chunks(
                content,
                chunk_size=chunk_size,
                overlap=overlap,
                prefix=f"{prefix}-{global_idx}",
                source=source,
                heading=heading,
                metadata=base_meta,
            )
            for c in sub:
                c.id = f"{prefix}-{global_idx}"
                c.chunk_index = global_idx
                chunks.append(c)
                global_idx += 1
    return chunks


def load_json_documents(
    raw: str | Path,
    *,
    text_fields: tuple[str, ...] = ("text", "content", "body", "description"),
    id_field: str = "id",
    prefix: str = "json",
) -> list[DocumentChunk]:
    """Load documents from a JSON array string, JSONL string, or file path."""
    if isinstance(raw, Path) or (len(raw) < 260 and "\n" not in raw and Path(raw).exists()):
        text_content = Path(raw).read_text(encoding="utf-8")
        source = str(raw)
    else:
        text_content = str(raw)
        source = ""

    stripped = text_content.strip()
    if not stripped:
        return []
    records: list[dict[str, Any]]
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        records = [r for r in parsed if isinstance(r, dict)]
    else:
        records = []
        for line in stripped.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)

    chunks: list[DocumentChunk] = []
    for i, rec in enumerate(records):
        doc_id = str(rec.get(id_field) or f"{prefix}-{i}")
        body = ""
        for field_name in text_fields:
            val = rec.get(field_name)
            if isinstance(val, str) and val.strip():
                body = val.strip()
                break
        if not body:
            body = json.dumps(rec, ensure_ascii=False)
        meta = {k: v for k, v in rec.items() if k != id_field and k not in text_fields}
        if "title" in rec:
            meta["title"] = rec["title"]
        chunks.append(
            DocumentChunk(
                id=doc_id,
                text=body,
                source=source,
                heading=str(rec.get("title", "")),
                chunk_index=i,
                metadata=meta,
            )
        )
    return chunks


def load_csv_documents(
    raw: str | Path,
    *,
    text_column: str | None = None,
    id_column: str | None = "id",
    prefix: str = "csv",
) -> list[DocumentChunk]:
    """Load tabular rows from a CSV string or file path into DocumentChunks."""
    if isinstance(raw, Path) or (len(raw) < 260 and "\n" not in raw and Path(raw).exists()):
        csv_text = Path(raw).read_text(encoding="utf-8")
        source = str(raw)
    else:
        csv_text = str(raw)
        source = ""

    reader = csv.DictReader(io.StringIO(csv_text))
    chunks: list[DocumentChunk] = []
    for i, row in enumerate(reader):
        if not row:
            continue
        doc_id = (row.get(id_column or "") or "").strip() or f"{prefix}-{i}"
        if text_column and text_column in row and row[text_column]:
            body = row[text_column].strip()
        else:
            body = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
        meta = {k: v for k, v in row.items() if k != id_column}
        chunks.append(
            DocumentChunk(
                id=doc_id,
                text=body,
                source=source,
                heading=str(row.get("title") or row.get("name") or ""),
                chunk_index=i,
                metadata=meta,
            )
        )
    return chunks


def deduplicate_chunks(chunks: Iterable[DocumentChunk]) -> list[DocumentChunk]:
    """Remove exact duplicate chunks preserving original insertion order."""
    seen: set[str] = set()
    unique: list[DocumentChunk] = []
    for chunk in chunks:
        digest = chunk.content_hash
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(chunk)
    return unique


def chunks_to_points(
    chunks: Iterable[DocumentChunk],
    *,
    dimension: int = 64,
    embedder: Callable[[str, int], list[float]] = embed_text,
) -> list[Point]:
    """Embed DocumentChunks into Collkal Point instances ready for upsert()."""
    points: list[Point] = []
    for chunk in chunks:
        vec = embedder(chunk.text, dimension)
        points.append(Point(id=chunk.id, vector=vec, payload=chunk.to_payload()))
    return points
