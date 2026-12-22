"""Streaming batch ingestion pipeline with deduplication and retry tracking.

Batches raw documents, deduplicates by ID or content hash, applies optional
schema validation and transformation hooks, records per-item failures, and
emits structured progress callbacks.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class IngestRecord:
    """Single document ready for embedding or upsert."""

    id: str
    text: str = ""
    vector: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def content_hash(self) -> str:
        payload = f"{self.text}\x00{sorted(self.metadata.items())}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class IngestFailure:
    """Recorded error for a single rejected or failed record."""

    id: str
    stage: str
    error: str


@dataclass(frozen=True)
class IngestReport:
    """Summary returned after running a batch ingestion job."""

    total_seen: int
    accepted: int
    deduplicated: int
    failed: int
    batches_written: int
    elapsed_ms: float
    failures: tuple[IngestFailure, ...] = ()

    @property
    def success_rate(self) -> float:
        denom = self.accepted + self.failed
        return self.accepted / denom if denom > 0 else 1.0


def iter_batches(items: Iterable[IngestRecord], batch_size: int) -> Iterable[list[IngestRecord]]:
    """Yield fixed-size chunks from an arbitrary iterable of records."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    buf: list[IngestRecord] = []
    for item in items:
        buf.append(item)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


class BatchIngestor:
    """Configurable ingestion pipeline writing batches into a sink callable."""

    def __init__(
        self,
        sink_fn: Callable[[Sequence[IngestRecord]], None],
        *,
        batch_size: int = 64,
        dedupe_by_id: bool = True,
        dedupe_by_content: bool = False,
        max_retries: int = 1,
        validator: Callable[[IngestRecord], tuple[bool, str | None]] | None = None,
        transform: Callable[[IngestRecord], IngestRecord] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self._sink_fn = sink_fn
        self._batch_size = batch_size
        self._dedupe_by_id = dedupe_by_id
        self._dedupe_by_content = dedupe_by_content
        self._max_retries = max_retries
        self._validator = validator
        self._transform = transform
        self._on_progress = on_progress

    def run(self, records: Iterable[IngestRecord]) -> IngestReport:
        """Process ``records`` in batches, isolating validation and sink faults."""
        started = time.perf_counter()
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        total_seen = 0
        accepted = 0
        deduplicated = 0
        batches_written = 0
        failures: list[IngestFailure] = []
        pending: list[IngestRecord] = []

        def _flush(chunk: list[IngestRecord]) -> None:
            nonlocal accepted, batches_written
            if not chunk:
                return
            attempt = 0
            while True:
                try:
                    self._sink_fn(chunk)
                    accepted += len(chunk)
                    batches_written += 1
                    if self._on_progress:
                        self._on_progress(accepted, total_seen)
                    return
                except Exception as exc:
                    if attempt < self._max_retries:
                        attempt += 1
                        continue
                    # Fall back to single-record isolation so good rows still land
                    for rec in chunk:
                        try:
                            self._sink_fn([rec])
                            accepted += 1
                        except Exception as item_exc:
                            failures.append(IngestFailure(rec.id, "sink", str(item_exc)))
                    batches_written += 1
                    if self._on_progress:
                        self._on_progress(accepted, total_seen)
                    _ = exc
                    return

        for raw in records:
            total_seen += 1
            if self._dedupe_by_id and raw.id in seen_ids:
                deduplicated += 1
                continue
            rec = self._transform(raw) if self._transform else raw
            if self._dedupe_by_content:
                chash = rec.content_hash()
                if chash in seen_hashes:
                    deduplicated += 1
                    continue
                seen_hashes.add(chash)
            if self._validator is not None:
                ok, reason = self._validator(rec)
                if not ok:
                    failures.append(IngestFailure(rec.id, "validation", reason or "invalid record"))
                    continue
            seen_ids.add(rec.id)
            pending.append(rec)
            if len(pending) >= self._batch_size:
                _flush(pending)
                pending = []

        if pending:
            _flush(pending)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return IngestReport(
            total_seen=total_seen,
            accepted=accepted,
            deduplicated=deduplicated,
            failed=len(failures),
            batches_written=batches_written,
            elapsed_ms=elapsed_ms,
            failures=tuple(failures),
        )


def normalize_dicts(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_field: str = "id",
    text_field: str = "text",
    vector_field: str = "vector",
    metadata_field: str = "metadata",
) -> list[IngestRecord]:
    """Convert raw JSON-like dicts into typed ``IngestRecord`` objects."""
    out: list[IngestRecord] = []
    for idx, row in enumerate(rows):
        doc_id = str(row.get(id_field, f"doc-{idx}"))
        text = str(row.get(text_field, ""))
        raw_vec = row.get(vector_field)
        vec = tuple(float(x) for x in raw_vec) if isinstance(raw_vec, Sequence) and not isinstance(raw_vec, (str, bytes)) else None
        raw_meta = row.get(metadata_field)
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        out.append(IngestRecord(id=doc_id, text=text, vector=vec, metadata=meta))
    return out
