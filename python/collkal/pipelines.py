"""End-to-end local ingestion and hybrid retrieval pipelines for Python Collkal."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .bm25 import rank_bm25, reciprocal_rank_fusion
from .chunking import chunk_markdown, chunks_to_points, deduplicate_chunks, load_csv_documents, load_json_documents
from .engine import CollkalCollection
from .query import parse_filter_dsl
from .rerank import RerankCandidate, mmr_rerank


def ingest_directory(
    collection: CollkalCollection,
    directory: str | Path,
    *,
    chunk_size: int = 600,
    overlap: int = 100,
    deduplicate: bool = True,
    seal_after: bool = True,
) -> dict[str, Any]:
    """Walk a local folder and ingest all Markdown, TXT, JSON, JSONL, and CSV files."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    all_chunks = []
    files_processed = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in (".md", ".markdown", ".txt"):
            chunks = chunk_markdown(
                path.read_text(encoding="utf-8", errors="replace"),
                chunk_size=chunk_size,
                overlap=overlap,
                prefix=path.stem,
                source=str(path.relative_to(root)),
            )
        elif ext in (".json", ".jsonl"):
            chunks = load_json_documents(path, prefix=path.stem)
        elif ext == ".csv":
            chunks = load_csv_documents(path, prefix=path.stem)
        else:
            continue
        all_chunks.extend(chunks)
        files_processed += 1

    raw_count = len(all_chunks)
    if deduplicate:
        all_chunks = deduplicate_chunks(all_chunks)
    points = chunks_to_points(all_chunks, dimension=collection.dimension)
    if points:
        collection.upsert(points)
    sealed = collection.seal() if (seal_after and points) else False
    return {
        "filesProcessed": files_processed,
        "chunksBeforeDedup": raw_count,
        "chunksIngested": len(points),
        "duplicatesSkipped": raw_count - len(points),
        "sealed": sealed,
    }


def hybrid_retrieve(
    collection: CollkalCollection,
    query_text: str,
    *,
    k: int = 5,
    filter_dsl: str | None = None,
    use_mmr: bool = False,
    mmr_lambda: float = 0.7,
) -> list[dict[str, Any]]:
    """Run filtered hybrid (vector + BM25 RRF) retrieval with optional MMR diversification."""
    flt = parse_filter_dsl(filter_dsl) if filter_dsl else None
    fetch_k = max(k * 4, 20)
    vec_hits = collection.search(
        text=query_text,
        k=fetch_k,
        with_payload=True,
        with_vector=use_mmr,
        metadata_filter=flt,
    )
    docs: dict[str, dict[str, Any]] = {}
    for pid in collection.id_index:
        found = collection._lookup_live(pid)
        if found:
            docs[pid] = found[1]
    bm25_hits = rank_bm25(docs, query_text, k=fetch_k)
    fused = reciprocal_rank_fusion(
        [(h.id, h.distance) for h in vec_hits],
        [(h.id, h.score) for h in bm25_hits],
        top_k=fetch_k if use_mmr else k,
    )

    if use_mmr and fused:
        from .engine import embed_text
        qvec = embed_text(query_text, collection.dimension)
        cands = []
        for fh in fused:
            found = collection._lookup_live(fh.id)
            if not found:
                continue
            cands.append(RerankCandidate(id=fh.id, vector=found[0], base_score=fh.rrf_score, metadata=found[1]))
        chosen = mmr_rerank(qvec, cands, k=k, lambda_mult=mmr_lambda)
        return [{"id": c.id, "score": round(c.base_score, 6), "payload": c.metadata} for c in chosen]

    return [
        {
            "id": fh.id,
            "score": round(fh.rrf_score, 6),
            "vectorRank": fh.vector_rank,
            "bm25Rank": fh.bm25_rank,
            "payload": docs.get(fh.id),
        }
        for fh in fused[:k]
    ]
