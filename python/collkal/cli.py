"""Command-line interface for Collkal (`python3 -m collkal`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmark import benchmark_results_to_json, format_benchmark_markdown, run_benchmark_suite
from .bm25 import rank_bm25, reciprocal_rank_fusion
from .chunking import chunk_markdown, chunks_to_points, load_csv_documents, load_json_documents
from .clustering import cluster_points, find_near_duplicates
from .diagnostics import run_doctor
from .engine import CollkalDatabase, CollkalError
from .gpu import detect_gpu_backend
from .server import serve_forever
from .snapshot import load_snapshot, save_snapshot


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="collkal", description="Collkal embedded vector engine CLI")
    parser.add_argument("--root", default="./collkal_data", help="Database root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new collection")
    p_create.add_argument("name")
    p_create.add_argument("--dimension", type=int, default=64)
    p_create.add_argument("--metric", default="cosine", choices=["l2", "l2Squared", "innerProduct", "cosine"])
    p_create.add_argument("--no-normalize", action="store_true")

    sub.add_parser("list", help="List collections and live counts")

    p_import = sub.add_parser("import", help="Bulk import Markdown, JSON, JSONL, or CSV into a collection")
    p_import.add_argument("collection")
    p_import.add_argument("file")
    p_import.add_argument("--format", choices=["auto", "markdown", "json", "csv"], default="auto")
    p_import.add_argument("--chunk-size", type=int, default=600)
    p_import.add_argument("--overlap", type=int, default=100)
    p_import.add_argument("--seal", action="store_true")

    p_search = sub.add_parser("search", help="Search a collection via vector, bm25, or hybrid RRF")
    p_search.add_argument("collection")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")

    p_seal = sub.add_parser("seal", help="Seal mutable overlay into immutable segment")
    p_seal.add_argument("collection")

    p_compact = sub.add_parser("compact", help="Compact sealed segments and drop tombstones")
    p_compact.add_argument("collection")

    p_export = sub.add_parser("export", help="Export collection snapshot JSON")
    p_export.add_argument("collection")
    p_export.add_argument("output")

    p_restore = sub.add_parser("restore", help="Restore collection snapshot JSON")
    p_restore.add_argument("input")
    p_restore.add_argument("--name", default=None)

    p_cluster = sub.add_parser("cluster", help="Cluster vectors and show exemplars")
    p_cluster.add_argument("collection")
    p_cluster.add_argument("--k", type=int, default=4)

    p_dups = sub.add_parser("duplicates", help="Find near-duplicate vectors")
    p_dups.add_argument("collection")
    p_dups.add_argument("--max-distance", type=float, default=0.08)

    sub.add_parser("doctor", help="Audit WAL, manifests, and segment CRC-32 checksums")
    sub.add_parser("gpu", help="Report detected GPU/CPU compute backend")

    p_bench = sub.add_parser("bench", help="Benchmark Flat, HNSW, IVFFlat, SQ8, PQ, and Binary Quantization")
    p_bench.add_argument("--count", type=int, default=256)
    p_bench.add_argument("--dimension", type=int, default=32)
    p_bench.add_argument("--queries", type=int, default=32)
    p_bench.add_argument("-k", type=int, default=10)
    p_bench.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Run standalone Python HTTP REST server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    p_wb = sub.add_parser("workbench", help="Run full-contract workbench backend server")
    p_wb.add_argument("--host", default="127.0.0.1")
    p_wb.add_argument("--port", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "workbench":
        from .workbench import serve_workbench
        serve_workbench(args.root, host=args.host, port=args.port)
        return 0

    if args.command == "bench":
        results = run_benchmark_suite(
            num_vectors=args.count,
            dimension=args.dimension,
            num_queries=args.queries,
            k=args.k,
        )
        print(json.dumps(benchmark_results_to_json(results), indent=2) if args.json else format_benchmark_markdown(results))
        return 0

    if args.command == "gpu":
        info = detect_gpu_backend()
        print(json.dumps({"backend": info.name, "device": info.device, "available": info.available}, indent=2))
        return 0

    if args.command == "doctor":
        report = run_doctor(args.root)
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.healthy else 1

    if args.command == "serve":
        serve_forever(args.root, host=args.host, port=args.port)
        return 0

    db = CollkalDatabase(args.root)
    try:
        if args.command == "create":
            coll = db.create_collection(
                args.name,
                dimension=args.dimension,
                metric=args.metric,
                normalize_vectors=not args.no_normalize,
            )
            print(f"Created collection '{coll.name}' (dim={coll.dimension}, metric={coll.metric})")
        elif args.command == "list":
            for name in db.list_collections():
                c = db.collection(name)
                print(f"{name}\tdim={c.dimension}\tmetric={c.metric}\tpoints={c.count()}\tsegments={len(c.sealed)}")
        elif args.command == "import":
            coll = db.collection(args.collection)
            fpath = Path(args.file)
            fmt = args.format
            if fmt == "auto":
                ext = fpath.suffix.lower()
                fmt = "csv" if ext == ".csv" else ("json" if ext in (".json", ".jsonl") else "markdown")
            if fmt == "csv":
                chunks = load_csv_documents(fpath)
            elif fmt == "json":
                chunks = load_json_documents(fpath)
            else:
                chunks = chunk_markdown(
                    fpath.read_text(encoding="utf-8"),
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                    prefix=fpath.stem,
                    source=str(fpath),
                )
            pts = chunks_to_points(chunks, dimension=coll.dimension)
            coll.upsert(pts)
            if args.seal:
                coll.seal()
            print(f"Imported {len(pts)} point(s) into '{coll.name}' (total={coll.count()})")
        elif args.command == "search":
            coll = db.collection(args.collection)
            if args.mode == "bm25":
                docs = {pid: coll._lookup_live(pid)[1] for pid in coll.id_index if coll._lookup_live(pid)}
                for h in rank_bm25(docs, args.query, k=args.k):
                    print(f"{h.id}\tscore={h.score:.4f}\t{h.snippet}")
            elif args.mode == "hybrid":
                vh = coll.search(text=args.query, k=args.k * 3)
                docs = {pid: coll._lookup_live(pid)[1] for pid in coll.id_index if coll._lookup_live(pid)}
                bh = rank_bm25(docs, args.query, k=args.k * 3)
                for fh in reciprocal_rank_fusion([(h.id, h.distance) for h in vh], [(h.id, h.score) for h in bh], top_k=args.k):
                    print(f"{fh.id}\trrf={fh.rrf_score:.5f}\tvec_rank={fh.vector_rank}\tbm25_rank={fh.bm25_rank}")
            else:
                for h in coll.search(text=args.query, k=args.k):
                    print(f"{h.id}\tdist={h.distance:.6f}\tsource={h.source}")
        elif args.command == "seal":
            print(json.dumps({"sealed": db.collection(args.collection).seal()}))
        elif args.command == "compact":
            print(json.dumps(db.collection(args.collection).compact(), indent=2))
        elif args.command == "export":
            out = save_snapshot(db.collection(args.collection), args.output)
            print(f"Saved snapshot to {out}")
        elif args.command == "restore":
            coll = load_snapshot(db, args.input, override_name=args.name)
            print(f"Restored '{coll.name}' with {coll.count()} point(s)")
        elif args.command == "cluster":
            coll = db.collection(args.collection)
            pts = {pid: coll._lookup_live(pid)[0] for pid in coll.id_index if coll._lookup_live(pid)}
            for summary in cluster_points(pts, k=args.k, metric=coll.metric):
                print(
                    f"cluster={summary.cluster_id}\tsize={summary.size}\t"
                    f"exemplar={summary.exemplar_id}\tmean_dist={summary.mean_intra_distance:.4f}"
                )
        elif args.command == "duplicates":
            coll = db.collection(args.collection)
            pts = {pid: coll._lookup_live(pid)[0] for pid in coll.id_index if coll._lookup_live(pid)}
            for pair in find_near_duplicates(pts, metric=coll.metric, max_distance=args.max_distance):
                print(f"{pair.id_a}\t{pair.id_b}\tdist={pair.distance:.6f}")
        return 0
    except CollkalError as exc:
        print(f"error[{exc.code}]: {exc}", file=sys.stderr)
        return 2
    finally:
        db.close()
