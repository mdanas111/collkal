"""Runnable Python 3 QuickStart for Collkal (embedded disk engine + live HTTP client)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

# Allow running directly via `python3 python/examples/quickstart.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collkal import CollkalClient, CollkalDatabase, Point, embed_text


def main() -> None:
    print(f"Python {sys.version.split()[0]} — Collkal Embedded Engine QuickStart")
    root = Path(tempfile.mkdtemp(prefix="collkal-py-"))
    try:
        print(f"Database root: {root}")
        db = CollkalDatabase(root, durability="strict")
        coll = db.create_collection("articles", dimension=64, metric="cosine", normalize_vectors=True)

        docs = [
            ("wal-notes", "Write-ahead log durability with IEEE CRC-32 checksums and crash recovery", "storage", 2026),
            ("hnsw-guide", "Hierarchical Navigable Small World graph indexing for fast vector search", "indexing", 2026),
            ("compact-doc", "Segment compaction merges binary VECTORS.bin files and reclaims tombstones", "storage", 2025),
        ]
        coll.upsert(
            [ 
                Point(
                    id=doc_id,
                    vector=embed_text(text, 64),
                    payload={"title": text, "category": cat, "year": year},
                )
                for doc_id, text, cat, year in docs
            ]
        )
        print(f"Upserted {coll.count()} embedded documents (64D cosine) into WAL.")

        hits = coll.search(
            text="how does write ahead log crc32 crash recovery work?",
            k=2,
            metadata_filter={"combinator": "and", "conditions": [{"field": "category", "op": "eq", "value": "storage"}]},
        )
        print("\nFiltered semantic search (category == 'storage'):")
        for idx, hit in enumerate(hits, start=1):
            print(f"  #{idx} {hit.id:<12} distance={hit.distance:.6f}  year={hit.payload['year']}")

        # Seal, delete one point, seal again, then compact
        coll.seal()
        coll.delete(["compact-doc"])
        report = coll.compact()
        print(
            f"\nCompacted segments {report['previousSegmentIds']} -> seg-{report['newSegmentId']:06d} "
            f"({report['rowsBefore']} -> {report['rowsAfter']} live rows, {report['vectorBytes']}B VECTORS.bin)"
        )
        db.close()

        # Reopen from disk & verify CRC-32 trailer integrity
        reopened = CollkalDatabase(root)
        reloaded = reopened.collection("articles")
        print(f"Reopened from disk cleanly: collections={reopened.list_collections()}, live_points={reloaded.count()}")
        reopened.close()

        # Verify live HTTP client against local Collkal Node.js server if running
        try:
            client = CollkalClient("http://127.0.0.1:3000", timeout=2.0)
            health = client.health()
            res = client.search("knowledge-base", text="segment compaction tombstones", k=1)
            top = res["hits"][0]
            print(
                f"\nLive CollkalClient HTTP check (Node {health['runtime']['nodeVersion']}): "
                f"top hit = '{top['id']}' (dist={top['distance']:.6f})"
            )
        except Exception:
            print("\nLive CollkalClient HTTP check skipped (server not reachable on 127.0.0.1:3000).")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
