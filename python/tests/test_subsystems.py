"""Comprehensive tests for Collkal Python subsystems (BM25, HNSW, IVF, Quantization, Chunking, Clustering, Snapshot, Diagnostics, Server, CLI)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from collkal import (
    BM25Index,
    BinaryQuantizer,
    CollkalDatabase,
    HNSWIndex,
    IVFFlatIndex,
    Point,
    ProductQuantizer,
    ScalarQuantizer8,
    TFIDFEmbedder,
    chunk_markdown,
    chunk_sentences,
    chunks_to_points,
    cli,
    cluster_points,
    create_server,
    deduplicate_chunks,
    export_collection_snapshot,
    export_jsonl,
    find_near_duplicates,
    find_outliers,
    generate_clustered_vectors,
    hash_embed,
    import_jsonl,
    load_csv_documents,
    load_json_documents,
    project_pca_2d,
    reciprocal_rank_fusion,
    restore_collection_snapshot,
    run_benchmark_suite,
    run_doctor,
    validate_snapshot,
)


class CollkalPythonSubsystemsTests(unittest.TestCase):
    def test_bm25_and_rrf(self) -> None:
        idx = BM25Index()
        idx.index_document("d1", {"title": "WAL crash recovery", "text": "fsync durability logs"})
        idx.index_document("d2", {"title": "HNSW graph index", "text": "multi-layer navigable search"})
        idx.index_document("d3", {"title": "Segment compaction", "text": "tombstone garbage collection"})

        hits = idx.search("wal durability", k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "d1")
        self.assertTrue(hits[0].snippet)

        roundtrip = BM25Index.from_dict(idx.to_dict())
        self.assertEqual(roundtrip.search("compaction tombstones", k=1)[0].id, "d3")

        fused = reciprocal_rank_fusion(
            [("d2", 0.1), ("d1", 0.2), ("d3", 0.5)],
            [("d1", 4.2), ("d3", 1.1)],
            top_k=3,
        )
        self.assertEqual(fused[0].id, "d1")
        self.assertEqual(fused[0].vector_rank, 2)
        self.assertEqual(fused[0].bm25_rank, 1)

        self.assertTrue(idx.remove_document("d2"))
        self.assertEqual(len(idx), 2)

    def test_chunking_and_loaders(self) -> None:
        md = "---\nauthor: dev\n---\n# Intro\nHello world. Collkal is local.\n\n# Search\nHybrid BM25 and vector search.\n"
        chunks = chunk_markdown(md, chunk_size=200, overlap=20, prefix="doc")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].heading, "Intro")
        self.assertEqual(chunks[0].metadata.get("author"), "dev")

        sent_chunks = chunk_sentences("First sentence. Second sentence. Third sentence.", max_chars=32, overlap_sentences=1)
        self.assertGreaterEqual(len(sent_chunks), 2)

        json_raw = json.dumps([{"id": "j1", "title": "A", "text": "Alpha"}, {"id": "j2", "text": "Beta"}])
        jchunks = load_json_documents(json_raw)
        self.assertEqual([c.id for c in jchunks], ["j1", "j2"])

        csv_raw = "id,title,text\nc1,One,First row\nc2,Two,Second row\n"
        cchunks = load_csv_documents(csv_raw, text_column="text")
        self.assertEqual(len(cchunks), 2)
        self.assertEqual(cchunks[0].text, "First row")

        deduped = deduplicate_chunks([cchunks[0], cchunks[0], cchunks[1]])
        self.assertEqual(len(deduped), 2)

        pts = chunks_to_points(deduped, dimension=16)
        self.assertEqual(len(pts), 2)
        self.assertEqual(len(pts[0].vector), 16)

    def test_quantization_sq8_bq_pq(self) -> None:
        vecs = generate_clustered_vectors(64, 16, clusters=4, seed=7)
        sq = ScalarQuantizer8(16).fit(vecs)
        sq_stats = sq.evaluate(vecs)
        self.assertGreater(sq_stats.compression_ratio, 3.0)
        self.assertLess(sq_stats.mean_squared_error, 1e-3)
        sq_rt = ScalarQuantizer8.from_bytes(sq.to_bytes())
        self.assertAlmostEqual(sq.distance_l2_sq(vecs[0], sq.encode(vecs[1])), sq_rt.distance_l2_sq(vecs[0], sq_rt.encode(vecs[1])), places=5)

        bq = BinaryQuantizer(16).fit(vecs)
        bcodes = [bq.encode(v) for v in vecs]
        self.assertEqual(bq.search_codes(vecs[0], bcodes, k=1)[0][1], 0)

        pq = ProductQuantizer(16, subspaces=4, k_sub=8).fit(vecs, max_iters=6, seed=7)
        pq_stats = pq.evaluate(vecs)
        self.assertGreater(pq_stats.compression_ratio, 2.0)
        tbl = pq.build_distance_table(vecs[0])
        self.assertGreaterEqual(ProductQuantizer.adc_distance(tbl, pq.encode(vecs[0])), 0.0)

    def test_hnsw_ivf_and_embeddings(self) -> None:
        vecs = generate_clustered_vectors(48, 16, clusters=4, seed=11)
        hnsw = HNSWIndex(16, metric="cosine", m=8, ef_construction=64, ef_search=32, seed=11)
        for i, v in enumerate(vecs):
            hnsw.upsert(f"p{i}", v)
        hits = hnsw.search(vecs[0], k=3)
        self.assertEqual(hits[0][0], "p0")
        snap = hnsw.export_graph_snapshot(max_nodes=20)
        self.assertEqual(snap["index"], "hnsw")
        self.assertEqual(len(snap["nodes"]), 20)
        hnsw_rt = HNSWIndex.from_dict(hnsw.to_dict())
        self.assertEqual(hnsw_rt.search(vecs[1], k=1)[0][0], "p1")
        hnsw.remove("p0")
        self.assertNotEqual(hnsw.search(vecs[0], k=1)[0][0], "p0")

        ivf = IVFFlatIndex(16, metric="cosine", nlist=4, nprobe=2)
        ivf.train(vecs, seed=11)
        for i, v in enumerate(vecs):
            ivf.upsert(f"p{i}", v)
        self.assertEqual(ivf.search(vecs[0], k=1)[0][0], "p0")
        self.assertEqual(ivf.stats().total_vectors, 48)
        ivf.rebalance()
        ivf_rt = IVFFlatIndex.from_dict(ivf.to_dict())
        self.assertEqual(len(ivf_rt), 48)

        tfidf = TFIDFEmbedder(dimension=32).fit(["wal recovery durability", "hnsw search graph"])
        v1 = tfidf.transform("wal durability")
        v2 = hash_embed("wal durability", 32)
        self.assertEqual(len(v1), 32)
        self.assertEqual(len(v2), 32)

    def test_clustering_pca_duplicates_and_benchmarks(self) -> None:
        vecs = generate_clustered_vectors(24, 12, clusters=3, seed=5)
        named = {f"v{i}": vecs[i] for i in range(len(vecs))}
        named["v0_dup"] = list(vecs[0])
        coords = project_pca_2d(vecs)
        self.assertEqual(len(coords), 24)
        clusters = cluster_points(named, k=3, seed=5)
        self.assertGreaterEqual(len(clusters), 1)
        dups = find_near_duplicates(named, max_distance=1e-4)
        self.assertTrue(any(p.id_a == "v0" and p.id_b == "v0_dup" for p in dups))
        outliers = find_outliers(named, top_k=2)
        self.assertEqual(len(outliers), 2)

        bench = run_benchmark_suite(num_vectors=48, dimension=16, num_queries=8, k=5, seed=3)
        self.assertGreaterEqual(len(bench), 4)
        self.assertEqual(bench[0].recall_at_k, 1.0)

    def test_snapshot_doctor_server_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            db = CollkalDatabase(root)
            coll = db.create_collection("notes", dimension=16)
            coll.upsert([
                Point("n1", hash_embed("wal crash recovery", 16), {"title": "WAL Notes", "text": "durability fsync"}),
                Point("n2", hash_embed("hnsw graph layers", 16), {"title": "HNSW Guide", "text": "approximate search"}),
            ])
            coll.seal()

            snap = export_collection_snapshot(coll)
            self.assertTrue(validate_snapshot(snap)["valid"])
            restored = restore_collection_snapshot(db, snap, override_name="notes-copy")
            self.assertEqual(restored.count(), 2)

            jsonl_path = Path(tmp) / "backup.jsonl"
            self.assertEqual(export_jsonl(coll, jsonl_path), 2)
            extra = db.create_collection("notes-jsonl", dimension=16)
            self.assertEqual(import_jsonl(extra, jsonl_path), 2)

            report = run_doctor(root)
            self.assertTrue(report.healthy)
            db.close()

            # Test CLI list & doctor commands
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--root", str(root), "doctor"]), 0)
                self.assertEqual(cli.main(["--root", str(root), "list"]), 0)

            # Test standalone HTTP server endpoints
            server, sdb = create_server(root, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
                    self.assertEqual(json.loads(resp.read())["status"], "ok")
                req = Request(
                    f"http://127.0.0.1:{port}/api/collections/notes/search",
                    data=json.dumps({"text": "wal durability", "mode": "hybrid", "k": 2}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp:
                    payload = json.loads(resp.read())
                    self.assertEqual(payload["searchMode"], "hybrid")
                    self.assertEqual(payload["hits"][0]["id"], "n1")
            finally:
                server.shutdown()
                server.server_close()
                sdb.close()


if __name__ == "__main__":
    unittest.main()
