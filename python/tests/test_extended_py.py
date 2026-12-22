"""Extended unit tests covering Collkal's Python math, storage, IR, and index modules."""

from __future__ import annotations

import math
import random
import tempfile
import unittest
from pathlib import Path

from collkal import (
    ann_tree,
    anomaly,
    batch_ops,
    cache,
    clustering_eval,
    compression,
    eval as eval_mod,
    filter_expr,
    formats,
    graph_index,
    hnsw_ops,
    kd_tree,
    linalg,
    lsh,
    metrics,
    migration,
    multivector,
    planner,
    recall_tuner,
    recommender,
    schema,
    sharding,
    sparse,
    telemetry,
    text_analysis,
    versioning,
    wal_tools,
)


def _random_vectors(count: int, dim: int, seed: int = 123) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(count)]


class CollkalMetricsTests(unittest.TestCase):
    def test_core_and_distribution_metrics(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0]
        b = [2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(metrics.euclidean_distance(a, b), 2.0, places=6)
        self.assertAlmostEqual(metrics.squared_euclidean_distance(a, b), 4.0, places=6)
        self.assertAlmostEqual(metrics.manhattan_distance(a, b), 4.0, places=6)
        self.assertAlmostEqual(metrics.chebyshev_distance(a, b), 1.0, places=6)
        self.assertAlmostEqual(metrics.minkowski_distance(a, b, p=2.0), 2.0, places=6)
        self.assertAlmostEqual(metrics.dot_product(a, b), 40.0, places=6)
        self.assertAlmostEqual(metrics.inner_product_distance(a, b), -40.0, places=6)
        self.assertAlmostEqual(metrics.cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=6)
        self.assertAlmostEqual(metrics.cosine_distance([1.0, 0.0], [0.0, 1.0]), 1.0, places=6)
        self.assertAlmostEqual(metrics.angular_distance([1.0, 0.0], [0.0, 1.0]), 0.5, places=6)
        self.assertAlmostEqual(metrics.correlation_distance(a, b), 0.0, places=6)
        self.assertAlmostEqual(metrics.bray_curtis_distance(a, a), 0.0, places=6)
        self.assertAlmostEqual(metrics.canberra_distance(a, a), 0.0, places=6)
        self.assertAlmostEqual(metrics.jaccard_distance([1.0, 0.0, 1.0], [1.0, 1.0, 0.0]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.hamming_distance([1.0, 0.0, 1.0], [1.0, 1.0, 0.0]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics.dice_distance([1.0, 0.0], [1.0, 0.0]), 0.0, places=6)
        self.assertAlmostEqual(metrics.jensen_shannon_distance([0.5, 0.5], [0.5, 0.5]), 0.0, places=6)
        self.assertAlmostEqual(metrics.kl_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, places=6)
        self.assertAlmostEqual(sum(metrics.softmax([1.0, 2.0, 3.0])), 1.0, places=6)
        self.assertAlmostEqual(metrics.spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]), 1.0, places=6)
        self.assertAlmostEqual(metrics.diagonal_mahalanobis_distance([1.0, 2.0], [1.0, 2.0], [1.0, 4.0]), 0.0, places=6)
        self.assertAlmostEqual(metrics.weighted_jaccard_distance([1.0, 2.0], [1.0, 2.0]), 0.0, places=6)
        fn = metrics.get_metric_fn("l2")
        self.assertAlmostEqual(fn(a, b), 2.0, places=6)

        pmat = metrics.pairwise_distance_matrix([[0.0, 0.0], [3.0, 4.0]], metric="l2")
        self.assertAlmostEqual(pmat[0][1], 5.0, places=6)
        summary = metrics.distance_summary([0.0, 0.0], [[3.0, 4.0], [6.0, 8.0]], metric="l2")
        self.assertGreater(summary["max"], summary["min"])


class CollkalLinalgTests(unittest.TestCase):
    def test_matrix_cholesky_ridge_and_eigen(self) -> None:
        eye = linalg.identity(3)
        self.assertAlmostEqual(linalg.matrix_trace(eye), 3.0, places=6)
        self.assertAlmostEqual(linalg.frobenius_norm(eye), math.sqrt(3.0), places=6)
        self.assertEqual(linalg.zeros(2, 3), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        spd = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        chol = linalg.cholesky_decompose(spd)
        reconstructed = linalg.matmul(chol, linalg.transpose(chol))
        for r in range(3):
            for c in range(3):
                self.assertAlmostEqual(reconstructed[r][c], spd[r][c], places=6)

        rhs = [1.0, 2.0, 3.0]
        sol = linalg.cholesky_solve(spd, rhs)
        check = linalg.matvec(spd, sol)
        for a, b in zip(check, rhs):
            self.assertAlmostEqual(a, b, places=6)

        x = [[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]]
        y = [2.0, 3.0, 7.0, 8.0]
        w = linalg.ridge_regression(x, y, alpha=1e-6)
        self.assertAlmostEqual(w[0], 2.0, places=3)
        self.assertAlmostEqual(w[1], 3.0, places=3)

        pairs = linalg.top_eigenpairs(spd, num_components=2)
        self.assertEqual(len(pairs), 2)
        self.assertGreaterEqual(pairs[0][0], pairs[1][0])

        ortho = linalg.gram_schmidt([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        self.assertAlmostEqual(linalg.vec_dot(ortho[0], ortho[1]), 0.0, places=6)

        proj = linalg.RandomProjector(8, 4, seed=17)
        out = proj.transform_one([1.0] * 8)
        self.assertEqual(len(out), 4)
        std_rows, std_means, std_devs = linalg.standardize_matrix([[1.0, 2.0], [3.0, 6.0]])
        self.assertEqual(len(std_rows), 2)
        self.assertEqual(std_means, [2.0, 4.0])
        self.assertEqual(std_devs, [1.0, 2.0])
        self.assertEqual(len(linalg.weighted_average([[1.0, 0.0], [0.0, 1.0]], [0.5, 0.5])), 2)


class CollkalCompressionTests(unittest.TestCase):
    def test_fp16_bf16_int4_rvq(self) -> None:
        vecs = _random_vectors(24, 16, seed=7)
        fp16 = compression.encode_fp16(vecs[0])
        self.assertEqual(len(fp16), 32)
        dec16 = compression.decode_fp16(fp16)
        self.assertGreater(metrics.cosine_similarity(vecs[0], dec16), 0.9999)

        bf16 = compression.fp32_to_bf16_bytes(vecs[0])
        self.assertEqual(len(bf16), 32)
        dec_bf = compression.bf16_bytes_to_fp32(bf16)
        self.assertGreater(metrics.cosine_similarity(vecs[0], dec_bf), 0.999)

        q4 = compression.Int4Quantizer.fit(vecs)
        code4 = q4.encode(vecs[0])
        dec4 = q4.decode(code4)
        self.assertEqual(len(dec4), 16)
        self.assertGreater(metrics.cosine_similarity(vecs[0], dec4), 0.95)
        self.assertLess(q4.mean_squared_error(vecs), 0.5)

        rvq = compression.ResidualVectorQuantizer(16, stages=2, k_per_stage=4)
        rvq.fit(vecs)
        codes = rvq.encode(vecs[0])
        self.assertEqual(len(codes), 2)
        self.assertEqual(len(rvq.decode(codes)), 16)
        report = compression.compare_codecs(vecs)
        codec_names = {entry["codec"] for entry in report}
        self.assertIn("fp16", codec_names)
        self.assertIn("int4", codec_names)


class CollkalTreeIndexesTests(unittest.TestCase):
    def test_rp_forest_and_kd_tree(self) -> None:
        vecs = _random_vectors(50, 6, seed=21)
        forest = ann_tree.RandomProjectionForest(6, metric="l2", num_trees=10, max_leaf_size=6, seed=42)
        for i, v in enumerate(vecs):
            forest.add(f"p{i}", v)
        forest.build()
        hits = forest.search(vecs[4], k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0][0], "p4")
        self.assertIn("trees", forest.stats())
        self.assertTrue(forest.remove("p4"))

        kd = kd_tree.KDTree(6)
        kd.build([(f"k{i}", v) for i, v in enumerate(vecs)])
        self.assertGreaterEqual(kd.height(), 1)
        knn = kd.search_knn(vecs[9], k=3)
        self.assertEqual(knn[0][0], "k9")
        self.assertAlmostEqual(knn[0][1], 0.0, places=5)
        rad = kd.search_radius(vecs[9], radius=0.05)
        self.assertTrue(any(item[1] == "k9" for item in rad))


class CollkalEvalAndWalTests(unittest.TestCase):
    def test_eval_metrics_and_bootstrap(self) -> None:
        j1 = eval_mod.QueryJudgment("q1", frozenset({"d1", "d3"}), {"d1": 2.0, "d3": 1.0})
        j2 = eval_mod.QueryJudgment("q2", frozenset({"d2"}))
        run_a = {"q1": ["d1", "d2", "d3"], "q2": ["d2", "d1", "d4"]}
        run_b = {"q1": ["d4", "d2", "d3"], "q2": ["d5", "d2", "d4"]}
        rep_a = eval_mod.evaluate_run("dense", [j1, j2], run_a, k=3, latencies_ms={"q1": 1.2, "q2": 2.4})
        rep_b = eval_mod.evaluate_run("base", [j1, j2], run_b, k=3, latencies_ms={"q1": 2.0, "q2": 3.0})
        self.assertAlmostEqual(rep_a.mean_recall, 1.0)
        self.assertAlmostEqual(rep_a.mrr, 1.0)
        self.assertGreater(rep_a.mean_ndcg, rep_b.mean_ndcg)
        diff = eval_mod.compare_reports(rep_b, rep_a, metric="ndcg")
        self.assertEqual(diff["wins"], 2)
        self.assertIn("| dense |", eval_mod.format_markdown_table([rep_a, rep_b]))
        mean_v, lo, hi = eval_mod.bootstrap_confidence_interval([0.6, 0.8, 0.9, 1.0], iterations=200)
        self.assertLessEqual(lo, mean_v)
        self.assertLessEqual(mean_v, hi)
        self.assertGreater(eval_mod.rank_overlap(["a", "b"], ["b", "c"], 2), 0.0)
        self.assertAlmostEqual(eval_mod.spearman_rank_correlation(["a", "b", "c"], ["a", "b", "c"]), 1.0)

    def test_wal_scan_repair_and_compaction(self) -> None:
        raw = wal_tools.encode_frames([
            (wal_tools.OP_UPSERT, {"id": "p1", "v": [1, 2]}),
            (wal_tools.OP_UPSERT, {"id": "p1", "v": [3, 4]}),
            (wal_tools.OP_DELETE, {"id": "p2"}),
            (wal_tools.OP_UPSERT, {"id": "p3", "v": [5, 6]}),
        ])
        scan = wal_tools.scan_wal_bytes(raw)
        self.assertTrue(scan.is_clean)
        self.assertEqual(len(scan.frames), 4)
        self.assertEqual(wal_tools.plan_repair(scan).action, "none")

        est = wal_tools.estimate_compaction(scan, avg_vector_bytes=512, dead_ratio_threshold=0.2)
        self.assertEqual(est.live_ids, 2)
        self.assertEqual(est.overwritten_versions, 1)
        self.assertTrue(est.recommended)

        torn = wal_tools.simulate_torn_tail(raw, drop_bytes=6)
        damaged = wal_tools.scan_wal_bytes(torn)
        self.assertFalse(damaged.is_clean)
        plan = wal_tools.plan_repair(damaged)
        self.assertEqual(plan.action, "truncate")
        self.assertEqual(plan.valid_frames, 3)

        flipped = wal_tools.simulate_bit_flip(raw, 20)
        self.assertEqual(wal_tools.scan_wal_bytes(flipped).corrupt_reason, "crc_mismatch")
        self.assertIn("43 4b 57 4c", wal_tools.hexdump(raw, 0, 16))

        with tempfile.TemporaryDirectory() as tmp:
            wal_path = Path(tmp) / "wal.bin"
            wal_path.write_bytes(torn)
            applied = wal_tools.apply_repair(wal_path, backup=True)
            self.assertEqual(applied.action, "truncate")
            self.assertTrue(wal_tools.scan_wal_file(wal_path).is_clean)


class CollkalSchemaCacheShardingTests(unittest.TestCase):
    def test_schema_validation_inference_and_diff(self) -> None:
        s1 = schema.CollectionSchema("docs", version=1, allow_additional=False)
        s1.add_field(schema.FieldSpec("title", "string", required=True, min_length=2))
        s1.add_field(schema.FieldSpec("score", "number", default=0.0, has_default=True, min_value=0.0, max_value=1.0))
        s1.add_field(schema.FieldSpec("tags", "array", item_type="string"))
        res = s1.validate({"title": "Hello", "score": "0.5", "tags": ["a", "b"]}, coerce=True)
        self.assertTrue(res.valid)
        self.assertEqual(res.payload["score"], 0.5)
        self.assertFalse(s1.validate({"title": "x", "extra": 1}).valid)

        restored = schema.CollectionSchema.from_dict(s1.to_dict())
        self.assertEqual(restored.name, "docs")
        inferred = schema.infer_schema("auto", [{"a": 1, "b": "hi"}, {"a": 2, "b": "yo"}])
        self.assertTrue(inferred.fields["a"].required)

        s2 = schema.CollectionSchema("docs", version=2)
        s2.add_field(schema.FieldSpec("title", "string", required=True))
        s2.add_field(schema.FieldSpec("score", "integer", required=True))
        diff = schema.diff_schemas(s1, s2)
        self.assertTrue(diff.breaking)
        self.assertIn("tags", diff.removed_fields)
        self.assertIn("score", diff.type_changes)

    def test_lru_and_semantic_cache(self) -> None:
        now = [0.0]
        lru: cache.LRUTTLCache[str] = cache.LRUTTLCache(capacity=2, ttl_seconds=10.0, clock=lambda: now[0])
        lru.put("a:1", "one")
        lru.put("a:2", "two")
        self.assertEqual(lru.get("a:1"), "one")
        lru.put("b:1", "three")
        self.assertIsNone(lru.get("a:2"))
        now[0] = 15.0
        self.assertIsNone(lru.get("a:1"))
        self.assertEqual(lru.invalidate_prefix("b:"), 1)
        self.assertGreater(lru.stats().expirations, 0)

        key = cache.make_query_cache_key("kb", [1.0, 0.0], "hello", top_k=5)
        self.assertTrue(key.startswith("kb:"))

        sqc: cache.SemanticQueryCache[str] = cache.SemanticQueryCache(capacity=8, similarity_threshold=0.95)
        sqc.store("k1", "tenant-1", [1.0, 0.0, 0.0], "ans")
        val, sim = sqc.lookup("tenant-1", [0.99, 0.05, 0.0])
        self.assertEqual(val, "ans")
        self.assertGreaterEqual(sim, 0.95)
        val_other, _ = sqc.lookup("tenant-2", [1.0, 0.0, 0.0])
        self.assertIsNone(val_other)

    def test_sharding_ring_and_scatter_gather(self) -> None:
        r1 = sharding.HashRing(["s0", "s1", "s2"], vnodes_per_node=32)
        p = r1.locate("doc-42", replication_factor=2)
        self.assertEqual(len(p.replicas), 1)
        self.assertNotEqual(p.primary, p.replicas[0])
        dist = r1.distribution_stats([f"k{i}" for i in range(300)])
        self.assertEqual(dist["nodes"], 3)

        r2 = sharding.HashRing(["s0", "s1", "s2", "s3"], vnodes_per_node=32)
        plan = sharding.plan_rebalance(r1, r2, [f"k{i}" for i in range(200)])
        self.assertGreater(plan.churn_ratio, 0.05)
        self.assertLess(plan.churn_ratio, 0.55)

        router = sharding.ShardedRouter(["s0", "s1"], replication_factor=2)
        self.assertEqual(len(router.write_targets("abc")), 2)
        merged = router.scatter_gather(
            lambda shard: [{"id": "x", "s": 0.7 if shard == "s0" else 0.9}, {"id": shard, "s": 0.6}],
            key_fn=lambda item: item["id"],
            score_fn=lambda item: item["s"],
            top_k=2,
        )
        self.assertEqual(merged[0]["id"], "x")
        self.assertAlmostEqual(merged[0]["s"], 0.9)


class CollkalTextFormatsSparseMultiTests(unittest.TestCase):
    def test_text_analysis(self) -> None:
        toks = text_analysis.tokenize("Vector search indexes enable fast retrieval!", remove_stopwords=True)
        self.assertIn("vector", toks)
        self.assertGreater(len(text_analysis.ngrams(toks, 2)), 0)
        mh = text_analysis.MinHash(num_perm=64, seed=7)
        s1 = mh.signature(text_analysis.char_shingles("vector database search engine"))
        s2 = mh.signature(text_analysis.char_shingles("vector database search engines"))
        self.assertGreater(mh.estimate_jaccard(s1, s2), 0.7)

        dups = text_analysis.find_near_duplicates([
            ("a", "hybrid vector bm25 keyword search engine"),
            ("b", "hybrid vector bm25 keyword search engines"),
            ("c", "completely unrelated banana recipe pastry"),
        ], max_hamming=16)
        self.assertTrue(any(pair[0] == "a" and pair[1] == "b" for pair in dups))

        corpus = text_analysis.CorpusAnalyzer([
            "vector search uses hnsw graph indexes",
            "hnsw graph indexes accelerate vector search",
            "bm25 keyword search improves hybrid recall",
        ])
        kws = corpus.extract_keywords("hnsw graph accelerates vector search", top_k=3)
        self.assertTrue(kws)
        cols = corpus.top_collocations(min_count=2, top_k=3)
        self.assertTrue(cols)
        read = text_analysis.readability_report("Short clear sentences work well. Users read them quickly.")
        self.assertGreater(read["words"], 5.0)

    def test_formats_and_ckl_bundle(self) -> None:
        vecs = _random_vectors(4, 5, seed=3)
        dec_f = formats.decode_fvecs(formats.encode_fvecs(vecs))
        self.assertEqual(len(dec_f), 4)
        self.assertAlmostEqual(dec_f[1][2], vecs[1][2], places=5)

        ivecs = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(formats.decode_ivecs(formats.encode_ivecs(ivecs)), ivecs)
        bvecs = [[0, 128, 255], [7, 8, 9]]
        self.assertEqual(formats.decode_bvecs(formats.encode_bvecs(bvecs)), bvecs)

        csv_text = formats.export_csv(["a", "b"], vecs[:2], [{"k": 1}, {"k": 2}])
        ids, parsed_vecs, metas = formats.import_csv(csv_text)
        self.assertEqual(ids, ["a", "b"])
        self.assertEqual(len(parsed_vecs[0]), 5)
        self.assertEqual(metas[0]["k"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = formats.CklBundle(
                name="demo",
                metric="cosine",
                dimension=5,
                ids=("a", "b"),
                vectors=(tuple(vecs[0]), tuple(vecs[1])),
                metadata=({"tag": "x"}, {"tag": "y"}),
            )
            path = Path(tmp) / "demo.ckl"
            formats.save_ckl_file(path, bundle)
            loaded = formats.load_ckl_file(path)
            self.assertEqual(loaded.name, "demo")
            self.assertEqual(loaded.ids, ("a", "b"))
            corrupt = bytearray(path.read_bytes())
            corrupt[-1] ^= 0xFF
            with self.assertRaises(ValueError):
                formats.decode_ckl_bundle(bytes(corrupt))

    def test_sparse_and_multivector(self) -> None:
        v1 = sparse.SparseVector.from_dict({0: 1.0, 2: 2.0, 5: 3.0})
        v2 = sparse.SparseVector.from_dict({2: 4.0, 4: 1.0, 5: 2.0})
        self.assertAlmostEqual(sparse.sparse_dot(v1, v2), 14.0)
        self.assertAlmostEqual(sparse.sparse_cosine(v1, v1), 1.0, places=6)
        self.assertEqual(sparse.sparse_add(v1, v2).nnz, 4)
        self.assertEqual(v1.prune_top_k(2).nnz, 2)
        csr = sparse.CSRMatrix.from_vectors([v1, v2])
        self.assertAlmostEqual(csr.matvec(v2)[0], 14.0)

        idx = sparse.SparseInvertedIndex()
        idx.upsert("d1", v1)
        idx.upsert("d2", v2)
        self.assertEqual(idx.search(v2, top_k=1)[0][0], "d2")
        self.assertTrue(idx.delete("d1"))

        fused = sparse.fuse_sparse_and_dense([("a", 5.0), ("b", 1.0)], [("b", 0.9), ("c", 0.4)], alpha=0.5, top_k=3)
        self.assertEqual(len(fused), 3)

        q = multivector.MultiVector.from_raw([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        d_good = multivector.MultiVector.from_raw([[1.0, 0.0, 0.0], [0.0, 0.98, 0.1], [0.2, 0.2, 0.9]])
        d_bad = multivector.MultiVector.from_raw([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        self.assertGreater(multivector.maxsim(q, d_good), multivector.maxsim(q, d_bad))
        self.assertEqual(len(multivector.token_alignment(q, d_good)), 2)
        self.assertEqual(multivector.compress_to_centroids(d_good, 2).num_tokens, 2)
        mv_idx = multivector.MultiVectorIndex(3)
        mv_idx.upsert("good", d_good)
        mv_idx.upsert("bad", d_bad)
        self.assertEqual(mv_idx.search(q, top_k=2, shortlist_k=1)[0][0], "good")


class CollkalOpsAndAdvancedTests(unittest.TestCase):
    def test_telemetry_and_hnsw_ops(self) -> None:
        reg = telemetry.MetricsRegistry()
        reg.inc("queries", 4)
        reg.set_gauge("docs", 12.0)
        with reg.time_op("search"):
            reg.histogram("search").observe(2.5)
        snap = reg.snapshot()
        self.assertEqual(snap["counters"]["queries"], 4)
        self.assertIn("search", snap["histograms"])
        self.assertTrue(reg.to_json().startswith("{"))

        adj = {
            "a": ["b", "c"],
            "b": ["a", "c"],
            "c": ["a", "b"],
            "d": ["e"],
            "e": ["d"],
        }
        comps = hnsw_ops.connected_components(adj)
        self.assertEqual(len(comps), 2)
        self.assertEqual(hnsw_ops.shortest_path_bfs(adj, "a", "c"), ["a", "c"])
        stats = hnsw_ops.analyze_graph_layers({0: adj})[0]
        self.assertAlmostEqual(stats.largest_component_ratio, 0.6)
        plan = hnsw_ops.recommend_hnsw_params(50_000, 128, target_recall=0.98)
        self.assertEqual(plan.m, 32)

    def test_lsh_anomaly_and_vamana(self) -> None:
        vecs = _random_vectors(40, 8, seed=101)
        clsh = lsh.CosineLSHIndex(8, num_tables=12, hash_bits=8, seed=42)
        for i, v in enumerate(vecs):
            clsh.add(f"c{i}", v)
        self.assertEqual(clsh.query(vecs[2], top_k=3, multi_probe_bits=2)[0][0], "c2")
        self.assertTrue(clsh.delete("c2"))

        elsh = lsh.EuclideanLSHIndex(8, num_tables=10, num_projections=3, bucket_width=2.5, seed=7)
        for i, v in enumerate(vecs):
            elsh.add(f"e{i}", v)
        self.assertEqual(elsh.query(vecs[5], top_k=3, probe_neighbors=True)[0][0], "e5")

        ids = [f"in{i}" for i in range(15)] + ["outlier"]
        pts = [[i * 0.02, (i % 3) * 0.02, 0.01] for i in range(15)] + [[12.0, 12.0, 12.0]]
        self.assertEqual(anomaly.centroid_zscore_outliers(ids, pts, z_threshold=2.0)[0].id, "outlier")
        self.assertEqual(anomaly.knn_distance_outliers(ids, pts, k=4, threshold_ratio=2.0)[0].id, "outlier")
        self.assertEqual(anomaly.local_outlier_factor(ids, pts, k=4, lof_threshold=2.0)[0].id, "outlier")
        self.assertEqual(anomaly.mahalanobis_outliers(ids, pts, reg=1e-2, threshold_quantile=0.9)[0].id, "outlier")

        vamana = graph_index.VamanaGraphIndex(8, max_degree=8, search_list_size=16, alpha=1.2)
        vstats = vamana.build([(f"v{i}", v) for i, v in enumerate(vecs[:25])])
        self.assertEqual(vstats.num_nodes, 25)
        self.assertEqual(vamana.search(vecs[3], top_k=3)[0][0], "v3")

    def test_batch_migration_planner_and_recommender(self) -> None:
        collected: list[str] = []
        fail_once = {"flag": True}

        def sink(batch):
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("transient glitch")
            collected.extend(r.id for r in batch)

        rows = batch_ops.normalize_dicts([
            {"id": "1", "text": "alpha", "vector": [1.0, 0.0]},
            {"id": "1", "text": "alpha dup", "vector": [1.0, 0.0]},
            {"id": "2", "text": "", "vector": [0.0, 1.0]},
            {"id": "3", "text": "gamma", "vector": [0.5, 0.5]},
        ])
        ingestor = batch_ops.BatchIngestor(
            sink,
            batch_size=2,
            dedupe_by_id=True,
            max_retries=1,
            validator=lambda r: (bool(r.text), "empty text"),
        )
        rep = ingestor.run(rows)
        self.assertEqual(rep.accepted, 2)
        self.assertEqual(rep.deduplicated, 1)
        self.assertEqual(rep.failed, 1)
        self.assertEqual(collected, ["1", "3"])

        src = migration.CollectionSpec("kb", 8, "l2", 1)
        dst = migration.CollectionSpec("kb", 4, "cosine", 2)
        mplan = migration.plan_migration(src, dst, prefer_pca=True)
        self.assertEqual(mplan.dimension_action, "pca")
        vecs = _random_vectors(10, 8, seed=11)
        ids, new_vecs, new_meta = migration.migrate_records(
            [f"m{i}" for i in range(10)],
            vecs,
            [{"v": 1} for _ in range(10)],
            mplan,
            meta_transform=lambda m: {**m, "v": 2},
        )
        self.assertEqual(len(new_vecs[0]), 4)
        self.assertEqual(new_meta[0]["v"], 2)
        c1 = migration.collection_checksum(ids, new_vecs, new_meta)
        self.assertEqual(c1, migration.collection_checksum(list(reversed(ids)), list(reversed(new_vecs)), list(reversed(new_meta))))

        p_hybrid = planner.plan_query(
            planner.CollectionProfile(50_000, 128, has_bm25=True, tombstone_ratio=0.35),
            planner.QueryShape(top_k=10, has_text_query=True, has_filter=True, estimated_selectivity=0.05),
        )
        self.assertEqual(p_hybrid.index_strategy, "hybrid_rrf")
        self.assertEqual(p_hybrid.filter_strategy, "pre_filter")
        self.assertTrue(p_hybrid.suggest_compaction)
        self.assertIn("hybrid_rrf", planner.explain_plan(p_hybrid))

        item_vecs = {"i1": [1.0, 0.0, 0.0], "i2": [0.9, 0.1, 0.0], "i3": [0.0, 1.0, 0.0]}
        profile = recommender.build_user_profile([recommender.Interaction("i1", weight=1.0, age_days=0.0)], item_vecs)
        steered = recommender.rocchio_update(profile, positives=[[0.0, 1.0, 0.0]], negatives=[[0.0, 0.0, 1.0]])
        cands = [
            recommender.CandidateItem("i2", (0.9, 0.1, 0.0), category="a"),
            recommender.CandidateItem("i3", (0.0, 1.0, 0.0), category="a"),
            recommender.CandidateItem("i4", (0.6, 0.6, 0.0), category="b"),
        ]
        recs = recommender.recommend_items(steered, cands, top_k=2, max_per_category=1)
        self.assertEqual(len(recs), 2)
        self.assertNotEqual(recs[0].category, recs[1].category)

    def test_filter_expr_versioning_and_clustering_eval(self) -> None:
        docs = [
            {"author": {"name": "Ada"}, "score": 0.9, "tags": ["hnsw", "wal"], "title": "WAL Guide"},
            {"author": {"name": "Bob"}, "score": 0.4, "tags": ["bm25"], "title": "BM25 Notes"},
            {"author": {"name": "Ada"}, "score": 0.7, "tags": ["ivf"], "title": "IVF Tuning"},
        ]
        expr = {
            "$and": [
                {"author.name": "Ada"},
                {"score": {"$gte": 0.6}},
                {"$or": [{"tags": {"$contains": "wal"}}, {"title": {"$startswith": "IVF"}}]},
            ]
        }
        valid, err = filter_expr.validate_filter(expr)
        self.assertTrue(valid)
        self.assertIsNone(err)
        matched = filter_expr.filter_documents(docs, expr)
        self.assertEqual(len(matched), 2)
        stats = filter_expr.profile_filter(docs, expr)
        self.assertAlmostEqual(stats.selectivity, 2.0 / 3.0, places=5)
        self.assertIn("author.name", stats.field_references)

        hist = versioning.VersionHistory("kb")
        c1 = hist.commit([("p1", [1.0, 0.0], {"v": 1}), ("p2", [0.0, 1.0], {"v": 1})], message="init", tag="v1")
        c2 = hist.commit([("p1", [1.0, 0.0], {"v": 2}), ("p3", [0.5, 0.5], {"v": 1})], message="update")
        diff = hist.diff("v1", c2.version_id)
        self.assertEqual(diff.added, ("p3",))
        self.assertEqual(diff.updated, ("p1",))
        self.assertEqual(diff.deleted, ("p2",))
        rb = hist.rollback_plan(c1.version_id)
        self.assertEqual(rb["total_ops"], 3)
        self.assertEqual(len(hist.lineage()), 2)

        pts = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]]
        labels = [0, 0, 0, 1, 1, 1]
        rep = clustering_eval.evaluate_clustering(pts, labels)
        self.assertGreater(rep.silhouette, 0.9)
        self.assertLess(rep.davies_bouldin, 0.1)
        self.assertGreater(rep.calinski_harabasz, 100.0)
        self.assertAlmostEqual(clustering_eval.adjusted_rand_index(labels, [1, 1, 1, 0, 0, 0]), 1.0, places=6)

    def test_recall_tuner(self) -> None:
        ids, vecs, queries = recall_tuner.generate_tuning_workload(
            num_docs=40, num_queries=6, dimension=8, clusters=4, seed=13
        )
        truth = recall_tuner.compute_exact_ground_truth(ids, vecs, queries, top_k=3, metric="cosine")
        self.assertEqual(len(truth), 6)

        def factory(params):
            limit = int(params["scan_limit"])
            def _search(q, k):
                sub_ids = ids[:limit]
                sub_vecs = vecs[:limit]
                return recall_tuner.compute_exact_ground_truth(sub_ids, sub_vecs, [q], top_k=k, metric="cosine")[0]
            return _search

        report = recall_tuner.run_recall_sweep(
            [("partial", {"scan_limit": 15}), ("full", {"scan_limit": 40})],
            factory,
            queries,
            truth,
            top_k=3,
            target_recall=0.95,
        )
        self.assertIsNotNone(report.recommended)
        self.assertEqual(report.recommended.label, "full")
        self.assertIn("Recommended", report.to_markdown())
        eff = recall_tuner.summarize_tuning_efficiency(report)
        self.assertAlmostEqual(eff["max_recall"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
