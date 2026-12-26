"""Tests for the full-contract Python workbench backend, query DSL, MMR, and pipelines."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from collkal.engine import CollkalDatabase
from collkal.pipelines import hybrid_retrieve, ingest_directory
from collkal.query import evaluate_dsl, explain_filter, parse_filter_dsl
from collkal.rerank import RerankCandidate, lexical_boost_rerank, mmr_rerank
from collkal.workbench import WorkbenchDatabase, _run_workbench_benchmark, seed_initial_collections


class CollkalWorkbenchAndPipelineTests(unittest.TestCase):
    def test_workbench_seed_search_compact_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "wb"
            db = WorkbenchDatabase(root)
            seed_initial_collections(db)
            self.assertIn("knowledge-base", db.list_collections())
            self.assertIn("demo-3d", db.list_collections())

            kb = db.collection("knowledge-base")
            graph = kb.get_hnsw_graph_snapshot(max_nodes=50)
            self.assertEqual(graph["indexType"], "hnsw")
            self.assertEqual(len(graph["nodes"]), 12)
            self.assertGreater(len(graph["edges"]), 0)

            demo = db.collection("demo-3d")
            demo_graph = demo.get_hnsw_graph_snapshot(max_nodes=50)
            self.assertEqual(demo_graph["indexType"], "hnsw")
            self.assertEqual(len(demo_graph["nodes"]), 4)
            self.assertGreater(len(demo_graph["edges"]), 0)
            self.assertGreaterEqual(demo_graph["maxLevel"], 1)

            res_hybrid = kb.search(
                vector=None,
                text="wal crash recovery",
                k=3,
                with_payload=True,
                with_vector=False,
                ef=None,
                flt=None,
                mode="hybrid",
            )
            self.assertEqual(res_hybrid["searchMode"], "hybrid")
            self.assertEqual(res_hybrid["hits"][0]["id"], "wal-recovery")

            res_bm25 = kb.search(
                vector=None,
                text="compaction tombstones",
                k=3,
                with_payload=True,
                with_vector=False,
                ef=None,
                flt=None,
                mode="bm25",
            )
            self.assertEqual(res_bm25["hits"][0]["id"], "compaction-tombstones")

            kb.delete(["sq8-quantization"])
            rep = kb.compact()
            self.assertTrue(rep["compacted"])
            self.assertEqual(rep["rowsAfter"], 11)

            snap = kb.export_snapshot()
            self.assertEqual(snap["format"], "collkal-snapshot-v1")
            self.assertEqual(len(snap["points"]), 11)

            # Torn WAL recovery
            kb.inject_torn_wal()
            db.close()
            reopened = WorkbenchDatabase(root)
            try:
                kb2 = reopened.collection("knowledge-base")
                self.assertTrue(kb2.recovery["truncatedTornTail"])
                self.assertEqual(kb2.count(), 11)
            finally:
                reopened.close()

            bench = _run_workbench_benchmark({"vectorCount": 64, "dimension": 16, "queries": 8, "k": 5})
            self.assertGreaterEqual(bench["recallAtK"], 0.8)

    def test_query_dsl_and_rerank_and_pipeline(self) -> None:
        flt = parse_filter_dsl('category == "storage" AND year >= 2025')
        self.assertEqual(flt["combinator"], "and")
        self.assertTrue(evaluate_dsl({"category": "storage", "year": 2026}, 'category == "storage" AND year >= 2025'))
        self.assertFalse(evaluate_dsl({"category": "search", "year": 2026}, 'category == "storage" AND year >= 2025'))
        self.assertIn("storage", explain_filter(flt))

        cands = [
            RerankCandidate("a", [1.0, 0.0], 0.9, "wal crash recovery"),
            RerankCandidate("b", [0.99, 0.01], 0.88, "wal recovery notes"),
            RerankCandidate("c", [0.0, 1.0], 0.7, "hnsw graph layers"),
        ]
        diverse = mmr_rerank([1.0, 0.0], cands, k=2, lambda_mult=0.3)
        self.assertEqual(diverse[0].id, "a")
        self.assertEqual(diverse[1].id, "c")

        boosted = lexical_boost_rerank("hnsw graph", cands)
        self.assertEqual(boosted[0].id, "c")

        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            (docs_dir / "guide.md").write_text("# WAL\nWrite ahead log durability.\n\n# HNSW\nGraph search.\n", encoding="utf-8")
            (docs_dir / "items.json").write_text(json.dumps([{"id": "j1", "title": "PQ", "text": "Product quantization ADC"}]), encoding="utf-8")
            db = CollkalDatabase(Path(tmp) / "db")
            coll = db.create_collection("corpus", dimension=32)
            stats = ingest_directory(coll, docs_dir)
            self.assertEqual(stats["filesProcessed"], 2)
            self.assertEqual(stats["chunksIngested"], 3)
            hits = hybrid_retrieve(coll, "product quantization", k=2, use_mmr=True)
            self.assertEqual(hits[0]["id"], "j1")
            db.close()


if __name__ == "__main__":
    unittest.main()
