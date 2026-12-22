"""Integration tests for Collkal's Python LabService powering the workbench Lab tab."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from collkal.lab import LabService
from collkal.workbench import WorkbenchDatabase


class CollkalLabServiceTests(unittest.TestCase):
    def test_lab_tuner_codecs_anomalies_plan_and_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = WorkbenchDatabase(root, durability="strict")
            coll = db.create_collection(
                {
                    "name": "lab-kb",
                    "dimension": 8,
                    "metric": "cosine",
                    "index": "hnsw",
                    "normalizeVectors": True,
                }
            )
            pts = [
                {
                    "id": f"doc-{i}",
                    "vector": [1.0, 0.1 * (i % 3), 0.05 * i, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "payload": {"title": f"Document {i}", "text": "wal crash recovery durability hnsw"},
                }
                for i in range(8)
            ]
            pts.append(
                {
                    "id": "outlier-1",
                    "vector": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    "payload": {"title": "Outlier", "text": "unrelated orthogonal vector"},
                }
            )
            coll.upsert(pts)
            lab = LabService(root)

            # 1. Recall vs Latency Pareto tuner
            tuner_res = lab.run_tuner(coll, {"vectorCount": 48, "dimension": 8, "queries": 6, "k": 3, "targetRecall": 0.9})
            self.assertGreaterEqual(len(tuner_res["points"]), 7)
            self.assertIsNotNone(tuner_res["recommended"])
            self.assertTrue(any(p["isParetoOptimal"] for p in tuner_res["points"]))

            # 2. Compression codec comparison
            codec_res = lab.run_codec_comparison(coll)
            names = [c["codec"] for c in codec_res["codecs"]]
            self.assertIn("fp32", names)
            self.assertIn("fp16", names)
            self.assertIn("int4", names)

            # 3. Anomaly scan
            anom_res = lab.run_anomaly_scan(coll, {"method": "knn", "k": 3, "threshold": 1.3})
            self.assertEqual(anom_res["totalPoints"], 9)
            self.assertEqual(anom_res["results"][0]["id"], "outlier-1")

            # 4. Planner & live cache hit/miss probe
            p1 = lab.run_plan_and_cache(
                coll,
                {"simulateVectors": 25000, "hasTextQuery": True, "hasFilter": True, "selectivity": 0.05, "probeCache": True},
            )
            self.assertEqual(p1["plan"]["indexStrategy"], "hybrid_rrf")
            self.assertEqual(p1["plan"]["filterStrategy"], "pre_filter")
            self.assertEqual(p1["cache"]["lastProbe"]["status"], "miss")
            p2 = lab.run_plan_and_cache(
                coll,
                {"simulateVectors": 25000, "hasTextQuery": True, "hasFilter": True, "selectivity": 0.05, "probeCache": True},
            )
            self.assertEqual(p2["cache"]["lastProbe"]["status"], "hit")
            self.assertEqual(p2["cache"]["lru"]["hits"], 1)

            # 5. Version commit, diff, and rollback
            v1 = lab.commit_version(coll, {"message": "baseline", "tag": "v1"})
            coll.delete(["doc-0"])
            coll.upsert([{"id": "doc-new", "vector": [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "payload": {"title": "New"}}])
            v2 = lab.commit_version(coll, {"message": "after edits"})
            diff = lab.diff_versions(coll, "v1", v2["committed"])
            self.assertEqual(diff["added"], ["doc-new"])
            self.assertEqual(diff["deleted"], ["doc-0"])

            rb = lab.rollback_version(coll, "v1")
            self.assertEqual(rb["rolledBackTo"], v1["committed"])
            live_ids = {p["id"] for p in rb["points"]}
            self.assertIn("doc-0", live_ids)
            self.assertNotIn("doc-new", live_ids)


if __name__ == "__main__":
    unittest.main()
