"""Unit tests for the pure-Python Collkal storage engine."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collkal import CollkalDatabase, Point, batch_distances, detect_gpu_backend, embed_text


class CollkalPythonEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="collkal-py-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_crc32_known_vector(self) -> None:
        self.assertEqual(zlib.crc32(b"123456789") & 0xFFFFFFFF, 0xCBF43926)

    def test_gpu_backend_detection_and_batch_distances(self) -> None:
        info = detect_gpu_backend()
        self.assertIn(info.backend, {"cuda", "mps", "cupy", "numpy", "cpu"})
        self.assertIsInstance(info.device_name, str)

        query = [1.0, 0.0, 0.0]
        vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

        dists_cos, used = batch_distances(query, vectors, metric="cosine")
        self.assertIn(used, {"cuda", "mps", "cupy", "numpy", "cpu"})
        self.assertAlmostEqual(dists_cos[0], 0.0, places=5)
        self.assertAlmostEqual(dists_cos[1], 1.0, places=5)

        dists_l2, _ = batch_distances(query, vectors, metric="l2")
        self.assertAlmostEqual(dists_l2[0], 0.0, places=5)
        self.assertAlmostEqual(dists_l2[1], 2.0 ** 0.5, places=5)

        dists_ip, _ = batch_distances(query, vectors, metric="innerProduct") 
        self.assertAlmostEqual(dists_ip[0], -1.0, places=5)
        self.assertAlmostEqual(dists_ip[1], 0.0, places=5)

    def test_upsert_filtered_search_seal_compact_reopen(self) -> None:
        db = CollkalDatabase(self.root, durability="strict")
        coll = db.create_collection("articles", dimension=64, metric="cosine", normalize_vectors=True)
        coll.upsert(
            [
                Point(
                    id="wal-notes",
                    vector=embed_text("Write-ahead log durability and IEEE CRC-32 checksums", 64),
                    payload={"category": "storage", "year": 2026},
                ),
                Point(
                    id="hnsw-guide",
                    vector=embed_text("Hierarchical Navigable Small World approximate index", 64),
                    payload={"category": "indexing", "year": 2026},
                ),
                Point(
                    id="compact-doc",
                    vector=embed_text("Segment compaction merges sealed binary files", 64),
                    payload={"category": "storage", "year": 2025},
                ),
            ]
        )
        self.assertEqual(coll.count(), 3)

        hits = coll.search(
            text="write ahead log crash recovery crc32",
            k=2,
            metadata_filter={
                "combinator": "and",
                "conditions": [{"field": "category", "op": "eq", "value": "storage"}],
            },
        )
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].id, "wal-notes")

        self.assertTrue(coll.seal())
        coll.delete(["compact-doc"])
        report = coll.compact()
        self.assertEqual(report["rowsAfter"], 2)
        db.close()

        # Append a torn line to WAL tail to verify crash-safe truncation on reopen
        wal_path = self.root / "collections" / "articles" / "wal" / "wal.log"
        wal_path.parent.mkdir(parents=True, exist_ok=True)
        with wal_path.open("ab") as fh:
            fh.write(b'{"op":"upsert","broken":')

        reopened = CollkalDatabase(self.root)
        reloaded = reopened.collection("articles")
        self.assertEqual(reloaded.count(), 2)
        reopened.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
