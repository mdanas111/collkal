"""Regression tests for core Python HNSW parity, benchmark history persistence, schema inference, and WAL doctor."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collkal import CollkalDatabase, CollkalError, Point  # noqa: E402


class ParityAndApisTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="collkal-parity-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_core_engine_hnsw_lifecycle_filter_and_reopen(self) -> None:
        db = CollkalDatabase(self.root, durability="strict")
        with self.assertRaises(CollkalError) as ctx:
            db.create_collection("bad_idx", dimension=4, index="bogus")
        self.assertEqual(ctx.exception.code, "invalidArgument")

        coll = db.create_collection(
            "vecs",
            dimension=4,
            metric="cosine",
            index="hnsw",
            hnsw={"m": 8, "efConstruction": 64, "efSearch": 32},
        )
        points = [
            Point(id="a1", vector=[1.0, 0.05, 0.0, 0.0], payload={"group": "alpha"}),
            Point(id="a2", vector=[0.95, 0.1, 0.0, 0.0], payload={"group": "alpha"}),
            Point(id="b1", vector=[0.0, 1.0, 0.05, 0.0], payload={"group": "beta"}),
            Point(id="b2", vector=[0.05, 0.95, 0.0, 0.0], payload={"group": "beta"}),
            Point(id="c1", vector=[0.0, 0.0, 1.0, 0.05], payload={"group": "gamma"}),
        ]
        coll.upsert(points)

        hits = coll.search(vector=[1.0, 0.0, 0.0, 0.0], k=2, ef=32)
        self.assertEqual([h.id for h in hits], ["a1", "a2"])
        self.assertTrue(all(h.source.endswith(":hnsw") for h in hits))

        filtered = coll.search(
            vector=[1.0, 0.0, 0.0, 0.0],
            k=2,
            metadata_filter={"combinator": "and", "conditions": [{"field": "group", "op": "eq", "value": "beta"}]},
        )
        self.assertEqual({h.id for h in filtered}, {"b1", "b2"})

        coll.delete(["a1"])
        after_del = coll.search(vector=[1.0, 0.0, 0.0, 0.0], k=2)
        self.assertNotIn("a1", [h.id for h in after_del])

        coll.seal()
        report = coll.compact()
        self.assertTrue(report["compacted"])
        db.close()

        reopened = CollkalDatabase(self.root)
        rc = reopened.collection("vecs")
        self.assertEqual(rc.index, "hnsw")
        self.assertEqual(rc.hnsw_config["m"], 8)
        stats = rc.hnsw_stats()
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats["liveNodes"], 4)
        self.assertEqual(rc.search(vector=[1.0, 0.0, 0.0, 0.0], k=1)[0].id, "a2")
        reopened.close()

    def _start_server(self, token: str) -> tuple[subprocess.Popen[str], str]:
        env = os.environ.copy()
        env["COLLKAL_WORKBENCH_TOKEN"] = token
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, 'python'); "
                    f"from collkal.workbench import serve_workbench; "
                    f"serve_workbench({str(self.root)!r}, host='127.0.0.1', port=0)"
                ),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        self.assertTrue(line.startswith("COLLKAL_WORKBENCH_PORT="), msg=f"unexpected output: {line}")
        port = int(line.split("=", 1)[1])
        return proc, f"http://127.0.0.1:{port}"

    def _stop_server(self, proc: subprocess.Popen[str]) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    def _req_json(self, url: str, token: str, *, method: str = "GET", body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"X-Collkal-Token": token}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_workbench_benchmark_history_schema_and_wal_doctor(self) -> None:
        token = "parity-test-token"
        proc, base = self._start_server(token)
        try:
            # 1. Benchmark run persists to disk
            run1 = self._req_json(
                f"{base}/api/benchmark",
                token,
                method="POST",
                body={
                    "vectorCount": 64,
                    "dimension": 8,
                    "queries": 5,
                    "k": 5,
                    "metric": "cosine",
                    "m": 8,
                    "efConstruction": 32,
                    "efSearch": 16,
                },
            )
            self.assertEqual(run1["runNumber"], 1)
            self.assertIn("timestamp", run1)
            self.assertIn("recordedAt", run1)
            self.assertTrue((self.root / "BENCHMARK_HISTORY.json").exists())

            # 2. Schema inference returns populated fields for seeded collection
            schema = self._req_json(f"{base}/api/collections/knowledge-base/schema", token)
            self.assertGreater(schema["totalPoints"], 0)
            field_names = {f["name"] for f in schema["fields"]}
            self.assertIn("title", field_names)
            self.assertIn("category", field_names)
            title_field = next(f for f in schema["fields"] if f["name"] == "title")
            self.assertEqual(title_field["type"], "string")
            self.assertTrue(title_field["required"])
            self.assertEqual(title_field["coveragePct"], 100.0)

            # 3. WAL doctor reports healthy on clean seeded collection
            doc_ok = self._req_json(f"{base}/api/collections/knowledge-base/wal-doctor", token)
            self.assertTrue(doc_ok["healthy"])
            self.assertEqual(doc_ok["status"], "healthy")
            self.assertEqual(doc_ok["walCorruptLines"], 0)
            self.assertTrue(len(doc_ok["segments"]) >= 1)
            self.assertTrue(all(s["crcValid"] for s in doc_ok["segments"]))

            # 4. Inject torn WAL and confirm doctor warns
            self._req_json(f"{base}/api/collections/knowledge-base/torn-wal", token, method="POST", body={})
            doc_warn = self._req_json(f"{base}/api/collections/knowledge-base/wal-doctor", token)
            self.assertTrue(doc_warn["healthy"])
            self.assertEqual(doc_warn["status"], "warning")
            self.assertGreaterEqual(doc_warn["walCorruptLines"], 1)
        finally:
            self._stop_server(proc)

        # 5. Restart server and confirm benchmark history persisted across restarts
        proc2, base2 = self._start_server(token)
        try:
            hist = self._req_json(f"{base2}/api/benchmark/history", token)
            self.assertEqual(len(hist["history"]), 1)
            self.assertEqual(hist["history"][0]["runNumber"], 1)
            self.assertEqual(hist["nextRunNumber"], 2)

            cleared = self._req_json(f"{base2}/api/benchmark/history", token, method="DELETE")
            self.assertTrue(cleared["cleared"])
            self.assertEqual(cleared["history"], [])

            hist_after = self._req_json(f"{base2}/api/benchmark/history", token)
            self.assertEqual(hist_after["history"], [])
            self.assertEqual(hist_after["nextRunNumber"], 1)

            # 6. Tamper segment IDS.json and confirm doctor detects CRC error
            seg_dir = sorted((self.root / "collections" / "knowledge-base" / "segments").iterdir())[0]
            ids_path = seg_dir / "IDS.json"
            orig_ids = ids_path.read_bytes()
            try:
                parsed = json.loads(orig_ids.decode("utf-8"))
                parsed.append("tampered-id")
                ids_path.write_text(json.dumps(parsed), encoding="utf-8")
                doc_err = self._req_json(f"{base2}/api/collections/knowledge-base/wal-doctor", token)
                self.assertFalse(doc_err["healthy"])
                self.assertEqual(doc_err["status"], "error")
                self.assertTrue(any(not s["crcValid"] for s in doc_err["segments"]))
            finally:
                ids_path.write_bytes(orig_ids)
        finally:
            self._stop_server(proc2)

    def test_deployment_artifacts_exist(self) -> None:
        repo = Path(__file__).resolve().parents[2]
        dockerfile = repo / "Dockerfile"
        dockerignore = repo / ".dockerignore"
        render_yaml = repo / "render.yaml"
        self.assertTrue(dockerfile.exists())
        self.assertTrue(dockerignore.exists())
        self.assertTrue(render_yaml.exists())
        df_text = dockerfile.read_text(encoding="utf-8")
        self.assertIn("python3", df_text)
        self.assertIn("npm run build", df_text)
        self.assertIn("/api/health", df_text)
        ry_text = render_yaml.read_text(encoding="utf-8")
        self.assertIn("runtime: docker", ry_text)
        self.assertIn("healthCheckPath: /api/health", ry_text)
        self.assertIn("mountPath: /data", ry_text)
