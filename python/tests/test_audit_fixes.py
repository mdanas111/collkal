"""Regression tests for technical audit findings C1, C2, C4, H3, H4, H5, H6."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collkal import CollkalDatabase, CollkalError, Point  # noqa: E402
from collkal.workbench import WorkbenchDatabase  # noqa: E402


class AuditFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="collkal-audit-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_c1_append_only_wal_does_not_rewrite_prior_bytes(self) -> None:
        db = CollkalDatabase(self.root, durability="strict")
        coll = db.create_collection("docs", dimension=2, metric="l2")
        coll.upsert([Point(id="p0", vector=[1.0, 0.0], payload={"i": 0})])
        wal_path = self.root / "collections" / "docs" / "wal" / "wal.log"
        first_bytes = wal_path.read_bytes()
        first_inode = os.stat(wal_path).st_ino

        coll.upsert([Point(id="p1", vector=[0.0, 1.0], payload={"i": 1})])
        second_bytes = wal_path.read_bytes()
        second_inode = os.stat(wal_path).st_ino

        self.assertEqual(first_inode, second_inode)
        self.assertTrue(second_bytes.startswith(first_bytes))
        self.assertGreater(len(second_bytes), len(first_bytes))

        coll.delete(["p0"])
        third_bytes = wal_path.read_bytes()
        self.assertTrue(third_bytes.startswith(second_bytes))
        db.close()

        reopened = CollkalDatabase(self.root)
        self.assertEqual(reopened.collection("docs").count(), 1)
        reopened.close()

    def test_c2_refuses_cpp_database_without_modifying_files(self) -> None:
        (self.root / "collections" / "cppc" / "wal").mkdir(parents=True)
        db_meta = json.dumps({"engineFormat": "cpp-tsv-v1", "config": {"durability": "strict"}})
        catalog = json.dumps({"collections": [{"name": "cppc"}]})
        wal_text = "UPSERT\tx\t2\t1,0\t\t12345\n"
        (self.root / "DB_META.json").write_text(db_meta, encoding="utf-8")
        (self.root / "CATALOG.json").write_text(catalog, encoding="utf-8")
        (self.root / "collections" / "cppc" / "wal" / "wal.log").write_text(wal_text, encoding="utf-8")

        with self.assertRaises(CollkalError) as ctx:
            CollkalDatabase(self.root)
        self.assertEqual(ctx.exception.code, "incompatibleFormat")

        # Files must remain byte-for-byte untouched
        self.assertEqual((self.root / "DB_META.json").read_text(encoding="utf-8"), db_meta)
        self.assertEqual((self.root / "CATALOG.json").read_text(encoding="utf-8"), catalog)
        self.assertEqual(
            (self.root / "collections" / "cppc" / "wal" / "wal.log").read_text(encoding="utf-8"),
            wal_text,
        )

    def test_h3_tampered_wal_and_segment_files_fail_closed(self) -> None:
        db = CollkalDatabase(self.root, durability="strict")
        coll = db.create_collection("docs", dimension=2, metric="l2")
        coll.upsert([Point(id="a", vector=[1.0, 2.0], payload={"title": "orig"})])
        coll.seal()
        coll.upsert([Point(id="b", vector=[3.0, 4.0], payload={"title": "wal"})])
        db.close()

        wal_path = self.root / "collections" / "docs" / "wal" / "wal.log"
        orig_wal = wal_path.read_text(encoding="utf-8")
        rec = json.loads(orig_wal.strip().splitlines()[0])
        rec["payload"] = {"title": "tampered"}
        wal_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        with self.assertRaises(CollkalError) as ctx:
            CollkalDatabase(self.root)
        self.assertEqual(ctx.exception.code, "corrupted")
        wal_path.write_text(orig_wal, encoding="utf-8")

        seg_dirs = list((self.root / "collections" / "docs" / "segments").iterdir())
        self.assertEqual(len(seg_dirs), 1)
        seg = seg_dirs[0]

        for filename in ("IDS.json", "PAYLOAD.json", "TOMBSTONES.json"):
            target = seg / filename
            saved = target.read_bytes()
            # Mutate content while keeping valid JSON
            parsed = json.loads(saved.decode("utf-8"))
            if isinstance(parsed, list):
                parsed.append("tampered")
            else:
                parsed["tampered"] = "x"
            target.write_text(json.dumps(parsed), encoding="utf-8")
            with self.assertRaises(CollkalError) as ctx:
                CollkalDatabase(self.root)
            self.assertEqual(ctx.exception.code, "corrupted", msg=f"{filename} did not fail CRC check")
            target.write_bytes(saved)

        # Clean state reopens properly
        ok_db = CollkalDatabase(self.root)
        self.assertEqual(ok_db.collection("docs").count(), 2)
        ok_db.close()

    def test_h4_writer_lock_blocks_second_handle_until_close(self) -> None:
        db1 = CollkalDatabase(self.root)
        with self.assertRaises(CollkalError) as ctx:
            CollkalDatabase(self.root)
        self.assertEqual(ctx.exception.code, "locked")
        db1.close()

        db2 = CollkalDatabase(self.root)
        db2.close()

        w1 = WorkbenchDatabase(self.root)
        with self.assertRaises(CollkalError) as ctx:
            WorkbenchDatabase(self.root)
        self.assertEqual(ctx.exception.code, "locked")
        w1.close()

    def test_h5_rejects_nan_and_inf_on_upsert_and_search(self) -> None:
        db = CollkalDatabase(self.root)
        coll = db.create_collection("finite", dimension=3, metric="l2")
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(CollkalError) as ctx:
                coll.upsert([Point(id="bad", vector=[bad, 0.0, 0.0])])
            self.assertEqual(ctx.exception.code, "invalidArgument")
        coll.upsert([Point(id="ok", vector=[1.0, 0.0, 0.0])])
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(CollkalError) as ctx:
                coll.search(vector=[0.0, bad, 0.0], k=1)
            self.assertEqual(ctx.exception.code, "invalidArgument")
        db.close()

    def test_h6_auto_seal_threshold_bounds_mutable_wal(self) -> None:
        db = CollkalDatabase(self.root, durability="relaxed", mutable_segment_max_points=5)
        coll = db.create_collection("stream", dimension=2, metric="l2")
        for i in range(12):
            coll.upsert([Point(id=f"p{i}", vector=[float(i), 1.0])])
        seg_dir = self.root / "collections" / "stream" / "segments"
        self.assertGreaterEqual(len(list(seg_dir.iterdir())), 2)
        self.assertEqual(coll.count(), 12)
        db.close()

    def test_c4_workbench_http_auth_origin_content_type_and_redaction(self) -> None:
        token = "unit-test-secret-token"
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
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline().strip()
            self.assertTrue(line.startswith("COLLKAL_WORKBENCH_PORT="), msg=f"unexpected output: {line}")
            port = int(line.split("=", 1)[1])
            base = f"http://127.0.0.1:{port}"

            # /api/health is accessible without token
            with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            # /api/state requires token -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/state", timeout=5)
            self.assertEqual(ctx.exception.code, 401)

            # /api/state with token succeeds and omits raw file contents
            req = urllib.request.Request(
                f"{base}/api/state",
                headers={"X-Collkal-Token": token},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                state = json.loads(resp.read().decode("utf-8"))
            disk_files = state.get("diskFiles", [])
            self.assertTrue(len(disk_files) > 0)
            for f in disk_files:
                content_l = f.get("content", "").lower()
                self.assertTrue(
                    "omitted" in content_l or "binary float32le" in content_l,
                    msg=f"unredacted disk file content: {f.get('path')}: {content_l}",
                )

            # Mutating POST with foreign Origin -> 403
            bad_origin = urllib.request.Request(
                f"{base}/api/collections",
                data=b'{"name":"x","dimension":2}',
                method="POST",
                headers={
                    "X-Collkal-Token": token,
                    "Origin": "https://evil.example",
                    "Content-Type": "application/json",
                },
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_origin, timeout=5)
            self.assertEqual(ctx.exception.code, 403)

            # Mutating POST with non-JSON Content-Type -> 415
            bad_ct = urllib.request.Request(
                f"{base}/api/collections",
                data=b"name=x",
                method="POST",
                headers={
                    "X-Collkal-Token": token,
                    "Content-Type": "text/plain",
                },
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_ct, timeout=5)
            self.assertEqual(ctx.exception.code, 415)
        finally:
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


if __name__ == "__main__":
    unittest.main()
