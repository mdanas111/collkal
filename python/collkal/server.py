"""Standalone zero-dependency HTTP/JSON REST server for Python Collkal."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .bm25 import rank_bm25, reciprocal_rank_fusion
from .diagnostics import run_doctor
from .engine import CollkalDatabase, CollkalError, Point, _matches_filter
from .gpu import detect_gpu_backend
from .snapshot import export_collection_snapshot, restore_collection_snapshot


def _make_handler(db: CollkalDatabase) -> type[BaseHTTPRequestHandler]:
    class CollkalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path == "/api/health":
                    self._send_json(200, {"status": "ok", "engine": "python"})
                    return
                if path == "/api/compute":
                    info = detect_gpu_backend()
                    self._send_json(200, {"backend": info.name, "details": asdict(info)})
                    return
                if path == "/api/doctor":
                    self._send_json(200, run_doctor(db.root).to_dict())
                    return
                if path == "/api/collections":
                    items = []
                    for name in db.list_collections():
                        coll = db.collection(name)
                        items.append(
                            {
                                "name": coll.name,
                                "dimension": coll.dimension,
                                "metric": coll.metric,
                                "normalizeVectors": coll.normalize_vectors,
                                "count": coll.count(),
                                "segments": len(coll.sealed),
                            }
                        )
                    self._send_json(200, {"collections": items})
                    return
                m = re.match(r"^/api/collections/([^/]+)/export$", path)
                if m:
                    coll = db.collection(m.group(1))
                    self._send_json(200, export_collection_snapshot(coll))
                    return
                m = re.match(r"^/api/collections/([^/]+)/points$", path)
                if m:
                    coll = db.collection(m.group(1))
                    qs = parse_qs(parsed.query)
                    limit = max(1, min(500, int(qs.get("limit", ["50"])[0])))
                    pts = []
                    for pid in sorted(coll.id_index.keys())[:limit]:
                        found = coll._lookup_live(pid)
                        if found:
                            vec, payload, src = found
                            pts.append({"id": pid, "vector": vec, "payload": payload, "source": src})
                    self._send_json(200, {"points": pts, "total": coll.count()})
                    return
                m = re.match(r"^/api/collections/([^/]+)$", path)
                if m:
                    coll = db.collection(m.group(1))
                    self._send_json(
                        200,
                        {
                            "name": coll.name,
                            "dimension": coll.dimension,
                            "metric": coll.metric,
                            "count": coll.count(),
                            "segments": len(coll.sealed),
                        },
                    )
                    return
                self._send_json(404, {"error": "Not found", "path": path})
            except CollkalError as exc:
                status = 404 if exc.code == "collectionNotFound" else 400
                self._send_json(status, {"error": str(exc), "code": exc.code})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                body = self._read_json()
                if path == "/api/collections":
                    coll = db.create_collection(
                        name=str(body["name"]),
                        dimension=int(body["dimension"]),
                        metric=str(body.get("metric", "cosine")),
                        normalize_vectors=bool(body.get("normalizeVectors", True)),
                    )
                    self._send_json(201, {"name": coll.name, "dimension": coll.dimension, "metric": coll.metric})
                    return
                if path == "/api/collections/import":
                    coll = restore_collection_snapshot(
                        db,
                        body.get("snapshot", body),
                        override_name=body.get("overrideName"),
                    )
                    self._send_json(201, {"name": coll.name, "count": coll.count()})
                    return

                m = re.match(r"^/api/collections/([^/]+)/points$", path)
                if m:
                    coll = db.collection(m.group(1))
                    raw_points = body.get("points", [])
                    pts = [
                        Point(id=str(p["id"]), vector=[float(x) for x in p["vector"]], payload=dict(p.get("payload") or {}))
                        for p in raw_points
                    ]
                    coll.upsert(pts)
                    self._send_json(200, {"upserted": len(pts), "count": coll.count()})
                    return

                m = re.match(r"^/api/collections/([^/]+)/points/delete$", path)
                if m:
                    coll = db.collection(m.group(1))
                    ids = [str(x) for x in body.get("ids", [])]
                    coll.delete(ids)
                    self._send_json(200, {"deleted": len(ids), "count": coll.count()})
                    return

                m = re.match(r"^/api/collections/([^/]+)/search$", path)
                if m:
                    coll = db.collection(m.group(1))
                    mode = str(body.get("mode", "vector"))
                    k = max(1, int(body.get("k", 5)))
                    text = body.get("text") or body.get("textQuery")
                    vector = body.get("vector")
                    flt = body.get("filter")
                    with_payload = bool(body.get("withPayload", True))
                    with_vector = bool(body.get("withVector", False))

                    if mode == "bm25":
                        docs: dict[str, dict[str, Any]] = {}
                        for pid in coll.id_index:
                            found = coll._lookup_live(pid)
                            if found and _matches_filter(found[1], flt):
                                docs[pid] = found[1]
                        bhits = rank_bm25(docs, str(text or ""), k=k)
                        hits_out = [
                            {
                                "id": h.id,
                                "distance": round(1.0 / (1.0 + h.score), 6),
                                "score": round(h.score, 6),
                                "payload": docs[h.id] if with_payload else None,
                                "source": "bm25",
                            }
                            for h in bhits
                        ]
                        self._send_json(200, {"searchMode": "bm25", "hits": hits_out})
                        return

                    vec_hits = coll.search(
                        vector=vector,
                        text=text,
                        k=k * 3 if mode == "hybrid" else k,
                        with_payload=True,
                        with_vector=with_vector,
                        metadata_filter=flt,
                    )
                    if mode == "hybrid" and text:
                        docs = {}
                        for pid in coll.id_index:
                            found = coll._lookup_live(pid)
                            if found and _matches_filter(found[1], flt):
                                docs[pid] = found[1]
                        bm25_hits = rank_bm25(docs, str(text), k=k * 3)
                        fused = reciprocal_rank_fusion(
                            [(h.id, h.distance) for h in vec_hits],
                            [(h.id, h.score) for h in bm25_hits],
                            top_k=k,
                        )
                        hits_out = []
                        for fh in fused:
                            found = coll._lookup_live(fh.id)
                            if not found:
                                continue
                            vec, pay, src = found
                            hits_out.append(
                                {
                                    "id": fh.id,
                                    "distance": fh.vector_distance if fh.vector_distance is not None else round(1.0 - fh.rrf_score, 6),
                                    "rrfScore": round(fh.rrf_score, 6),
                                    "payload": pay if with_payload else None,
                                    "vector": vec if with_vector else None,
                                    "source": f"{src}:rrf",
                                }
                            )
                        self._send_json(200, {"searchMode": "hybrid", "hits": hits_out})
                        return

                    self._send_json(
                        200,
                        {
                            "searchMode": "vector",
                            "hits": [
                                {
                                    "id": h.id,
                                    "distance": h.distance,
                                    "payload": h.payload if with_payload else None,
                                    "vector": h.vector if with_vector else None,
                                    "source": h.source,
                                }
                                for h in vec_hits[:k]
                            ],
                        },
                    )
                    return

                m = re.match(r"^/api/collections/([^/]+)/seal$", path)
                if m:
                    coll = db.collection(m.group(1))
                    sealed = coll.seal()
                    self._send_json(200, {"sealed": sealed})
                    return

                m = re.match(r"^/api/collections/([^/]+)/compact$", path)
                if m:
                    coll = db.collection(m.group(1))
                    self._send_json(200, coll.compact())
                    return

                self._send_json(404, {"error": "Not found", "path": path})
            except CollkalError as exc:
                status = 404 if exc.code == "collectionNotFound" else 400
                self._send_json(status, {"error": str(exc), "code": exc.code})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})

    return CollkalHandler


def create_server(
    root_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    durability: str = "balanced",
) -> tuple[ThreadingHTTPServer, CollkalDatabase]:
    """Instantiate a standalone Collkal ThreadingHTTPServer bound to root_path."""
    db = CollkalDatabase(root_path, durability=durability)
    server = ThreadingHTTPServer((host, port), _make_handler(db))
    return server, db


def serve_forever(
    root_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    durability: str = "balanced",
) -> None:
    server, db = create_server(root_path, host=host, port=port, durability=durability)
    print(f"Collkal Python server listening on http://{host}:{port} (root={db.root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        db.close()
