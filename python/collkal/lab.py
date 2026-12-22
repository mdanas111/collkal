"""Interactive Lab service bridging Collkal's Python engine modules to the workbench REST API.

Wraps five local subsystems against live workbench collections:
1. Recall vs. Latency Pareto tuner (`recall_tuner` + `HNSWIndex` / `RandomProjectionForest` / `KDTree`)
2. Compression codec comparator (`compression`: FP16, BF16, INT4, RVQ)
3. Vector anomaly & outlier inspector (`anomaly`: centroid z-score, kNN, LOF, Mahalanobis)
4. Query planner explain view & live cache metrics (`planner` + `LRUTTLCache` / `SemanticQueryCache`)
5. Collection version history, diffs, tags, and rollback (`versioning`)
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from . import anomaly, cache, compression, planner, recall_tuner, versioning
from .ann_tree import RandomProjectionForest
from .engine import CollkalError, _compute_distance, _normalize_vector
from .hnsw import HNSWIndex
from .kd_tree import KDTree


def _extract_plain_payload(raw_payload: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(raw_payload, dict):
        return out
    for key, val in raw_payload.items():
        if isinstance(val, dict) and "type" in val:
            out[key] = None if val["type"] == "null" else val.get("value")
        else:
            out[key] = val
    return out


class LabService:
    """Stateful coordinator holding per-collection caches and version logs."""

    def __init__(self, storage_root: Path) -> None:
        self._root = storage_root
        self._lock = threading.RLock()
        self._versions: dict[str, versioning.VersionHistory] = {}
        self._point_snapshots: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._lru_caches: dict[str, cache.LRUTTLCache[list[dict[str, Any]]]] = {}
        self._sem_caches: dict[str, cache.SemanticQueryCache[list[dict[str, Any]]]] = {}

    def _history_path(self, name: str) -> Path:
        return self._root / "collections" / name / "lab_versions.json"

    def _ensure_history(self, name: str) -> versioning.VersionHistory:
        if name not in self._versions:
            hist = versioning.VersionHistory(collection_name=name)
            snap_store: dict[str, list[dict[str, Any]]] = {}
            path = self._history_path(name)
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    hist.head = raw.get("head")
                    hist.tags = dict(raw.get("tags") or {})
                    hist._seq = int(raw.get("seq", 0))
                    for cdata in raw.get("commits") or []:
                        commit = versioning.VersionCommit(
                            version_id=str(cdata["version_id"]),
                            parent_id=cdata.get("parent_id"),
                            message=str(cdata.get("message", "")),
                            timestamp=float(cdata.get("timestamp", 0.0)),
                            point_digests=dict(cdata.get("point_digests") or {}),
                            tags=tuple(cdata.get("tags") or ()),
                        )
                        hist.commits[commit.version_id] = commit
                    for vid, pts in (raw.get("snapshots") or {}).items():
                        if isinstance(pts, list):
                            snap_store[str(vid)] = pts
                except Exception:
                    pass
            self._versions[name] = hist
            self._point_snapshots[name] = snap_store
        return self._versions[name]

    def _save_history(self, name: str) -> None:
        hist = self._versions.get(name)
        if hist is None:
            return
        path = self._history_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "collection": name,
            "head": hist.head,
            "seq": hist._seq,
            "tags": hist.tags,
            "commits": [
                {
                    "version_id": c.version_id,
                    "parent_id": c.parent_id,
                    "message": c.message,
                    "timestamp": c.timestamp,
                    "point_digests": c.point_digests,
                    "tags": list(c.tags),
                }
                for c in hist.commits.values()
            ],
            "snapshots": self._point_snapshots.get(name, {}),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    def _get_caches(self, name: str) -> tuple[cache.LRUTTLCache[list[dict[str, Any]]], cache.SemanticQueryCache[list[dict[str, Any]]]]:
        if name not in self._lru_caches:
            self._lru_caches[name] = cache.LRUTTLCache(capacity=128, ttl_seconds=300.0)
        if name not in self._sem_caches:
            self._sem_caches[name] = cache.SemanticQueryCache(capacity=64, similarity_threshold=0.95, ttl_seconds=300.0)
        return self._lru_caches[name], self._sem_caches[name]

    def run_tuner(self, coll: Any, body: dict[str, Any]) -> dict[str, Any]:
        """Sweep HNSW, RP-Forest, and KD-Tree configs against exact brute-force truth."""
        num_docs = max(24, min(400, int(body.get("vectorCount", 120))))
        dim = max(2, min(64, int(body.get("dimension", coll.config["dimension"]))))
        num_queries = max(4, min(40, int(body.get("queries", 16))))
        top_k = max(1, min(20, int(body.get("k", 5))))
        target_recall = max(0.5, min(1.0, float(body.get("targetRecall", 0.90))))
        metric_raw = str(body.get("metric", coll.config["metric"]))
        tune_metric = "l2" if metric_raw in ("l2", "l2Squared") else "cosine"

        ids, vectors, queries = recall_tuner.generate_tuning_workload(
            num_docs=num_docs,
            num_queries=num_queries,
            dimension=dim,
            clusters=max(3, min(8, num_docs // 20)),
            spread=0.28,
            seed=42,
        )
        truth = recall_tuner.compute_exact_ground_truth(
            ids, vectors, queries, top_k=top_k, metric=tune_metric
        )

        # Build reusable indexes once so sweep measures pure search latency vs recall
        hnsw_index = HNSWIndex(
            dim,
            metric=tune_metric,
            m=12,
            ef_construction=100,
            ef_search=32,
            seed=42,
        )
        for pid, vec in zip(ids, vectors):
            hnsw_index.upsert(pid, vec)

        rp_forest = RandomProjectionForest(
            dim,
            metric=tune_metric,
            num_trees=10,
            max_leaf_size=10,
            seed=42,
        )
        for pid, vec in zip(ids, vectors):
            rp_forest.add(pid, vec)
        rp_forest.build()

        kd = KDTree(dim) if dim <= 16 and tune_metric == "l2" else None
        if kd is not None:
            kd.build(list(zip(ids, vectors)))

        configs: list[tuple[str, dict[str, Any]]] = [
            ("hnsw-ef16", {"engine": "hnsw", "ef": 16}),
            ("hnsw-ef32", {"engine": "hnsw", "ef": 32}),
            ("hnsw-ef64", {"engine": "hnsw", "ef": 64}),
            ("hnsw-ef128", {"engine": "hnsw", "ef": 128}),
            ("rp-leaves4", {"engine": "rp", "maxLeaves": 4}),
            ("rp-leaves12", {"engine": "rp", "maxLeaves": 12}),
            ("rp-leaves24", {"engine": "rp", "maxLeaves": 24}),
        ]
        if kd is not None:
            configs.append(("kd-exact", {"engine": "kd"}))
        configs.append(("flat-exact", {"engine": "flat"}))

        def factory(params: dict[str, Any]):
            eng = params["engine"]
            if eng == "hnsw":
                ef = int(params["ef"])
                return lambda q, k: [hit[0] for hit in hnsw_index.search(q, k=k, ef=ef)]
            if eng == "rp":
                ml = int(params["maxLeaves"])
                return lambda q, k: [hit[0] for hit in rp_forest.search(q, k=k, search_k=ml * 8)]
            if eng == "kd" and kd is not None:
                return lambda q, k: [hit[1] for hit in kd.search_knn(q, k=k)]
            return lambda q, k: recall_tuner.compute_exact_ground_truth(
                ids, vectors, [q], top_k=k, metric=tune_metric
            )[0]

        report = recall_tuner.run_recall_sweep(
            configs,
            factory,
            queries,
            truth,
            top_k=top_k,
            target_recall=target_recall,
        )
        eff = recall_tuner.summarize_tuning_efficiency(report)
        return {
            "collection": coll.name,
            "metric": tune_metric,
            "vectorCount": num_docs,
            "dimension": dim,
            "topK": report.top_k,
            "numQueries": report.num_queries,
            "targetRecall": report.target_recall,
            "points": [
                {
                    "label": p.label,
                    "params": p.params,
                    "recallAtK": round(p.recall_at_k, 4),
                    "meanLatencyMs": round(p.mean_latency_ms, 4),
                    "p95LatencyMs": round(p.p95_latency_ms, 4),
                    "qps": round(p.qps, 1),
                    "isParetoOptimal": p.is_pareto_optimal,
                }
                for p in report.points
            ],
            "recommended": (
                {
                    "label": report.recommended.label,
                    "recallAtK": round(report.recommended.recall_at_k, 4),
                    "meanLatencyMs": round(report.recommended.mean_latency_ms, 4),
                    "qps": round(report.recommended.qps, 1),
                }
                if report.recommended
                else None
            ),
            "summary": {k: round(v, 4) for k, v in eff.items()},
        }

    def run_codec_comparison(self, coll: Any) -> dict[str, Any]:
        """Compare FP32 baseline vs FP16, BF16, INT4, and RVQ-2 on live points."""
        live = coll.list_live_points()
        dim = int(coll.config["dimension"])
        if len(live) < 4:
            # Synthesize a small representative sample if collection is nearly empty
            _, vectors, _ = recall_tuner.generate_tuning_workload(
                num_docs=24, num_queries=1, dimension=dim, clusters=4, seed=7
            )
            source = "synthetic"
        else:
            vectors = [list(p["vector"]) for p in live]
            source = "live"

        raw_bytes = len(vectors) * dim * 4
        reports = compression.compare_codecs(vectors)
        codecs = [
            {
                "codec": "fp32",
                "bytes": raw_bytes,
                "ratio": 1.0,
                "mse": 0.0,
                "savingsPct": 0.0,
            }
        ]
        for entry in reports:
            cbytes = int(entry["bytes"])
            savings = ((raw_bytes - cbytes) / raw_bytes * 100.0) if raw_bytes > 0 else 0.0
            codecs.append(
                {
                    "codec": str(entry["codec"]),
                    "bytes": cbytes,
                    "ratio": round(float(entry["ratio"]), 2),
                    "mse": float(entry["mse"]),
                    "savingsPct": round(max(0.0, savings), 1),
                }
            )
        return {
            "collection": coll.name,
            "source": source,
            "vectorCount": len(vectors),
            "dimension": dim,
            "codecs": codecs,
        }

    def run_anomaly_scan(self, coll: Any, body: dict[str, Any]) -> dict[str, Any]:
        """Score every live point for outlier likelihood using the selected detector."""
        method = str(body.get("method", "lof"))
        k = max(2, min(20, int(body.get("k", 4))))
        threshold = float(body.get("threshold", 1.5 if method == "lof" else 1.8))

        live = coll.list_live_points()
        ids = [str(p["id"]) for p in live]
        vectors = [list(p["vector"]) for p in live]

        if len(vectors) < 3:
            return {
                "collection": coll.name,
                "method": method,
                "threshold": threshold,
                "totalPoints": len(vectors),
                "anomalyCount": 0,
                "results": [
                    {"id": pid, "score": 0.0, "isAnomaly": False, "detail": "insufficient points"}
                    for pid in ids
                ],
            }

        if method == "zscore":
            scored = anomaly.centroid_zscore_outliers(ids, vectors, z_threshold=threshold)
        elif method == "knn":
            scored = anomaly.knn_distance_outliers(ids, vectors, k=k, threshold_ratio=threshold)
        elif method == "mahalanobis":
            scored = anomaly.mahalanobis_outliers(
                ids, vectors, reg=1e-2, threshold_quantile=max(0.5, min(0.99, threshold if threshold < 1.0 else 0.85))
            )
        else:
            method = "lof"
            scored = anomaly.local_outlier_factor(ids, vectors, k=k, lof_threshold=threshold)

        payload_map = {str(p["id"]): _extract_plain_payload(p.get("payload")) for p in live}
        results = [
            {
                "id": item.id,
                "score": round(float(item.score), 4),
                "isAnomaly": bool(item.is_anomaly),
                "detail": item.detail,
                "title": str(payload_map.get(item.id, {}).get("title", "")),
            }
            for item in scored
        ]
        return {
            "collection": coll.name,
            "method": method,
            "threshold": threshold,
            "totalPoints": len(vectors),
            "anomalyCount": sum(1 for r in results if r["isAnomaly"]),
            "results": results,
        }

    def run_plan_and_cache(self, coll: Any, body: dict[str, Any]) -> dict[str, Any]:
        """Run cost-based query planner and optionally execute a live cache probe."""
        snap = coll.get_snapshot()
        live_count = int(snap["liveCount"])
        tomb_count = int(snap["tombstoneCount"])
        total_rows = max(1, live_count + tomb_count)
        tomb_ratio = tomb_count / total_rows

        scale_override = body.get("simulateVectors")
        num_vectors = max(0, int(scale_override)) if isinstance(scale_override, (int, float)) else live_count
        has_text = bool(body.get("hasTextQuery", False))
        has_filter = bool(body.get("hasFilter", False))
        selectivity = max(0.01, min(1.0, float(body.get("selectivity", 0.25 if has_filter else 1.0))))
        target_recall = max(0.5, min(1.0, float(body.get("targetRecall", 0.95))))
        top_k = max(1, min(100, int(body.get("topK", 10))))
        prefer_exact = bool(body.get("preferExact", False))

        profile = planner.CollectionProfile(
            num_vectors=num_vectors,
            dimension=int(coll.config["dimension"]),
            metric=str(coll.config["metric"]),
            has_hnsw=(coll.config["index"] == "hnsw"),
            has_ivf=False,
            has_bm25=True,
            tombstone_ratio=tomb_ratio,
        )
        shape = planner.QueryShape(
            top_k=top_k,
            has_text_query=has_text,
            has_filter=has_filter,
            estimated_selectivity=selectivity,
            target_recall=target_recall,
            prefer_exact=prefer_exact,
        )
        plan = planner.plan_query(profile, shape)

        probe_result: dict[str, Any] | None = None
        with self._lock:
            lru_c, sem_c = self._get_caches(coll.name)
            if body.get("probeCache"):
                query_text = str(body.get("probeQuery") or "wal crash recovery durability")
                qvec = _normalize_vector([float(i + 1) for i in range(int(coll.config["dimension"]))])
                cache_key = cache.make_query_cache_key(
                    coll.name, query_vector=qvec, query_text=query_text, top_k=top_k, mode="hybrid" if has_text else "vector"
                )
                t0 = time.perf_counter()
                hit = lru_c.get(cache_key)
                if hit is not None:
                    probe_result = {
                        "cacheType": "exact_lru",
                        "status": "hit",
                        "latencyMs": round((time.perf_counter() - t0) * 1000.0, 4),
                        "similarity": 1.0,
                        "hitCount": len(hit),
                    }
                else:
                    sem_hit, sim = sem_c.lookup(coll.name, qvec)
                    if sem_hit is not None:
                        probe_result = {
                            "cacheType": "semantic_cosine",
                            "status": "hit",
                            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 4),
                            "similarity": round(sim, 4),
                            "hitCount": len(sem_hit),
                        }
                    else:
                        res = coll.search(
                            vector=None,
                            text=query_text,
                            k=min(5, top_k),
                            with_payload=False,
                            with_vector=False,
                            ef=None,
                            flt=None,
                            mode="hybrid" if has_text else "bm25",
                        )
                        hits_data = res.get("hits", [])
                        lru_c.put(cache_key, hits_data)
                        sem_c.store(cache_key, coll.name, qvec, hits_data)
                        probe_result = {
                            "cacheType": "miss_populated",
                            "status": "miss",
                            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 4),
                            "similarity": 0.0,
                            "hitCount": len(hits_data),
                        }
            elif body.get("clearCache"):
                lru_c.clear()
                sem_c.clear()

            lru_stats = lru_c.stats()
            sem_stats = sem_c.stats()

        return {
            "collection": coll.name,
            "numVectors": num_vectors,
            "plan": {
                "indexStrategy": plan.index_strategy,
                "filterStrategy": plan.filter_strategy,
                "efSearch": plan.ef_search,
                "nprobe": plan.nprobe,
                "estimatedDistanceOps": plan.estimated_distance_ops,
                "estimatedLatencyMs": plan.estimated_latency_ms,
                "suggestCompaction": plan.suggest_compaction,
                "reasons": list(plan.reasons),
                "explainText": planner.explain_plan(plan),
            },
            "cache": {
                "lru": {
                    "hits": lru_stats.hits,
                    "misses": lru_stats.misses,
                    "size": lru_stats.size,
                    "capacity": lru_stats.capacity,
                    "hitRate": round(lru_stats.hit_rate, 4),
                },
                "semantic": {
                    "hits": sem_stats.hits,
                    "misses": sem_stats.misses,
                    "size": sem_stats.size,
                    "capacity": sem_stats.capacity,
                    "hitRate": round(sem_stats.hit_rate, 4),
                },
                "lastProbe": probe_result,
            },
        }

    def list_versions(self, coll: Any) -> dict[str, Any]:
        """Return version lineage and tags for a collection."""
        with self._lock:
            hist = self._ensure_history(coll.name)
            lineage = hist.lineage()
            ordered = lineage if lineage else list(reversed(list(hist.commits.values())))
            tags_by_vid: dict[str, list[str]] = {}
            for tag_name, vid in hist.tags.items():
                tags_by_vid.setdefault(vid, []).append(tag_name)
            return {
                "collection": coll.name,
                "head": hist.head,
                "tags": dict(hist.tags),
                "commits": [
                    {
                        "versionId": c.version_id,
                        "parentId": c.parent_id,
                        "message": c.message,
                        "timestamp": int(c.timestamp * 1000),
                        "pointCount": c.point_count,
                        "tags": sorted(set(c.tags) | set(tags_by_vid.get(c.version_id, []))),
                    }
                    for c in ordered
                ],
            }

    def commit_version(self, coll: Any, body: dict[str, Any]) -> dict[str, Any]:
        """Capture an immutable version commit of the collection's live points."""
        message = str(body.get("message") or "manual snapshot").strip()
        tag = str(body.get("tag") or "").strip() or None
        live = coll.list_live_points()
        points_for_digest = [
            (str(p["id"]), list(p["vector"]), _extract_plain_payload(p.get("payload")))
            for p in live
        ]
        stored_points = [
            {
                "id": str(p["id"]),
                "vector": list(p["vector"]),
                "payload": _extract_plain_payload(p.get("payload")),
            }
            for p in live
        ]
        with self._lock:
            hist = self._ensure_history(coll.name)
            commit = hist.commit(points_for_digest, message=message, tag=tag)
            self._point_snapshots[coll.name][commit.version_id] = stored_points
            self._save_history(coll.name)
        return {"committed": commit.version_id, "history": self.list_versions(coll)}

    def diff_versions(self, coll: Any, from_ref: str, to_ref: str) -> dict[str, Any]:
        """Compute added, updated, and deleted point IDs between two commits/tags."""
        with self._lock:
            hist = self._ensure_history(coll.name)
            try:
                diff = hist.diff(from_ref, to_ref)
            except KeyError as exc:
                raise CollkalError("invalidArgument", str(exc)) from exc
            return {
                "fromVersion": diff.from_version,
                "toVersion": diff.to_version,
                "added": list(diff.added),
                "updated": list(diff.updated),
                "deleted": list(diff.deleted),
                "totalChanges": diff.total_changes,
            }

    def rollback_version(self, coll: Any, target_ref: str) -> dict[str, Any]:
        """Restore live points to match ``target_ref`` and record a rollback commit."""
        with self._lock:
            hist = self._ensure_history(coll.name)
            try:
                target = hist.resolve(target_ref)
            except KeyError as exc:
                raise CollkalError("invalidArgument", str(exc)) from exc
            snap_pts = self._point_snapshots.get(coll.name, {}).get(target.version_id)
            if snap_pts is None:
                raise CollkalError("invalidArgument", f"No point payload snapshot stored for {target.version_id}")

            live = coll.list_live_points()
            live_ids = {str(p["id"]) for p in live}
            target_ids = {str(p["id"]) for p in snap_pts}
            to_delete = sorted(live_ids - target_ids)
            if to_delete:
                coll.delete(to_delete)
            if snap_pts:
                coll.upsert(snap_pts)

            # Invalidate query caches after state mutation
            if coll.name in self._lru_caches:
                self._lru_caches[coll.name].clear()
            if coll.name in self._sem_caches:
                self._sem_caches[coll.name].clear()

            # Record rollback commit on top of lineage
            commit = hist.commit(
                [(str(p["id"]), list(p["vector"]), dict(p["payload"])) for p in snap_pts],
                message=f"rollback to {target.version_id}",
            )
            self._point_snapshots[coll.name][commit.version_id] = [dict(p) for p in snap_pts]
            self._save_history(coll.name)
            return {
                "rolledBackTo": target.version_id,
                "newHead": commit.version_id,
                "deletedCount": len(to_delete),
                "restoredCount": len(snap_pts),
                "points": coll.list_live_points(),
                "history": self.list_versions(coll),
            }
