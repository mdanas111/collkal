"""Zero-dependency HTTP SDK client for connecting Python apps to a Collkal Node.js server."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class CollkalClient:
    """Thin REST client for Collkal's HTTP API."""

    def __init__(self, base_url: str = "http://127.0.0.1:3000", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Collkal HTTP {exc.code}: {detail}") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def list_collections(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/collections")["collections"]

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        index: str = "hnsw",
        normalize_vectors: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/collections",
            {
                "name": name,
                "dimension": dimension,
                "metric": metric,
                "index": index,
                "normalizeVectors": normalize_vectors,
            },
        )

    def upsert(self, collection: str, points: list[dict[str, Any]]) -> dict[str, Any]:
        safe = urllib.parse.quote(collection, safe="")
        return self._request("POST", f"/api/collections/{safe}/upsert", {"points": points})

    def search(
        self,
        collection: str,
        *,
        vector: list[float] | None = None,
        text: str | None = None,
        k: int = 5,
        with_payload: bool = True,
        metadata_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe = urllib.parse.quote(collection, safe="")
        payload: dict[str, Any] = {"k": k, "withPayload": with_payload}
        if vector is not None:
            payload["vector"] = vector
        if text is not None:
            payload["text"] = text
        if metadata_filter is not None:
            payload["filter"] = metadata_filter
        return self._request("POST", f"/api/collections/{safe}/search", payload)

    def compact(self, collection: str) -> dict[str, Any]:
        safe = urllib.parse.quote(collection, safe="")
        return self._request("POST", f"/api/collections/{safe}/compact")
