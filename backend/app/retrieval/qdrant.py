"""A minimal Qdrant REST client: create, load and query one collection per index.

Only four endpoints are needed, so this speaks REST through ``httpx2`` instead of adding
``qdrant-client`` (which brings gRPC and protobuf). The server is local, so proxy settings
from the environment are ignored.

Search is exact (brute force) by default: at a few thousand points it is cheap, and it makes
results deterministic, so an eval measures the embedder, not approximate-search noise.

Each point carries its chunk ID, its article's outlet (``source``) and UTC publication day
(``day``, ``YYYY-MM-DD``), so a search can be restricted to outlets or days a question names.
The payload layout is part of the collection name: changing it loads a new collection
instead of altering one an earlier run used.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import httpx2

from app.retrieval.index import DenseIndex

UPSERT_BATCH = 256
PAYLOAD_LAYOUT = "s2"  # payload {chunk_id, source, day}


def collection_name(index_id: str) -> str:
    """Name the Qdrant collection that holds index ``index_id`` in the current payload layout."""
    return f"{index_id}-{PAYLOAD_LAYOUT}"


class QdrantError(RuntimeError):
    """Qdrant refused a request or holds a collection that does not match the index."""


class QdrantStore:
    """Async access to the Qdrant server at ``url``."""

    def __init__(self, url: str, *, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        """Connect lazily; pass ``transport`` to substitute the server in tests."""
        self._http = httpx2.AsyncClient(
            base_url=url.rstrip("/"), timeout=60.0, trust_env=False, transport=transport
        )

    async def aclose(self) -> None:
        """Close the HTTP client."""
        await self._http.aclose()

    async def __aenter__(self) -> "QdrantStore":
        """Use as an async context manager."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close on exit."""
        await self.aclose()

    async def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx2.Response:
        try:
            return await self._http.request(method, path, json=body, params=params)
        except httpx2.TransportError as exc:
            raise QdrantError(
                f"Qdrant unreachable at {self._http.base_url} ({exc}); run: docker compose up -d"
            ) from exc

    async def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any],
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = await self._send(method, path, body, params)
        if response.status_code >= 400:
            raise QdrantError(f"{method} {path}: HTTP {response.status_code} {response.text}")
        return response.json()

    async def _collection(self, name: str) -> dict[str, Any] | None:
        response = await self._send("GET", f"/collections/{name}")
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise QdrantError(f"GET /collections/{name}: HTTP {response.status_code}")
        return response.json()["result"]

    async def count(self, name: str) -> int:
        """Exact number of points in collection ``name``."""
        body = await self._request("POST", f"/collections/{name}/points/count", {"exact": True})
        return int(body["result"]["count"])

    async def load(self, index: DenseIndex, metadata: Sequence[Mapping[str, str]]) -> bool:
        """Make ``collection_name(index.index_id)`` hold exactly the index; True if it uploaded.

        ``metadata[row]`` is the payload (besides ``chunk_id``) of the chunk in row ``row``.
        An existing collection with every point is reused. A partial one (an interrupted
        load) is completed: upserts are idempotent because point IDs are row numbers. A
        collection whose vector settings differ from the index is refused, never replaced.
        """
        name, expected = collection_name(index.index_id), len(index.chunk_ids)
        if len(metadata) != expected:
            raise QdrantError(f"metadata for {len(metadata)} chunks, {expected} indexed")
        info = await self._collection(name)
        if info is None:
            vectors = {"size": index.dim, "distance": "Cosine"}
            await self._request("PUT", f"/collections/{name}", {"vectors": vectors})
        else:
            params = info["config"]["params"]["vectors"]
            if params["size"] != index.dim or params["distance"] != "Cosine":
                raise QdrantError(f"collection {name} has vectors {params}, not the index's")
            if await self.count(name) == expected:
                return False
        for start in range(0, expected, UPSERT_BATCH):
            rows = range(start, min(start + UPSERT_BATCH, expected))
            points = [
                {
                    "id": row,
                    "vector": index.vectors[row].tolist(),
                    "payload": {"chunk_id": index.chunk_ids[row], **metadata[row]},
                }
                for row in rows
            ]
            await self._request(
                "PUT",
                f"/collections/{name}/points",
                {"points": points},
                {"wait": "true"},
            )
        loaded = await self.count(name)
        if loaded != expected:
            raise QdrantError(f"collection {name} holds {loaded} points, expected {expected}")
        return True

    async def search(
        self,
        name: str,
        vector: Sequence[float],
        limit: int,
        *,
        sources: Sequence[str] | None = None,
        days: Sequence[str] | None = None,
        exact: bool = True,
    ) -> list[tuple[str, float]]:
        """Top ``limit`` chunk IDs with cosine scores, best first.

        With ``sources`` and/or ``days``, only chunks from those outlets and/or publication
        days are searched.
        """
        body: dict[str, Any] = {
            "query": list(vector),
            "limit": limit,
            "with_payload": ["chunk_id"],
            "params": {"exact": exact},
        }
        must = [
            {"key": key, "match": {"any": list(values)}}
            for key, values in (("source", sources), ("day", days))
            if values is not None
        ]
        if must:
            body["filter"] = {"must": must}
        result = await self._request("POST", f"/collections/{name}/points/query", body)
        return [(p["payload"]["chunk_id"], float(p["score"])) for p in result["result"]["points"]]
