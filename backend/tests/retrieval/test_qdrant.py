import asyncio
from pathlib import Path

import httpx2
import numpy as np
import pytest

from app.retrieval.index import DenseIndex
from app.retrieval.qdrant import UPSERT_BATCH, QdrantError, QdrantStore


def _index(embedder, n: int, dim: int = 768) -> DenseIndex:
    chunk_ids = [f"d-a:{i:03d}" for i in range(n)]
    vectors = embedder.embed_documents([f"text {i}" for i in range(n)])
    return DenseIndex("idx-0123456789ab", Path("unused"), chunk_ids, vectors[:, :dim], {})


def _store(fake) -> QdrantStore:
    return QdrantStore("http://qdrant.test:6333", transport=httpx2.MockTransport(fake))


def test_load_creates_uploads_then_reuses(fake_qdrant, hash_embedder) -> None:
    index = _index(hash_embedder, UPSERT_BATCH + 5)

    async def scenario() -> tuple[bool, bool]:
        async with _store(fake_qdrant) as store:
            return await store.load(index), await store.load(index)

    first, second = asyncio.run(scenario())
    assert (first, second) == (True, False)
    collection = fake_qdrant.collections[index.index_id]
    assert (collection["size"], collection["distance"]) == (768, "Cosine")
    assert len(collection["points"]) == len(index.chunk_ids)
    assert collection["points"][3][1] == {"chunk_id": "d-a:003"}
    upserts = [r for r in fake_qdrant.requests if r[0] == "PUT" and r[1].endswith("/points")]
    assert len(upserts) == 2  # batched, and nothing re-uploaded on the second load


def test_interrupted_load_is_completed(fake_qdrant, hash_embedder) -> None:
    index = _index(hash_embedder, 10)
    fake_qdrant.collections[index.index_id] = {"size": 768, "distance": "Cosine", "points": {}}
    fake_qdrant.collections[index.index_id]["points"][0] = ([0.0] * 768, {"chunk_id": "d-a:000"})

    async def scenario() -> bool:
        async with _store(fake_qdrant) as store:
            return await store.load(index)

    assert asyncio.run(scenario()) is True
    assert len(fake_qdrant.collections[index.index_id]["points"]) == 10


def test_collection_with_other_vectors_is_refused(fake_qdrant, hash_embedder) -> None:
    index = _index(hash_embedder, 3)
    fake_qdrant.collections[index.index_id] = {"size": 1024, "distance": "Cosine", "points": {}}

    async def scenario() -> None:
        async with _store(fake_qdrant) as store:
            await store.load(index)

    with pytest.raises(QdrantError, match="not the index's"):
        asyncio.run(scenario())


def test_search_is_exact_and_best_first(fake_qdrant, hash_embedder) -> None:
    index = _index(hash_embedder, 20)

    async def scenario() -> list[tuple[str, float]]:
        async with _store(fake_qdrant) as store:
            await store.load(index)
            return await store.search(index.index_id, index.vectors[7].tolist(), 5)

    hits = asyncio.run(scenario())
    assert hits[0][0] == "d-a:007" and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    expected = np.argsort(-(index.vectors @ index.vectors[7]), kind="stable")[:5]
    assert [cid for cid, _ in hits] == [index.chunk_ids[i] for i in expected]
    _, path, body = fake_qdrant.requests[-1]
    assert path.endswith("/points/query") and body["params"] == {"exact": True}


def test_http_errors_and_unreachable_server_raise_qdrant_error(fake_qdrant) -> None:
    async def search(store: QdrantStore) -> None:
        async with store:
            await store.search("missing", [0.0], 1)

    with pytest.raises(QdrantError, match="HTTP 404"):
        asyncio.run(search(_store(fake_qdrant)))

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(QdrantError, match="docker compose up -d"):
        asyncio.run(search(QdrantStore("http://q.test", transport=httpx2.MockTransport(refuse))))


def test_unexpected_status_on_collection_lookup(hash_embedder) -> None:
    def broken(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"status": {"error": "boom"}})

    async def scenario() -> None:
        async with QdrantStore("http://q.test", transport=httpx2.MockTransport(broken)) as store:
            await store.load(_index(hash_embedder, 1))

    with pytest.raises(QdrantError, match="HTTP 500"):
        asyncio.run(scenario())


def test_collection_with_stray_points_fails_verification(fake_qdrant, hash_embedder) -> None:
    index = _index(hash_embedder, 3)
    stray = {999: ([0.0] * 768, {"chunk_id": "d-z:000"})}
    fake_qdrant.collections[index.index_id] = {"size": 768, "distance": "Cosine", "points": stray}

    async def scenario() -> None:
        async with _store(fake_qdrant) as store:
            await store.load(index)

    with pytest.raises(QdrantError, match="holds 4 points, expected 3"):
        asyncio.run(scenario())
