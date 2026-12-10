import asyncio

import numpy as np

from app.gateway.models import EMBEDDER
from app.retrieval.prefixes import qwen3_query
from app.retrieval.remote import QWEN3_DIM, REQUEST_TEXTS, GatewayEmbedder


def test_documents_are_batched_in_order_and_cached(openrouter_api) -> None:
    texts = [f"chunk {i}" for i in range(REQUEST_TEXTS * 2 + 3)]

    async def scenario() -> tuple[np.ndarray, np.ndarray]:
        async with openrouter_api.gateway() as gateway:
            embedder = GatewayEmbedder(gateway)
            assert len(embedder.document_bodies(texts)) == 3
            return await embedder.embed_documents(texts), await embedder.embed_documents(texts)

    first, again = asyncio.run(scenario())
    assert first.shape == (len(texts), QWEN3_DIM) and first.dtype == np.float32
    assert len(openrouter_api.sent) == 3  # the second pass came from the cache
    batches = sorted(openrouter_api.sent, key=lambda body: texts.index(body["input"][0]))
    assert [t for body in batches for t in body["input"]] == texts  # sent concurrently
    for i, text in enumerate(texts):  # results come back in input order regardless
        np.testing.assert_array_equal(first[i], openrouter_api.vectors_for([text])[0])
    np.testing.assert_array_equal(first, again)
    assert openrouter_api.sent[0]["provider"]["only"] == [EMBEDDER.provider]


def test_queries_get_the_model_card_instruction_and_report_cost(openrouter_api) -> None:
    async def scenario() -> tuple[tuple[np.ndarray, float], tuple[np.ndarray, float]]:
        async with openrouter_api.gateway() as gateway:
            embedder = GatewayEmbedder(gateway)
            first = await embedder.embed_queries_with_cost(["Who won?"])
            return first, await embedder.embed_queries_with_cost(["Who won?"])

    (vectors, cost), (_, cached_cost) = asyncio.run(scenario())
    assert vectors.shape == (1, QWEN3_DIM)
    assert cost > 0 and cached_cost == 0.0
    assert openrouter_api.sent == [{**openrouter_api.sent[0], "input": [qwen3_query("Who won?")]}]
