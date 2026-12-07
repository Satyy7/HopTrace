import asyncio
import sqlite3

import httpx2
import pytest
from openai import AsyncOpenAI

from app.gateway.budget import BudgetGuard, Category
from app.gateway.cache import ResponseCache
from app.gateway.client import Gateway, RunApprovalRequiredError
from app.gateway.ledger import Ledger
from app.gateway.models import GENERATOR, RERANKERS, rerank_body
from app.gateway.pricing import (
    RERANK_DOCUMENT_OVERHEAD_TOKENS,
    Price,
    PriceSnapshot,
    estimate_cost,
)

COHERE = RERANKERS["cohere/rerank-5-fast"]


def test_rerank_body_pins_the_provider_and_keeps_every_document() -> None:
    body = rerank_body(COHERE, "q", ["a", "b"])
    assert body == {
        "model": "cohere/rerank-5-fast",
        "query": "q",
        "documents": ["a", "b"],
        "provider": {"only": ["cohere"], "allow_fallbacks": False},
    }
    with pytest.raises(ValueError, match="not rerank"):
        rerank_body(GENERATOR, "q", ["a"])
    with pytest.raises(ValueError, match="must not be empty"):
        rerank_body(COHERE, "q", [])


def test_rerank_estimate_counts_the_query_once_per_document() -> None:
    body = rerank_body(COHERE, "q" * 30, ["x" * 300, "y" * 600])  # 10, 100 and 200 tokens
    tokens = estimate_cost(body, Price(1.0, 0.0, 0.0, "x"))
    assert tokens == 10 * 2 + (100 + 200) + RERANK_DOCUMENT_OVERHEAD_TOKENS * 2


def test_rerank_ranks_records_and_caches(openrouter_api, tmp_path) -> None:
    body = rerank_body(COHERE, "q", ["three", "a", "two"])

    async def scenario() -> tuple:
        async with openrouter_api.gateway() as gateway:
            first = await gateway.rerank(Category.RERANK, body)
            return first, gateway.is_cached(body), await gateway.rerank(Category.RERANK, body)

    first, cached, again = asyncio.run(scenario())
    assert first.ranking == [1, 2, 0]  # the fake prefers shorter documents
    assert (first.cost_usd, cached, again.cache_hit, again.cost_usd) == (1e-7, True, True, 0.0)
    assert len(openrouter_api.sent) == 1
    con = sqlite3.connect(tmp_path / "ledger.sqlite")
    rows = con.execute("SELECT kind, prompt_tokens, cost_usd FROM calls").fetchall()
    con.close()
    assert rows[0] == ("rerank", 30, 1e-7)


def test_rerank_cost_is_computed_from_total_tokens_when_not_reported(tmp_path) -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        results = [{"index": 0, "relevance_score": 0.5}]
        return httpx2.Response(200, json={"results": results, "usage": {"total_tokens": 100}})

    client = AsyncOpenAI(
        api_key="t",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )
    gateway = Gateway(
        client=client,
        cache=ResponseCache(tmp_path / "c.sqlite"),
        ledger=Ledger(tmp_path / "l.sqlite"),
        guard=BudgetGuard(),
        prices=PriceSnapshot("t", {COHERE.model: Price(2e-8, 0.0, 0.0, "cohere")}),
    )

    async def scenario():
        async with gateway:
            return await gateway.rerank(Category.RERANK, rerank_body(COHERE, "q", ["d"]))

    assert asyncio.run(scenario()).cost_usd == pytest.approx(2e-6)


def test_run_approval_applies_to_the_total_across_categories(openrouter_api) -> None:
    body = rerank_body(COHERE, "q", ["d" * 400])
    tokens = estimate_cost(body, Price(1.0, 0.0, 0.0, "x"))
    gateway = openrouter_api.gateway(price=0.15 / tokens)  # $0.15 per call
    other = rerank_body(COHERE, "q", ["e" * 400])
    calls = {Category.RERANK: [body], Category.DEBUG: [other]}  # $0.15 each, $0.30 in all
    try:
        with pytest.raises(RunApprovalRequiredError, match=r"\$0\.3000 for 2 uncached calls"):
            gateway.preflight_run(calls)
        reports = gateway.preflight_run(calls, approved_usd=0.31)
        assert reports[Category.RERANK].estimate_usd == pytest.approx(0.15)
        assert gateway.preflight(Category.RERANK, [body]).calls == 1  # one category: < $0.25
    finally:
        asyncio.run(gateway.aclose())


def test_rerank_estimate_stays_above_the_billed_tokens_of_a_real_probe() -> None:
    # Cohere billed 133 tokens for this exact body (query + 3 short documents); the estimate
    # must not undercut that.
    query = "Which company unveiled new Macs in October 2023?"
    docs = [
        "TechCrunch | 2023-10-30 | Apple event\n"
        "Apple unveiled new MacBook Pro models with M3 chips.",
        "The Verge | 2023-10-02 | Sports\nThe Chicago Bears lost again on Sunday.",
        "Wired | 2023-10-31 | Chips\nApple's M3 family arrived in the new iMac and MacBook Pro.",
    ]
    tokens = estimate_cost(rerank_body(COHERE, query, docs), Price(1.0, 0.0, 0.0, "x"))
    assert tokens >= 133
