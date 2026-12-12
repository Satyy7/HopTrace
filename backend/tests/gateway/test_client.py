import asyncio
import json
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI, BadRequestError, PermissionDeniedError

from app.gateway.budget import (
    CAPS_USD,
    BudgetGuard,
    Category,
    CategoryCapError,
    DailyLimitError,
    HardStopError,
)
from app.gateway.cache import ResponseCache
from app.gateway.client import (
    Gateway,
    OutOfCreditsError,
    ProviderMismatchError,
    ReasoningNotDisabledError,
    RunApprovalRequiredError,
    UncachedCallError,
    provider_matches,
)
from app.gateway.ledger import Ledger, LedgerEntry
from app.gateway.models import EMBEDDER, GENERATOR, chat_body, embedding_body
from app.gateway.pricing import Price, PriceSnapshot

PRICES = PriceSnapshot(
    fetched_at="2026-12-06T00:00:00+00:00",
    prices={
        GENERATOR.model: Price(3e-8, 1.3e-7, 0.0, "alibaba"),
        EMBEDDER.model: Price(1e-8, 0.0, 0.0, "nebius/bf16"),
    },
)


def chat_response(content: str = "Paris", **overrides: Any) -> dict[str, Any]:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "cost": 5e-7,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    usage.update(overrides.pop("usage", {}))
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": GENERATOR.model,
        "provider": "Alibaba",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
        **overrides,
    }


class FakeOpenRouter:
    """Records every request and answers with queued (status, json, headers) responses."""

    def __init__(
        self, respond: Callable[[dict[str, Any]], tuple[int, dict[str, Any], dict[str, str]]]
    ):
        self.respond = respond
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        await asyncio.sleep(0.02)  # keep concurrent calls in flight together
        status, payload, headers = self.respond(body)
        return httpx2.Response(status, json=payload, headers=headers)


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[ResponseCache, Ledger]]:
    cache, ledger = ResponseCache(tmp_path / "c.sqlite"), Ledger(tmp_path / "l.sqlite")
    yield cache, ledger
    cache.close()
    ledger.close()


def make_gateway(
    fake: FakeOpenRouter,
    stores: tuple[ResponseCache, Ledger],
    guard: BudgetGuard | None = None,
    prices: PriceSnapshot = PRICES,
    **options: Any,
) -> Gateway:
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        max_retries=2,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fake)),
    )
    cache, ledger = stores
    return Gateway(
        client=client,
        cache=cache,
        ledger=ledger,
        guard=guard or BudgetGuard(),
        prices=prices,
        **options,
    )


def ok(
    payload: dict[str, Any],
) -> Callable[[dict[str, Any]], tuple[int, dict[str, Any], dict[str, str]]]:
    return lambda _: (200, payload, {})


BODY = chat_body(GENERATOR, [{"role": "user", "content": "Capital of France?"}], max_tokens=8)


def test_miss_then_hit_costs_once(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    gw = make_gateway(fake, stores)
    first = asyncio.run(gw.chat(Category.DEBUG, BODY))
    second = asyncio.run(gw.chat(Category.DEBUG, BODY))
    assert (first.text, first.cost_usd, first.cache_hit) == ("Paris", 5e-7, False)
    assert (second.text, second.cost_usd, second.cache_hit) == ("Paris", 0.0, True)
    assert len(fake.requests) == 1
    assert stores[1].total_spent() == pytest.approx(5e-7)


def test_wire_body_is_exactly_the_hashed_body(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    asyncio.run(make_gateway(fake, stores).chat(Category.DEBUG, BODY))
    assert fake.requests == [BODY]
    assert fake.requests[0]["provider"] == {"only": ["alibaba"], "allow_fallbacks": False}
    assert fake.requests[0]["reasoning"] == {"enabled": False}


def test_embeddings_sent_as_float_and_returned_in_input_order(
    stores: tuple[ResponseCache, Ledger],
) -> None:
    payload = {
        "object": "list",
        "model": EMBEDDER.model,
        "provider": "Nebius",
        "data": [
            {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
        ],
        "usage": {"prompt_tokens": 4, "total_tokens": 4, "cost": 4e-8},
    }
    fake = FakeOpenRouter(ok(payload))
    body = embedding_body(EMBEDDER, ["a", "b"])
    result = asyncio.run(make_gateway(fake, stores).embed(Category.EMBEDDINGS, body))
    assert fake.requests == [body]
    assert result.vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_cost_computed_from_prices_when_not_reported(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response(usage={"cost": None})))
    result = asyncio.run(make_gateway(fake, stores).chat(Category.DEBUG, BODY))
    assert result.cost_usd == pytest.approx(10 * 3e-8 + 2 * 1.3e-7)


def test_provider_mismatch_is_billed_but_not_cached(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response(provider="SomeoneElse")))
    gw = make_gateway(fake, stores)
    with pytest.raises(ProviderMismatchError):
        asyncio.run(gw.chat(Category.DEBUG, BODY))
    assert stores[1].total_spent() == pytest.approx(5e-7)
    with pytest.raises(ProviderMismatchError):  # not cached, so it is sent (and checked) again
        asyncio.run(gw.chat(Category.DEBUG, BODY))
    assert len(fake.requests) == 2


def test_billed_reasoning_tokens_raise(stores: tuple[ResponseCache, Ledger]) -> None:
    payload = chat_response(usage={"completion_tokens_details": {"reasoning_tokens": 7}})
    with pytest.raises(ReasoningNotDisabledError, match="7 reasoning tokens"):
        asyncio.run(make_gateway(FakeOpenRouter(ok(payload)), stores).chat(Category.DEBUG, BODY))


def test_guard_refuses_before_anything_is_sent(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    gw = make_gateway(fake, stores, guard=BudgetGuard(hard_stop_usd=1e-12))
    with pytest.raises(HardStopError):
        asyncio.run(gw.chat(Category.DEBUG, BODY))
    assert fake.requests == []


def test_concurrent_calls_cannot_jointly_overshoot_a_cap(
    stores: tuple[ResponseCache, Ledger],
) -> None:
    # Each call is estimated at ~$0.10 (100 output tokens at $0.001); the cap is $0.25.
    prices = PriceSnapshot("t", {GENERATOR.model: Price(0.0, 1e-3, 0.0, "alibaba")})
    guard = BudgetGuard(
        caps={**CAPS_USD, Category.DEBUG: 0.25},
        approved_past_warning=frozenset({Category.DEBUG}),
    )
    fake = FakeOpenRouter(ok(chat_response(usage={"cost": 0.1})))
    gw = make_gateway(fake, stores, guard=guard, prices=prices)
    bodies = [
        chat_body(GENERATOR, [{"role": "user", "content": f"q{i}"}], max_tokens=100)
        for i in range(3)
    ]

    async def run_all() -> list[Any]:
        calls = [gw.chat(Category.DEBUG, b) for b in bodies]
        return await asyncio.gather(*calls, return_exceptions=True)

    outcomes = asyncio.run(run_all())
    assert sum(isinstance(o, CategoryCapError) for o in outcomes) == 1
    assert len(fake.requests) == 2


def _spend(cost: float, run_id: str, ts: str = "") -> LedgerEntry:
    return LedgerEntry(
        Category.DEBUG, "chat", "m", "h", cost, "reported", False, run_id=run_id, ts=ts
    )


def test_a_daily_limit_counts_this_run_today_and_calls_in_flight(
    stores: tuple[ResponseCache, Ledger],
) -> None:
    _, ledger = stores
    ledger.record(_spend(0.3, "live", ts="2020-01-01T10:00:00+00:00"))  # another day
    ledger.record(_spend(0.3, "eval"))  # another run
    ledger.record(_spend(0.05, "live"))
    # Each call is estimated at ~$0.10, so one fits under $0.20 and two together do not.
    prices = PriceSnapshot("t", {GENERATOR.model: Price(0.0, 1e-3, 0.0, "alibaba")})
    fake = FakeOpenRouter(ok(chat_response(usage={"cost": 0.1})))
    gw = make_gateway(fake, stores, prices=prices, run_id="live", daily_limit_usd=0.20)
    bodies = [
        chat_body(GENERATOR, [{"role": "user", "content": f"q{i}"}], max_tokens=100)
        for i in range(2)
    ]

    async def run_all() -> list[Any]:
        calls = [gw.chat(Category.DEBUG, b) for b in bodies]
        return await asyncio.gather(*calls, return_exceptions=True)

    first, second = asyncio.run(run_all())
    assert first.cost_usd == 0.1 and len(fake.requests) == 1
    assert isinstance(second, DailyLimitError) and "resets at 00:00 UTC" in str(second)
    # What is cached still answers once the day's money is gone.
    assert asyncio.run(gw.chat(Category.DEBUG, bodies[0])).cache_hit


def test_a_daily_limit_needs_a_run(stores: tuple[ResponseCache, Ledger]) -> None:
    with pytest.raises(ValueError, match="needs a run_id"):
        make_gateway(FakeOpenRouter(ok({})), stores, daily_limit_usd=0.1)


def test_a_call_already_sent_is_recorded_when_its_caller_gives_up(tmp_path: Path) -> None:
    stores = ResponseCache(tmp_path / "c.sqlite"), Ledger(tmp_path / "l.sqlite")
    fake = FakeOpenRouter(ok(chat_response()))

    async def scenario() -> None:
        async with make_gateway(fake, stores) as gw:
            caller = asyncio.create_task(gw.chat(Category.DEBUG, BODY))
            while not fake.requests:
                await asyncio.sleep(0)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller

    asyncio.run(scenario())  # closing the gateway waits for the call
    reopened = Ledger(tmp_path / "l.sqlite")
    assert reopened.total_spent() == pytest.approx(5e-7)
    reopened.close()


def test_rate_limit_is_retried(stores: tuple[ResponseCache, Ledger]) -> None:
    replies = iter([(429, {"error": {"message": "slow down"}}, {"retry-after-ms": "1"})])

    def respond(_: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        return next(replies, (200, chat_response(), {}))

    fake = FakeOpenRouter(respond)
    result = asyncio.run(make_gateway(fake, stores).chat(Category.DEBUG, BODY))
    assert result.text == "Paris"
    assert len(fake.requests) == 2


def test_out_of_credits_stops_sending_but_cache_still_serves(
    stores: tuple[ResponseCache, Ledger],
) -> None:
    def respond(body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        if body["messages"][0]["content"] == "Capital of France?":
            return 200, chat_response(), {}
        return 402, {"error": {"code": 402, "message": "Insufficient credits"}}, {}

    fake = FakeOpenRouter(respond)
    gw = make_gateway(fake, stores)
    other = chat_body(GENERATOR, [{"role": "user", "content": "Capital of Peru?"}], max_tokens=8)
    third = chat_body(GENERATOR, [{"role": "user", "content": "Capital of Chile?"}], max_tokens=8)

    async def scenario() -> None:
        await gw.chat(Category.DEBUG, BODY)  # cached from here on
        for body in (other, third):
            with pytest.raises(OutOfCreditsError, match="add credits"):
                await gw.chat(Category.DEBUG, body)
        assert (await gw.chat(Category.DEBUG, BODY)).cache_hit

    asyncio.run(scenario())
    assert len(fake.requests) == 2  # the third question was never sent


def test_other_client_errors_pass_through(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(lambda _: (400, {"error": {"message": "bad request"}}, {}))
    with pytest.raises(BadRequestError):
        asyncio.run(make_gateway(fake, stores).chat(Category.DEBUG, BODY))


def test_preflight_counts_cached_calls_as_free(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    gw = make_gateway(fake, stores)
    asyncio.run(gw.chat(Category.DEBUG, BODY))
    other = chat_body(GENERATOR, [{"role": "user", "content": "x" * 30}], max_tokens=10)
    report = gw.preflight(Category.DEBUG, [BODY, other])
    assert (report.calls, report.cached_calls) == (2, 1)
    assert report.estimate_usd == pytest.approx((10 + 4) * 3e-8 + 10 * 1.3e-7)


def test_bind_run_tags_later_ledger_entries_once(
    stores: tuple[ResponseCache, Ledger], tmp_path: Path
) -> None:
    gw = make_gateway(FakeOpenRouter(ok(chat_response())), stores)
    gw.bind_run("closed-book-20260101T000000Z")
    asyncio.run(gw.chat(Category.GENERATION, BODY))
    with pytest.raises(RuntimeError, match="already bound"):
        gw.bind_run("other")
    con = sqlite3.connect(tmp_path / "l.sqlite")
    assert con.execute("SELECT run_id FROM calls").fetchall() == [("closed-book-20260101T000000Z",)]
    con.close()


def test_preflight_over_threshold_needs_matching_approval(
    stores: tuple[ResponseCache, Ledger],
) -> None:
    prices = PriceSnapshot("t", {GENERATOR.model: Price(0.0, 1e-3, 0.0, "alibaba")})
    gw = make_gateway(FakeOpenRouter(ok(chat_response())), stores, prices=prices)
    big = [chat_body(GENERATOR, [{"role": "user", "content": "q"}], max_tokens=300)]  # ~$0.30
    with pytest.raises(RunApprovalRequiredError, match="--approve-usd"):
        gw.preflight(Category.GENERATION, big)
    with pytest.raises(RunApprovalRequiredError):
        gw.preflight(Category.GENERATION, big, approved_usd=0.29)
    assert gw.preflight(Category.GENERATION, big, approved_usd=0.31).estimate_usd == pytest.approx(
        0.3
    )


def test_approval_counts_earlier_stages(stores: tuple[ResponseCache, Ledger]) -> None:
    prices = PriceSnapshot("t", {GENERATOR.model: Price(0.0, 1e-3, 0.0, "alibaba")})
    gw = make_gateway(FakeOpenRouter(ok(chat_response())), stores, prices=prices)
    stage = {Category.GENERATION: [chat_body(GENERATOR, [], max_tokens=100)]}  # ~$0.10
    assert gw.preflight_run(stage, committed_usd=0.1)
    with pytest.raises(RunApprovalRequiredError, match=r"\$0\.2000 of it in earlier stages"):
        gw.preflight_run(stage, committed_usd=0.2)
    assert gw.preflight_run(stage, approved_usd=0.31, committed_usd=0.2)


def test_planning_serves_the_cache_and_stops_at_an_uncached_call(
    tmp_path: Path, stores: tuple[ResponseCache, Ledger]
) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    gw = make_gateway(fake, stores)
    other = chat_body(GENERATOR, [{"role": "user", "content": "Capital of Spain?"}], max_tokens=8)
    asyncio.run(gw.chat(Category.GENERATION, BODY))

    async def plan() -> list:
        with gw.planning() as calls:
            assert (await gw.chat(Category.GENERATION, BODY)).text == "Paris"
            with pytest.raises(UncachedCallError) as uncached:
                await gw.chat(Category.GENERATION, other)
        assert (uncached.value.category, uncached.value.kind) == (Category.GENERATION, "chat")
        assert uncached.value.body == other
        return calls

    assert asyncio.run(plan()) == [(Category.GENERATION, BODY)]
    assert len(fake.requests) == 1  # planning sent nothing
    con = sqlite3.connect(tmp_path / "l.sqlite")
    assert con.execute("SELECT count(*) FROM calls").fetchone() == (1,)  # hits not ledgered
    con.close()


def test_replay_serves_the_cache_at_its_original_price_and_sends_nothing(
    tmp_path: Path, stores: tuple[ResponseCache, Ledger]
) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    asyncio.run(make_gateway(fake, stores).chat(Category.GENERATION, BODY))  # paid: $5e-7
    cache, ledger = stores
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fake)),
    )
    replay = Gateway(
        client=client, cache=cache, ledger=ledger, guard=BudgetGuard(), prices=PRICES, replay=True
    )
    hit = asyncio.run(replay.chat(Category.GENERATION, BODY))
    assert hit.cache_hit and hit.cost_usd == pytest.approx(5e-7)  # the price first paid
    other = chat_body(GENERATOR, [{"role": "user", "content": "Capital of Spain?"}], max_tokens=8)
    with pytest.raises(UncachedCallError):
        asyncio.run(replay.chat(Category.GENERATION, other))
    assert len(fake.requests) == 1
    con = sqlite3.connect(tmp_path / "l.sqlite")
    rows = con.execute("SELECT cost_usd, cache_hit FROM calls ORDER BY rowid").fetchall()
    assert rows == [(5e-7, 0), (0.0, 1)]  # the ledger records what was paid
    con.close()


def test_a_refusal_is_not_sent_twice(stores: tuple[ResponseCache, Ledger]) -> None:
    refusal = {"error": {"message": "Output data may contain inappropriate content", "code": 403}}
    fake = FakeOpenRouter(lambda _: (403, refusal, {}))
    gw = make_gateway(fake, stores)
    with pytest.raises(PermissionDeniedError):
        asyncio.run(gw.chat(Category.GENERATION, BODY))
    with pytest.raises(PermissionDeniedError):
        asyncio.run(gw.chat(Category.GENERATION, BODY))

    async def plan() -> None:
        with gw.planning():
            await gw.chat(Category.GENERATION, BODY)

    with pytest.raises(PermissionDeniedError):
        asyncio.run(plan())
    assert len(fake.requests) == 1

    # The refusal is stored with the cache: a new gateway (another process, or a replay)
    # raises it again without sending, and the pre-flight counts the call as free.
    cache, ledger = stores
    for replay in (False, True):
        client = AsyncOpenAI(
            api_key="test",
            base_url="https://openrouter.test/api/v1",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(fake)),
        )
        fresh = Gateway(
            client=client,
            cache=cache,
            ledger=ledger,
            guard=BudgetGuard(),
            prices=PRICES,
            replay=replay,
        )
        with pytest.raises(PermissionDeniedError, match="inappropriate content") as refused:
            asyncio.run(fresh.chat(Category.GENERATION, BODY))
        assert refused.value.status_code == 403 and fresh.is_cached(BODY)
        assert fresh.preflight(Category.GENERATION, [BODY]).cached_calls == 1
    assert len(fake.requests) == 1 and cache.refusal("missing") is None


def test_concurrency_bounds(stores: tuple[ResponseCache, Ledger]) -> None:
    fake = FakeOpenRouter(ok(chat_response()))
    for bad in (0, 11):
        with pytest.raises(ValueError, match="concurrency"):
            Gateway(
                client=AsyncOpenAI(api_key="t"),
                cache=stores[0],
                ledger=stores[1],
                guard=BudgetGuard(),
                prices=PRICES,
                concurrency=bad,
            )
    assert fake.requests == []


@pytest.mark.parametrize(
    ("pinned", "reported", "expected"),
    [
        ("google-ai-studio", "Google AI Studio", True),
        ("nebius", "Nebius", True),
        ("alibaba", "Alibaba Cloud", False),
        ("voyageai", "VoyageAI by MongoDB", True),
        ("voyageai", "VoyageAI", True),
        ("cohere", "VoyageAI by MongoDB", False),
    ],
)
def test_provider_matches(pinned: str, reported: str, expected: bool) -> None:
    assert provider_matches(pinned, reported) is expected
