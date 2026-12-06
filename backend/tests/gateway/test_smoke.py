import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.gateway.cache import ResponseCache
from app.gateway.client import Gateway
from app.gateway.ledger import Ledger
from app.gateway.models import EMBEDDER, GENERATOR
from app.gateway.pricing import Price, PriceSnapshot
from app.gateway.smoke import run_smoke
from app.gateway.tracing import Tracer

from .test_client import FakeOpenRouter, chat_response, make_gateway

PRICES = PriceSnapshot("t", {m.model: Price(3e-8, 1.3e-7, 0.0, "x") for m in (GENERATOR, EMBEDDER)})
NO_TRACING = Tracer(client=None, quota=None, project="p")


def _respond(body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
    if "messages" in body:
        return 200, chat_response("ok"), {}
    payload = {
        "object": "list",
        "model": body["model"],
        "provider": "Nebius",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5, "cost": 5e-8},
    }
    return 200, payload, {}


@pytest.fixture
def fake() -> FakeOpenRouter:
    return FakeOpenRouter(_respond)


@pytest.fixture
def gateway(fake: FakeOpenRouter, tmp_path: Path) -> Iterator[Gateway]:
    cache, ledger = ResponseCache(tmp_path / "c.sqlite"), Ledger(tmp_path / "l.sqlite")
    yield make_gateway(fake, (cache, ledger), prices=PRICES)
    cache.close()
    ledger.close()


def test_dry_run_sends_nothing(gateway: Gateway, fake: FakeOpenRouter) -> None:
    lines = asyncio.run(run_smoke(gateway, NO_TRACING, send=False))
    assert lines[0].startswith("pre-flight: 2 calls, 0 cached")
    assert "dry run" in lines[-1]
    assert fake.requests == []


def test_send_makes_each_call_once_then_hits_cache(gateway: Gateway, fake: FakeOpenRouter) -> None:
    lines = asyncio.run(run_smoke(gateway, NO_TRACING, send=True))
    assert len(fake.requests) == 2
    assert "cache_hit=False" in lines[1]
    assert "cache_hit=True" in lines[3]
    assert "dims=3" in lines[2]
    assert lines[-1] == "trace: not traced"
