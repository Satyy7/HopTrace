from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.gateway.models import EMBEDDER, GENERATOR, JUDGE, chat_body, embedding_body
from app.gateway.pricing import (
    Price,
    PriceSnapshot,
    estimate_cost,
    estimate_tokens,
    fetch_snapshot,
    select_endpoint,
)


def _ep(tag: str, prompt: str = "0.00000003", completion: str = "0.00000013") -> dict[str, Any]:
    return {"tag": tag, "pricing": {"prompt": prompt, "completion": completion, "request": "0"}}


def test_select_plain_tag_and_ignore_tiers() -> None:
    endpoints = [
        _ep("google-ai-studio/flex"),
        _ep("google-ai-studio"),
        _ep("google-ai-studio/priority"),
    ]
    assert select_endpoint(JUDGE, endpoints)["tag"] == "google-ai-studio"


def test_select_quantized_tag() -> None:
    endpoints = [_ep("deepinfra/us"), _ep("nebius/bf16"), _ep("siliconflow/fp8")]
    assert select_endpoint(EMBEDDER, endpoints)["tag"] == "nebius/bf16"


@pytest.mark.parametrize("endpoints", [[], [_ep("alibaba"), _ep("alibaba")], [_ep("alibaba/us")]])
def test_select_requires_exactly_one_match(endpoints: list[dict[str, Any]]) -> None:
    with pytest.raises(LookupError, match="expected one endpoint"):
        select_endpoint(GENERATOR, endpoints)


def test_estimates_are_upper_bounds() -> None:
    price = Price(prompt=1e-6, completion=2e-6, request=1e-4, endpoint_tag="x")
    body = chat_body(GENERATOR, [{"role": "user", "content": "abcdefg"}], max_tokens=50)
    # ceil(7 / 3) = 3 tokens + 4 overhead; all 50 output tokens assumed.
    assert estimate_cost(body, price) == pytest.approx(7 * 1e-6 + 50 * 2e-6 + 1e-4)
    emb = embedding_body(EMBEDDER, ["abc", "abcd"])
    assert estimate_cost(emb, price) == pytest.approx((1 + 2) * 1e-6 + 1e-4)
    assert estimate_tokens("") == 0


def test_snapshot_roundtrip_picks_latest(tmp_path: Path) -> None:
    PriceSnapshot("2026-01-01T00:00:00+00:00", {"m": Price(1.0, 2.0, 0.0, "a")}).save(tmp_path)
    PriceSnapshot("2026-02-01T00:00:00+00:00", {"m": Price(3.0, 4.0, 0.0, "b")}).save(tmp_path)
    latest = PriceSnapshot.load_latest(tmp_path)
    assert latest.fetched_at == "2026-02-01T00:00:00+00:00"
    assert latest.price("m") == Price(3.0, 4.0, 0.0, "b")
    with pytest.raises(KeyError, match="not in price snapshot"):
        latest.price("other")


def test_load_latest_without_snapshot_explains_fix(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="hoptrace prices"):
        PriceSnapshot.load_latest(tmp_path)


def test_fetch_snapshot_uses_pinned_endpoints() -> None:
    by_model = {
        GENERATOR.model: [_ep("alibaba")],
        EMBEDDER.model: [_ep("nebius/bf16", prompt="0.00000001", completion="0")],
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        model = request.url.path.removeprefix("/api/v1/models/").removesuffix("/endpoints")
        return httpx2.Response(200, json={"data": {"endpoints": by_model[model]}})

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        snap = fetch_snapshot([GENERATOR, EMBEDDER], client, "https://openrouter.test/api/v1/")
    assert snap.price(GENERATOR.model) == Price(3e-8, 1.3e-7, 0.0, "alibaba")
    assert snap.price(EMBEDDER.model).endpoint_tag == "nebius/bf16"
