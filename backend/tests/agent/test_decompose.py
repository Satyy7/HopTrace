import asyncio
from typing import Any

import pytest

from app.agent.decompose import Decomposer, parse_claims
from app.agent.prompts import DECOMPOSE_PROMPTS, DECOMPOSE_V2, get_decompose_prompt
from app.gateway.budget import Category
from app.gateway.client import CallResult
from app.gateway.models import GENERATOR

# Runs record these hashes; change a prompt's text by adding a new version instead.
PINNED = {
    "decompose-v1": "71171e020dbf49d3157b3fbe627b45a41f37949c8590923600fa3482a22e3220",
    "decompose-v2": "7451f2d0425184b47ddbde6eea42933ce31083c0fcdf6ac205d07bb6052512ad",
}


def test_prompt_hashes_are_pinned() -> None:
    assert {name: p.sha256() for name, p in DECOMPOSE_PROMPTS.items()} == PINNED
    assert get_decompose_prompt("decompose-v2") is DECOMPOSE_V2
    with pytest.raises(KeyError, match="choose one of decompose-v1, decompose-v2"):
        get_decompose_prompt("decompose-v9")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            "TechCrunch SBF trial\nThe Verge FTX collapse",
            ("TechCrunch SBF trial", "The Verge FTX collapse"),
        ),
        (
            '1. "Wired AI rules"\n2) Fortune AI rules\n- wired ai rules\n',
            ("Wired AI rules", "Fortune AI rules"),
        ),
        ("* a\n• b\nQuery 3: c\n\n  d  \ne", ("a", "b", "c", "d")),  # capped at 4
        ("   \n", ()),
    ],
)
def test_parse_claims(reply: str, expected: tuple[str, ...]) -> None:
    assert parse_claims(reply, max_claims=4) == expected


class _Gateway:
    def __init__(self) -> None:
        self.calls: list[tuple[Category, dict[str, Any]]] = []

    async def chat(self, category: Category, body: dict[str, Any]) -> CallResult:
        self.calls.append((category, body))
        response = {"choices": [{"message": {"content": "Wired AI rules\nFortune AI rules"}}]}
        return CallResult(response, 3e-6, cache_hit=False, latency_ms=1.0)


def test_decomposer_asks_the_generator_and_parses_the_reply() -> None:
    gateway = _Gateway()
    decomposer = Decomposer(gateway, DECOMPOSE_V2, max_tokens=160, max_claims=1)  # type: ignore[arg-type]
    claims, cost = asyncio.run(decomposer.claims("Did Wired and Fortune agree on AI rules?"))
    assert claims == ("Wired AI rules",) and cost == 3e-6
    [(category, body)] = gateway.calls
    assert category is Category.GENERATION and body == decomposer.body(
        "Did Wired and Fortune agree on AI rules?"
    )
    assert body["model"] == GENERATOR.model and body["max_tokens"] == 160
    assert "Did Wired and Fortune agree" in body["messages"][-1]["content"]
    assert decomposer.gateway is gateway
