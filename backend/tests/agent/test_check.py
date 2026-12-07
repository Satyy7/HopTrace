import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from app.agent.check import Checker, Verdict, parse_verdict
from app.agent.prompts import CHECK_PROMPTS, CHECK_V1, get_check_prompt
from app.gateway.budget import Category
from app.gateway.client import CallResult
from app.generation.prompts import Excerpt

CLAIMS = ("Wired rates report", "Fortune rates report")


def test_check_prompt_hash_is_pinned() -> None:
    # Runs record this hash; change the text by adding a new version instead.
    assert {name: p.sha256() for name, p in CHECK_PROMPTS.items()} == {
        "check-v1": "452525766b2f603a7250e318a5510bb3e16283aeb67ae21cc9b923e1161ba02a"
    }
    assert get_check_prompt("check-v1") is CHECK_V1
    with pytest.raises(KeyError, match="choose one of check-v1"):
        get_check_prompt("check-v9")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("1: FOUND 2, 4\n2: FOUND 7", Verdict(frozenset({2, 4, 7}))),
        (
            "1: FOUND [3]\n2: MISSING Fortune, October 4, 2023, rate decision",
            Verdict(frozenset({3}), ("Fortune, October 4, 2023, rate decision",)),
        ),
        # Markdown, a bare MISSING (searches the query again), lower case, a repeat line.
        (
            "**1**. **MISSING**\n2) missing: 'Fortune rates'\n2: FOUND 1",
            Verdict(frozenset(), ("Wired rates report", "Fortune rates")),
        ),
        # Out-of-range queries and excerpts, chatter: ignored.
        ("Sure!\n3: MISSING x\n1: FOUND 0, 9, 11\n", Verdict(frozenset({9}))),
        ("", Verdict()),
    ],
)
def test_parse_verdict(reply: str, expected: Verdict) -> None:
    assert parse_verdict(reply, CLAIMS, excerpts=10) == expected


class _Gateway:
    def __init__(self) -> None:
        self.calls: list[tuple[Category, dict[str, Any]]] = []

    async def chat(self, category: Category, body: dict[str, Any]) -> CallResult:
        self.calls.append((category, body))
        response = {"choices": [{"message": {"content": "1: FOUND 1\n2: MISSING Fortune"}}]}
        return CallResult(response, 4e-6, cache_hit=False, latency_ms=1.0)


def test_checker_shows_the_queries_and_the_top_excerpts() -> None:
    excerpts = {
        f"d-{n}:000": Excerpt("Wired", datetime(2023, 10, 1, tzinfo=UTC), "Rates", f"Text {n}.")
        for n in range(3)
    }
    gateway = _Gateway()
    checker = Checker(gateway, CHECK_V1, 96, 2, excerpts)  # type: ignore[arg-type]
    ranking = ("d-0:000", "d-1:000", "d-2:000")
    verdict, cost = asyncio.run(checker.check("Did they agree?", CLAIMS, ranking))
    assert verdict == Verdict(frozenset({1}), ("Fortune",)) and cost == 4e-6
    [(category, body)] = gateway.calls
    assert category is Category.GENERATION and body["max_tokens"] == 96
    user = body["messages"][1]["content"]
    assert "1. Wired rates report\n2. Fortune rates report" in user
    assert "[2] Wired | 2023-10-01 00:00 UTC | Rates\nText 1." in user
    assert "Text 2." not in user  # only the top context_k excerpts
