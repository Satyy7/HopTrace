"""Question decomposition: one search query per report a question refers to.

Comparison and temporal questions join claims from two or more articles, and a single
search for the whole question rarely returns evidence for all of them. The decomposer asks
the generator model for one short query per report, keeping each report's outlet and date
so that the outlet and date quotas apply to that query alone.
"""

import re
from typing import Any

from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import GENERATOR, chat_body
from app.generation.prompts import Prompt

_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)]|query\s*\d*\s*:)\s*", re.IGNORECASE)


def parse_claims(text: str, max_claims: int) -> tuple[str, ...]:
    """Read the search queries in the model's reply.

    One query per non-empty line, list markers and quotes stripped, duplicates dropped
    (case-insensitive), at most ``max_claims``.
    """
    claims: dict[str, str] = {}
    for line in text.splitlines():
        claim = _LIST_MARKER.sub("", line).strip().strip("\"'").strip()
        if claim and claim.casefold() not in claims:
            claims[claim.casefold()] = claim
    return tuple(claims.values())[:max_claims]


class Decomposer:
    """Splits questions into search queries with the generator model (reasoning off)."""

    def __init__(self, gateway: Gateway, prompt: Prompt, max_tokens: int, max_claims: int) -> None:
        """Ask through ``gateway`` with ``prompt``; keep at most ``max_claims`` queries."""
        self._gateway, self._prompt = gateway, prompt
        self._max_tokens, self._max_claims = max_tokens, max_claims

    @property
    def gateway(self) -> Gateway:
        """The gateway the decomposer sends through."""
        return self._gateway

    @property
    def prompt(self) -> Prompt:
        """The decomposition prompt."""
        return self._prompt

    def body(self, question: str) -> dict[str, Any]:
        """Build the request body for ``question`` (pre-flight estimate and cache key)."""
        return chat_body(GENERATOR, self._prompt.messages(question), max_tokens=self._max_tokens)

    async def claims(self, question: str) -> tuple[tuple[str, ...], float]:
        """Return the question's search queries and their cost (cache hits cost $0)."""
        result = await self._gateway.chat(Category.GENERATION, self.body(question))
        return parse_claims(result.text, self._max_claims), result.cost_usd
