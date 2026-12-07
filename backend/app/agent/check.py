"""Evidence check: which of a question's reports the retrieved excerpts already cover.

After retrieval, the generator model reads the question, its search queries (one per
report) and the excerpts the answer prompt would get. For each query it names the excerpts
that carry that report's facts, or writes a new search query for a report it cannot find.
The agent then searches again for the missing reports only.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import GENERATOR, chat_body
from app.generation.prompts import Excerpt, Prompt

# "2: MISSING query", "**1**. FOUND 3, 4", "2) missing: 'query'"
_LINE = re.compile(r"^\W*(\d+)\**\s*[:.)\]-]\s*\**(FOUND|MISSING)\b\**\s*:?\s*(.*)$", re.I)


@dataclass(frozen=True)
class Verdict:
    """The check's reading: excerpts it cited (numbered from 1) and queries to search again."""

    cited: frozenset[int] = frozenset()
    missing: tuple[str, ...] = ()


def parse_verdict(text: str, claims: Sequence[str], excerpts: int) -> Verdict:
    """Read the check's reply: one ``<n>: FOUND <excerpts>`` or ``<n>: MISSING <query>`` line.

    Lines that do not parse, or name a query or excerpt out of range, are ignored, so an
    unreadable reply means "nothing missing" and the agent answers with what it has. A
    MISSING line without a query searches the original one again; the first line for a
    query wins.
    """
    cited: set[int] = set()
    missing: dict[int, str] = {}
    seen: set[int] = set()
    for line in text.splitlines():
        match = _LINE.match(line)
        if match is None or not 1 <= (n := int(match[1])) <= len(claims) or n in seen:
            continue
        seen.add(n)
        if match[2].upper() == "FOUND":
            cited.update(i for i in map(int, re.findall(r"\d+", match[3])) if 1 <= i <= excerpts)
        else:
            missing[n] = match[3].strip().strip("\"'").strip() or claims[n - 1]
    return Verdict(frozenset(cited), tuple(dict.fromkeys(missing.values())))


@dataclass(frozen=True)
class Checker:
    """Asks the generator model (reasoning off) whether the top ``context_k`` chunks suffice."""

    gateway: Gateway
    prompt: Prompt
    max_tokens: int
    context_k: int
    excerpts: Mapping[str, Excerpt]

    def body(self, question: str, claims: Sequence[str], ranking: Sequence[str]) -> dict[str, Any]:
        """Build the request for ``question``, its search queries and the top chunks."""
        context = self.prompt.render_context([self.excerpts[c] for c in ranking[: self.context_k]])
        queries = "\n".join(f"{n}. {claim}" for n, claim in enumerate(claims, start=1))
        user = self.prompt.user.format(question=question, queries=queries, context=context)
        messages = [
            {"role": "system", "content": self.prompt.system},
            {"role": "user", "content": user},
        ]
        return chat_body(GENERATOR, messages, max_tokens=self.max_tokens)

    async def check(
        self, question: str, claims: Sequence[str], ranking: Sequence[str]
    ) -> tuple[Verdict, float]:
        """Return the verdict and its cost (cache hits cost $0)."""
        body = self.body(question, claims, ranking)
        result = await self.gateway.chat(Category.GENERATION, body)
        shown = min(self.context_k, len(ranking))
        return parse_verdict(result.text, claims, shown), result.cost_usd
