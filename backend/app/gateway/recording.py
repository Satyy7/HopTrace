"""Listing the model calls made inside a block of code, with their tokens, price and time.

A reply served from the cache is listed with the response time of the call that first paid
for it, so a replayed question shows what its steps really took, not how fast the cache is.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from app.gateway.ledger import CallKind


@dataclass(frozen=True)
class ModelCall:
    """One model call made to answer a question.

    ``cost_usd`` is what the caller was charged: $0 for a cached reply, or its first price
    on a replay gateway. ``latency_ms`` is the provider's response time when the call was
    paid for. Tokens and time are null for a question embedded in a batch with others.
    """

    kind: CallKind
    model: str
    provider: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float
    latency_ms: float | None
    cached: bool


_CALLS: ContextVar[list[ModelCall] | None] = ContextVar("model_calls", default=None)


@contextmanager
def recording() -> Iterator[list[ModelCall]]:
    """List every model call made in this block and in tasks started from it.

    The list is the caller's to read and clear, so it can be cut into steps.
    """
    calls: list[ModelCall] = []
    token = _CALLS.set(calls)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def current_calls() -> list[ModelCall] | None:
    """Return the list to add calls to, or ``None`` when nothing is recording."""
    return _CALLS.get()
