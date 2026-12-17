"""One live question as a stream of server-sent events.

Each finished step is one event named after it (``route``, ``decompose``, ``retrieve``,
``answer``) with ``{data, cost_usd, latency_ms, calls}``; ``calls`` lists the step's model
calls with their tokens, price and original response time. The stream always ends with
``done`` (the totals, and the LangSmith page if the question was traced) or ``error`` (a
code and what to do), so a client can tell an answer that failed from a connection that
broke.
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi.sse import ServerSentEvent
from openai import APIError
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.gateway.budget import BudgetError, DailyLimitError
from app.gateway.client import OutOfCreditsError, UncachedCallError
from app.live import ROUTER, LiveAnswerer
from app.retrieval.qdrant import QdrantError

MAX_QUESTION = 1000  # characters; the longest recorded question has 652
logger = logging.getLogger("uvicorn.error")

ErrorCode = Literal["not_recorded", "daily_limit", "budget", "upstream", "internal"]


class AskRequest(BaseModel):
    """A question, the system to answer it, and whether to use recorded calls only."""

    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)
    ]
    system: Literal["router", "hybrid", "agent", "naive"] = ROUTER
    replay: bool = False


def describe_error(exc: Exception) -> tuple[ErrorCode, str]:
    """Return the code and message a client gets for ``exc``."""
    if isinstance(exc, UncachedCallError):
        return "not_recorded", "this question is not recorded for this system; ask it live"
    if isinstance(exc, DailyLimitError):
        return "daily_limit", f"{exc}; recorded questions stay free"
    if isinstance(exc, BudgetError | OutOfCreditsError):
        return "budget", str(exc)
    if isinstance(exc, APIError | QdrantError):
        return "upstream", str(exc)
    logger.error("live question failed", exc_info=exc)
    return "internal", "unexpected error; see the server log"


async def ask_events(request: AskRequest, answerer: LiveAnswerer) -> AsyncIterator[ServerSentEvent]:
    """Answer ``request``, one event per finished step, then ``done`` or ``error``."""
    started, cost = time.perf_counter(), 0.0
    traces: list[str] = []
    try:
        async with aclosing(answerer.ask(request.question, request.system, traces.append)) as steps:
            async for step in steps:
                cost += step.cost_usd
                payload = {
                    "data": step.data,
                    "cost_usd": step.cost_usd,
                    "latency_ms": step.latency_ms,
                    "calls": [asdict(call) for call in step.calls],
                }
                yield ServerSentEvent(event=step.name, data=payload)
    except Exception as exc:  # the response has started: an event is the only way to report it
        code, message = describe_error(exc)
        yield ServerSentEvent(event="error", data={"code": code, "message": message})
        return
    totals = {
        "cost_usd": cost,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "replay": request.replay,
        "trace_url": traces[0] if traces else None,
    }
    yield ServerSentEvent(event="done", data=totals)
