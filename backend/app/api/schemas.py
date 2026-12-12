"""Response models of the API (and, through OpenAPI, the types of its clients).

Results that mirror a run artifact (a comparison, a failure distribution, a Pareto or
significance table) are passed on as they are written to ``runs/``.
"""

from typing import Any, Literal

from pydantic import BaseModel

from app.checks import Status


class Estimate(BaseModel):
    """A mean with its 95% bootstrap interval and sample size."""

    mean: float
    ci95: tuple[float, float]
    n: int


class Check(BaseModel):
    """One check of the local environment; secrets are only reported as set or not."""

    status: Status
    message: str


class Health(BaseModel):
    """``ok`` when nothing failed; stored results are served either way."""

    status: Literal["ok", "degraded"]
    checks: list[Check]


class RunSummary(BaseModel):
    """One eval run.

    ``evidence``: all gold articles in the top 10 (answerable questions). ``correct``: right
    answers over all questions, pending ones counted as wrong. ``cost_per_1k_usd``: list
    price, absent when the run reused cached calls and so paid less than it costs.
    """

    run_id: str
    config: str
    description: str
    split: str
    status: str
    git_dirty: bool | None
    started_at: str
    judged_from: str | None
    queries: int
    errors: int
    evidence: Estimate | None
    correct: Estimate | None
    correct_if_pending_right: float | None
    pending: int
    cost_per_1k_usd: float | None


class RunDetail(BaseModel):
    """A run's summary, its manifest and every metric, overall and per question type.

    ``metrics.latency_ms`` is null for a replayed run, whose timings are cache reads.
    """

    summary: RunSummary
    manifest: dict[str, Any]
    metrics: dict[str, Any]


class QueryRow(BaseModel):
    """One question of a run; ``verdict`` is null if it errored or the run does not answer."""

    qid: str
    question: str
    question_type: str
    gold_answer: str
    answer: str | None
    verdict: str | None
    decided_by: str | None
    reason: str | None
    evidence_complete: bool | None
    route: str | None
    cost_usd: float
    latency_ms: float | None
    error: str | None


class QueryPage(BaseModel):
    """A page of the questions that match the filters; ``total`` counts all of them."""

    total: int
    offset: int
    limit: int
    items: list[QueryRow]


class Fact(BaseModel):
    """A gold fact and the best rank of a chunk that contains it (null: not retrieved)."""

    index: int
    text: str
    source: str
    title: str
    published_at: str
    url: str
    rank: int | None


class Segment(BaseModel):
    """A piece of a chunk's text and the gold facts it belongs to (usually none)."""

    text: str
    facts: list[int]


class RetrievedChunk(BaseModel):
    """One ranked chunk; ``gold_facts`` are the facts it counts as evidence for."""

    rank: int
    chunk_id: str
    source: str
    title: str
    published_at: str
    in_prompt: bool
    gold_facts: list[int]
    segments: list[Segment]


class QueryDetail(BaseModel):
    """One question with its gold facts and everything the run retrieved for it.

    ``details`` holds what some systems add, such as the agent's search queries.
    """

    run_id: str
    query: QueryRow
    facts: list[Fact]
    chunks: list[RetrievedChunk]
    details: dict[str, Any]


class CategorySpend(BaseModel):
    """Spend of one budget category against its cap."""

    category: str
    spent_usd: float
    cap_usd: float


class Spend(BaseModel):
    """Everything spent so far, from the cost ledger; ``live_today`` covers live questions."""

    total_usd: float
    hard_stop_usd: float
    live_today_usd: float
    live_daily_limit_usd: float
    categories: list[CategorySpend]


class SystemInfo(BaseModel):
    """A system that answers live questions, and the newest judged run that measured it."""

    name: str
    config: str
    description: str
    routes: dict[str, str] | None
    evaluated_run: str | None
