"""The HTTP API behind the web UI: stored results, and live questions.

Results are read-only and free; every number comes from a run folder or the cost ledger.
Only ``POST /api/ask`` can spend money, within a daily limit. The live systems load in the
background when the server starts; without them, stored results are served all the same.

The server is meant for the machine it runs on: it listens on the loopback address and
answers only requests addressed to it, so a web page elsewhere cannot reach it by pointing
a host name at 127.0.0.1. Nor can one post a question: ``/api/ask`` takes JSON only, which
a browser does not send to another site without permission, and none is given.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.ask import AskRequest, ask_events, logger
from app.api.catalog import Catalog, QueryNotFoundError, refuse_test_split
from app.api.schemas import (
    Health,
    QueryDetail,
    QueryPage,
    RunDetail,
    RunSummary,
    Spend,
    StepProfiles,
    SystemInfo,
)
from app.checks import run_checks
from app.config import Settings
from app.data.chunkset import ChunksetNotFoundError
from app.data.multihop import QueryType
from app.data.splits import LockedSplitError, Split, SplitIntegrityError
from app.eval.answers import Verdict
from app.eval.compare import IncomparableRunsError, RunNotFoundError
from app.eval.config import load_config
from app.eval.failures import NotDiagnosableError
from app.eval.routed import load_router
from app.eval.runner import DatasetMismatchError
from app.gateway.budget import CAPS_USD, HARD_STOP_USD
from app.gateway.ledger import Ledger
from app.live import (
    CONFIGS,
    LIVE_DAILY_USD,
    LIVE_RUN_ID,
    ROUTER,
    ROUTER_FILE,
    SYSTEMS,
    LiveAnswerer,
    LiveSystems,
    LiveUnavailableError,
)

LOCAL_HOSTS = ["127.0.0.1", "localhost"]
MAX_PAGE = 200
RUN_PATTERN = r"^[a-z0-9-]+-\d{8}T\d{6}Z(-\d+)?$"
RunId = Annotated[str, Path(pattern=RUN_PATTERN)]
RunParam = Annotated[str, Query(pattern=RUN_PATTERN)]

# Known failures and the status that says whose they are; the message says what to do.
ERROR_STATUS: dict[type[Exception], int] = {
    LockedSplitError: 403,
    RunNotFoundError: 404,
    QueryNotFoundError: 404,
    IncomparableRunsError: 422,
    NotDiagnosableError: 422,
    ChunksetNotFoundError: 503,
    DatasetMismatchError: 503,
    LiveUnavailableError: 503,
    SplitIntegrityError: 503,
}


def _error(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, ERROR_STATUS[type(exc)])


def _spend(settings: Settings) -> dict[str, Any]:
    ledger = Ledger(settings.data_dir / "gateway" / "ledger.sqlite")
    try:
        spent = ledger.spent_by_category()
        live_today = ledger.spent_today(LIVE_RUN_ID)
    finally:
        ledger.close()
    return {
        "total_usd": sum(spent.values()),
        "hard_stop_usd": HARD_STOP_USD,
        "live_today_usd": live_today,
        "live_daily_limit_usd": LIVE_DAILY_USD,
        "categories": [
            {"category": category, "spent_usd": spent[category], "cap_usd": cap}
            for category, cap in CAPS_USD.items()
        ],
    }


def _systems(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """List the systems on offer, each with its newest complete judged dev run."""
    judged = {
        s["config"]: s["run_id"]
        for s in summaries
        if s["judged_from"] and s["split"] == Split.DEV and s["status"] == "complete"
    }
    router = load_router(CONFIGS / ROUTER_FILE)
    routes = {str(shape): name for shape, name in router.routes.items()}
    offered = [(ROUTER, router, routes)]
    offered += [(n, load_config(CONFIGS / f"{c}.toml"), None) for n, c in SYSTEMS.items()]
    return [
        {
            "name": name,
            "config": config.name,
            "description": config.description,
            "routes": routes,
            "evaluated_run": judged.get(f"{config.name}-judged"),
        }
        for name, config, routes in offered
    ]


async def _load(live: LiveSystems) -> None:
    """Load the live systems ahead of the first question."""
    try:
        await live.corpus()
    except LiveUnavailableError as exc:
        logger.warning("%s (tried again on the next question)", exc)
    else:
        logger.info("Live questions are ready")


def create_app(settings: Settings) -> FastAPI:
    """Build the API over the runs and data folders of ``settings``."""
    live = LiveSystems(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with live:
            loading = asyncio.create_task(_load(live))
            yield
            loading.cancel()
            with suppress(asyncio.CancelledError):
                await loading

    app = FastAPI(
        title="HopTrace",
        description="Evaluation results of multi-hop RAG systems, and live questions to them.",
        lifespan=lifespan,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    for error in ERROR_STATUS:
        app.add_exception_handler(error, _error)
    catalog = Catalog(settings)

    @app.get("/api/health", response_model=Health)
    def health() -> dict[str, Any]:
        """Check the local environment."""
        checks = [
            {"status": status, "message": message} for status, message in run_checks(settings)
        ]
        failed = any(check["status"] == "FAIL" for check in checks)
        return {"status": "degraded" if failed else "ok", "checks": checks}

    @app.get("/api/runs", response_model=list[RunSummary])
    def runs(split: Split = Split.DEV) -> list[dict[str, Any]]:
        """List every eval run on a split in start order, whether or not it helped."""
        refuse_test_split(split)
        return [s for s in catalog.summaries() if s["split"] == split]

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    def run(run_id: RunId) -> dict[str, Any]:
        """Return one run's manifest and all its metrics."""
        return catalog.run(run_id)

    @app.get("/api/runs/{run_id}/queries", response_model=QueryPage)
    def queries(
        run_id: RunId,
        question_type: QueryType | None = None,
        verdict: Verdict | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    ) -> dict[str, Any]:
        """Page through a run's questions."""
        return catalog.queries(
            run_id, question_type=question_type, verdict=verdict, offset=offset, limit=limit
        )

    @app.get("/api/runs/{run_id}/queries/{qid}", response_model=QueryDetail)
    def query(run_id: RunId, qid: str) -> dict[str, Any]:
        """Return one question with the retrieved text, gold facts marked."""
        return catalog.query(run_id, qid)

    @app.get("/api/runs/{run_id}/failures")
    def failures(run_id: RunId) -> dict[str, Any]:
        """Return the distribution of failure causes, and the cause for each question."""
        return catalog.failures(run_id)

    @app.get("/api/compare")
    def compare(
        a: RunParam, b: RunParam, half: Literal["design", "held-out"] | None = None
    ) -> dict[str, Any]:
        """Compare run ``b`` with run ``a`` question by question (p-values uncorrected)."""
        return catalog.compare(a, b, half)

    @app.get("/api/pareto")
    def pareto() -> dict[str, Any]:
        """Return the newest cost and accuracy table."""
        tables = catalog.artifacts("pareto")
        if not tables:
            raise HTTPException(404, "no Pareto table yet; run: uv run hoptrace pareto <config>")
        return tables[0]

    @app.get("/api/steps", response_model=StepProfiles)
    def steps() -> dict[str, Any]:
        """Return the newest profile of where each system's time and money go."""
        profiles = catalog.artifacts("steps")
        if not profiles:
            raise HTTPException(404, "no step profile yet; run: uv run hoptrace step-profile")
        return profiles[0]

    @app.get("/api/significance")
    def significance() -> list[dict[str, Any]]:
        """Return the newest Holm-corrected table of every declared family of tests."""
        newest: dict[str, dict[str, Any]] = {}
        for table in catalog.artifacts("holm"):
            newest.setdefault(table["family"], table)
        return list(newest.values())

    @app.get("/api/spend", response_model=Spend)
    def spend() -> dict[str, Any]:
        """Return spend by category from the cost ledger."""
        return _spend(settings)

    @app.get("/api/systems", response_model=list[SystemInfo])
    def systems() -> list[dict[str, Any]]:
        """List the systems that answer live questions and the runs that measured them."""
        return _systems(catalog.summaries())

    async def answerer(request: AskRequest) -> LiveAnswerer:
        return await live.answerer(replay=request.replay)

    @app.post("/api/ask", response_class=EventSourceResponse)
    async def ask(
        request: AskRequest, answerer: Annotated[LiveAnswerer, Depends(answerer)]
    ) -> AsyncIterator[ServerSentEvent]:
        """Answer a question live, or from recorded calls for $0, one event per step."""
        async for event in ask_events(request, answerer):
            yield event

    return app
