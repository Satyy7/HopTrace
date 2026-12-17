import json
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from app.api.app import create_app
from app.api.ask import MAX_QUESTION
from app.config import Settings
from app.gateway.budget import Category, CategoryCapError, DailyLimitError
from app.gateway.client import OutOfCreditsError, UncachedCallError
from app.gateway.recording import ModelCall
from app.live import LiveUnavailableError, Step
from app.retrieval.qdrant import QdrantError

CALL = ModelCall("chat", "m", "P", 50, 10, 3e-6, 700.0, cached=True)
ROUTE = Step("route", {"shape": "lookup", "config": "c"}, 0.0, 1.0, (CALL,))


class _Live:
    """Stands in for ``LiveSystems``: streams one step, then raises ``error`` if set."""

    def __init__(self, settings: Settings) -> None:
        self.asked: list[tuple[str, str, bool]] = []
        self.error: Exception | None = None
        self.trace_url: str | None = None
        self.unavailable: Exception | None = None

    async def __aenter__(self) -> "_Live":
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    async def corpus(self) -> None:
        if self.unavailable:
            raise self.unavailable

    async def answerer(self, *, replay: bool) -> Any:
        await self.corpus()
        live = self

        class Answerer:
            async def ask(
                self, question: str, system: str, on_trace: Callable[[str], None]
            ) -> AsyncIterator[Step]:
                live.asked.append((question, system, replay))
                yield ROUTE
                if live.error:
                    raise live.error
                if live.trace_url:
                    on_trace(live.trace_url)

        return Answerer()


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[TestClient, _Live]]:
    settings = Settings(_env_file=None, HOPTRACE_DATA_DIR=tmp_path, HOPTRACE_RUNS_DIR=tmp_path)
    systems = _Live(settings)
    monkeypatch.setattr("app.api.app.LiveSystems", lambda settings: systems)
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8000") as client:
        yield client, systems


def _events(text: str) -> list[tuple[str, Any]]:
    blocks = [block.split("\n") for block in text.strip().split("\n\n")]
    return [(e.removeprefix("event: "), json.loads(d.removeprefix("data: "))) for e, d in blocks]


def test_steps_are_followed_by_the_totals(live: tuple[TestClient, _Live]) -> None:
    client, systems = live
    response = client.post("/api/ask", json={"question": "  Who?  "})
    step, done = _events(response.text)
    calls = [
        {"kind": "chat", "model": "m", "provider": "P", "prompt_tokens": 50}
        | {"completion_tokens": 10, "cost_usd": 3e-6, "latency_ms": 700.0, "cached": True}
    ]
    expected = {"data": ROUTE.data, "cost_usd": 0.0, "latency_ms": 1.0, "calls": calls}
    assert step == ("route", expected)
    assert done[0] == "done" and done[1]["cost_usd"] == 0.0 and done[1]["replay"] is False
    assert done[1]["trace_url"] is None
    assert systems.asked == [("Who?", "router", False)]

    systems.trace_url = "https://smith.example/r/1"
    _, done = _events(client.post("/api/ask", json={"question": "Who?"}).text)
    assert done[1]["trace_url"] == "https://smith.example/r/1"


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (UncachedCallError(Category.GENERATION, "chat", {"model": "m"}), "not_recorded", "live"),
        (DailyLimitError("live: $0.1 spent"), "daily_limit", "recorded questions stay free"),
        (CategoryCapError("over its cap"), "budget", "over its cap"),
        (OutOfCreditsError("no credits"), "budget", "no credits"),
        (QdrantError("Qdrant unreachable"), "upstream", "Qdrant unreachable"),
        (APIConnectionError(request=httpx2.Request("POST", "http://x")), "upstream", "onnection"),
        (KeyError("secret detail"), "internal", "see the server log"),
    ],
)
def test_a_failure_after_the_first_step_is_the_last_event(
    live: tuple[TestClient, _Live], error: Exception, code: str, message: str
) -> None:
    client, systems = live
    systems.error = error
    events = _events(client.post("/api/ask", json={"question": "Who?"}).text)
    assert [name for name, _ in events] == ["route", "error"]
    assert events[-1][1]["code"] == code and message in events[-1][1]["message"]
    assert "secret detail" not in json.dumps(events)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "x" * (MAX_QUESTION + 1)},
        {"question": "Who?", "system": "oracle"},
        {"question": "Who?", "replai": True},  # a typo must not turn into a paid call
    ],
)
def test_bad_requests_are_refused_before_anything_runs(
    live: tuple[TestClient, _Live], body: dict[str, Any]
) -> None:
    client, systems = live
    assert client.post("/api/ask", json=body).status_code == 422
    assert systems.asked == []


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", None])
def test_another_site_cannot_ask(live: tuple[TestClient, _Live], content_type: str | None) -> None:
    """A browser sends these types across sites without asking; JSON needs permission first."""
    client, systems = live
    headers = {"Origin": "https://evil.example"}
    headers |= {"Content-Type": content_type} if content_type else {}
    response = client.post("/api/ask", content=b'{"question": "Who?"}', headers=headers)
    assert response.status_code == 422 and systems.asked == []
    preflight = client.options(
        "/api/ask", headers=headers | {"Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in preflight.headers


def test_unavailable_live_systems_leave_the_rest_working(live: tuple[TestClient, _Live]) -> None:
    client, systems = live
    systems.unavailable = LiveUnavailableError("run: docker compose up -d")
    response = client.post("/api/ask", json={"question": "Who?"})
    assert response.status_code == 503 and "docker compose" in response.json()["detail"]
    assert client.get("/api/runs").json() == []


def test_a_server_without_qdrant_still_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None, HOPTRACE_DATA_DIR=tmp_path, HOPTRACE_RUNS_DIR=tmp_path)
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        assert client.get("/api/runs").status_code == 200
        response = client.post("/api/ask", json={"question": "Who?"})
    assert response.status_code == 503 and "OPENROUTER_API_KEY is not set" in response.text
