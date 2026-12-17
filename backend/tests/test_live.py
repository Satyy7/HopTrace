import asyncio
import json
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient

from app.api.app import create_app
from app.cli import main
from app.config import REPO_ROOT, Settings
from app.data.multihop import NULL_ANSWER
from app.data.splits import make_splits
from app.eval.config import load_config
from app.eval.routed import load_router
from app.gateway.client import UncachedCallError, _refusal
from app.gateway.recording import ModelCall
from app.gateway.tracing import Tracer
from app.live import (
    CONFIGS,
    ROUTER_FILE,
    SYSTEMS,
    LiveAnswerer,
    LiveSystems,
    LiveUnavailableError,
    RecordedQueries,
    SearchPath,
    Step,
    UnknownSystemError,
    load_corpus,
    recorded_queries,
)
from app.retrieval.qdrant import QdrantStore
from app.step_profile import summarize

OFF = Tracer(client=None, quota=None, project="test")
QWEN = 'embedder = "qwen3-embedding-8b"\noutlets = "quota"\n[retrieval.hybrid]\n'
AGENT = '[agent]\ndecompose_prompt = "decompose-v2"\n'
BODIES = {
    "rag-qwen3-odq-hybrid": QWEN + '[generation]\nprompt = "rag-v1"\ncontext_k = 2\n',
    "rag-agent-decompose-hybrid-lead8": QWEN
    + AGENT
    + '[generation]\nprompt = "rag-v1"\ncontext_k = 2\n',
    "rag-agent-decompose-hybrid-lead8-v4": QWEN
    + AGENT
    + '[generation]\nprompt = "rag-v4"\ncontext_k = 2\n',
    "rag-dense-bge": '[generation]\nprompt = "rag-v1"\ncontext_k = 2\n',
}


@pytest.fixture
def live(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant,
    hash_embedder,
    openrouter_api,
) -> tuple[Settings, Path, Callable[[str], QdrantStore]]:
    """Toy data, indexed for every offered system, behind fakes of both services."""
    data_dir = toy_raw.parents[1]
    settings = Settings(
        _env_file=None,
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )

    def store(url: str) -> QdrantStore:
        return QdrantStore(url, transport=httpx2.MockTransport(fake_qdrant))

    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    monkeypatch.setattr("app.eval.indexes.resolve_snapshot", lambda models, repo: Path("rev"))
    for module in ("app.cli", "app.live"):
        monkeypatch.setattr(f"{module}.LocalEmbedder", lambda models_dir: hash_embedder)
        monkeypatch.setattr(f"{module}.build_gateway", openrouter_api.gateway)
        monkeypatch.setattr(f"{module}.build_tracer", lambda settings: OFF)
        monkeypatch.setattr(f"{module}.QdrantStore", store)
    configs = tmp_path / "configs"
    monkeypatch.setattr("app.live.load_corpus", partial(load_corpus, configs_dir=configs))

    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    (configs / "routers").mkdir(parents=True)
    shutil.copy(CONFIGS / ROUTER_FILE, configs / ROUTER_FILE)
    for name, body in BODIES.items():
        head = f'name = "{name}"\nchunkset = "{chunkset}"\nretrieval_depth = 5\n'
        text = head + '[retrieval]\nkind = "dense"\n' + body
        (configs / f"{name}.toml").write_text(text, encoding="utf-8")
        assert main(["index", str(configs / f"{name}.toml")]) == 0
    return settings, configs, store


async def _collect(answerer: LiveAnswerer, question: str, system: str) -> list[Step]:
    return [step async for step in answerer.ask(question, system)]


def test_the_live_router_answers_exactly_like_the_evaluated_run(
    live, tmp_path: Path, capsys: pytest.CaptureFixture[str], openrouter_api
) -> None:
    _, configs, _ = live
    eval_dir = tmp_path / "runs" / "eval"
    router = load_router(configs / ROUTER_FILE)
    for name in router.routes.values():
        assert main(["eval", str(configs / f"{name}.toml"), "--split", "dev"]) == 0
    parts = [p.name for p in sorted(eval_dir.iterdir())]
    for run in parts:  # the composed run needs one cost basis and embedding cost
        path = eval_dir / run / "manifest.json"
        manifest = json.loads(path.read_text("utf-8")) | {"query_embeddings": None}
        path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["route", str(configs / ROUTER_FILE), "--runs", *parts]) == 0
    [routed] = [p for p in eval_dir.iterdir() if p.name.startswith(router.name)]
    sent = len(openrouter_api.sent)
    capsys.readouterr()

    assert main(["live-check", routed.name]) == 0
    assert "4 of 4 answered identically live" in capsys.readouterr().out
    assert len(openrouter_api.sent) == sent  # served from the cache

    # A row the live system does not reproduce is reported, not averaged away.
    results = routed / "results.jsonl"
    rows = [json.loads(line) for line in results.read_text("utf-8").splitlines()]
    rows[0]["answer"] = "Someone else"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert main(["live-check", routed.name]) == 1
    out = capsys.readouterr().out
    assert "3 of 4" in out and f"{rows[0]['qid']} differs in answer" in out
    assert len(list((tmp_path / "runs" / "live").glob("live-check-*.json"))) == 2

    path = routed / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["config"]["name"] = "closed-book"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["live-check", routed.name]) == 2
    assert "closed-book is not offered live" in capsys.readouterr().err


def test_ask_prints_each_step_and_replays_only_what_was_asked(
    live, capsys: pytest.CaptureFixture[str], openrouter_api
) -> None:
    question = "Did Wired change its view after the launch?"
    capsys.readouterr()
    assert main(["ask", question]) == 0
    out = capsys.readouterr().out
    steps = [line.split("]")[0][1:] for line in out.splitlines() if line.startswith("[")]
    assert steps == ["route", "decompose", "retrieve", "answer"]
    assert "shape: temporal" in out and "config: rag-agent-decompose-hybrid-lead8-v4" in out
    assert "queries: ['Wired on the first report'" in out and "   1. " in out
    assert "total $0.000006" in out  # two chat calls and the search embeddings

    # Replaying needs the dev questions' recorded embeddings, then sends nothing new.
    name = SYSTEMS["hybrid"]
    _, configs, _ = live
    assert main(["eval", str(configs / f"{name}.toml"), "--split", "dev"]) == 0
    sent = len(openrouter_api.sent)
    capsys.readouterr()
    assert main(["ask", question, "--replay"]) == 0
    assert "total $0.000006" in capsys.readouterr().out
    assert main(["ask", "Who was never asked about?", "--replay"]) == 2
    assert "not recorded; ask it without --replay" in capsys.readouterr().err
    assert len(openrouter_api.sent) == sent


def test_the_api_answers_live_then_replays_for_free(live, openrouter_api) -> None:
    settings, configs, _ = live
    name = SYSTEMS["hybrid"]  # records the dev questions' embeddings
    assert main(["eval", str(configs / f"{name}.toml"), "--split", "dev"]) == 0
    question = "Did Wired change its view after the launch?"

    def ask(client: TestClient, **body: Any) -> list[tuple[str, dict[str, Any]]]:
        response = client.post("/api/ask", json={"question": question} | body)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        blocks = [b.split("\n") for b in response.text.strip().split("\n\n")]
        return [(e.removeprefix("event: "), json.loads(d[len("data: ") :])) for e, d in blocks]

    with TestClient(create_app(settings), base_url="http://localhost") as client:
        events = ask(client)
        assert [e for e, _ in events] == ["route", "decompose", "retrieve", "answer", "done"]
        assert events[0][1]["data"]["shape"] == "temporal"
        assert events[2][1]["data"]["sources"][0]["rank"] == 1
        total = events[-1][1]
        assert total["cost_usd"] == pytest.approx(sum(d["cost_usd"] for _, d in events[:-1]))

        sent = len(openrouter_api.sent)
        replayed = ask(client, replay=True)
        assert replayed[3][1]["data"] == events[3][1]["data"]
        assert replayed[-1][1]["replay"] is True
        assert replayed[-1][1]["cost_usd"] == pytest.approx(total["cost_usd"])
        # An evaluated question asked live is served from the cache, and costs nothing.
        evaluated = {"question": "What colour is Delta's logo?", "system": "hybrid"}
        assert ask(client, **evaluated)[-1][1]["cost_usd"] == 0.0
        assert len(openrouter_api.sent) == sent
        name, error = ask(client, question="Who was never asked about?", replay=True)[-1]
        assert name == "error" and error["code"] == "not_recorded"


def test_a_failed_opening_is_reported_and_tried_again(live, monkeypatch, tmp_path: Path) -> None:
    settings, _, store = live
    down = QdrantStore("http://qdrant", transport=httpx2.MockTransport(_refuse_connection))

    async def scenario() -> None:
        async with LiveSystems(settings) as systems:
            monkeypatch.setattr("app.live.QdrantStore", lambda url: down)
            with pytest.raises(LiveUnavailableError, match="docker compose up -d"):
                await systems.corpus()
            monkeypatch.setattr("app.live.QdrantStore", store)
            corpora = await asyncio.gather(*(systems.corpus() for _ in range(3)))
            assert len({id(c) for c in corpora}) == 1  # opened once, then shared

    asyncio.run(scenario())


def _refuse_connection(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def test_every_system_answers_with_sources(live, openrouter_api) -> None:
    settings, configs, store = live

    async def scenario() -> dict[str, list[Step]]:
        async with store("http://qdrant") as qdrant, openrouter_api.gateway() as gateway:
            corpus = await load_corpus(settings, qdrant, configs_dir=configs)
            # The three Qwen3 systems search the same way, so they share one retriever.
            assert len({id(r) for r in corpus.retrievers.values()}) == 2
            answerer = LiveAnswerer(corpus, gateway, OFF)
            assert answerer.systems == ("router", "hybrid", "agent", "naive")
            with pytest.raises(UnknownSystemError, match="choose router, hybrid, agent, naive"):
                await _collect(answerer, "Who?", "oracle")
            return {s: await _collect(answerer, "Who hired?", s) for s in answerer.systems}

    answers = asyncio.run(scenario())
    assert [s.name for s in answers["router"]] == ["route", "retrieve", "answer"]
    assert answers["router"][0].data == {"shape": "lookup", "config": SYSTEMS["hybrid"]}
    assert [s.name for s in answers["agent"]] == ["decompose", "retrieve", "answer"]
    assert [s.name for s in answers["naive"]] == ["retrieve", "answer"]
    assert answers["naive"][0].cost_usd == 0.0  # embedded locally
    retrieve = answers["hybrid"][0].data
    assert [s["rank"] for s in retrieve["sources"]] == [1, 2]
    assert [s["chunk_id"] for s in retrieve["sources"]] == retrieve["ranking"][:2]
    assert set(retrieve["sources"][0]) >= {"source", "published_at", "title", "text"}
    assert all(s.latency_ms >= 0 for steps in answers.values() for s in steps)


def test_a_replayed_step_lists_the_calls_first_paid_for(live, openrouter_api) -> None:
    settings, configs, store = live
    question = "Did Wired change its view after the launch?"

    async def scenario(replay: bool) -> list[Step]:
        async with (
            store("http://qdrant") as qdrant,
            openrouter_api.gateway(replay=replay) as gateway,
        ):
            corpus = await load_corpus(settings, qdrant, configs_dir=configs)
            return await _collect(LiveAnswerer(corpus, gateway, OFF), question, "router")

    paid, replayed = asyncio.run(scenario(False)), asyncio.run(scenario(True))
    assert [(s.name, [c.kind for c in s.calls]) for s in paid] == [
        ("route", []),
        ("decompose", ["chat"]),
        ("retrieve", ["embedding"]),
        ("answer", ["chat"]),
    ]
    assert (paid[1].calls[0].prompt_tokens, paid[1].calls[0].completion_tokens) == (50, 10)
    for first, again in zip(paid, replayed, strict=True):
        assert first.cost_usd == pytest.approx(sum(c.cost_usd for c in first.calls))
        assert not any(c.cached for c in first.calls)
        assert [replace(c, cached=False) for c in again.calls] == list(first.calls)
        assert all(c.cached and c.latency_ms is not None for c in again.calls)


def test_a_recorded_embedding_has_a_price_but_no_time_of_its_own(live, openrouter_api) -> None:
    settings, configs, store = live
    vector = openrouter_api.vectors_for(["Who?"])[0]
    recorded = RecordedQueries({"Who?": vector}, cost_each=2e-9)

    async def scenario() -> list[Step]:
        async with store("http://qdrant") as qdrant, openrouter_api.gateway() as gateway:
            corpus = await load_corpus(settings, qdrant, configs_dir=configs)
            return await _collect(
                LiveAnswerer(corpus, gateway, OFF, recorded=recorded), "Who?", "hybrid"
            )

    [call] = asyncio.run(scenario())[0].calls
    assert (call.kind, call.cost_usd, call.latency_ms) == ("embedding", 2e-9, None)


@pytest.mark.parametrize("failing", [False, True])
def test_a_traced_question_reports_its_page(live, openrouter_api, failing: bool) -> None:
    settings, configs, store = live

    class Run:
        def get_url(self) -> str:
            if failing:
                raise ConnectionError("LangSmith is down")
            return "https://smith.example/r/1"

    class Traced:
        @contextmanager
        def root(self, *args: Any, **kwargs: Any) -> Iterator[Run]:
            yield Run()

    async def scenario() -> tuple[list[Step], list[str]]:
        pages: list[str] = []
        async with store("http://qdrant") as qdrant, openrouter_api.gateway() as gateway:
            corpus = await load_corpus(settings, qdrant, configs_dir=configs)
            answerer = LiveAnswerer(corpus, gateway, Traced())  # type: ignore[arg-type]
            steps = [s async for s in answerer.ask("Who?", "hybrid", pages.append)]
        return steps, pages

    steps, pages = asyncio.run(scenario())
    assert [s.name for s in steps] == ["retrieve", "answer"]  # answered either way
    assert pages == ([] if failing else ["https://smith.example/r/1"])


def test_step_profile_is_written_and_served(
    live, openrouter_api, capsys: pytest.CaptureFixture[str]
) -> None:
    settings, configs, _ = live
    router = load_router(configs / ROUTER_FILE)
    for name in {*SYSTEMS.values(), *router.routes.values()}:
        assert main(["eval", str(configs / f"{name}.toml"), "--split", "dev"]) == 0
    sent = len(openrouter_api.sent)
    assert main(["step-profile"]) == 0
    assert len(openrouter_api.sent) == sent  # replayed for free
    assert "replaying router" in capsys.readouterr().out

    with TestClient(create_app(settings), base_url="http://localhost") as client:
        served = client.get("/api/steps").json()
    assert served["split"] == "dev" and served["questions"] == 4
    systems = {s["system"]: s for s in served["systems"]}
    assert list(systems) == ["router", "hybrid", "agent", "naive"]
    agent, hybrid = systems["agent"], systems["hybrid"]
    assert [s["step"] for s in agent["steps"]] == ["decompose", "retrieve", "answer"]
    assert agent["total_ms"]["p50"] >= agent["model_ms"]["p50"] > 0
    assert agent["cost_per_1k_usd"] == pytest.approx(
        sum(s["cost_per_1k_usd"] for s in agent["steps"])
    )
    # The hybrid's questions were embedded in one batch: priced, but not timed.
    assert hybrid["steps"][0]["model_ms"] is None and hybrid["total_ms"] is None
    assert hybrid["steps"][0]["cost_per_1k_usd"] > 0
    assert hybrid["steps"][1]["model_ms"]["p50"] > 0


def test_a_profile_spreads_cost_over_all_questions_and_time_over_those_that_took_the_step() -> None:
    def call(ms: float, tokens: int) -> ModelCall:
        return ModelCall("chat", "m", None, tokens, 2, 1e-6, ms, cached=True)

    answer = Step("answer", {}, 1e-6, 5.0, (call(100.0, 10),))
    split = Step("decompose", {}, 1e-6, 1.0, (call(300.0, 30),))
    found = summarize([[answer], [split, answer]])
    assert [s["step"] for s in found["steps"]] == ["decompose", "answer"]
    first, second = found["steps"]
    assert (first["questions"], first["calls"], first["prompt_tokens"]) == (1, 1, 30)
    assert first["cost_per_1k_usd"] == pytest.approx(5e-4)
    assert second["cost_per_1k_usd"] == pytest.approx(1e-3)
    assert first["total_ms"] == {"p50": 301.0, "p95": 301.0}
    assert found["total_ms"] == {"p50": (105 + 406) / 2, "p95": 406.0}


def test_a_replay_gateway_refuses_unrecorded_dev_embeddings(live, openrouter_api) -> None:
    settings, _, _ = live

    async def scenario() -> None:
        async with openrouter_api.gateway(replay=True) as gateway:
            await recorded_queries(settings, gateway)

    with pytest.raises(UncachedCallError):
        asyncio.run(scenario())


class _Path:
    """Yields one step, then waits until it is cancelled."""

    def __init__(self) -> None:
        self.cancelled = False

    async def steps(self, question: str) -> Any:
        yield "answer", {"answer": NULL_ANSWER, "cost_usd": 0.0}
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def test_closing_the_stream_stops_the_work(live, openrouter_api) -> None:
    settings, configs, store = live
    path = _Path()

    async def scenario() -> Step:
        async with store("http://qdrant") as qdrant, openrouter_api.gateway() as gateway:
            corpus = await load_corpus(settings, qdrant, configs_dir=configs)
            answerer = LiveAnswerer(corpus, gateway, OFF)
            answerer._paths[SYSTEMS["hybrid"]] = path
            stream = answerer.ask("Who?", "hybrid")
            step = await anext(stream)
            await asyncio.sleep(0)  # let the producer move on to the slow part
            await stream.aclose()
            return step

    step = asyncio.run(scenario())
    assert step.data["abstained"] and path.cancelled


def test_a_refused_answer_is_an_abstention_with_its_reason() -> None:
    class Retriever:
        async def ranking(self, text: str, vector: Any) -> tuple[str, ...]:
            return ("d-1:000",)

    class Refusing:
        async def answer(self, question: str, ranking: Any) -> tuple[str, float]:
            raise _refusal("inappropriate content")

    async def embed(question: str) -> tuple[Any, float]:
        return None, 1e-7

    async def scenario() -> list[tuple[str, dict[str, Any]]]:
        path = SearchPath(embed, Retriever(), Refusing())  # type: ignore[arg-type]
        return [step async for step in path.steps("Who?")]

    (_, retrieved), (_, answered) = asyncio.run(scenario())
    assert retrieved["cost_usd"] == 1e-7
    assert answered["answer"] == NULL_ANSWER
    assert "inappropriate" in answered["answer_refused"]


def test_only_configs_that_retrieve_and_generate_can_go_live(live) -> None:
    settings, configs, store = live
    name = SYSTEMS["naive"]
    path = configs / f"{name}.toml"
    path.write_text(path.read_text("utf-8").split("[generation]")[0], encoding="utf-8")

    async def scenario() -> None:
        async with store("http://qdrant") as qdrant:
            await load_corpus(settings, qdrant, configs_dir=configs)

    with pytest.raises(ValueError, match="rag-dense-bge cannot answer live"):
        asyncio.run(scenario())


def test_offered_systems_are_committed_configs() -> None:
    for name in SYSTEMS.values():
        assert load_config(REPO_ROOT / "configs" / f"{name}.toml").generation is not None
    assert load_router(CONFIGS / ROUTER_FILE).name == "rag-routed"
