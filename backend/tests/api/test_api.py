import asyncio
import json
import shutil
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.app import create_app
from app.api.catalog import segments
from app.cli import main
from app.config import Settings
from app.data.chunking import Chunk
from app.data.chunkset import load_chunks
from app.data.multihop import Query
from app.data.splits import Split, make_splits
from app.eval.compare import compare_runs
from app.eval.config import OracleRetrieval, RunConfig
from app.eval.pipelines import QueryOutput
from app.eval.runner import load_run_inputs, run_eval
from app.gateway.budget import CAPS_USD, HARD_STOP_USD
from app.gateway.ledger import Ledger, LedgerEntry
from app.live import LIVE_DAILY_USD, LIVE_RUN_ID

RAG = "rag-judged-20260101T000000Z"
BASE = "base-20260101T000001Z"
SEARCH = "search-20260101T000002Z"
LOCKED = "locked-20260101T000003Z"


class _Fixed:
    """Retrieves every chunk in a fixed order and gives the same answer to everything."""

    def __init__(self, ranking: list[str], answer: str | None) -> None:
        self._ranking, self._answer = ranking, answer

    async def run(self, query: Query) -> QueryOutput:
        details = {"claims": [query.query]}
        return QueryOutput(tuple(self._ranking), self._answer, 0.001, details)


def _settings(root: Path) -> Settings:
    return Settings(
        _env_file=None,
        HOPTRACE_DATA_DIR=root / "data",
        HOPTRACE_RUNS_DIR=root / "runs",
        HOPTRACE_MODELS_DIR=root,
        HOPTRACE_ALLOW_TEST_SPLIT=True,  # the API must refuse the test split regardless
        OPENROUTER_API_KEY="sk-secret",
    )


@pytest.fixture(scope="module")
def stored(toy_root: Path) -> Path:
    """Toy data with four stored runs, one of them on the test split (built once)."""
    root = toy_root
    settings = _settings(root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.cli.get_settings", lambda: settings)
        patch.setattr("app.cli.tokenizer_file", lambda models_dir: root / "tokenizer.json")
        patch.setattr("app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0))
        assert main(["data", "chunk"]) == 0
        assert main(["data", "split"]) == 0
    [set_dir] = (root / "data" / "processed").iterdir()
    chunk_ids = [c.chunk_id for c in load_chunks(set_dir)]
    inputs, _ = load_run_inputs(root / "data", set_dir.name, Split.DEV, allow_test=False)
    judged = {"judged_from": "rag-1", "cost_basis": "replay", "generation": {"context_k": 1}}
    for run_id, answer, extra in (
        (RAG, "Alpha", judged),
        (BASE, "Yes", {"generation": {"context_k": 1}}),
        (SEARCH, None, {}),
        (LOCKED, "Yes", {"split": "test"}),
    ):
        config = RunConfig(
            name=run_id[:-17], chunkset=set_dir.name, retrieval=OracleRetrieval(kind="oracle")
        )
        run_dir = root / "runs" / "eval" / run_id
        run_dir.mkdir(parents=True)
        pipeline = _Fixed(chunk_ids, answer)
        asyncio.run(run_eval(config, Path("c.toml"), inputs, pipeline, run_dir, 2, extra))
    return root


@pytest.fixture
def settings(stored: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A private copy of the stored runs, with Qdrant down."""
    shutil.copytree(stored, tmp_path / "copy")
    monkeypatch.setattr("app.checks.probe_qdrant", lambda url: ("FAIL", "Qdrant down"))
    return _settings(tmp_path / "copy")


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings), base_url="http://127.0.0.1:8000")


def _get(client: TestClient, path: str, **params: Any) -> Any:
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _artifact(settings: Settings, kind: str, run_id: str, timestamp: str, **payload: Any) -> None:
    folder = settings.runs_dir / kind
    folder.mkdir(parents=True, exist_ok=True)
    body = {"run_id": run_id, "timestamp": timestamp, **payload}
    (folder / f"{run_id}.json").write_text(json.dumps(body), encoding="utf-8")


def test_health_reports_failures_but_never_a_key(client: TestClient) -> None:
    body = _get(client, "/api/health")
    assert body["status"] == "degraded"
    assert {"status": "FAIL", "message": "Qdrant down"} in body["checks"]
    assert {"status": "OK", "message": "OPENROUTER_API_KEY set"} in body["checks"]
    assert "sk-secret" not in json.dumps(body)


def test_runs_lists_one_split_and_run_shows_every_metric(client: TestClient) -> None:
    runs = _get(client, "/api/runs")
    assert {r["run_id"] for r in runs} == {RAG, BASE, SEARCH}
    assert _get(client, "/api/runs", split="smoke") == []
    detail = _get(client, f"/api/runs/{RAG}")
    assert detail["summary"] in runs
    assert detail["manifest"]["run_id"] == RAG
    assert detail["metrics"]["answers"]["by_type"].keys() >= {"inference_query", "null_query"}
    # Replayed runs read their answers from the cache, so their timings are not latencies.
    assert detail["metrics"]["latency_ms"] is None
    assert _get(client, f"/api/runs/{BASE}")["metrics"]["latency_ms"]["p50"] >= 0


def test_a_new_run_shows_up_without_a_restart(client: TestClient, settings: Settings) -> None:
    assert len(_get(client, "/api/runs")) == 3
    source = settings.runs_dir / "eval" / BASE
    copy = source.with_name("later-20260102T000000Z")
    copy.mkdir()
    manifest = json.loads((source / "manifest.json").read_text("utf-8")) | {"run_id": copy.name}
    (copy / "results.jsonl").write_bytes((source / "results.jsonl").read_bytes())
    (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert copy.name in {r["run_id"] for r in _get(client, "/api/runs")}


def test_queries_are_paged_and_filtered(client: TestClient) -> None:
    path = f"/api/runs/{RAG}/queries"
    page = _get(client, path, offset=1, limit=2)
    assert (page["total"], page["offset"], len(page["items"])) == (4, 1, 2)
    everything = _get(client, path)["items"]
    assert page["items"] == everything[1:3]
    found = _get(client, path, question_type="inference_query", verdict="correct")
    assert [(q["answer"], q["gold_answer"]) for q in found["items"]] == [("Alpha", "Alpha")]
    assert found["items"][0]["latency_ms"] is None
    assert _get(client, path, question_type="inference_query", verdict="wrong")["total"] == 0


def test_a_query_marks_gold_facts_in_the_retrieved_text(client: TestClient) -> None:
    path = f"/api/runs/{RAG}/queries"
    [row] = _get(client, path, question_type="inference_query")["items"]
    body = _get(client, f"{path}/{row['qid']}")
    assert body["query"] == row and body["run_id"] == RAG
    assert [(f["text"], f["source"], f["rank"]) for f in body["facts"]] == [
        ("Alpha reported record profits.", "Source 1", 1),
        ("Alpha hired a new CEO.", "Source 2", 2),
    ]
    first, second = body["chunks"]
    assert (first["in_prompt"], second["in_prompt"]) == (True, False)  # context_k is 1
    assert (first["gold_facts"], second["gold_facts"]) == ([0], [1])
    marked = [s["text"] for s in second["segments"] if s["facts"] == [1]]
    assert marked == ["Alpha hired a new CEO."]
    assert body["details"] == {"claims": [row["question"]]}


def test_segments_keep_the_text_and_handle_overlaps_and_chunk_edges() -> None:
    body = "aa BEGIN mid END zz"
    chunk = Chunk("d:000", "d", 0, 5, 16, 1, body[5:16])
    parts = segments(chunk, body, {0: "BEGIN mid", 1: "mid END", 2: "absent"})
    assert "".join(p["text"] for p in parts) == chunk.text
    assert [(p["text"], p["facts"]) for p in parts] == [
        ("GIN ", [0]),
        ("mid", [0, 1]),
        (" END", [1]),
    ]
    assert segments(chunk, body, {}) == [{"text": chunk.text, "facts": []}]


def test_failures_and_compare_return_the_analysis(client: TestClient, settings: Settings) -> None:
    failures = _get(client, f"/api/runs/{BASE}/failures")
    assert failures["eval_run_id"] == BASE and len(failures["diagnoses"]) == 4
    dirs = [settings.runs_dir / "eval" / run for run in (BASE, RAG)]
    assert _get(client, "/api/compare", a=BASE, b=RAG) == json.loads(
        json.dumps(compare_runs(*dirs))
    )
    halves = [_get(client, "/api/compare", a=BASE, b=RAG, half="held-out")["queries"]]
    assert halves == [4]  # one question per type: the design half is empty
    response = client.get("/api/compare", params={"a": BASE, "b": RAG, "half": "design"})
    assert response.status_code == 422 and "no queries in the design half" in response.text


@pytest.mark.parametrize(
    ("path", "status", "message"),
    [
        ("/api/runs?split=test", 403, "not served"),
        (f"/api/runs/{LOCKED}", 403, "not served"),
        (f"/api/runs/{LOCKED}/queries", 403, "not served"),
        (f"/api/runs/{LOCKED}/queries/q-0", 403, "not served"),
        (f"/api/runs/{LOCKED}/failures", 403, "not served"),
        (f"/api/compare?a={RAG}&b={LOCKED}", 403, "not served"),
        ("/api/runs/gone-20260101T000000Z", 404, "no eval run"),
        (f"/api/runs/{RAG}/queries/q-0", 404, "no question q-0"),
        ("/api/pareto", 404, "hoptrace pareto"),
        ("/api/steps", 404, "hoptrace step-profile"),
        ("/api/runs/..%5C..%5Cdata", 422, "pattern"),
        ("/api/compare?a=../x&b=y", 422, "pattern"),
        (f"/api/runs/{RAG}/queries?limit=201", 422, "200"),
        (f"/api/runs/{SEARCH}/failures", 422, "diagnose a run that retrieves"),
    ],
)
def test_refusals_say_why(client: TestClient, path: str, status: int, message: str) -> None:
    response = client.get(path)
    assert response.status_code == status and message in response.text


def test_only_requests_to_this_machine_are_answered(client: TestClient) -> None:
    response = client.get("/api/spend", headers={"Host": "rebound.example"})
    assert response.status_code == 400


def test_newest_tables_are_served_without_any_on_the_test_split(
    client: TestClient, settings: Settings
) -> None:
    assert _get(client, "/api/significance") == []
    _artifact(settings, "pareto", "p-1", "2026-01-01", split="dev")
    _artifact(settings, "pareto", "p-2", "2026-01-02", split="dev")
    _artifact(settings, "pareto", "p-3", "2026-01-03", split="test")
    assert _get(client, "/api/pareto")["run_id"] == "p-2"
    dev, test = [{"split": "dev"}], [{"split": "dev"}, {"split": "test"}]
    _artifact(settings, "holm", "h-1", "2026-01-01", family="one", tests=dev)
    _artifact(settings, "holm", "h-2", "2026-01-02", family="one", tests=dev)
    _artifact(settings, "holm", "h-3", "2026-01-01", family="two", tests=dev)
    _artifact(settings, "holm", "h-4", "2026-01-04", family="two", tests=test)
    assert [t["run_id"] for t in _get(client, "/api/significance")] == ["h-2", "h-3"]


def test_spend_comes_from_the_ledger(client: TestClient, settings: Settings) -> None:
    ledger = Ledger(settings.data_dir / "gateway" / "ledger.sqlite")
    ledger.record(LedgerEntry("judge", "chat", "m", "h", 0.25, "reported", False))
    live = LedgerEntry("judge", "chat", "m", "h", 0.01, "reported", False, run_id=LIVE_RUN_ID)
    ledger.record(live)
    ledger.close()
    body = _get(client, "/api/spend")
    assert (body["total_usd"], body["hard_stop_usd"]) == (0.26, HARD_STOP_USD)
    assert (body["live_today_usd"], body["live_daily_limit_usd"]) == (0.01, LIVE_DAILY_USD)
    assert {c["category"]: c["cap_usd"] for c in body["categories"]} == {
        str(category): cap for category, cap in CAPS_USD.items()
    }
    assert [c["category"] for c in body["categories"] if c["spent_usd"]] == ["judge"]


def test_systems_name_the_run_that_measured_them(client: TestClient, settings: Settings) -> None:
    systems = _get(client, "/api/systems")
    assert [s["name"] for s in systems] == ["router", "hybrid", "agent", "naive"]
    assert set(systems[0]["routes"]) == {"lookup", "comparison", "temporal"}
    assert all(s["evaluated_run"] is None and s["description"] for s in systems)
    manifest = settings.runs_dir / "eval" / RAG / "manifest.json"
    payload = json.loads(manifest.read_text("utf-8"))
    payload["config"]["name"] = "rag-dense-bge-judged"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    fresh = TestClient(create_app(settings), base_url="http://localhost")
    assert _get(fresh, "/api/systems")[-1]["evaluated_run"] == RAG


def test_serve_listens_on_this_machine_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.uvicorn.run", lambda app, **options: calls.append(options))
    assert main(["serve", "--port", "8123"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8123}]
