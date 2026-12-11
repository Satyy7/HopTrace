import json
import sqlite3
from functools import partial
from pathlib import Path

import httpx2
import pytest
from openai import AsyncOpenAI

from app.checks import run_checks
from app.cli import _diff_line, main
from app.config import REPO_ROOT, Settings
from app.data.multihop import load_dataset
from app.data.splits import make_splits
from app.gateway.budget import BudgetGuard
from app.gateway.cache import ResponseCache
from app.gateway.client import Gateway
from app.gateway.ledger import Ledger
from app.gateway.models import GENERATOR
from app.gateway.pricing import Price, PriceSnapshot
from app.gateway.tracing import Tracer
from app.generation.prompts import CLOSED_BOOK_V1
from app.local_models import LOCAL_EMBEDDER, LOCAL_RERANKER
from app.retrieval.qdrant import QdrantStore


@pytest.fixture(autouse=True)
def _stub_qdrant(monkeypatch: pytest.MonkeyPatch) -> None:
    # The probe itself is tested in test_qdrant_probe.py; here we never touch a real server.
    monkeypatch.setattr("app.checks.probe_qdrant", lambda url: ("OK", f"Qdrant stub at {url}"))


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    for repo_id in (LOCAL_EMBEDDER, LOCAL_RERANKER):
        model_root = tmp_path / f"models--{repo_id.replace('/', '--')}"
        (model_root / "refs").mkdir(parents=True)
        (model_root / "refs" / "main").write_text("deadbeef", encoding="utf-8")
        (model_root / "snapshots" / "deadbeef").mkdir(parents=True)
    return tmp_path


def _settings(**values: object) -> Settings:
    # _env_file=None isolates tests from the developer's real .env file.
    return Settings(_env_file=None, **values)


def test_checks_pass_with_models_and_keys(models_dir: Path) -> None:
    settings = _settings(
        HOPTRACE_MODELS_DIR=models_dir,
        OPENROUTER_API_KEY="sk-test",
        LANGSMITH_API_KEY="ls-test",
    )
    statuses = [status for status, _ in run_checks(settings)]
    assert statuses == ["OK"] * 6


def test_missing_keys_warn_but_do_not_fail(models_dir: Path) -> None:
    checks = run_checks(_settings(HOPTRACE_MODELS_DIR=models_dir))
    assert ("WARN", "OPENROUTER_API_KEY not set") in checks
    assert ("WARN", "LANGSMITH_API_KEY not set") in checks
    assert not any(status == "FAIL" for status, _ in checks)


def test_missing_models_dir_fails() -> None:
    checks = run_checks(_settings())
    assert ("FAIL", "HOPTRACE_MODELS_DIR is not set") in checks


def test_models_dir_without_models_fails(tmp_path: Path) -> None:
    checks = run_checks(_settings(HOPTRACE_MODELS_DIR=tmp_path))
    failures = [message for status, message in checks if status == "FAIL"]
    assert len(failures) == 2
    assert all("no refs/main" in message for message in failures)


def test_secret_values_never_printed(
    models_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(HOPTRACE_MODELS_DIR=models_dir, OPENROUTER_API_KEY="sk-SECRET-VALUE")
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    assert main(["doctor"]) == 0
    assert "sk-SECRET-VALUE" not in capsys.readouterr().out


def test_spend_reports_every_category(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_DATA_DIR=tmp_path))
    assert main(["spend"]) == 0
    out = capsys.readouterr().out
    assert "generation  $0.000000 / $3.00" in out
    assert "/ $9.50 hard stop" in out


def test_prices_saves_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = PriceSnapshot("2026-12-06T00:00:00+00:00", {"m/x": Price(1e-8, 2e-8, 0.0, "p")})
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_DATA_DIR=tmp_path))
    monkeypatch.setattr("app.cli.fetch_snapshot", lambda *args: snapshot)
    assert main(["prices"]) == 0
    assert PriceSnapshot.load_latest(tmp_path / "gateway" / "prices") == snapshot
    assert "m/x" in capsys.readouterr().out


class _FakeLocal:
    def __init__(self, models_dir: Path, threads: int | None = None) -> None:
        self.snapshot = models_dir / "snap"

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def token_counts(self, texts: list[str]) -> list[int]:
        return [len(t.split()) for t in texts]

    def score(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
        return [0.0] * len(documents)


def test_bench_local_writes_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(HOPTRACE_MODELS_DIR=tmp_path, HOPTRACE_RUNS_DIR=tmp_path / "runs")
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.LocalEmbedder", _FakeLocal)
    monkeypatch.setattr("app.cli.LocalReranker", _FakeLocal)
    assert main(["bench-local", "--chunks", "4", "--pairs", "2", "--repeats", "1"]) == 0
    out = capsys.readouterr().out
    assert "chunks | rerank" in out
    assert len(list((tmp_path / "runs" / "bench").glob("bench-local-*.json"))) == 1


def test_bench_local_requires_models_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings())
    assert main(["bench-local"]) == 1


def test_smoke_prints_report_and_closes_tracer(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    class FakeTracer:
        def close(self) -> None:
            closed.append(True)

    class FakeGateway:
        async def __aenter__(self) -> "FakeGateway":
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def fake_run_smoke(gateway: object, tracer: object, *, send: bool) -> list[str]:
        return [f"send={send}"]

    monkeypatch.setattr("app.cli.get_settings", lambda: _settings())
    monkeypatch.setattr("app.cli.build_tracer", lambda settings: FakeTracer())
    monkeypatch.setattr("app.cli.build_gateway", lambda settings, run_id: FakeGateway())
    monkeypatch.setattr("app.cli.run_smoke", fake_run_smoke)
    assert main(["smoke"]) == 0
    assert capsys.readouterr().out.strip() == "send=False"
    assert closed == [True]


def test_doctor_exit_code_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings())
    assert main(["doctor"]) == 1


def test_data_validate_writes_artifact_and_samples(
    toy_raw: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(HOPTRACE_DATA_DIR=data_dir, HOPTRACE_RUNS_DIR=data_dir / "runs")
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    # The toy dataset is not the full 609/2,556, so validation reports the counts and exits 1.
    assert main(["data", "validate"]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] expected 609 articles, found 2" in out
    assert "[null_query]" in out and "fact: Alpha reported record profits." in out
    [artifact] = (data_dir / "runs" / "data").glob("data-validate-*.json")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["source"]["license"] == "ODC-BY"
    assert set(payload["source"]["sha256"]) == {"corpus.json", "MultiHopRAG.json"}
    assert payload["stats"]["queries"]["total"] == 4
    assert len(payload["samples"]) == 4 and all(
        s["qid"].startswith("q-") for s in payload["samples"]
    )


def test_data_download_prints_each_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_DATA_DIR=tmp_path))
    monkeypatch.setattr("app.cli.download.fetch", lambda client, raw_dir: [f"to {raw_dir.name}"])
    assert main(["data", "download"]) == 0
    assert capsys.readouterr().out.strip() == "to multihop-rag"


def test_data_chunk_builds_once_and_writes_artifacts(
    toy_raw: Path,
    word_tokenizer_file: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=data_dir / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    assert main(["data", "chunk"]) == 0
    assert " built at " in capsys.readouterr().out
    assert main(["data", "chunk"]) == 0
    assert "already present" in capsys.readouterr().out
    # Two runs in one second give "...Z.json" and "...Z-2.json", which do not sort in run
    # order, so check the set of outcomes rather than the file order.
    payloads = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (data_dir / "runs" / "data").glob("data-chunk-*.json")
    ]
    assert sorted(p["built"] for p in payloads) == [False, True]
    assert all(p["summary"]["facts"] == 7 for p in payloads)
    assert len({p["chunkset_id"] for p in payloads}) == 1
    # Another chunk size is another chunk set; the default one is left as it was.
    assert main(["data", "chunk", "--max-tokens", "32"]) == 0
    assert " built at " in capsys.readouterr().out
    assert len(list((data_dir / "processed").iterdir())) == 2
    with pytest.raises(SystemExit):
        main(["data", "chunk", "--max-tokens", "8"])


def test_data_chunk_requires_models_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings())
    assert main(["data", "chunk"]) == 1


def test_data_split_writes_then_verifies(
    toy_raw: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(HOPTRACE_DATA_DIR=data_dir, HOPTRACE_RUNS_DIR=data_dir / "runs")
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    # The toy dataset has 4 queries, too few for the real 30-query smoke subset.
    monkeypatch.setattr("app.cli.make_splits", partial(make_splits, smoke_size=1))
    assert main(["data", "split"]) == 0
    assert "written" in capsys.readouterr().out
    assert main(["data", "split"]) == 0
    out = capsys.readouterr().out
    assert "verified" in out and "written" not in out
    assert sorted(p.name for p in (data_dir / "splits").glob("*.sha256")) == [
        "dev.txt.sha256",
        "pilot.txt.sha256",
        "smoke.txt.sha256",
        "test.txt.sha256",
    ]
    [first, _] = sorted((data_dir / "runs" / "data").glob("data-split-*.json"))
    assert json.loads(first.read_text(encoding="utf-8"))["sizes"]["smoke"] == 1


def test_data_split_rejects_a_reload_mismatch(
    toy_raw: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = toy_raw.parents[1]
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_DATA_DIR=data_dir))
    monkeypatch.setattr("app.cli.make_splits", partial(make_splits, smoke_size=1))
    monkeypatch.setattr("app.cli.load_split", lambda split, splits_dir: ["q-other"])
    assert main(["data", "split"]) == 2
    assert "reloaded split differs" in capsys.readouterr().err


def test_eval_end_to_end_on_toy_data(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    config = tmp_path / "oracle.toml"
    config.write_text(
        f'name = "oracle"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "oracle"\n',
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["eval", str(config), "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "oracle on dev: 4 queries, 0 errors" in out
    assert "doc_complete@10 1.000" in out
    [run_dir] = (tmp_path / "runs" / "eval").iterdir()
    assert json.loads((run_dir / "manifest.json").read_text("utf-8"))["chunkset"] == chunkset

    # The test split stays locked; the error is one line, not a traceback.
    assert main(["eval", str(config), "--split", "test"]) == 2
    assert "HOPTRACE_ALLOW_TEST_SPLIT=1" in capsys.readouterr().err

    # Keyword retrieval runs in process: no vector store, no gateway.
    bm25 = tmp_path / "bm25.toml"
    bm25.write_text(
        f'name = "bm25"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "bm25"\n', encoding="utf-8"
    )
    assert main(["eval", str(bm25), "--dry-run"]) == 0
    assert "pre-flight: no paid calls" in capsys.readouterr().out
    assert main(["eval", str(bm25), "--split", "dev"]) == 0
    assert "bm25 on dev: 4 queries, 0 errors" in capsys.readouterr().out

    # Raw data that no longer matches the chunk set is refused.
    corpus = toy_raw / "corpus.json"
    corpus.write_text(corpus.read_text("utf-8") + " ", encoding="utf-8")
    assert main(["eval", str(config), "--split", "dev"]) == 2
    assert "raw dataset differs" in capsys.readouterr().err


def _chat_reply(request: httpx2.Request, sent: list[dict]) -> httpx2.Response:
    sent.append(json.loads(request.content))
    return httpx2.Response(
        200,
        json={
            "id": f"gen-{len(sent)}",
            "object": "chat.completion",
            "created": 1,
            "model": GENERATOR.model,
            "provider": "Alibaba",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": " Yes\n"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 1, "cost": 1e-6},
        },
    )


def test_closed_book_eval_preflights_then_runs_through_the_gateway(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    config = tmp_path / "closed-book.toml"
    config.write_text(
        f'name = "closed-book"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "none"\n'
        '[generation]\nprompt = "closed-book-v1"\n',
        encoding="utf-8",
    )

    sent: list[dict] = []
    price = {"completion": 1.3e-7}

    def gateway(settings: Settings, run_id: str | None = None, replay: bool = False) -> Gateway:
        client = AsyncOpenAI(
            api_key="test",
            base_url="https://openrouter.test/api/v1",
            http_client=httpx2.AsyncClient(
                transport=httpx2.MockTransport(partial(_chat_reply, sent=sent))
            ),
        )
        prices = PriceSnapshot("t", {GENERATOR.model: Price(3e-8, price["completion"], 0, "x")})
        return Gateway(
            client=client,
            cache=ResponseCache(tmp_path / "cache.sqlite"),
            ledger=Ledger(tmp_path / "ledger.sqlite"),
            guard=BudgetGuard(),
            prices=prices,
            replay=replay,
        )

    monkeypatch.setattr("app.cli.build_gateway", gateway)
    monkeypatch.setattr(
        "app.cli.build_tracer", lambda settings: Tracer(client=None, quota=None, project="t")
    )
    eval_args = ["eval", str(config), "--split", "dev"]
    capsys.readouterr()

    # Dry run: estimate only, nothing sent, no run folder.
    assert main([*eval_args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (generation, upper bound: full max_tokens output): 4 calls, 0 cached" in out
    assert "dry run: nothing sent" in out
    assert sent == [] and not (tmp_path / "runs" / "eval").exists()

    # An estimate above $0.25 is refused unless approved, before anything is sent.
    price["completion"] = 1e-3
    assert main(eval_args) == 2
    assert "--approve-usd" in capsys.readouterr().err
    assert sent == [] and not (tmp_path / "runs" / "eval").exists()
    price["completion"] = 1.3e-7

    # A replay needs every call cached: refused before a run folder exists.
    assert main([*eval_args, "--replay"]) == 2
    assert "--replay re-runs only a fully cached" in capsys.readouterr().err
    assert sent == [] and not (tmp_path / "runs" / "eval").exists()

    assert main(eval_args) == 0
    out = capsys.readouterr().out
    assert len(sent) == 4
    assert "closed-book on dev: 4 queries, 0 errors" in out
    assert "answer accuracy" in out and "cost $0.000004" in out
    [run_dir] = (tmp_path / "runs" / "eval").iterdir()
    generation = json.loads((run_dir / "manifest.json").read_text("utf-8"))["generation"]
    assert generation["model"] == GENERATOR.model
    assert generation["prompt_sha256"] == CLOSED_BOOK_V1.sha256()
    assert generation["preflight"]["calls"] == 4
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text("utf-8").splitlines()]
    assert {r["answer"] for r in rows} == {"Yes"}
    con = sqlite3.connect(tmp_path / "ledger.sqlite")
    assert con.execute("SELECT DISTINCT run_id FROM calls").fetchall() == [(run_dir.name,)]
    con.close()

    # A rerun is served from the cache: free, and the pre-flight says so.
    assert main([*eval_args, "--dry-run"]) == 0
    assert "4 calls, 4 cached, estimate $0.0000" in capsys.readouterr().out

    # A replay sends nothing and pays nothing, but each row states its full price.
    assert main([*eval_args, "--replay"]) == 0
    capsys.readouterr()
    [replay_dir] = [d for d in (tmp_path / "runs" / "eval").iterdir() if d != run_dir]
    replayed = [
        json.loads(x) for x in (replay_dir / "results.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(sent) == 4 and [r["cost_usd"] for r in replayed] == [r["cost_usd"] for r in rows]
    assert all(r["cost_usd"] > 0 for r in replayed)
    manifest = json.loads((replay_dir / "manifest.json").read_text("utf-8"))
    assert manifest["cost_basis"].startswith("replay: full price")
    con = sqlite3.connect(tmp_path / "ledger.sqlite")
    paid = con.execute("SELECT SUM(cost_usd) FROM calls WHERE run_id = ?", (replay_dir.name,))
    assert paid.fetchone() == (0.0,)
    con.close()

    # Closed-book runs have no context to diagnose.
    assert main(["failures", run_dir.name]) == 2
    assert "does not put retrieved chunks in a prompt" in capsys.readouterr().err

    # A RAG run (oracle retrieval, so every fact is shown) is diagnosed per query.
    rag = tmp_path / "oracle-rag.toml"
    rag.write_text(
        f'name = "oracle-rag"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "oracle"\n'
        '[generation]\nprompt = "rag-v1"\ncontext_k = 5\n',
        encoding="utf-8",
    )
    assert main(["eval", str(rag), "--split", "dev"]) == 0
    [rag_dir] = (tmp_path / "runs" / "eval").glob("oracle-rag-*")
    assert "[1] " in sent[-1]["messages"][1]["content"]  # excerpts reached the prompt
    capsys.readouterr()
    assert main(["failures", rag_dir.name]) == 0
    out = capsys.readouterr().out
    assert f"{rag_dir.name}: " in out and "queries" in out and "evidence = facts in top 5" in out
    [artifact] = (tmp_path / "runs" / "failures").glob("failures-*.json")
    payload = json.loads(artifact.read_text("utf-8"))
    assert payload["eval_run_id"] == rag_dir.name and len(payload["diagnoses"]) == 4
    # With every fact shown, no failure can be blamed on retrieval.
    assert not {"wrong_source", "retrieval_miss", "partial_evidence"} & set(
        payload["distribution"]["outcomes"]
    )


def test_index_then_dense_eval_on_toy_data(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant,
    hash_embedder,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    monkeypatch.setattr(
        "app.eval.indexes.resolve_snapshot", lambda models_dir, repo: Path("rev-test")
    )
    monkeypatch.setattr("app.cli.LocalEmbedder", lambda models_dir: hash_embedder)
    monkeypatch.setattr(
        "app.cli.QdrantStore",
        lambda url: QdrantStore(url, transport=httpx2.MockTransport(fake_qdrant)),
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    config = tmp_path / "dense-bge.toml"
    config.write_text(
        f'name = "dense-bge"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "dense"\n',
        encoding="utf-8",
    )
    capsys.readouterr()

    # Evaluating before the index exists says how to build it.
    assert main(["eval", str(config), "--split", "dev"]) == 2
    assert "run: uv run hoptrace index" in capsys.readouterr().err

    assert main(["index", str(config), "--dry-run"]) == 0
    assert "no paid calls (local embedder)" in capsys.readouterr().out
    assert main(["index", str(config)]) == 0
    out = capsys.readouterr().out
    assert "embedding" in out and ": built at" in out and ": loaded" in out
    assert main(["index", str(config)]) == 0
    out = capsys.readouterr().out
    assert "already built" in out and "already loaded" in out
    assert len(list((tmp_path / "runs" / "index").glob("index-*.json"))) == 2

    assert main(["eval", str(config), "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "dense-bge on dev: 4 queries, 0 errors" in out and "doc_complete@10" in out
    [run_dir] = (tmp_path / "runs" / "eval").iterdir()
    index = json.loads((run_dir / "manifest.json").read_text("utf-8"))["index"]
    assert index["id"].startswith("idx-") and index["model_revision"] == "rev-test"
    assert index["exact_search"] is True

    oracle = tmp_path / "oracle.toml"
    oracle.write_text(
        f'name = "oracle"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "oracle"\n',
        encoding="utf-8",
    )
    assert main(["index", str(oracle)]) == 2
    assert "does not use dense retrieval" in capsys.readouterr().err


def test_api_embedder_index_and_eval_preflight_then_reuse_the_cache(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant,
    openrouter_api,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(  # an empty models dir: no local model may be touched
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=tmp_path / "no-models",
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    monkeypatch.setattr("app.cli.build_gateway", openrouter_api.gateway)
    monkeypatch.setattr(
        "app.cli.QdrantStore",
        lambda url: QdrantStore(url, transport=httpx2.MockTransport(fake_qdrant)),
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    config = tmp_path / "dense-qwen3.toml"
    config.write_text(
        f'name = "dense-qwen3"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "dense"\n'
        'embedder = "qwen3-embedding-8b"\n',
        encoding="utf-8",
    )
    capsys.readouterr()

    # Dry runs estimate and send nothing.
    assert main(["index", str(config), "--dry-run"]) == 0
    assert "pre-flight (document embeddings): 1 calls, 0 cached" in capsys.readouterr().out
    assert main(["eval", str(config), "--split", "dev", "--dry-run"]) == 0
    assert "pre-flight (query embeddings): 1 calls, 0 cached" in capsys.readouterr().out
    assert openrouter_api.sent == [] and not (data_dir / "indexes").exists()

    assert main(["index", str(config)]) == 0
    assert ": built at" in capsys.readouterr().out
    assert main(["index", str(config)]) == 0
    assert "already built" in capsys.readouterr().out
    assert len(openrouter_api.sent) == 1

    assert main(["eval", str(config), "--split", "dev"]) == 0
    assert main(["eval", str(config), "--split", "dev"]) == 0
    assert "pre-flight (query embeddings): 1 calls, 1 cached" in capsys.readouterr().out
    assert len(openrouter_api.sent) == 2  # queries embedded once, then served from the cache
    run_dir = sorted((tmp_path / "runs" / "eval").iterdir())[0]
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    assert manifest["index"]["embedder"] == "qwen/qwen3-embedding-8b"
    assert manifest["index"]["dim"] == 4096
    assert manifest["query_embeddings"]["preflight"]["calls"] == 1
    assert manifest["query_embeddings"]["cost_usd"] > 0  # batched, so recorded per run

    # A headed config is a different index: its chunks are embedded with the article header.
    headed = tmp_path / "dense-qwen3-headers.toml"
    headed.write_text(
        config.read_text("utf-8").replace('"dense-qwen3"', '"dense-qwen3-headers"')
        + 'headers = "outlet-day-title"\n',
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["index", str(headed)]) == 0
    assert ": built at" in capsys.readouterr().out
    article = load_dataset(toy_raw).articles[0]
    first = openrouter_api.sent[-1]["input"][0]
    assert first.startswith(f"{article.source} | ") and f" | {article.title}\n" in first
    assert len({p.name for p in (data_dir / "indexes").iterdir()}) == 2


def test_agent_eval_preflights_each_stage_before_sending_it(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant,
    openrouter_api,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=tmp_path / "no-models",
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    monkeypatch.setattr("app.cli.build_gateway", openrouter_api.gateway)
    monkeypatch.setattr(
        "app.cli.QdrantStore",
        lambda url: QdrantStore(url, transport=httpx2.MockTransport(fake_qdrant)),
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    config = tmp_path / "agent.toml"
    config.write_text(
        f'name = "agent"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "dense"\n'
        'embedder = "qwen3-embedding-8b"\n[agent]\ndecompose_prompt = "decompose-v2"\n',
        encoding="utf-8",
    )
    assert main(["index", str(config)]) == 0
    capsys.readouterr()

    def chats() -> int:
        return sum("messages" in body for body in openrouter_api.sent)

    # A dry run estimates the first stage and sends none of it.
    assert main(["eval", str(config), "--split", "dev", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (agent stage 1 (question decomposition): generation, upper bound" in out
    assert "later calls are estimated after this stage" in out and chats() == 0

    assert main(["eval", str(config), "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (agent stage 2 (search-query embeddings): embeddings): 4 calls, 0" in out
    assert "agent on dev: 4 queries, 0 errors" in out and chats() == 4
    [run_dir] = (tmp_path / "runs" / "eval").iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    assert manifest["agent"]["decompose_prompt"] == "decompose-v2"
    assert manifest["stages"]["agent stage 1 (question decomposition)"]["generation"]["calls"] == 4
    row = json.loads((run_dir / "results.jsonl").read_text("utf-8").splitlines()[0])
    assert row["details"] == {
        "claims": ["Wired on the first report", "Fortune on the second report"]
    }

    # Everything is cached now: a second run plans in one go and sends nothing new.
    sent = len(openrouter_api.sent)
    assert main(["eval", str(config), "--split", "dev"]) == 0
    assert "question decomposition" not in capsys.readouterr().out
    assert len(openrouter_api.sent) == sent

    # With [generation] the graph also answers; retrieval stages are already cached.
    answering = tmp_path / "agent-rag.toml"
    answering.write_text(
        config.read_text("utf-8").replace('"agent"', '"agent-rag"')
        + '[generation]\nprompt = "rag-v1"\ncontext_k = 3\n',
        encoding="utf-8",
    )
    assert main(["eval", str(answering), "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (agent stage 1 (answers): generation, upper bound" in out
    assert "pre-flight (generation, upper bound: full max_tokens output): 8 calls, 8 cached" in out
    assert "agent-rag on dev: 4 queries, 0 errors" in out and "answer accuracy" in out
    assert chats() == 8  # four decompositions, then four answers

    # The evidence loop adds a check stage. The fake's reply names no missing report, so
    # the answers are the cached ones.
    checking = tmp_path / "agent-check.toml"
    checking.write_text(
        answering.read_text("utf-8").replace('"agent-rag"', '"agent-check"')
        + "[agent.correction]\nmax_rounds = 1\n",
        encoding="utf-8",
    )
    assert main(["eval", str(checking), "--split", "dev"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (agent stage 1 (evidence check): generation" in out
    assert "agent-check on dev: 4 queries, 0 errors" in out and chats() == 12
    run_dir = max((tmp_path / "runs" / "eval").glob("agent-check-*"))
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    assert manifest["agent"]["correction"]["max_rounds"] == 1
    assert len(manifest["agent"]["correction"]["check_prompt_sha256"]) == 64
    row = json.loads((run_dir / "results.jsonl").read_text("utf-8").splitlines()[0])
    assert row["details"]["trail"] == [{"missing": []}]


def test_rerank_eval_preflights_and_generation_waits_for_cached_reranks(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant,
    hash_embedder,
    openrouter_api,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    monkeypatch.setattr(
        "app.eval.indexes.resolve_snapshot", lambda models_dir, repo: Path("rev-test")
    )
    monkeypatch.setattr("app.cli.LocalEmbedder", lambda models_dir: hash_embedder)
    monkeypatch.setattr(
        "app.cli.QdrantStore",
        lambda url: QdrantStore(url, transport=httpx2.MockTransport(fake_qdrant)),
    )
    monkeypatch.setattr("app.cli.build_gateway", openrouter_api.gateway)
    monkeypatch.setattr(
        "app.cli.build_tracer", lambda settings: Tracer(client=None, quota=None, project="t")
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    head = f'chunkset = "{chunkset}"\nretrieval_depth = 5\n[retrieval]\nkind = "dense"\n'
    rerank = '[rerank]\nmodel = "cohere/rerank-5-fast"\ndepth = 3\n'
    generation = '[generation]\nprompt = "rag-v1"\ncontext_k = 2\n'
    retrieval_only = tmp_path / "dense-rerank.toml"
    retrieval_only.write_text('name = "dense-rerank"\n' + head + rerank, encoding="utf-8")
    rag = tmp_path / "rag-rerank.toml"
    rag.write_text('name = "rag-rerank"\n' + head + rerank + generation, encoding="utf-8")
    assert main(["index", str(retrieval_only)]) == 0
    capsys.readouterr()

    assert main(["eval", str(retrieval_only), "--split", "dev", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (rerank): 4 calls, 0 cached" in out and "dry run: nothing sent" in out
    # The generation estimate needs reranked contexts: refused until the reranks are cached.
    assert main(["eval", str(rag), "--split", "dev", "--dry-run"]) == 2
    assert "run the retrieval-only config" in capsys.readouterr().err
    assert openrouter_api.sent == []

    assert main(["eval", str(retrieval_only), "--split", "dev"]) == 0
    assert len(openrouter_api.sent) == 4
    [run_dir] = (tmp_path / "runs" / "eval").iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    assert manifest["rerank"]["model"] == "cohere/rerank-5-fast"
    assert manifest["rerank"]["provider"] == "cohere" and manifest["rerank"]["depth"] == 3
    assert manifest["rerank"]["preflight"]["calls"] == 4
    capsys.readouterr()

    assert main(["eval", str(rag), "--split", "dev", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pre-flight (rerank): 4 calls, 4 cached, estimate $0.0000" in out
    assert "pre-flight (generation, upper bound: full max_tokens output): 4 calls" in out
    assert len(openrouter_api.sent) == 4


def test_models_dir_is_required_for_dense_configs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_DATA_DIR=tmp_path))
    config = tmp_path / "dense.toml"
    config.write_text(
        'name = "dense"\nchunkset = "chunks-0123456789ab"\n[retrieval]\nkind = "dense"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("app.cli.load_chunks", lambda path: [])
    monkeypatch.setattr("app.cli.chunkset_dir", lambda root, set_id: tmp_path)
    assert main(["index", str(config)]) == 2
    assert "HOPTRACE_MODELS_DIR is not set" in capsys.readouterr().err


def test_eval_dry_run_of_a_free_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cli.load_run_inputs", lambda *a, **k: (None, tmp_path))
    monkeypatch.setattr("app.cli.load_chunks", lambda path: [])
    assert main(["eval", str(REPO_ROOT / "configs" / "oracle.toml"), "--dry-run"]) == 0
    assert "pre-flight: no paid calls" in capsys.readouterr().out


def test_compare_and_report_two_toy_runs(
    toy_raw: Path,
    word_tokenizer_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = toy_raw.parents[1]
    settings = _settings(
        HOPTRACE_DATA_DIR=data_dir,
        HOPTRACE_RUNS_DIR=tmp_path / "runs",
        HOPTRACE_MODELS_DIR=data_dir,
    )
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr("app.cli.tokenizer_file", lambda models_dir: word_tokenizer_file)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    assert main(["data", "chunk"]) == 0
    assert main(["data", "split"]) == 0
    [chunkset] = [p.name for p in (data_dir / "processed").iterdir()]
    for kind in ("oracle", "random"):
        (tmp_path / f"{kind}.toml").write_text(
            f'name = "{kind}"\nchunkset = "{chunkset}"\n[retrieval]\nkind = "{kind}"\n',
            encoding="utf-8",
        )
        assert main(["eval", str(tmp_path / f"{kind}.toml"), "--split", "dev"]) == 0
    oracle, random_run = sorted(p.name for p in (tmp_path / "runs" / "eval").iterdir())
    capsys.readouterr()
    assert main(["compare", random_run, oracle]) == 0
    out = capsys.readouterr().out
    assert f"{oracle} vs {random_run} on dev: 4 queries" in out
    assert "doc_complete@10" in out and "McNemar p=" in out
    assert len(list((tmp_path / "runs" / "compare").glob("compare-*.json"))) == 1
    assert main(["compare", random_run, "missing-run"]) == 2
    assert "no eval run 'missing-run'" in capsys.readouterr().err
    # One query per type: the held-out half has all four and the design half none.
    assert main(["compare", random_run, oracle, "--half", "held-out"]) == 0
    assert f"{oracle} vs {random_run} on dev (held-out half): 4 queries" in capsys.readouterr().out
    assert main(["compare", random_run, oracle, "--half", "design"]) == 2
    assert "no queries in the design half" in capsys.readouterr().err

    compare_id = min(p.stem for p in (tmp_path / "runs" / "compare").glob("compare-*.json"))
    family = tmp_path / "toy.toml"
    family.write_text(
        f'name = "toy"\n[[test]]\nlabel = "oracle vs random"\ncompare = "{compare_id}"\n'
        'metric = "doc_complete@10"\n',
        encoding="utf-8",
    )
    assert main(["holm", str(family)]) == 0
    out = capsys.readouterr().out
    assert "toy: 1 tests, Holm at alpha 0.05" in out and "oracle vs random" in out
    assert len(list((tmp_path / "runs" / "holm").glob("holm-*.json"))) == 1

    assert main(["report", "--baseline", random_run]) == 0
    out = capsys.readouterr().out
    assert "# HopTrace eval report: dev split" in out
    assert f"`{oracle}`" in out and f"## Paired comparison against `{random_run}`" in out
    [report] = (tmp_path / "runs" / "reports").glob("report-*.md")
    assert report.read_text(encoding="utf-8") in out
    assert main(["report", "--runs", oracle, random_run]) == 0
    assert main(["report", "--split", "smoke"]) == 2
    assert "no eval runs on split 'smoke'" in capsys.readouterr().err


def test_route_composes_a_run_and_reports_how_types_were_routed(
    toy_raw: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    settings = _settings(HOPTRACE_DATA_DIR=toy_raw.parents[1], HOPTRACE_RUNS_DIR=runs_dir)
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.cli.make_splits", partial(make_splits, smoke_size=1, test_fraction=0.0)
    )
    assert main(["data", "split"]) == 0
    score = {"verdict": "correct", "decided_by": "rule", "reason": ""}
    for name in ("cheap", "agent"):
        run_dir = runs_dir / "eval" / f"{name}-1"
        run_dir.mkdir(parents=True)
        manifest = {"run_id": f"{name}-1", "status": "complete", "config": {"name": name}}
        manifest |= {"split": "dev", "generation": {"context_k": 10}}
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = [
            {"qid": q.qid, "question_type": str(q.question_type), "answer": name, "error": None}
            | {"retrieval": None, "answer_score": score, "latency_ms": 1.0, "cost_usd": 0.0}
            for q in load_dataset(toy_raw).queries
        ]
        (run_dir / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    router = tmp_path / "router.toml"
    router.write_text(
        'name = "routed"\n[routes]\nlookup = "cheap"\ncomparison = "agent"\ntemporal = "agent"\n',
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["route", str(router), "--runs", "cheap-1", "agent-1"]) == 0
    out = capsys.readouterr().out
    assert "held-out: 4 queries, 100.0% expected shape" in out and "design:" not in out
    [routed] = (runs_dir / "eval").glob("routed-*")
    assert json.loads((routed / "manifest.json").read_text("utf-8"))["composed_from"] == {
        "comparison": "agent-1",
        "lookup": "cheap-1",
        "temporal": "agent-1",
    }

    # The same folders, marked as judged replays, go on the cost and accuracy axes.
    for name in ("cheap", "agent"):
        path = runs_dir / "eval" / f"{name}-1" / "manifest.json"
        manifest = json.loads(path.read_text("utf-8"))
        manifest |= {"judged_from": f"{name}-1", "cost_basis": "replay"}
        path.write_text(json.dumps(manifest | {"split_sha256": "s", "dataset_sha256": {}}), "utf-8")
    pareto = tmp_path / "pareto.toml"
    pareto.write_text(
        'name = "toy"\nhalf = "held-out"\ncost_range = [0, 1]\naccuracy_range = [0, 1]\n'
        + "".join(f'[[system]]\nrun = "{n}-1"\nlabel = "{n}"\n' for n in ("cheap", "agent")),
        encoding="utf-8",
    )
    assert main(["pareto", str(pareto)]) == 0
    assert "toy: 4 queries" in capsys.readouterr().out
    assert main(["pareto", str(pareto), "--export", str(tmp_path / "results")]) == 0
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["toy.md", "toy.svg"]
    assert len(list((runs_dir / "pareto").glob("toy-*.json"))) == 2

    assert main(["route", str(router), "--runs", "cheap-1"]) == 2
    assert "needs exactly one run of each of: agent, cheap" in capsys.readouterr().err


def test_diff_line_never_prints_an_underflowed_p_value_as_zero() -> None:
    entry = {"a": 0.0, "b": 1.0, "diff": 1.0, "diff_ci95": [1.0, 1.0], "mcnemar_p": 0.0}
    line = _diff_line("doc_complete@10", entry | {"only_a": 0, "only_b": 1578})
    assert "McNemar p=<1e-300 (0 vs 1578)" in line
    assert "p=0 " not in line


def test_runs_lists_runs_or_says_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_RUNS_DIR=tmp_path))
    assert main(["runs"]) == 0
    assert "no eval runs yet" in capsys.readouterr().out

    class FakeStore:
        def __init__(self, runs_dir: Path) -> None:
            pass

        def __enter__(self) -> "FakeStore":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def runs(self, split: str | None, metric: str) -> list[dict]:
            row = {"split": "dev", "status": "complete", "git_dirty": False, "errors": 0}
            return [
                row | {"run_id": "a-1", "queries": 5, "mean": 0.5},
                row | {"run_id": "b-1", "queries": 5, "mean": None},
            ]

    monkeypatch.setattr("app.cli.RunStore", FakeStore)
    assert main(["runs", "--metric", "doc_mrr"]) == 0
    out = capsys.readouterr().out
    assert "doc_mrr" in out and "0.500" in out and out.rstrip().endswith("-")


def _judge_gateway(tmp_path: Path, sent: list[dict]) -> Gateway:
    """A real gateway whose judge always answers {"correct": true}."""
    from app.gateway.models import JUDGE

    def reply(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        content = '{"correct": true, "reason": "same"}'
        return httpx2.Response(
            200,
            json={
                "id": "j",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "provider": "Google AI Studio",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 4e-5},
            },
        )

    client = AsyncOpenAI(
        api_key="test",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    )
    return Gateway(
        client=client,
        cache=ResponseCache(tmp_path / "judge-cache.sqlite"),
        ledger=Ledger(tmp_path / "judge-ledger.sqlite"),
        guard=BudgetGuard(),
        prices=PriceSnapshot("t", {JUDGE.model: Price(2.5e-7, 1.5e-6, 0.0, "google-ai-studio")}),
    )


def test_label_then_judge_calibrate(
    toy_raw: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, runs_dir = toy_raw.parents[1], tmp_path / "runs"
    queries = load_dataset(toy_raw).queries
    rows = [
        {
            "qid": q.qid,
            "question_type": str(q.question_type),
            "answer": answer,
            "answer_score": {"verdict": verdict, "decided_by": "rule", "reason": ""},
        }
        for q in queries
        for answer, verdict in (("Free-form " + q.qid, "judge"), (q.answer, "correct"))
    ]
    for name, split, written in (("rag-dev", "dev", rows), ("rag-test", "test", rows[:1])):
        run = runs_dir / "eval" / name
        run.mkdir(parents=True)
        manifest = {"run_id": name, "split": split, "config": {"name": name.split("-")[0]}}
        (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        lines = written if split == "dev" else [{**written[0], "answer": "LEAK"}]
        (run / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8"
        )
    settings = _settings(HOPTRACE_DATA_DIR=data_dir, HOPTRACE_RUNS_DIR=runs_dir)
    monkeypatch.setattr("app.cli.get_settings", lambda: settings)
    sent: list[dict] = []
    monkeypatch.setattr("app.cli.build_gateway", lambda s: _judge_gateway(tmp_path, sent))

    replies = iter(["y", "n", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    assert main(["label", "--count", "4"]) == 0
    out = capsys.readouterr().out
    assert "labeled 2 now, 2 in total" in out and "LEAK" not in out
    assert "(tune set)" in out and "A bare Yes or No picks no option" in out
    assert (data_dir / "labels" / "judge-labels-tune.jsonl").exists()

    assert main(["judge", "calibrate", "--size", "4", "--dry-run"]) == 0
    assert "pre-flight (judge)" in capsys.readouterr().out and sent == []

    assert main(["judge", "calibrate", "--size", "4"]) == 0
    out = capsys.readouterr().out
    assert "tune labels   n=   2" in out and "not passed" in out  # one label says wrong
    [run_dir] = (runs_dir / "judge").iterdir()
    result = json.loads((run_dir / "calibration.json").read_text("utf-8"))
    assert result["judge"]["prompt"] == "judge-correct-v3" and result["answer_runs"] == ["rag-dev"]
    assert result["hand_label_set"] == "tune"
    assert result["hand_label_file"] == "judge-labels-tune.jsonl"
    assert result["rule_decided"]["n"] >= 1 and result["hand_labels"]["n"] == 2
    assert all(body["provider"]["only"] == ["google-ai-studio"] for body in sent)

    # Re-check, blind, the one answer the judge disagreed on; the new label counts.
    [disagreement] = result["hand_labels"]["disagreements"]
    replies = iter(["y"])
    assert main(["label", "--recheck", run_dir.name]) == 0
    out = capsys.readouterr().out
    assert "1 labeled answers to re-check (tune set" in out and "labeled 1 now, 2 in total" in out
    assert disagreement["prediction"] in out
    assert main(["label", "--set", "holdout", "--recheck", run_dir.name]) == 2
    assert "did not score the holdout set" in capsys.readouterr().err
    assert main(["label", "--recheck", "judge-calibrate-missing"]) == 2
    assert "no judge calibration run" in capsys.readouterr().err

    # The holdout set has no labels yet: the run says how to add them and does not pass.
    assert main(["judge", "calibrate", "--size", "4", "--labels", "holdout"]) == 0
    out = capsys.readouterr().out
    assert "none yet (run: uv run hoptrace label --set holdout)" in out and "not passed" in out

    # Apply the calibrated judge: a judged copy of the dev run; test-split runs are refused.
    calibrated = ["--calibration", run_dir.name]
    assert main(["judge", "apply", "rag-dev", *calibrated, "--dry-run"]) == 0
    assert "dry run: 4 pending answers in 1 runs" in capsys.readouterr().out
    assert main(["judge", "apply", "rag-dev", *calibrated]) == 0
    out = capsys.readouterr().out
    assert "rag-dev -> rag-judged-" in out and "(0 still pending)" in out
    [judged_dir] = (runs_dir / "eval").glob("rag-judged-*")
    judged_rows = [json.loads(line) for line in (judged_dir / "results.jsonl").open()]
    assert {r["answer_score"]["decided_by"] for r in judged_rows} == {"rule", "judge"}
    [apply_dir] = (runs_dir / "judge").glob("judge-apply-*")
    applied = json.loads((apply_dir / "apply.json").read_text("utf-8"))
    assert applied["runs"][0]["judged"] == judged_dir.name and applied["answers"] == 4
    assert applied["judge"]["calibrations"][0]["run_id"] == run_dir.name
    assert main(["judge", "apply", "rag-test", *calibrated]) == 2
    assert "not on a judged split" in capsys.readouterr().err
    assert main(["judge", "apply", "rag-dev", "--calibration", "judge-calibrate-missing"]) == 2
    assert "no judge calibration run" in capsys.readouterr().err


def test_holm_marks_claims_that_hold_under_every_bound(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def row(label: str, significant: bool, robust: bool, bounds: dict | None) -> dict:
        return {
            "label": label,
            "metric": "answer_correct",
            "diff": 0.011,
            "diff_ci95": [-0.001, 0.022],
            "p": 0.08,
            "p_holm": 0.04 if significant else 0.5,
            "p_holm_lower": 0.06,
            "p_holm_upper": 0.01,
            "significant": significant,
            "significant_all_bounds": robust,
            "bounds": bounds,
        }

    bounds = {"diff_lower": 0.011, "diff_upper": 0.012}
    table = {
        "family": "f",
        "alpha": 0.05,
        "tests": [row("judged only", True, False, bounds), row("robust", True, True, None)],
    }
    monkeypatch.setattr("app.cli.holm_table", lambda runs_dir, family: table)
    monkeypatch.setattr("app.cli.load_family", lambda path: None)
    monkeypatch.setattr("app.cli.get_settings", lambda: _settings(HOPTRACE_RUNS_DIR=tmp_path))
    assert main(["holm", "family.toml"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].startswith("  ? judged only") and "bounds +0.011..+0.012" in lines[2]
    assert "Holm p 0.06..0.01" in lines[2]
    assert lines[3].startswith("  * robust") and "bounds" not in lines[3]
