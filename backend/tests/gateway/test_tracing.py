import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langsmith import Client

from app.config import Settings
from app.gateway.budget import Category
from app.gateway.cache import ResponseCache
from app.gateway.ledger import Ledger
from app.gateway.models import GENERATOR, chat_body
from app.gateway.tracing import TraceQuota, Tracer, build_tracer, sampled

from .test_client import FakeOpenRouter, chat_response, make_gateway, ok


@pytest.fixture
def quota(tmp_path: Path) -> Iterator[TraceQuota]:
    q = TraceQuota(tmp_path / "traces.sqlite", cap=2)
    yield q
    q.close()


def _posted_runs(fake: MagicMock) -> list[dict[str, Any]]:
    return [c.kwargs for c in fake.create_run.call_args_list]


def test_sampling_is_deterministic_and_close_to_rate() -> None:
    keys = [f"q{i}" for i in range(20_000)]
    picked = [k for k in keys if sampled(k, 0.10)]
    assert picked == [k for k in keys if sampled(k, 0.10)]
    assert 0.09 < len(picked) / len(keys) < 0.11
    assert not any(sampled(k, 0.0) for k in keys[:100])
    assert all(sampled(k, 1.0) for k in keys[:100])
    with pytest.raises(ValueError, match="rate"):
        sampled("q", 1.5)


def test_quota_caps_each_month(quota: TraceQuota) -> None:
    assert [quota.try_acquire("2026-12") for _ in range(3)] == [True, True, False]
    assert quota.used("2026-12") == 2
    assert quota.try_acquire("2027-01") is True


def test_no_client_means_no_tracing() -> None:
    tracer = Tracer(client=None, quota=None, project="p")
    with tracer.root("q", kind="live", sample_key="k", inputs={}) as run:
        assert run is None


def test_live_query_traced_until_quota_runs_out(quota: TraceQuota) -> None:
    fake = MagicMock(spec=Client)
    tracer = Tracer(client=fake, quota=quota, project="p")
    outcomes = []
    for i in range(3):
        with tracer.root(f"q{i}", kind="live", sample_key=f"k{i}", inputs={"i": i}) as run:
            outcomes.append(run is not None)
    assert outcomes == [True, True, False]
    assert [r["name"] for r in _posted_runs(fake)] == ["q0", "q1"]


def test_unsampled_eval_query_uses_no_quota(quota: TraceQuota) -> None:
    unsampled = next(f"k{i}" for i in range(1000) if not sampled(f"k{i}", 0.10))
    tracer = Tracer(client=MagicMock(spec=Client), quota=quota, project="p")
    with tracer.root("q", kind="eval", sample_key=unsampled, inputs={}) as run:
        assert run is None
    assert quota.used() == 0


def test_gateway_call_becomes_child_span_with_cost(quota: TraceQuota, tmp_path: Path) -> None:
    fake = MagicMock(spec=Client)
    tracer = Tracer(client=fake, quota=quota, project="p")
    cache, ledger = ResponseCache(tmp_path / "c.sqlite"), Ledger(tmp_path / "l.sqlite")
    gw = make_gateway(FakeOpenRouter(ok(chat_response())), (cache, ledger))
    body = chat_body(GENERATOR, [{"role": "user", "content": "hi"}], max_tokens=4)

    async def traced_query() -> None:
        with tracer.root("query", kind="live", sample_key="k", inputs={"q": "hi"}) as root:
            assert root is not None
            await gw.chat(Category.DEBUG, body)

    asyncio.run(traced_query())
    cache.close()
    ledger.close()
    root_run, child_run = _posted_runs(fake)
    assert child_run["name"] == f"chat:{GENERATOR.model}"
    assert child_run["run_type"] == "llm"
    assert child_run["parent_run_id"] == root_run["id"]
    updates = [c.kwargs for c in fake.update_run.call_args_list]
    child_meta = next(u for u in updates if u.get("run_id") == child_run["id"])
    assert child_meta["extra"]["metadata"]["cost_usd"] == pytest.approx(5e-7)


def test_build_tracer_with_key_enables_quota_and_trust_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    injected = []
    monkeypatch.setattr(
        "app.gateway.tracing.truststore.inject_into_ssl", lambda: injected.append(1)
    )
    # The real Client contacts LangSmith on construction; tests must stay offline.
    fake_client_cls = MagicMock()
    monkeypatch.setattr("app.gateway.tracing.Client", fake_client_cls)
    settings = Settings(_env_file=None, HOPTRACE_DATA_DIR=tmp_path, LANGSMITH_API_KEY="ls-test")
    tracer = build_tracer(settings)
    assert injected == [1]
    fake_client_cls.assert_called_once_with(api_key="ls-test")
    assert (tmp_path / "gateway" / "traces.sqlite").exists()
    tracer.close()
    fake_client_cls.return_value.flush.assert_called_once_with()


def test_build_tracer_without_key_disables_tracing(tmp_path: Path) -> None:
    tracer = build_tracer(Settings(_env_file=None, HOPTRACE_DATA_DIR=tmp_path))
    with tracer.root("q", kind="live", sample_key="k", inputs={}) as run:
        assert run is None
    tracer.close()
