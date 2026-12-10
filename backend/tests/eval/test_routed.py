import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.data.multihop import Query, load_dataset
from app.eval.compare import load_run
from app.eval.config import load_config
from app.eval.routed import (
    RouteMismatchError,
    RouterConfig,
    Run,
    compose,
    load_router,
    rules_sha256,
    write_routed_run,
)

ROUTER = RouterConfig(
    name="routed", routes={"lookup": "cheap", "comparison": "agent", "temporal": "notes"}
)


@pytest.fixture
def queries(toy_raw: Path) -> dict[str, Query]:
    return {q.qid: q for q in load_dataset(toy_raw).queries}


def _run(name: str, queries: dict[str, Query], **changes: Any) -> Run:
    manifest = {
        "run_id": f"{name}-1",
        "status": "complete",
        "config": {"name": name},
        "split": "dev",
        "split_sha256": "s",
        "dataset_sha256": {"corpus.json": "c"},
        "chunkset": "chunks-1",
        "cost_basis": "replay",
        "query_embeddings": {"cost_usd": 0.5},
        "generation": {"context_k": 10, "prompt": name},
    }
    rows = [
        {
            "qid": qid,
            "question_type": str(query.question_type),
            "latency_ms": 1.0,
            "cost_usd": 0.25,
            "error": None,
            "retrieved": None,
            "retrieval": None,
            "answer": name,
            "answer_score": {"verdict": "correct", "decided_by": "rule", "reason": ""},
        }
        for qid, query in sorted(queries.items())
    ]
    return manifest | changes, rows


def _runs(queries: dict[str, Query]) -> list[Run]:
    return [_run(name, queries) for name in ("cheap", "agent", "notes")]


def test_each_question_gets_the_row_of_the_path_its_shape_names(
    queries: dict[str, Query], tmp_path: Path
) -> None:
    inference = next(q for q, v in queries.items() if v.question_type == "inference_query")
    manifest, rows = compose(ROUTER, _runs(queries), queries, {inference})
    assert {r["question_type"]: (r["answer"], r["route"]) for r in rows} == {
        "inference_query": ("cheap", "lookup"),
        "null_query": ("cheap", "lookup"),
        "comparison_query": ("agent", "comparison"),
        "temporal_query": ("notes", "temporal"),
    }
    assert manifest["composed_from"] == {
        "comparison": "agent-1",
        "lookup": "cheap-1",
        "temporal": "notes-1",
    }
    assert manifest["query_embeddings"] == {"cost_usd": 0.5}  # embedded once, whatever the route
    assert manifest["generation"] == {"context_k": 10}
    routing = manifest["routing"]
    assert routing["rules_sha256"] == rules_sha256()
    assert (routing["design"]["n"], routing["held-out"]["n"]) == (1, 3)
    assert routing["held-out"]["expected_shape"] == 1.0
    assert routing["held-out"]["shapes_by_type"]["temporal_query"]["temporal"] == 1

    run_id, run_dir = write_routed_run(tmp_path / "runs", Path("r.toml"), (manifest, rows))
    saved, saved_rows = load_run(run_dir)
    assert run_id.startswith("routed-") and saved["run_id"] == run_id and saved_rows == rows
    assert saved["split_sha256"] == "s" and saved["config"]["routes"]["lookup"] == "cheap"
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["queries"] == 4 and metrics["cost_usd"] == 1.0


def test_an_empty_design_half_has_no_expected_share(queries: dict[str, Query]) -> None:
    manifest, _ = compose(ROUTER, _runs(queries), queries, set())
    assert manifest["routing"]["design"]["expected_shape"] is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"config": {"name": "other"}}, "exactly one run of each of: agent, cheap, notes"),
        ({"status": "partial"}, "partial or a judged copy"),
        ({"judged_from": "notes-0"}, "partial or a judged copy"),
        ({"split_sha256": "t"}, "in split_sha256"),
        ({"cost_basis": None}, "in cost_basis"),
        ({"generation": {"context_k": 5}}, "in context_k"),
    ],
)
def test_runs_that_do_not_form_one_system_are_refused(
    queries: dict[str, Query], changes: dict[str, Any], message: str
) -> None:
    runs = [*_runs(queries)[:2], _run("notes", queries, **changes)]
    with pytest.raises(RouteMismatchError, match=message):
        compose(ROUTER, runs, queries, set())


def test_runs_on_other_queries_or_given_twice_are_refused(queries: dict[str, Query]) -> None:
    manifest, rows = _run("notes", queries)
    with pytest.raises(RouteMismatchError, match="other queries"):
        compose(ROUTER, [*_runs(queries)[:2], (manifest, rows[:2])], queries, set())
    with pytest.raises(RouteMismatchError, match="exactly one run"):
        compose(ROUTER, [*_runs(queries), (manifest, rows)], queries, set())


def test_every_shape_needs_a_route() -> None:
    with pytest.raises(ValidationError, match="no route for comparison, lookup"):
        RouterConfig(name="r", routes={"temporal": "notes"})


def test_the_committed_router_routes_to_committed_configs() -> None:
    router = load_router(REPO_ROOT / "configs" / "routers" / "rag-routed.toml")
    for name in router.routes.values():
        assert load_config(REPO_ROOT / "configs" / f"{name}.toml").name == name
    assert len(router.sha256()) == 64
