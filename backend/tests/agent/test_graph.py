import asyncio

from app.agent.check import Verdict
from app.agent.graph import Correction, build_graph


def test_graph_decomposes_then_retrieves_and_sums_cost() -> None:
    seen: list[tuple[str, tuple[str, ...]]] = []

    async def decompose(question: str) -> tuple[tuple[str, ...], float]:
        return (f"{question} A", f"{question} B"), 0.25

    async def retrieve(question: str, claims: tuple[str, ...]) -> tuple[tuple[str, ...], float]:
        seen.append((question, claims))
        return ("d-a:000", "d-b:000"), 0.5

    graph = build_graph(decompose, retrieve)
    state = asyncio.run(graph.ainvoke({"question": "Q", "cost_usd": 0.0}))
    assert seen == [("Q", ("Q A", "Q B"))]
    assert state["claims"] == ("Q A", "Q B") and state["ranking"] == ("d-a:000", "d-b:000")
    assert state["cost_usd"] == 0.75


def test_graph_with_an_answer_node_answers_from_the_ranking() -> None:
    async def decompose(question: str) -> tuple[tuple[str, ...], float]:
        return ("claim",), 0.125

    async def retrieve(question: str, claims: tuple[str, ...]) -> tuple[tuple[str, ...], float]:
        return ("d-a:000",), 0.125

    async def answer(question: str, ranking: tuple[str, ...]) -> tuple[str, float]:
        return f"{question} from {ranking[0]}", 0.25

    state = asyncio.run(
        build_graph(decompose, retrieve, answer).ainvoke({"question": "Q", "cost_usd": 0.0})
    )
    assert state["answer"] == "Q from d-a:000" and state["cost_usd"] == 0.5


def _loop_graph(verdicts: list[Verdict], max_rounds: int, calls: list[str]):
    async def decompose(question: str) -> tuple[tuple[str, ...], float]:
        return (), 0.0  # no claims: the check gets the question itself

    async def retrieve(question: str, claims: tuple[str, ...]) -> tuple[tuple[str, ...], float]:
        return ("d-a:000",), 0.0

    async def check(
        question: str, claims: tuple[str, ...], ranking: tuple[str, ...]
    ) -> tuple[Verdict, float]:
        calls.append(f"check {claims} {ranking}")
        return verdicts.pop(0), 0.5

    async def research(verdict: Verdict, ranking: tuple[str, ...]) -> tuple[tuple[str, ...], float]:
        calls.append(f"research {verdict.missing}")
        return (*ranking, f"d-r:{len(ranking):03d}"), 0.25

    async def answer(question: str, ranking: tuple[str, ...]) -> tuple[str, float]:
        calls.append(f"answer {len(ranking)}")
        return "A", 0.0

    return build_graph(decompose, retrieve, answer, Correction(check, research, max_rounds))


def test_evidence_loop_checks_again_until_nothing_is_missing() -> None:
    calls: list[str] = []
    verdicts = [Verdict(missing=("B report",)), Verdict(cited=frozenset({1, 2}))]
    graph = _loop_graph(verdicts, max_rounds=2, calls=calls)
    state = asyncio.run(graph.ainvoke({"question": "Q", "cost_usd": 0.0}))
    assert calls == [
        "check ('Q',) ('d-a:000',)",
        "research ('B report',)",
        "check ('Q',) ('d-a:000', 'd-r:001')",
        "answer 2",
    ]
    assert state["trail"] == [
        {"missing": ["B report"]},
        {"ranking_changed": True},
        {"missing": []},
    ]
    assert state["rounds"] == 1 and state["cost_usd"] == 1.25


def test_evidence_loop_stops_after_max_rounds_without_a_last_check() -> None:
    calls: list[str] = []
    verdicts = [Verdict(missing=("B",)), Verdict(missing=("B",))]
    graph = _loop_graph(verdicts, max_rounds=2, calls=calls)
    state = asyncio.run(graph.ainvoke({"question": "Q", "cost_usd": 0.0}))
    assert [c.split()[0] for c in calls] == ["check", "research", "check", "research", "answer"]
    assert state["rounds"] == 2
