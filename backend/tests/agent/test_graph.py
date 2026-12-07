import asyncio

from app.agent.graph import build_graph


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
