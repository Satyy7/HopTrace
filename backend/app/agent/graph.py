"""The agent as a LangGraph state graph.

Nodes get their work as injected async functions, so the graph's shape (which node runs
after which, and what state each adds) is tested without models or a vector store.

Graph: ``decompose`` -> ``retrieve`` (-> ``check`` <-> ``research``) (-> ``answer``) -> end.
With a ``Correction``, ``check`` reads the top excerpts; while it names missing reports
and rounds remain, ``research`` searches for them and the new ranking is checked again
(the last search is not checked).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.check import Verdict

Decompose = Callable[[str], Awaitable[tuple[tuple[str, ...], float]]]
Retrieve = Callable[[str, tuple[str, ...]], Awaitable[tuple[tuple[str, ...], float]]]
Check = Callable[[str, tuple[str, ...], tuple[str, ...]], Awaitable[tuple[Verdict, float]]]
Research = Callable[[Verdict, tuple[str, ...]], Awaitable[tuple[tuple[str, ...], float]]]
Answer = Callable[[str, tuple[str, ...]], Awaitable[tuple[str, float]]]


@dataclass(frozen=True)
class Correction:
    """The evidence loop and its limit of ``max_rounds`` searches.

    ``check(question, claims, ranking)`` returns a verdict and its cost;
    ``research(verdict, ranking)`` the new ranking and its cost.
    """

    check: Check
    research: Research
    max_rounds: int


class AgentState(TypedDict, total=False):
    """What the graph knows about one question; ``cost_usd`` and ``trail`` add up."""

    question: str
    claims: tuple[str, ...]
    ranking: tuple[str, ...]
    verdict: Verdict
    rounds: int
    trail: Annotated[list[dict[str, Any]], add]
    answer: str
    cost_usd: Annotated[float, add]


def build_graph(
    decompose: Decompose,
    retrieve: Retrieve,
    answer: Answer | None = None,
    correction: Correction | None = None,
) -> CompiledStateGraph:
    """Compile decompose -> retrieve, then the evidence loop and -> answer if given.

    ``decompose(question)`` returns the search queries and their cost; ``retrieve(question,
    claims)`` the merged chunk ranking and its cost; ``answer(question, ranking)`` the
    answer and its cost. Each check adds ``{"missing": [...]}`` to ``trail``, each search
    ``{"ranking_changed": bool}``.
    """

    async def decompose_node(state: AgentState) -> dict[str, Any]:
        claims, cost = await decompose(state["question"])
        return {"claims": claims, "cost_usd": cost}

    async def retrieve_node(state: AgentState) -> dict[str, Any]:
        ranking, cost = await retrieve(state["question"], state["claims"])
        return {"ranking": ranking, "rounds": 0, "trail": [], "cost_usd": cost}

    graph = StateGraph(AgentState)
    graph.add_node("decompose", decompose_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "retrieve")
    last = "answer" if answer is not None else END
    if correction is None:
        graph.add_edge("retrieve", last)
    else:
        _add_correction(graph, correction, last)
    if answer is not None:

        async def answer_node(state: AgentState) -> dict[str, Any]:
            text, cost = await answer(state["question"], state["ranking"])
            return {"answer": text, "cost_usd": cost}

        graph.add_node("answer", answer_node)
        graph.add_edge("answer", END)
    return graph.compile()


def _add_correction(graph: StateGraph, correction: Correction, last: str) -> None:
    async def check_node(state: AgentState) -> dict[str, Any]:
        claims = state["claims"] or (state["question"],)
        verdict, cost = await correction.check(state["question"], claims, state["ranking"])
        return {"verdict": verdict, "trail": [{"missing": list(verdict.missing)}], "cost_usd": cost}

    async def research_node(state: AgentState) -> dict[str, Any]:
        ranking, cost = await correction.research(state["verdict"], state["ranking"])
        return {
            "ranking": ranking,
            "rounds": state["rounds"] + 1,
            "trail": [{"ranking_changed": ranking != state["ranking"]}],
            "cost_usd": cost,
        }

    def after_check(state: AgentState) -> str:
        return "research" if state["verdict"].missing else last

    def after_research(state: AgentState) -> str:
        return "check" if state["rounds"] < correction.max_rounds else last

    graph.add_node("check", check_node)
    graph.add_node("research", research_node)
    graph.add_edge("retrieve", "check")
    graph.add_conditional_edges("check", after_check, ["research", last])
    graph.add_conditional_edges("research", after_research, ["check", last])
