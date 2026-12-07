"""The agent as a LangGraph state graph.

Nodes get their work as injected async functions, so the graph's shape (which node runs
after which, and what state each adds) is tested without models or a vector store.

Graph: ``decompose`` -> ``retrieve`` (-> ``answer``) -> end.
"""

from collections.abc import Awaitable, Callable
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

Decompose = Callable[[str], Awaitable[tuple[tuple[str, ...], float]]]
Retrieve = Callable[[str, tuple[str, ...]], Awaitable[tuple[tuple[str, ...], float]]]
Answer = Callable[[str, tuple[str, ...]], Awaitable[tuple[str, float]]]


class AgentState(TypedDict, total=False):
    """What the graph knows about one question; ``cost_usd`` sums over nodes."""

    question: str
    claims: tuple[str, ...]
    ranking: tuple[str, ...]
    answer: str
    cost_usd: Annotated[float, add]


def build_graph(
    decompose: Decompose, retrieve: Retrieve, answer: Answer | None = None
) -> CompiledStateGraph:
    """Compile decompose -> retrieve, then -> answer if ``answer`` is given.

    ``decompose(question)`` returns the search queries and their cost; ``retrieve(question,
    claims)`` the merged chunk ranking and its cost; ``answer(question, ranking)`` the
    answer and its cost.
    """

    async def decompose_node(state: AgentState) -> dict[str, Any]:
        claims, cost = await decompose(state["question"])
        return {"claims": claims, "cost_usd": cost}

    async def retrieve_node(state: AgentState) -> dict[str, Any]:
        ranking, cost = await retrieve(state["question"], state["claims"])
        return {"ranking": ranking, "cost_usd": cost}

    graph = StateGraph(AgentState)
    graph.add_node("decompose", decompose_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "retrieve")
    if answer is None:
        graph.add_edge("retrieve", END)
        return graph.compile()

    async def answer_node(state: AgentState) -> dict[str, Any]:
        text, cost = await answer(state["question"], state["ranking"])
        return {"answer": text, "cost_usd": cost}

    graph.add_node("answer", answer_node)
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
