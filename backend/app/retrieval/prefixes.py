r"""Query instruction formats for each embedder, exactly as their model cards specify.

Both models are asymmetric: queries get an instruction, documents are embedded as-is.
- BAAI/bge-base-en-v1.5 card: "Represent this sentence for searching relevant passages: "
  (trailing space included), added to queries only, never to passages.
- Qwen/Qwen3-Embedding-8B card: f'Instruct: {task_description}\nQuery:{query}'
  (no space after "Query:"); documents need no instruction. Omitting the instruction costs
  roughly 1-5% retrieval quality according to the card.
"""

from collections.abc import Callable

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QWEN3_DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"


def bge_query(query: str) -> str:
    """Format a retrieval query for bge-base-en-v1.5."""
    return f"{BGE_QUERY_INSTRUCTION}{query}"


def qwen3_query(query: str, task: str = QWEN3_DEFAULT_TASK) -> str:
    r"""Format a retrieval query for Qwen3-Embedding (``Instruct: ...\nQuery:...``)."""
    return f"Instruct: {task}\nQuery:{query}"


QUERY_FORMATTERS: dict[str, Callable[[str], str]] = {
    "BAAI/bge-base-en-v1.5": bge_query,
    "qwen/qwen3-embedding-8b": qwen3_query,
}


def format_query(model: str, query: str) -> str:
    """Return ``query`` formatted for ``model``; unknown models fail loudly, never silently."""
    if model not in QUERY_FORMATTERS:
        raise KeyError(f"no query format registered for embedder {model!r}")
    return QUERY_FORMATTERS[model](query)
