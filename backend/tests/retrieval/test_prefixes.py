import pytest

from app.retrieval.prefixes import (
    BGE_QUERY_INSTRUCTION,
    QUERY_FORMATTERS,
    QWEN3_DEFAULT_TASK,
    bge_query,
    format_query,
    qwen3_query,
)


def test_bge_instruction_matches_model_card_exactly() -> None:
    assert BGE_QUERY_INSTRUCTION == "Represent this sentence for searching relevant passages: "
    assert BGE_QUERY_INSTRUCTION.endswith(": ")  # trailing space is part of the instruction
    assert bge_query("who won?") == (
        "Represent this sentence for searching relevant passages: who won?"
    )


def test_qwen3_format_matches_model_card_exactly() -> None:
    assert qwen3_query("who won?") == (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query"
        "\nQuery:who won?"  # no space after "Query:"
    )
    assert qwen3_query("q", task="T") == "Instruct: T\nQuery:q"
    assert QWEN3_DEFAULT_TASK.endswith("answer the query")


@pytest.mark.parametrize("model", sorted(QUERY_FORMATTERS))
def test_every_embedder_prefixes_queries(model: str) -> None:
    formatted = format_query(model, "q")
    assert formatted != "q"
    assert formatted.endswith("q")


def test_both_project_embedders_are_registered() -> None:
    assert set(QUERY_FORMATTERS) == {"BAAI/bge-base-en-v1.5", "qwen/qwen3-embedding-8b"}


def test_unknown_embedder_fails_loudly() -> None:
    with pytest.raises(KeyError, match="no query format"):
        format_query("some/other-model", "q")
