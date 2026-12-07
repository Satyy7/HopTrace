from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.data.multihop import NULL_ANSWER
from app.generation.prompts import (
    CLOSED_BOOK_V1,
    PROMPTS,
    RAG_V1,
    RAG_V3,
    Excerpt,
    get_prompt,
)

# Runs record a prompt by name. Editing a used prompt must fail here: add a new version.
PINNED = {
    "closed-book-v1": "21135f146ffe5093144b1f7821581a9adc730ca807960cf17870a260217616cd",
    "rag-v1": "627c034d21d996aacfb374c856dccca63956c38152e410da37265a2bf50014de",
    "rag-v2": "91528161925595262e698aaaa0bf3d6f697bd97c949a2d47645fd2641aa51336",
    "rag-v3": "c0fb38f2b256218b79aaba1a321c9441a49b13e18b2b13bfded00c988c049e48",
    "rag-v4": "35756a6434df63141ad7563bc5308b4653c5bbcdb993ea1f06438be54d0de501",
}


def test_rag_prompt_numbers_excerpts_with_source_time_and_title() -> None:
    excerpts = [
        Excerpt("TechCrunch", datetime(2023, 10, 1, 9, 30, tzinfo=UTC), "T1", "Body {one}."),
        Excerpt(
            "Wired", datetime(2023, 10, 2, 7, 0, tzinfo=timezone(timedelta(hours=2))), "T2", "B2"
        ),
    ]
    _, user = RAG_V1.messages("Who?", excerpts)
    assert user["content"] == (
        "Excerpts:\n"
        "[1] TechCrunch | 2023-10-01 09:30 UTC | T1\nBody {one}.\n\n"
        "[2] Wired | 2023-10-02 05:00 UTC | T2\nB2\n\n"
        "Question: Who?\nAnswer:"
    )
    assert RAG_V1.uses_context and not CLOSED_BOOK_V1.uses_context
    with pytest.raises(ValueError, match="takes no context"):
        CLOSED_BOOK_V1.messages("Who?", excerpts)


def test_every_prompt_is_pinned_and_unchanged() -> None:
    assert {name: p.sha256() for name, p in PROMPTS.items()} == PINNED


def test_messages_fill_the_question_literally() -> None:
    question = "Did {braces} survive?"
    system, user = CLOSED_BOOK_V1.messages(question)
    assert system["role"] == "system" and user["role"] == "user"
    assert user["content"] == "Question: Did {braces} survive?\nAnswer:"


def test_prompts_require_the_exact_abstention_phrase() -> None:
    for prompt in PROMPTS.values():
        assert f"reply exactly: {NULL_ANSWER}" in prompt.system


def test_unknown_prompt_is_rejected() -> None:
    assert get_prompt("closed-book-v1") is CLOSED_BOOK_V1
    with pytest.raises(KeyError, match="unknown prompt 'nope'"):
        get_prompt("nope")


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("[1] Wired: rates rose\n[2] Fortune: rates fell\nAnswer: No", "No"),
        ("notes\n**Answer:** Sam Bankman-Fried\n", "Sam Bankman-Fried"),
        ("answer: early\nANSWER: Insufficient information.", "Insufficient information."),
        ("[1] Wired: rates rose", "[1] Wired: rates rose"),  # cut off: the reply as-is
    ],
)
def test_final_answer_reads_the_last_answer_line(reply: str, answer: str) -> None:
    assert RAG_V3.final_answer(reply) == answer
    assert RAG_V1.final_answer("  Yes \n") == "Yes"  # no marker: the stripped reply
