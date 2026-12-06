import pytest

from app.data.multihop import NULL_ANSWER
from app.generation.prompts import CLOSED_BOOK_V1, PROMPTS, get_prompt

# Runs record a prompt by name. Editing a used prompt must fail here: add a new version.
PINNED = {
    "closed-book-v1": "21135f146ffe5093144b1f7821581a9adc730ca807960cf17870a260217616cd",
}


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
