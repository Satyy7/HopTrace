"""Versioned generator prompts.

A prompt is identified by its name, and a name always means the same text: runs record the
name and its SHA-256, and a test pins every hash, so editing a prompt that runs already used
fails the tests. To change wording, add a new version (``...-v2``) instead.

All prompts ask for the short answer alone and for the exact abstention phrase, which is
what the rule-based answer scorer expects.
"""

import hashlib
import json
from dataclasses import dataclass

from app.data.multihop import NULL_ANSWER


@dataclass(frozen=True)
class Prompt:
    """A system message plus a user template with a ``{question}`` placeholder."""

    name: str
    system: str
    user: str

    def messages(self, question: str) -> list[dict[str, str]]:
        """Chat messages for one question."""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.format(question=question)},
        ]

    def sha256(self) -> str:
        """Hash of the prompt text (system and user template)."""
        canonical = json.dumps({"system": self.system, "user": self.user}, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


CLOSED_BOOK_V1 = Prompt(
    name="closed-book-v1",
    system=(
        "You answer questions about news stories. No documents are provided: answer from "
        "what you already know.\n"
        "Reply with the answer alone: a name, a short phrase, or Yes or No. Do not explain.\n"
        f"If you do not know the answer, reply exactly: {NULL_ANSWER}"
    ),
    user="Question: {question}\nAnswer:",
)

PROMPTS: dict[str, Prompt] = {p.name: p for p in (CLOSED_BOOK_V1,)}


def get_prompt(name: str) -> Prompt:
    """Return the prompt called ``name``."""
    if name not in PROMPTS:
        raise KeyError(f"unknown prompt {name!r}; choose one of {', '.join(PROMPTS)}")
    return PROMPTS[name]
