"""Versioned generator prompts.

A prompt is identified by its name, and a name always means the same text: runs record the
name and its SHA-256, and a test pins every hash, so editing a prompt that runs already used
fails the tests. To change wording, add a new version (``...-v2``) instead.

All prompts ask for the short answer alone and for the exact abstention phrase, which is
what the rule-based answer scorer expects. Prompts with a ``context_header`` take retrieved
excerpts; each excerpt is rendered with that header (number, source, time, title, text).
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from app.data.multihop import NULL_ANSWER


@dataclass(frozen=True)
class Excerpt:
    """One retrieved chunk with the metadata of its article."""

    source: str
    published_at: datetime
    title: str
    text: str


@dataclass(frozen=True)
class Prompt:
    """A system message, a user template and, for RAG prompts, an excerpt template."""

    name: str
    system: str
    user: str
    context_header: str = ""

    @property
    def uses_context(self) -> bool:
        """Whether the prompt takes retrieved excerpts."""
        return bool(self.context_header)

    def render_context(self, excerpts: Sequence[Excerpt]) -> str:
        """Render ``excerpts`` numbered from 1, in the given (rank) order."""
        return "\n\n".join(
            self.context_header.format(
                n=n,
                source=e.source,
                published=e.published_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                title=e.title,
                text=e.text,
            )
            for n, e in enumerate(excerpts, start=1)
        )

    def messages(self, question: str, excerpts: Sequence[Excerpt] = ()) -> list[dict[str, str]]:
        """Chat messages for one question (and its excerpts, for RAG prompts)."""
        if excerpts and not self.uses_context:
            raise ValueError(f"prompt {self.name} takes no context")
        user = self.user.format(question=question, context=self.render_context(excerpts))
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    def sha256(self) -> str:
        """Hash of the prompt text (system, user template and excerpt template, if any)."""
        parts = {"system": self.system, "user": self.user}
        if self.context_header:
            parts["context_header"] = self.context_header
        canonical = json.dumps(parts, sort_keys=True)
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

RAG_V1 = Prompt(
    name="rag-v1",
    system=(
        "You answer questions about news stories using only the numbered excerpts provided. "
        "Each excerpt shows its source, publication time and article title.\n"
        "Reply with the answer alone: a name, a short phrase, or Yes or No. Do not explain.\n"
        f"If the excerpts do not contain the answer, reply exactly: {NULL_ANSWER}"
    ),
    user="Excerpts:\n{context}\n\nQuestion: {question}\nAnswer:",
    context_header="[{n}] {source} | {published} | {title}\n{text}",
)

RAG_V2 = Prompt(
    name="rag-v2",
    system=(
        "You answer questions about news stories using only the numbered excerpts provided. "
        "Each excerpt shows its source, publication time and article title.\n"
        "Reply with the answer alone: a name, a short phrase, or Yes or No. Do not explain.\n"
        "Yes/no questions often combine several claims about one or more reports, such as "
        '"Did A report X, while B reported Y?" or "Was there a change between the earlier '
        'and the later report?". Answer Yes only if the excerpts support every part. If the '
        "excerpts cover the reports the question refers to but do not support some part, "
        "answer No.\n"
        "If the excerpts do not cover the reports or subject the question asks about, reply "
        f"exactly: {NULL_ANSWER}"
    ),
    user=RAG_V1.user,
    context_header=RAG_V1.context_header,
)

PROMPTS: dict[str, Prompt] = {p.name: p for p in (CLOSED_BOOK_V1, RAG_V1, RAG_V2)}


def get_prompt(name: str) -> Prompt:
    """Return the prompt called ``name``."""
    if name not in PROMPTS:
        raise KeyError(f"unknown prompt {name!r}; choose one of {', '.join(PROMPTS)}")
    return PROMPTS[name]
