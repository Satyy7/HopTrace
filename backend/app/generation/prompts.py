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
    """A system message, a user template and, for RAG prompts, an excerpt template.

    With an ``answer_marker``, the reply has notes first and the answer on a line that
    starts with the marker; ``final_answer`` reads it.
    """

    name: str
    system: str
    user: str
    context_header: str = ""
    answer_marker: str = ""

    @property
    def uses_context(self) -> bool:
        """Whether the prompt takes retrieved excerpts."""
        return bool(self.context_header)

    def final_answer(self, reply: str) -> str:
        """Return the short answer in ``reply``: after the last marker line, if any.

        A reply without a marker line (cut off, say) is returned whole, stripped.
        """
        if self.answer_marker:
            marker = self.answer_marker.casefold()
            for line in reversed(reply.splitlines()):
                text = line.strip().strip("*").strip()
                if text.casefold().startswith(marker):
                    return text[len(marker) :].strip().strip("*").strip()
        return reply.strip()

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
        if self.answer_marker:
            parts["answer_marker"] = self.answer_marker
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

RAG_V3 = Prompt(
    name="rag-v3",
    system=(
        "You answer questions about news stories using only the numbered excerpts provided. "
        "Each excerpt shows its source, publication time and article title.\n"
        "First write one short line for each report the question refers to: the numbers "
        "of the excerpts from that report and the fact the question needs from it, or "
        "'not found'. Compare the facts and dates the question asks about.\n"
        "Then write a last line that starts with 'Answer:' followed by the answer alone: a "
        "name, a short phrase, or Yes or No.\n"
        "If the excerpts do not contain the answer, write 'Answer:' and reply exactly: "
        f"{NULL_ANSWER}"
    ),
    user="Excerpts:\n{context}\n\nQuestion: {question}\nNotes:",
    context_header=RAG_V1.context_header,
    answer_marker="Answer:",
)

RAG_V4 = Prompt(
    name="rag-v4",
    system=(
        "You answer questions about news stories using only the numbered excerpts provided. "
        "Each excerpt shows its source, publication time and article title.\n"
        "Before answering, write at most 4 short notes, one for each report the question "
        "refers to (not one per excerpt). Each note gives the excerpt numbers, then the "
        "fact the question needs from that report in at most 15 words, or 'not found'.\n"
        "Then write a last line that starts with 'Answer:' followed by the answer alone: a "
        "name, a short phrase, or Yes or No. Do not explain.\n"
        "If the excerpts do not contain the answer, write 'Answer:' and reply exactly: "
        f"{NULL_ANSWER}"
    ),
    user=RAG_V3.user,
    context_header=RAG_V1.context_header,
    answer_marker="Answer:",
)

PROMPTS: dict[str, Prompt] = {p.name: p for p in (CLOSED_BOOK_V1, RAG_V1, RAG_V2, RAG_V3, RAG_V4)}


def get_prompt(name: str) -> Prompt:
    """Return the prompt called ``name``."""
    if name not in PROMPTS:
        raise KeyError(f"unknown prompt {name!r}; choose one of {', '.join(PROMPTS)}")
    return PROMPTS[name]
