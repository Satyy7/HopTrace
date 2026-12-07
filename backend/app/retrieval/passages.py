"""The text a retriever indexes for each chunk: the chunk as-is, or with its article header.

A chunk from the middle of an article rarely repeats the outlet, date or headline, yet
questions name all three. The header puts them back into every chunk's text.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from app.data.chunking import Chunk
from app.data.multihop import Article

Headers = Literal["outlet-day-title"]

PLAIN = "chunk text as-is"
# Recorded in index inputs, so a headed index gets its own content hash.
PASSAGE_TEXT: dict[Headers, str] = {
    "outlet-day-title": "outlet | UTC publication day | title, newline, chunk text",
}


def with_header(source: str, published_at: datetime, title: str, text: str) -> str:
    """Prefix ``text`` with ``outlet | YYYY-MM-DD | title`` (UTC day) on its own line."""
    day = published_at.astimezone(UTC).date().isoformat()
    return f"{source} | {day} | {title}\n{text}"


def passage_texts(
    chunks: Sequence[Chunk], articles: Mapping[str, Article], headers: Headers | None
) -> list[str]:
    """Each chunk's indexed text, in chunk order."""
    if headers is None:
        return [c.text for c in chunks]
    return [
        with_header(
            articles[c.doc_id].source,
            articles[c.doc_id].published_at,
            articles[c.doc_id].title,
            c.text,
        )
        for c in chunks
    ]


def passage_description(headers: Headers | None) -> str:
    """How the indexed text was formed, for index inputs and manifests."""
    return PLAIN if headers is None else PASSAGE_TEXT[headers]
