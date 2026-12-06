"""Sentence-packed chunking measured in bge tokens, with exact character offsets.

Each article body is split into sentences (never across a paragraph break). Whole sentences
are then packed greedily into chunks of at most ``max_tokens`` tokens, without overlap. A
sentence longer than the limit is cut into token windows. Every chunk is an exact slice
``body[start:end]``, so gold facts can be mapped to chunks by character offsets.
"""

import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from app.data.multihop import Article
from app.local_models import LOCAL_EMBEDDER, resolve_snapshot

MAX_TOKENS = 256
# A sentence ends at . ! or ? (optionally followed by a closing quote or bracket), then
# whitespace, then something that can start a sentence.
_CLOSE = "\"')\N{RIGHT DOUBLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}"
_OPEN = "\"'(\N{LEFT DOUBLE QUOTATION MARK}\N{LEFT SINGLE QUOTATION MARK}"
_SENTENCE_BREAK = re.compile(rf"[.!?][{_CLOSE}]?\s+(?=[{_OPEN}]?[A-Z0-9])")
_LINE = re.compile(r"[^\n]+")


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of one article body."""

    chunk_id: str
    doc_id: str
    position: int
    start: int
    end: int
    n_tokens: int
    text: str


def doc_id_of(chunk_id: str) -> str:
    """Return the document ID of a ``<doc_id>:<position>`` chunk ID."""
    doc_id, sep, position = chunk_id.rpartition(":")
    if not sep or not doc_id or not position.isdigit():
        raise ValueError(f"not a chunk ID: {chunk_id!r}")
    return doc_id


def tokenizer_file(models_dir: Path) -> Path:
    """Path of the local embedder's ``tokenizer.json``, so chunk token counts match it."""
    return resolve_snapshot(models_dir, LOCAL_EMBEDDER) / "tokenizer.json"


def load_tokenizer(path: Path) -> Tokenizer:
    """Load a ``tokenizer.json`` (read-only) with truncation and padding turned off."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def sentence_spans(body: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character spans of sentences; none crosses a line break."""
    spans = []
    for line in _LINE.finditer(body):
        cut = line.start()
        for brk in _SENTENCE_BREAK.finditer(line.group()):
            spans.append((cut, line.start() + brk.start() + len(brk.group().rstrip())))
            cut = line.start() + brk.end()
        spans.append((cut, line.end()))
    return [(s, e) for s, e in (_strip(body, s, e) for s, e in spans) if s < e]


def _strip(body: str, start: int, end: int) -> tuple[int, int]:
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    return start, end


def chunk_spans(
    body: str, offsets: list[tuple[int, int]], max_tokens: int = MAX_TOKENS
) -> list[tuple[int, int, int]]:
    """Pack sentences of ``body`` into ``(start, end, n_tokens)`` chunks of <= ``max_tokens``.

    ``offsets`` are the tokenizer's character offsets for ``body`` encoded without special
    tokens. Token counts are exact: the number of tokens whose start falls inside the span.
    """
    starts = [s for s, _ in offsets]

    def first_token(char: int) -> int:
        return bisect_left(starts, char)

    pieces: list[tuple[int, int]] = []
    for start, end in sentence_spans(body):
        lo, hi = first_token(start), first_token(end)
        if hi - lo <= max_tokens:
            pieces.append((start, end))
            continue
        for j in range(lo, hi, max_tokens):  # oversize sentence: plain token windows
            pieces.append((offsets[j][0], offsets[min(j + max_tokens, hi) - 1][1]))

    chunks: list[tuple[int, int, int]] = []
    for start, end in pieces:
        if chunks:
            prev_start, _, _ = chunks[-1]
            merged = first_token(end) - first_token(prev_start)
            if merged <= max_tokens:
                chunks[-1] = (prev_start, end, merged)
                continue
        chunks.append((start, end, first_token(end) - first_token(start)))
    return chunks


def chunk_article(
    article: Article, tokenizer: Tokenizer, max_tokens: int = MAX_TOKENS
) -> list[Chunk]:
    """Split one article into ``Chunk`` records with IDs ``<doc_id>:<position>``."""
    offsets = tokenizer.encode(article.body, add_special_tokens=False).offsets
    return [
        Chunk(
            chunk_id=f"{article.doc_id}:{i:03d}",
            doc_id=article.doc_id,
            position=i,
            start=start,
            end=end,
            n_tokens=n_tokens,
            text=article.body[start:end],
        )
        for i, (start, end, n_tokens) in enumerate(chunk_spans(article.body, offsets, max_tokens))
    ]
