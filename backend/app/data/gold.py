"""Map gold evidence facts to chunks by character offsets.

Rule: a chunk is gold for a fact if it covers at least half of the fact's characters at any
occurrence of the fact in its article (a few facts occur more than once, and the dataset does
not say which occurrence was meant). Doc-level relevance is simply the fact's article.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.data.chunking import Chunk
from app.data.multihop import Article, Query

COVERAGE_THRESHOLD = 0.5


@dataclass(frozen=True)
class GoldFact:
    """One evidence fact of a query, with its article and the chunks that count as gold."""

    fact_index: int
    doc_id: str
    chunk_ids: tuple[str, ...]


def occurrences(body: str, fact: str) -> list[int]:
    """Return every start offset of ``fact`` in ``body`` (overlapping matches included)."""
    found, at = [], body.find(fact)
    while at != -1:
        found.append(at)
        at = body.find(fact, at + 1)
    return found


def gold_chunk_ids(body: str, fact: str, chunks: Sequence[Chunk]) -> tuple[str, ...]:
    """IDs of ``chunks`` covering at least ``COVERAGE_THRESHOLD`` of ``fact`` somewhere."""
    gold = []
    for chunk in chunks:
        for at in occurrences(body, fact):
            covered = min(chunk.end, at + len(fact)) - max(chunk.start, at)
            if covered >= COVERAGE_THRESHOLD * len(fact):
                gold.append(chunk.chunk_id)
                break
    return tuple(gold)


def gold_for_query(
    query: Query,
    article_by_url: Mapping[str, Article],
    chunks_by_doc: Mapping[str, Sequence[Chunk]],
) -> list[GoldFact]:
    """Gold facts of ``query`` in evidence order; empty for null queries."""
    facts = []
    for i, evidence in enumerate(query.evidence_list):
        article = article_by_url[evidence.url]
        chunk_ids = gold_chunk_ids(article.body, evidence.fact, chunks_by_doc[article.doc_id])
        facts.append(GoldFact(i, article.doc_id, chunk_ids))
    return facts
