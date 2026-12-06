"""Typed loading and integrity checks for the MultiHop-RAG corpus and queries."""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from app.data.download import CORPUS_FILE, QUERIES_FILE

EXPECTED_ARTICLES = 609
EXPECTED_QUERIES = 2556
NULL_ANSWER = "Insufficient information."
MIN_EVIDENCE = 2


class QueryType(StrEnum):
    """The four MultiHop-RAG query types, valued as spelled in the dataset."""

    INFERENCE = "inference_query"
    COMPARISON = "comparison_query"
    TEMPORAL = "temporal_query"
    NULL = "null_query"


class _Record(BaseModel):
    # extra="forbid" turns any upstream schema change into a load error instead of silent drift.
    model_config = ConfigDict(frozen=True, extra="forbid")


class Article(_Record):
    """One news article from the corpus."""

    title: str
    author: str | None
    source: str
    category: str
    published_at: datetime
    url: str
    body: str

    @property
    def doc_id(self) -> str:
        """Stable ID derived from the URL, which is unique in the corpus."""
        return "d-" + hashlib.sha256(self.url.encode("utf-8")).hexdigest()[:12]


class Evidence(_Record):
    """A gold fact: a verbatim span of one article's body, plus that article's metadata."""

    title: str
    author: str | None
    source: str
    category: str
    published_at: datetime
    url: str
    fact: str


class Query(_Record):
    """One question with its gold answer and evidence (empty for null queries)."""

    query: str
    answer: str
    question_type: QueryType
    evidence_list: tuple[Evidence, ...]

    @property
    def qid(self) -> str:
        """Stable ID derived from the question text, independent of file order."""
        return "q-" + hashlib.sha256(self.query.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Dataset:
    """The loaded corpus and queries."""

    articles: tuple[Article, ...]
    queries: tuple[Query, ...]

    @cached_property
    def article_by_url(self) -> dict[str, Article]:
        """Articles keyed by URL (the join key used by every evidence record)."""
        return {article.url: article for article in self.articles}


def load_dataset(raw_dir: Path) -> Dataset:
    """Parse ``corpus.json`` and ``MultiHopRAG.json`` from ``raw_dir`` into typed records."""
    articles = TypeAdapter(tuple[Article, ...]).validate_json((raw_dir / CORPUS_FILE).read_bytes())
    queries = TypeAdapter(tuple[Query, ...]).validate_json((raw_dir / QUERIES_FILE).read_bytes())
    return Dataset(articles, queries)


def _duplicates(values: list[str]) -> int:
    return len(values) - len(set(values))


def validate(
    dataset: Dataset,
    *,
    expected_articles: int = EXPECTED_ARTICLES,
    expected_queries: int = EXPECTED_QUERIES,
) -> list[str]:
    """Return every integrity problem found; an empty list means the dataset is usable.

    Checks counts, uniqueness of IDs and join keys, null-query shape, and that each evidence
    record resolves to exactly one article with matching metadata and a verbatim fact.
    """
    problems = []
    if len(dataset.articles) != expected_articles:
        problems.append(f"expected {expected_articles} articles, found {len(dataset.articles)}")
    if len(dataset.queries) != expected_queries:
        problems.append(f"expected {expected_queries} queries, found {len(dataset.queries)}")

    for name, values in (
        ("article url", [a.url for a in dataset.articles]),
        ("article title", [a.title for a in dataset.articles]),
        ("doc_id", [a.doc_id for a in dataset.articles]),
        ("query text", [q.query for q in dataset.queries]),
        ("qid", [q.qid for q in dataset.queries]),
    ):
        if count := _duplicates(values):
            problems.append(f"{count} duplicate {name}(s)")

    metadata = ("title", "author", "source", "category", "published_at")
    for query in dataset.queries:
        if query.question_type is QueryType.NULL:
            if query.evidence_list or query.answer != NULL_ANSWER:
                problems.append(
                    f"{query.qid}: null query must have no evidence and answer {NULL_ANSWER!r}"
                )
            continue
        if len(query.evidence_list) < MIN_EVIDENCE:
            problems.append(f"{query.qid}: {len(query.evidence_list)} evidence item(s)")
        if not query.answer.strip():
            problems.append(f"{query.qid}: empty answer")
        for evidence in query.evidence_list:
            article = dataset.article_by_url.get(evidence.url)
            if article is None:
                problems.append(f"{query.qid}: evidence url not in corpus: {evidence.url}")
                continue
            mismatched = [k for k in metadata if getattr(article, k) != getattr(evidence, k)]
            if mismatched:
                problems.append(f"{query.qid}: evidence metadata differs on {mismatched}")
            if evidence.fact not in article.body:
                problems.append(f"{query.qid}: fact not found verbatim in {article.doc_id}")
    return problems
