"""Descriptive statistics and deterministic samples for a validated MultiHop-RAG dataset."""

import random
import statistics
from collections import Counter
from typing import Any

from app.data.multihop import Dataset, Query, QueryType

TOP_ANSWERS = 5


def _distribution(values: list[int]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(values).items())}


def _quantiles(values: list[int]) -> dict[str, float]:
    deciles = statistics.quantiles(values, n=10)
    return {
        "min": min(values),
        "p10": deciles[0],
        "median": statistics.median(values),
        "p90": deciles[-1],
        "max": max(values),
    }


def query_type_stats(queries: list[Query]) -> dict[str, Any]:
    """Summarize one query type: evidence and document counts per query, and answer shape.

    ``yes_no_share`` folds case only ("Yes", "no", "No"); full answer normalization is the
    answer metric's job, so the raw top answers are reported alongside it.
    """
    answers = Counter(q.answer for q in queries)
    facts = [len(e.fact.split()) for q in queries for e in q.evidence_list]
    return {
        "n": len(queries),
        "evidence_per_query": _distribution([len(q.evidence_list) for q in queries]),
        "docs_per_query": _distribution([len({e.url for e in q.evidence_list}) for q in queries]),
        "fact_words_median": statistics.median(facts) if facts else None,
        "yes_no_share": sum(answers[a] for a in answers if a.casefold() in {"yes", "no"})
        / len(queries),
        "distinct_answers": len(answers),
        "top_answers": answers.most_common(TOP_ANSWERS),
    }


def dataset_stats(dataset: Dataset) -> dict[str, Any]:
    """Corpus shape, per-query-type summaries and evidence coverage for ``dataset``."""
    articles = dataset.articles
    evidence = [e for q in dataset.queries for e in q.evidence_list]
    by_type = {t: [q for q in dataset.queries if q.question_type is t] for t in QueryType}
    return {
        "corpus": {
            "articles": len(articles),
            "sources": len({a.source for a in articles}),
            "categories": dict(Counter(a.category for a in articles).most_common()),
            "published_min": min(a.published_at for a in articles).isoformat(),
            "published_max": max(a.published_at for a in articles).isoformat(),
            "missing_author": sum(a.author is None for a in articles),
            "body_words": _quantiles([len(a.body.split()) for a in articles]),
        },
        "queries": {
            "total": len(dataset.queries),
            "by_type": {str(t): query_type_stats(qs) for t, qs in by_type.items()},
        },
        "evidence": {
            "facts": len(evidence),
            "articles_cited": len({e.url for e in evidence}),
            # A fact that occurs more than once in its article cannot be located by text alone.
            "facts_repeated_in_body": sum(
                dataset.article_by_url[e.url].body.count(e.fact) > 1 for e in evidence
            ),
        },
    }


def sample_queries(dataset: Dataset, n: int = 5, seed: int = 0) -> list[Query]:
    """Pick ``n`` queries deterministically: one per type first, then answerable extras."""
    shuffled = list(dataset.queries)
    random.Random(seed).shuffle(shuffled)
    picked: list[Query] = []
    for query_type in QueryType:
        picked += [q for q in shuffled if q.question_type is query_type][:1]
    extras = [q for q in shuffled if q not in picked and q.question_type is not QueryType.NULL]
    return (picked + extras)[:n]
