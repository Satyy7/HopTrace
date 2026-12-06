"""Retrieval metrics with binary relevance, at document and chunk level.

Generic metrics take a ranking (best first, no duplicates) and a non-empty set of relevant
items:

- ``recall_at_k``: fraction of relevant items in the top ``k``.
- ``complete_at_k``: 1.0 if every relevant item is in the top ``k``, else 0.0.
- ``reciprocal_rank``: 1 / rank of the first relevant item (0.0 if none within ``k``).
- ``ndcg_at_k``: DCG with gain 1 / log2(rank + 1), divided by the ideal DCG for
  ``min(len(relevant), k)`` hits. This is trec_eval's ``ndcg_cut``.

Per query, ``query_metrics`` applies them at two levels:

- **Doc level:** the retrieved chunks become a ranking of distinct documents in order of
  first appearance; the relevant items are the gold facts' documents. ``doc_complete@10``
  (evidence-complete Recall@10) is the headline metric.
- **Chunk level:** recall and completeness count *facts*: a fact is covered if any of its
  gold chunks is in the top ``k``, so a fact that straddles two chunks counts once. MRR and
  nDCG use the union of all gold chunks as the relevant set.

Null queries have no evidence and are excluded from retrieval metrics: passing one raises.
"""

import math
from collections.abc import Collection, Sequence

from app.data.chunking import doc_id_of
from app.data.gold import GoldFact

KS = (1, 5, 10, 20)
NDCG_K = 10


def _check(ranking: Sequence[str], relevant: Collection[str]) -> None:
    if not relevant:
        raise ValueError("relevant set is empty; exclude queries without evidence")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking contains duplicates")


def recall_at_k(ranking: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of ``relevant`` found in ``ranking[:k]``."""
    _check(ranking, relevant)
    return len(set(ranking[:k]) & set(relevant)) / len(set(relevant))


def complete_at_k(ranking: Sequence[str], relevant: Collection[str], k: int) -> float:
    """1.0 if all of ``relevant`` is in ``ranking[:k]``, else 0.0."""
    _check(ranking, relevant)
    return float(set(relevant) <= set(ranking[:k]))


def reciprocal_rank(
    ranking: Sequence[str], relevant: Collection[str], k: int | None = None
) -> float:
    """1 / rank of the first relevant item within ``ranking[:k]`` (whole ranking if None)."""
    _check(ranking, relevant)
    wanted = set(relevant)
    for rank, item in enumerate(ranking[:k], start=1):
        if item in wanted:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Binary-relevance nDCG@k (trec_eval ``ndcg_cut`` definition)."""
    _check(ranking, relevant)
    wanted = set(relevant)
    dcg = sum(1 / math.log2(r + 1) for r, item in enumerate(ranking[:k], 1) if item in wanted)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(wanted), k) + 1))
    return dcg / ideal


def doc_ranking(chunk_ranking: Sequence[str]) -> list[str]:
    """Distinct documents of ``chunk_ranking`` in order of first appearance."""
    return list(dict.fromkeys(doc_id_of(chunk_id) for chunk_id in chunk_ranking))


def facts_covered_at_k(chunk_ranking: Sequence[str], facts: Sequence[GoldFact], k: int) -> int:
    """Count the ``facts`` with at least one gold chunk in ``chunk_ranking[:k]``."""
    top = set(chunk_ranking[:k])
    return sum(bool(top.intersection(fact.chunk_ids)) for fact in facts)


def metric_names(ks: Sequence[int] = KS) -> list[str]:
    """Keys of ``query_metrics`` output, in order."""
    per_k = [
        f"{level}_{kind}@{k}"
        for k in ks
        for level, kind in (
            ("doc", "recall"),
            ("doc", "complete"),
            ("chunk", "recall"),
            ("chunk", "complete"),
        )
    ]
    return [*per_k, "doc_mrr", "chunk_mrr", f"doc_ndcg@{NDCG_K}", f"chunk_ndcg@{NDCG_K}"]


def query_metrics(
    chunk_ranking: Sequence[str], facts: Sequence[GoldFact], ks: Sequence[int] = KS
) -> dict[str, float]:
    """All retrieval metrics for one answerable query, keyed like ``doc_complete@10``."""
    if not facts:
        raise ValueError("query has no gold facts; null queries are scored on abstention")
    if len(set(chunk_ranking)) != len(chunk_ranking):
        raise ValueError("ranking contains duplicates")
    docs = doc_ranking(chunk_ranking)
    gold_docs = {fact.doc_id for fact in facts}
    gold_chunks = {chunk_id for fact in facts for chunk_id in fact.chunk_ids}
    metrics: dict[str, float] = {}
    for k in ks:
        covered = facts_covered_at_k(chunk_ranking, facts, k)
        metrics[f"doc_recall@{k}"] = recall_at_k(docs, gold_docs, k)
        metrics[f"doc_complete@{k}"] = complete_at_k(docs, gold_docs, k)
        metrics[f"chunk_recall@{k}"] = covered / len(facts)
        metrics[f"chunk_complete@{k}"] = float(covered == len(facts))
    metrics["doc_mrr"] = reciprocal_rank(docs, gold_docs)
    metrics["chunk_mrr"] = reciprocal_rank(chunk_ranking, gold_chunks)
    metrics[f"doc_ndcg@{NDCG_K}"] = ndcg_at_k(docs, gold_docs, NDCG_K)
    metrics[f"chunk_ndcg@{NDCG_K}"] = ndcg_at_k(chunk_ranking, gold_chunks, NDCG_K)
    return metrics
