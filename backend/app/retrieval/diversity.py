"""Article diversity for chunk rankings.

Multi-hop questions need evidence from several articles, but one article's chunks are
similar to each other and can fill the top of a ranking. Capping each article's share
leaves room for the other articles.
"""

from collections.abc import Sequence

from app.data.chunking import doc_id_of


def cap_per_article(ranking: Sequence[str], cap: int) -> tuple[str, ...]:
    """Keep each article's first ``cap`` chunks in place and move its others behind them.

    The result is every chunk within its article's first ``cap``, in ranking order, then
    the rest, in ranking order: nothing is dropped.
    """
    if cap < 1:
        raise ValueError(f"cap must be at least 1, got {cap}")
    seen: dict[str, int] = {}
    head, tail = [], []
    for chunk_id in ranking:
        doc_id = doc_id_of(chunk_id)
        seen[doc_id] = seen.get(doc_id, 0) + 1
        (head if seen[doc_id] <= cap else tail).append(chunk_id)
    return (*head, *tail)
