import math
import random

import pytest
import pytrec_eval

from app.data.chunking import doc_id_of
from app.data.gold import GoldFact
from app.eval.retrieval import (
    complete_at_k,
    doc_ranking,
    ndcg_at_k,
    query_metrics,
    recall_at_k,
    reciprocal_rank,
)

RANKING = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "e", "z"}  # "z" is never retrieved


# --- hand-computed cases -------------------------------------------------------------------


def test_recall_and_completeness_by_hand() -> None:
    assert recall_at_k(RANKING, RELEVANT, 1) == 0.0
    assert recall_at_k(RANKING, RELEVANT, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKING, RELEVANT, 100) == pytest.approx(2 / 3)  # k beyond the list
    assert complete_at_k(RANKING, {"b", "e"}, 4) == 0.0
    assert complete_at_k(RANKING, {"b", "e"}, 5) == 1.0


def test_reciprocal_rank_by_hand() -> None:
    assert reciprocal_rank(RANKING, RELEVANT) == 0.5
    assert reciprocal_rank(RANKING, RELEVANT, k=1) == 0.0
    assert reciprocal_rank(RANKING, {"z"}) == 0.0


def test_ndcg_by_hand() -> None:
    # Hits at ranks 2 and 5; ideal ranking has 3 hits at ranks 1-3.
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, RELEVANT, 5) == pytest.approx(dcg / idcg)
    # With k=2 the ideal DCG only counts 2 hits.
    assert ndcg_at_k(RANKING, RELEVANT, 2) == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )
    assert ndcg_at_k(["b", "e"], {"b", "e"}, 10) == pytest.approx(1.0)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="empty"):
        recall_at_k(RANKING, set(), 5)
    with pytest.raises(ValueError, match="duplicates"):
        ndcg_at_k(["a", "a"], {"a"}, 5)


def test_doc_id_of_and_doc_ranking() -> None:
    assert doc_id_of("d-abc:007") == "d-abc"
    for bad in ("d-abc", ":001", "d-abc:x1"):
        with pytest.raises(ValueError, match="not a chunk ID"):
            doc_id_of(bad)
    assert doc_ranking(["d1:002", "d2:000", "d1:000", "d3:004"]) == ["d1", "d2", "d3"]


def test_query_metrics_doc_and_chunk_levels() -> None:
    # Fact 0 lives in d1 and straddles chunks d1:000/d1:001; fact 1 is d2:003; fact 2 is d3:000.
    facts = [
        GoldFact(0, "d1", ("d1:000", "d1:001")),
        GoldFact(1, "d2", ("d2:003",)),
        GoldFact(2, "d3", ("d3:000",)),
    ]
    ranking = ["d9:000", "d1:001", "d1:000", "d2:000", "d4:000", "d3:000"]
    m = query_metrics(ranking, facts, ks=(1, 3, 6))
    # Docs in order: d9, d1, d2, d4, d3.
    assert m["doc_recall@1"] == 0.0
    assert m["doc_recall@3"] == pytest.approx(2 / 3)
    assert m["doc_complete@3"] == 0.0
    assert m["doc_complete@6"] == 1.0  # d3 is the 5th distinct document
    assert m["doc_mrr"] == 0.5
    # Chunks: fact 0 covered at rank 2 (counted once despite two gold chunks); d2:003 never.
    assert m["chunk_recall@3"] == pytest.approx(1 / 3)
    assert m["chunk_recall@6"] == pytest.approx(2 / 3)
    assert m["chunk_complete@6"] == 0.0
    assert m["chunk_mrr"] == 0.5
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(7)
    expected_idcg = sum(1 / math.log2(r + 1) for r in range(1, 5))
    assert m["chunk_ndcg@10"] == pytest.approx(expected_dcg / expected_idcg)


def test_query_metrics_rejects_null_queries_and_duplicates() -> None:
    with pytest.raises(ValueError, match="null queries"):
        query_metrics(["d1:000"], [])
    with pytest.raises(ValueError, match="duplicates"):
        query_metrics(["d1:000", "d1:000"], [GoldFact(0, "d1", ("d1:000",))])


# --- cross-check against trec_eval -----------------------------------------------------------


def _random_cases(n: int, seed: int = 7) -> list[tuple[list[str], set[str]]]:
    rng = random.Random(seed)
    pool = [f"x{i}" for i in range(40)]
    cases = []
    for _ in range(n):
        ranking = rng.sample(pool, rng.randint(1, 30))
        relevant = set(rng.sample(pool, rng.randint(1, 8)))
        cases.append((ranking, relevant))
    return cases


def test_metrics_match_trec_eval_on_random_cases() -> None:
    cases = _random_cases(300)
    qrels = {f"q{i}": {item: 1 for item in rel} for i, (_, rel) in enumerate(cases)}
    # Strictly decreasing scores so trec_eval keeps our exact order.
    run = {
        f"q{i}": {item: float(len(rank) - r) for r, item in enumerate(rank)}
        for i, (rank, _) in enumerate(cases)
    }
    measures = {"recall.1,5,10,20", "recip_rank", "ndcg_cut.5,10"}
    reference = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(run)
    for i, (ranking, relevant) in enumerate(cases):
        ref = reference[f"q{i}"]
        for k in (1, 5, 10, 20):
            assert recall_at_k(ranking, relevant, k) == pytest.approx(ref[f"recall_{k}"])
            assert complete_at_k(ranking, relevant, k) == float(ref[f"recall_{k}"] == 1.0)
        assert reciprocal_rank(ranking, relevant) == pytest.approx(ref["recip_rank"])
        for k in (5, 10):
            assert ndcg_at_k(ranking, relevant, k) == pytest.approx(ref[f"ndcg_cut_{k}"])
