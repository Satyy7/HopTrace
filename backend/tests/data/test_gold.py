from pathlib import Path

from app.data.chunking import Chunk
from app.data.gold import gold_chunk_ids, gold_for_query, occurrences
from app.data.multihop import load_dataset


def _chunk(cid: str, start: int, end: int) -> Chunk:
    return Chunk(cid, "d", 0, start, end, end - start, "")


def test_occurrences_include_overlapping_matches() -> None:
    assert occurrences("aaaa", "aa") == [0, 1, 2]
    assert occurrences("abc", "x") == []


def test_half_coverage_is_the_inclusive_threshold() -> None:
    body = "0123456789" + "FACTFACTFA" + "0123456789"  # fact spans chars 10..20
    fact = "FACTFACTFA"
    exactly_half = _chunk("half", 0, 15)  # covers 10..15 -> 5 of 10 chars
    just_under = _chunk("under", 16, 30)  # covers 16..20 -> 4 of 10 chars
    assert gold_chunk_ids(body, fact, [exactly_half, just_under]) == ("half",)


def test_straddling_fact_split_evenly_makes_both_chunks_gold() -> None:
    body = "xxAAAABBBBxx"
    chunks = [_chunk("left", 0, 6), _chunk("right", 6, 12)]
    assert gold_chunk_ids(body, "AAAABBBB", chunks) == ("left", "right")


def test_repeated_fact_counts_at_any_occurrence() -> None:
    body = "Beta was sued. filler filler. Beta was sued."
    chunks = [_chunk("first", 0, 14), _chunk("middle", 14, 30), _chunk("second", 30, len(body))]
    assert gold_chunk_ids(body, "Beta was sued.", chunks) == ("first", "second")


def test_gold_for_query_on_toy_dataset(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    whole_docs = {
        a.doc_id: [Chunk(f"{a.doc_id}:000", a.doc_id, 0, 0, len(a.body), 0, a.body)]
        for a in dataset.articles
    }
    inference, *_, null = dataset.queries
    facts = gold_for_query(inference, dataset.article_by_url, whole_docs)
    assert [(f.fact_index, f.doc_id) for f in facts] == [
        (0, dataset.articles[0].doc_id),
        (1, dataset.articles[1].doc_id),
    ]
    assert all(f.chunk_ids == (f"{f.doc_id}:000",) for f in facts)
    assert gold_for_query(null, dataset.article_by_url, whole_docs) == []
