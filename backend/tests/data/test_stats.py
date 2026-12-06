from pathlib import Path

from app.data.multihop import Dataset, QueryType, load_dataset
from app.data.stats import dataset_stats, sample_queries


def test_dataset_stats_on_toy(toy_raw: Path) -> None:
    stats = dataset_stats(load_dataset(toy_raw))
    corpus = stats["corpus"]
    assert corpus["articles"] == 2
    assert corpus["missing_author"] == 1
    assert corpus["published_min"] == "2023-10-01T12:00:00+00:00"
    assert corpus["body_words"]["max"] == 10

    by_type = stats["queries"]["by_type"]
    assert set(by_type) == {str(t) for t in QueryType}
    temporal = by_type["temporal_query"]
    assert temporal["evidence_per_query"] == {"3": 1}
    assert temporal["docs_per_query"] == {"2": 1}  # two facts come from the same article
    assert temporal["yes_no_share"] == 1.0  # "no" counts after case folding
    assert by_type["inference_query"]["yes_no_share"] == 0.0
    assert by_type["null_query"]["fact_words_median"] is None

    assert stats["evidence"] == {"facts": 7, "articles_cited": 2, "facts_repeated_in_body": 1}


def test_samples_cover_every_type_and_are_deterministic(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    first = sample_queries(dataset, n=4, seed=3)
    assert {q.question_type for q in first} == set(QueryType)
    assert [q.qid for q in first] == [q.qid for q in sample_queries(dataset, n=4, seed=3)]


def test_samples_truncate_to_n_in_type_order(toy_raw: Path) -> None:
    picked = sample_queries(load_dataset(toy_raw), n=2)
    assert [q.question_type for q in picked] == [QueryType.INFERENCE, QueryType.COMPARISON]


def test_samples_fill_with_answerable_extras_only(toy_raw: Path) -> None:
    toy = load_dataset(toy_raw)
    extra_null = toy.queries[3].model_copy(update={"query": "Another unanswerable one?"})
    extra_inference = toy.queries[0].model_copy(update={"query": "Another inference one?"})
    dataset = Dataset(toy.articles, (*toy.queries, extra_null, extra_inference))
    picked = sample_queries(dataset, n=6)
    assert len(picked) == 5  # the extra null query is never used as filler
    assert picked[-1].query == "Another inference one?"
