from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.data.multihop import Dataset, QueryType, load_dataset, validate

REAL_RAW = REPO_ROOT / "data" / "raw" / "multihop-rag"


@pytest.fixture
def problems_after(make_raw: Callable) -> Callable:
    def run(mutate: Callable) -> list[str]:
        return validate(load_dataset(make_raw(mutate)), expected_articles=2, expected_queries=4)

    return run


def test_toy_dataset_loads_and_is_valid(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    assert [q.question_type for q in dataset.queries] == list(QueryType)
    assert dataset.articles[1].author is None
    assert validate(dataset, expected_articles=2, expected_queries=4) == []


def test_ids_are_stable_and_prefixed(toy_raw: Path) -> None:
    first, second = load_dataset(toy_raw), load_dataset(toy_raw)
    assert [q.qid for q in first.queries] == [q.qid for q in second.queries]
    assert all(q.qid.startswith("q-") and len(q.qid) == 14 for q in first.queries)
    assert first.articles[0].doc_id.startswith("d-")
    assert first.article_by_url["https://example.com/1"] is first.articles[0]


def test_default_expected_counts_flag_toy_dataset(toy_raw: Path) -> None:
    problems = validate(load_dataset(toy_raw))
    assert problems == ["expected 609 articles, found 2", "expected 2556 queries, found 4"]


def test_unknown_field_fails_loudly(make_raw: Callable) -> None:
    raw = make_raw(lambda articles, queries: articles[0].update(summary="new upstream field"))
    with pytest.raises(ValidationError, match="summary"):
        load_dataset(raw)


def test_unknown_query_type_fails_loudly(make_raw: Callable) -> None:
    raw = make_raw(lambda articles, queries: queries[0].update(question_type="causal_query"))
    with pytest.raises(ValidationError, match="question_type"):
        load_dataset(raw)


def test_fact_not_verbatim_is_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        queries[0]["evidence_list"][0]["fact"] = "Alpha reported  record profits."

    [problem] = problems_after(mutate)
    assert "fact not found verbatim" in problem


def test_unresolved_evidence_url_is_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        queries[1]["evidence_list"][0]["url"] = "https://example.com/missing"

    [problem] = problems_after(mutate)
    assert "evidence url not in corpus" in problem


def test_evidence_metadata_mismatch_is_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        queries[0]["evidence_list"][1]["source"] = "Other Source"

    [problem] = problems_after(mutate)
    assert "metadata differs on ['source']" in problem


def test_null_query_with_evidence_is_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        queries[3]["evidence_list"] = queries[0]["evidence_list"]

    [problem] = problems_after(mutate)
    assert "null query must have no evidence" in problem


def test_single_evidence_and_empty_answer_are_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        queries[1]["evidence_list"] = queries[1]["evidence_list"][:1]
        queries[1]["answer"] = " "

    problems = problems_after(mutate)
    assert any("1 evidence item(s)" in p for p in problems)
    assert any("empty answer" in p for p in problems)


def test_duplicates_are_reported(problems_after: Callable) -> None:
    def mutate(articles: list, queries: list) -> None:
        articles[1]["title"] = articles[0]["title"]
        queries[2]["query"] = queries[1]["query"]

    problems = problems_after(mutate)
    assert "1 duplicate article title(s)" in problems
    assert "1 duplicate query text(s)" in problems
    assert "1 duplicate qid(s)" in problems


@pytest.mark.skipif(not REAL_RAW.exists(), reason="dataset not downloaded (hoptrace data download)")
def test_real_dataset_is_valid() -> None:
    dataset: Dataset = load_dataset(REAL_RAW)
    assert validate(dataset) == []
