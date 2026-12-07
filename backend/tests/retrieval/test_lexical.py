import math

import pytest

from app.retrieval.lexical import BM25Index, reciprocal_rank_fusion, tokenize

TEXTS = [
    "OpenAI fired Sam Altman.",
    "Sam Altman returned to OpenAI; OpenAI's board changed.",
    "The Fed held interest rates.",
    "Rates and rates: the Fed again.",
]
META = [
    {"source": "Wired", "day": "2023-11-17"},
    {"source": "Fortune", "day": "2023-11-22"},
    {"source": "Wired", "day": "2023-11-01"},
    {"source": "Fortune", "day": "2023-11-01"},
]
IDS = ["c0", "c1", "c2", "c3"]


def _index(**params: float) -> BM25Index:
    return BM25Index(IDS, TEXTS, META, **params)


def test_tokenize_lowercases_and_drops_stopwords_and_punctuation() -> None:
    assert tokenize("Did The Verge's 2023 report_on OpenAI-GPT say so?") == [
        "verge",
        "2023",
        "report",
        "openai",
        "gpt",
        "say",
    ]


def test_score_matches_the_bm25_formula() -> None:
    # "altman" is in c0 (tf 1, 4 tokens) and c1 (tf 1, 7 tokens); 4 chunks in all.
    k1, b = 1.2, 0.75
    lengths = [len(tokenize(t)) for t in TEXTS]
    avgdl = sum(lengths) / len(lengths)
    idf = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5))

    def expected(row: int) -> float:
        return idf * (k1 + 1) / (1 + k1 * (1 - b + b * lengths[row] / avgdl))

    scores = _index().scores("Who is Altman?")
    assert scores[0] == pytest.approx(expected(0))
    assert scores[1] == pytest.approx(expected(1))
    assert scores[2] == scores[3] == 0
    assert scores[0] > scores[1]  # the shorter chunk wins at equal term frequency


def test_search_ranks_matches_and_skips_chunks_without_a_shared_term() -> None:
    index = _index()
    assert index.search("Fed rates", 10) == ["c3", "c2"]  # c3 repeats "rates"
    assert index.search("Fed rates", 1) == ["c3"]
    assert index.search("unknown words only", 10) == []
    assert index.search("the and of", 10) == []  # stopwords only


def test_ties_keep_index_order() -> None:
    index = BM25Index(["a", "b", "c"], ["merger talks", "other", "merger talks"], META[:3])
    assert index.search("merger", 3) == ["a", "c"]


def test_search_restricts_by_outlet_and_day() -> None:
    index = _index()
    # c1 says "OpenAI" twice but is longer, so length normalization keeps c0 ahead.
    assert index.search("OpenAI Altman", 10) == ["c0", "c1"]
    assert index.search("OpenAI Altman", 10, sources=["Wired"]) == ["c0"]
    assert index.search("OpenAI Altman", 10, days=["2023-11-22"]) == ["c1"]
    assert index.search("Fed", 10, sources=["Wired"], days=["2023-11-01"]) == ["c2"]
    assert index.search("Fed", 10, sources=["Wired"], days=["2023-11-17"]) == []


def test_index_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match="4 chunk IDs, 3 texts, 4 metadata rows"):
        BM25Index(IDS, TEXTS[:3], META)
    with pytest.raises(ValueError, match="zero chunks"):
        BM25Index([], [], [])


def test_reciprocal_rank_fusion() -> None:
    # a: 1/61 + 1/63; b: 1/62 + 1/61; c: 1/63; d: 1/62
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]]) == ["b", "a", "d", "c"]
    # Ties keep first-seen order, earlier rankings first.
    assert reciprocal_rank_fusion([["a", "b"], ["b", "a"]]) == ["a", "b"]
    assert reciprocal_rank_fusion([["x"], ["y"]], k=1) == ["x", "y"]
    assert reciprocal_rank_fusion([]) == []


def test_weighted_fusion_scales_a_ranking_s_votes() -> None:
    dense, lexical = ["a", "b"], ["b", "a"]
    # Equal weights tie, and the first-seen "b" wins; a down-weighted ranking loses the tie.
    assert reciprocal_rank_fusion([lexical, dense], weights=[1.0, 1.0]) == ["b", "a"]
    assert reciprocal_rank_fusion([lexical, dense], weights=[0.25, 1.0]) == ["a", "b"]
    with pytest.raises(ValueError, match="1 weights for 2 rankings"):
        reciprocal_rank_fusion([dense, lexical], weights=[1.0])
