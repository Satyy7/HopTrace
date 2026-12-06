from datetime import UTC, datetime
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from app.config import Settings
from app.data.chunking import (
    chunk_article,
    chunk_spans,
    load_tokenizer,
    sentence_spans,
    tokenizer_file,
)
from app.data.multihop import Article

MODELS_DIR = Settings().models_dir  # reads the repo .env, like the CLI does


@pytest.fixture
def tok(word_tokenizer_file: Path) -> Tokenizer:
    return load_tokenizer(word_tokenizer_file)


def _texts(body: str) -> list[str]:
    return [body[s:e] for s, e in sentence_spans(body)]


def _article(body: str) -> Article:
    return Article(
        title="t",
        author=None,
        source="s",
        category="c",
        published_at=datetime(2023, 10, 1, tzinfo=UTC),
        url="https://example.com/a",
        body=body,
    )


def test_sentences_split_on_terminal_punctuation_before_a_capital() -> None:
    body = "Rates rose 3.5 percent. Stocks fell! Why? 2023 was odd."
    assert _texts(body) == ["Rates rose 3.5 percent.", "Stocks fell!", "Why?", "2023 was odd."]


def test_sentences_keep_closing_quotes_and_respect_lowercase() -> None:
    body = "He said “no.” “Yes,” she said. it continues e.g. here."
    assert _texts(body) == ["He said “no.”", "“Yes,” she said. it continues e.g. here."]


def test_sentences_never_cross_line_breaks_and_are_stripped() -> None:
    body = "  First line without stop\n\nSecond line.  \n\n\n"
    assert _texts(body) == ["First line without stop", "Second line."]


def test_packing_respects_limit_crosses_paragraphs_and_tiles_the_text(tok: Tokenizer) -> None:
    body = "One two.\n\nThree four. Five six seven eight nine."
    offsets = tok.encode(body, add_special_tokens=False).offsets
    chunks = chunk_spans(body, offsets, max_tokens=8)
    assert [body[s:e] for s, e, _ in chunks] == [
        "One two.\n\nThree four.",
        "Five six seven eight nine.",
    ]
    assert [n for _, _, n in chunks] == [6, 6]
    assert sum(n for _, _, n in chunks) == len(offsets)  # no token lost or duplicated


def test_oversize_sentence_is_cut_into_token_windows(tok: Tokenizer) -> None:
    body = "Short. A b c d e f g h i j."
    offsets = tok.encode(body, add_special_tokens=False).offsets
    chunks = chunk_spans(body, offsets, max_tokens=4)
    assert all(n <= 4 for _, _, n in chunks)
    assert [body[s:e] for s, e, _ in chunks] == ["Short.", "A b c d", "e f g h", "i j."]


def test_chunk_article_ids_and_exact_slices(tok: Tokenizer) -> None:
    article = _article("Alpha rose. Beta fell. Gamma held.")
    chunks = chunk_article(article, tok, max_tokens=4)
    assert [c.chunk_id for c in chunks] == [
        f"{article.doc_id}:000",
        f"{article.doc_id}:001",
        f"{article.doc_id}:002",
    ]
    assert all(c.text == article.body[c.start : c.end] for c in chunks)


@pytest.mark.skipif(
    MODELS_DIR is None or not MODELS_DIR.is_dir(), reason="local models not available"
)
def test_real_tokenizer_counts_match_a_recount() -> None:
    assert MODELS_DIR is not None
    tokenizer = load_tokenizer(tokenizer_file(MODELS_DIR))
    body = " ".join(
        f"Sentence number {i} mentions Sam Bankman-Fried\N{RIGHT SINGLE QUOTATION MARK}s trial."
        for i in range(80)
    )
    chunks = chunk_article(_article(body), tokenizer)
    for chunk in chunks:
        assert chunk.n_tokens == len(tokenizer.encode(chunk.text, add_special_tokens=False).ids)
        assert chunk.n_tokens <= 256
