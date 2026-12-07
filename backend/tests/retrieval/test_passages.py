from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from app.data.chunking import Chunk
from app.data.multihop import load_dataset
from app.retrieval.passages import (
    PASSAGE_TEXT,
    PLAIN,
    passage_description,
    passage_texts,
    with_header,
)


def test_header_uses_the_utc_day() -> None:
    late = datetime(2023, 10, 1, 22, 30, tzinfo=timezone(timedelta(hours=-5)))  # 03:30 UTC
    assert with_header("Wired", late, "Title", "Body") == "Wired | 2023-10-02 | Title\nBody"
    assert with_header("Wired", late.astimezone(UTC), "T", "B").startswith("Wired | 2023-10-02")


def test_passage_texts_with_and_without_headers(toy_raw: Path) -> None:
    articles = {a.doc_id: a for a in load_dataset(toy_raw).articles}
    doc_id = next(iter(articles))
    chunks = [Chunk(f"{doc_id}:000", doc_id, 0, 0, 4, 1, "Body text.")]
    assert passage_texts(chunks, articles, None) == ["Body text."]
    [headed] = passage_texts(chunks, articles, "outlet-day-title")
    article = articles[doc_id]
    assert headed == with_header(article.source, article.published_at, article.title, "Body text.")


def test_passage_description_tells_indexes_apart() -> None:
    assert passage_description(None) == PLAIN == "chunk text as-is"
    assert passage_description("outlet-day-title") == PASSAGE_TEXT["outlet-day-title"] != PLAIN
