import json
from pathlib import Path

import pytest

from app.data.chunking import load_tokenizer
from app.data.chunkset import (
    ChunksetNotFoundError,
    GoldMappingError,
    build_chunkset,
    chunk_inputs,
    chunkset_dir,
    chunkset_id,
    load_chunks,
    load_gold,
)
from app.data.multihop import load_dataset


def _inputs(max_tokens: int = 8) -> dict:
    return chunk_inputs({"corpus.json": "c", "MultiHopRAG.json": "q"}, "tok", max_tokens)


def test_chunkset_id_is_deterministic_and_input_sensitive() -> None:
    assert chunkset_id(_inputs()) == chunkset_id(_inputs())
    assert chunkset_id(_inputs()) != chunkset_id(_inputs(max_tokens=9))
    assert chunkset_id(_inputs()).startswith("chunks-")


def test_build_writes_chunks_gold_and_manifest(
    toy_raw: Path, word_tokenizer_file: Path, tmp_path: Path
) -> None:
    dataset = load_dataset(toy_raw)
    root = tmp_path / "processed"
    set_id, path, built = build_chunkset(
        dataset, load_tokenizer(word_tokenizer_file), root, _inputs()
    )
    assert built and path == root / set_id
    assert sorted(p.name for p in root.iterdir()) == [set_id]  # no temp folder left behind

    chunks = [json.loads(line) for line in (path / "chunks.jsonl").read_text("utf-8").splitlines()]
    bodies = {a.doc_id: a.body for a in dataset.articles}
    assert all(bodies[c["doc_id"]][c["start"] : c["end"]] == c["text"] for c in chunks)
    assert all(c["n_tokens"] <= 8 for c in chunks)

    gold = [json.loads(line) for line in (path / "gold.jsonl").read_text("utf-8").splitlines()]
    assert [g["qid"] for g in gold] == [q.qid for q in dataset.queries]
    assert gold[-1] == {"qid": dataset.queries[-1].qid, "question_type": "null_query", "facts": []}
    chunk_ids = {c["chunk_id"] for c in chunks}
    assert all(
        set(f["chunk_ids"]) <= chunk_ids and f["chunk_ids"] for g in gold for f in g["facts"]
    )

    summary = json.loads((path / "manifest.json").read_text("utf-8"))["summary"]
    assert summary["facts"] == 7
    assert summary["facts_fully_inside_a_gold_chunk"] == 7
    assert summary["tokens"]["total"] == sum(c["n_tokens"] for c in chunks)


def test_existing_chunkset_is_reused_not_rewritten(
    toy_raw: Path, word_tokenizer_file: Path, tmp_path: Path
) -> None:
    dataset, tok = load_dataset(toy_raw), load_tokenizer(word_tokenizer_file)
    _, path, _ = build_chunkset(dataset, tok, tmp_path, _inputs())
    before = {p.name: p.stat().st_mtime_ns for p in path.iterdir()}
    _, again, built = build_chunkset(dataset, tok, tmp_path, _inputs())
    assert (again, built) == (path, False)
    assert {p.name: p.stat().st_mtime_ns for p in path.iterdir()} == before


def test_fact_without_gold_chunk_aborts_the_build(
    toy_raw: Path, word_tokenizer_file: Path, tmp_path: Path
) -> None:
    # With 2-token chunks, "Alpha reported record profits." (5 tokens) spreads over three
    # chunks, none covering half of it.
    dataset, tok = load_dataset(toy_raw), load_tokenizer(word_tokenizer_file)
    with pytest.raises(GoldMappingError, match="no gold chunk"):
        build_chunkset(dataset, tok, tmp_path, _inputs(max_tokens=2))
    assert not any(p.name.startswith("chunks-") for p in tmp_path.iterdir())


def test_loaders_round_trip_and_missing_set_hint(
    toy_raw: Path, word_tokenizer_file: Path, tmp_path: Path
) -> None:
    dataset = load_dataset(toy_raw)
    set_id, path, _ = build_chunkset(
        dataset, load_tokenizer(word_tokenizer_file), tmp_path, _inputs()
    )
    assert chunkset_dir(tmp_path, set_id) == path
    chunks = load_chunks(path)
    assert chunks[0].chunk_id.endswith(":000") and chunks[0].text
    gold = load_gold(path)
    assert set(gold) == {q.qid for q in dataset.queries}
    assert all(isinstance(f.chunk_ids, tuple) for facts in gold.values() for f in facts)
    with pytest.raises(ChunksetNotFoundError, match="hoptrace data chunk"):
        chunkset_dir(tmp_path, "chunks-000000000000")
