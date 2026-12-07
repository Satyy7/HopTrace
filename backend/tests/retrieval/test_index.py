from pathlib import Path

import numpy as np
import pytest

from app.data.chunking import Chunk
from app.retrieval.index import (
    EMBED_BATCH,
    IndexBuildError,
    IndexNotFoundError,
    build_index,
    index_id,
    index_inputs,
    load_index,
    save_index,
)

INPUTS = index_inputs("chunks-0123456789ab", "BAAI/bge-base-en-v1.5", "rev1", 768)


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(f"d-a:{i:03d}", "d-a", i, 0, 1, 1, f"text {i}") for i in range(n)]


def test_index_id_depends_on_every_input() -> None:
    assert index_id(INPUTS).startswith("idx-") and len(index_id(INPUTS)) == 16
    assert index_id(INPUTS) == index_id(dict(reversed(list(INPUTS.items()))))
    for key, value in [("chunkset", "chunks-x"), ("model_revision", "rev2"), ("dim", 1024)]:
        assert index_id(INPUTS | {key: value}) != index_id(INPUTS)


def test_builds_once_then_reuses(tmp_path: Path, hash_embedder) -> None:
    chunks = _chunks(EMBED_BATCH + 3)  # two embedding batches
    seen: list[tuple[int, int]] = []
    idx, path, built = build_index(
        chunks, hash_embedder, tmp_path, INPUTS, lambda done, total: seen.append((done, total))
    )
    assert built and idx == index_id(INPUTS) and path == tmp_path / idx
    assert seen == [(EMBED_BATCH, len(chunks)), (len(chunks), len(chunks))]

    index = load_index(tmp_path, idx)
    assert index.chunk_ids == [c.chunk_id for c in chunks] and index.dim == 768
    assert index.vectors.dtype == np.float32
    np.testing.assert_allclose(index.vectors[5], hash_embedder._vector("text 5"))
    assert index.manifest["points"] == len(chunks) and index.manifest["inputs"] == INPUTS

    calls = hash_embedder.calls
    again = build_index(chunks, hash_embedder, tmp_path, INPUTS)
    assert again == (idx, path, False) and hash_embedder.calls == calls  # nothing re-embedded
    assert not list(tmp_path.glob(".*.tmp"))


def test_builds_from_given_texts_under_their_own_id(tmp_path: Path, hash_embedder) -> None:
    chunks = _chunks(2)
    headed = index_inputs("chunks-0123456789ab", "BAAI/bge-base-en-v1.5", "rev1", 768, "headed")
    assert index_id(headed) != index_id(INPUTS) and INPUTS["passage_text"] == "chunk text as-is"
    idx, _, built = build_index(chunks, hash_embedder, tmp_path, headed, texts=["h0", "h1"])
    assert built
    np.testing.assert_allclose(load_index(tmp_path, idx).vectors[1], hash_embedder._vector("h1"))
    with pytest.raises(IndexBuildError, match="1 texts for 2 chunks"):
        build_index(chunks, hash_embedder, tmp_path, INPUTS, texts=["only one"])


class _Bad:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors

    def embed_documents(self, texts, batch_size=32) -> np.ndarray:
        return self.vectors[: len(texts)]


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (np.ones((2, 4), dtype=np.float32), "shape"),
        (np.full((2, 768), 0.5, dtype=np.float32), "unit length"),
    ],
)
def test_bad_vectors_are_refused_and_nothing_is_written(
    tmp_path: Path, vectors: np.ndarray, message: str
) -> None:
    with pytest.raises(IndexBuildError, match=message):
        build_index(_chunks(2), _Bad(vectors), tmp_path, INPUTS)
    assert not any(tmp_path.iterdir())


def test_missing_index_says_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError, match="uv run hoptrace index"):
        load_index(tmp_path, "idx-000000000000")


def test_save_index_never_overwrites(tmp_path: Path, hash_embedder) -> None:
    chunks = _chunks(3)
    vectors = hash_embedder.embed_documents([c.text for c in chunks])
    idx, _ = save_index(chunks, vectors, tmp_path, INPUTS, 1.0)
    assert load_index(tmp_path, idx).manifest["embed_seconds"] == 1.0
    with pytest.raises(FileExistsError, match="already exists"):
        save_index(chunks, vectors, tmp_path, INPUTS, 1.0)
