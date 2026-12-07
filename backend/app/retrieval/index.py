"""Content-hashed dense indexes: chunk vectors on disk, mirrored into a Qdrant collection.

``data/indexes/<index_id>/`` holds ``vectors.npy`` (float32, one row per chunk in chunk-set
order), ``chunk_ids.json`` and ``manifest.json``. The ID hashes everything that determines
the vectors (chunk set, embedder, model revision, dimension, passage formatting), so an index
is built once and never overwritten. The Qdrant collection of the same name is a loadable
copy of these files: Qdrant can be rebuilt without re-embedding.
"""

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.data.chunking import Chunk
from app.retrieval.passages import PLAIN

INDEX_VERSION = 1
EMBED_BATCH = 256  # texts per progress update; the model batches internally
_UNIT_TOLERANCE = 1e-3


class Embedder(Protocol):
    """What index building needs from an embedding model."""

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed passages; returns an ``(n, dim)`` array."""
        ...


class IndexBuildError(RuntimeError):
    """The embedder returned vectors of the wrong shape or not unit length."""


class IndexNotFoundError(FileNotFoundError):
    """No built index with the given ID."""


@dataclass(frozen=True)
class DenseIndex:
    """A built index: its ID, folder, chunk IDs in row order, vectors and manifest."""

    index_id: str
    path: Path
    chunk_ids: list[str]
    vectors: np.ndarray
    manifest: dict[str, Any]

    @property
    def dim(self) -> int:
        """Vector dimension."""
        return int(self.vectors.shape[1])


def index_inputs(
    chunkset: str, embedder: str, model_revision: str, dim: int, passage_text: str = PLAIN
) -> dict[str, Any]:
    """Everything that determines an index's vectors (``passage_text`` says what was embedded)."""
    return {
        "chunkset": chunkset,
        "embedder": embedder,
        "model_revision": model_revision,
        "dim": dim,
        "passage_text": passage_text,
        "index_version": INDEX_VERSION,
    }


def index_id(inputs: dict[str, Any]) -> str:
    """Return ``idx-<hash>`` over the canonical JSON of ``inputs``."""
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return "idx-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _embed(
    texts: Sequence[str],
    embedder: Embedder,
    dim: int,
    progress: Callable[[int, int], None] | None,
) -> np.ndarray:
    parts = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = list(texts[start : start + EMBED_BATCH])
        parts.append(np.asarray(embedder.embed_documents(batch), dtype=np.float32))
        if progress is not None:
            progress(min(start + EMBED_BATCH, len(texts)), len(texts))
    return np.concatenate(parts) if parts else np.empty((0, dim), dtype=np.float32)


def index_exists(root: Path, inputs: dict[str, Any]) -> bool:
    """Whether the index for ``inputs`` is already built under ``root``."""
    return (root / index_id(inputs) / "manifest.json").is_file()


def save_index(
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    root: Path,
    inputs: dict[str, Any],
    embed_seconds: float,
) -> tuple[str, Path]:
    """Check and write vectors embedded elsewhere as the index for ``inputs``.

    Vectors must be ``(len(chunks), inputs["dim"])`` unit vectors in chunk order. The folder
    is written under a temporary name and renamed, so a crash never leaves a half index; an
    existing index is never overwritten.
    """
    idx = index_id(inputs)
    target = root / idx
    if target.exists():
        raise FileExistsError(f"index {idx} already exists at {target}")
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(chunks), inputs["dim"]):
        raise IndexBuildError(
            f"expected vectors of shape {(len(chunks), inputs['dim'])}, got {vectors.shape}"
        )
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=_UNIT_TOLERANCE):
        raise IndexBuildError("embedder returned vectors that are not unit length")
    tmp = root / f".{idx}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)  # leftovers of an interrupted build of this index
    tmp.mkdir(parents=True)
    np.save(tmp / "vectors.npy", vectors)
    chunk_ids = [c.chunk_id for c in chunks]
    (tmp / "chunk_ids.json").write_text(json.dumps(chunk_ids), encoding="utf-8")
    manifest = {
        "index_id": idx,
        "inputs": inputs,
        "points": len(chunk_ids),
        "vectors_sha256": hashlib.sha256((tmp / "vectors.npy").read_bytes()).hexdigest(),
        "embed_seconds": round(embed_seconds, 1),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.rename(target)
    return idx, target


def build_index(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    root: Path,
    inputs: dict[str, Any],
    progress: Callable[[int, int], None] | None = None,
    texts: Sequence[str] | None = None,
) -> tuple[str, Path, bool]:
    """Build the index for ``inputs`` with a local embedder unless it exists.

    ``texts`` are what gets embedded for each chunk (default: the chunk text). Returns
    ``(id, path, built)``.
    """
    idx = index_id(inputs)
    if index_exists(root, inputs):
        return idx, root / idx, False
    texts = [c.text for c in chunks] if texts is None else texts
    if len(texts) != len(chunks):
        raise IndexBuildError(f"{len(texts)} texts for {len(chunks)} chunks")
    started = time.perf_counter()
    vectors = _embed(texts, embedder, inputs["dim"], progress)
    idx, path = save_index(chunks, vectors, root, inputs, time.perf_counter() - started)
    return idx, path, True


def load_index(root: Path, idx: str) -> DenseIndex:
    """Load a built index, or raise ``IndexNotFoundError`` saying how to build it."""
    path = root / idx
    if not (path / "manifest.json").is_file():
        raise IndexNotFoundError(f"index {idx} not built; run: uv run hoptrace index <config>")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    chunk_ids = json.loads((path / "chunk_ids.json").read_text(encoding="utf-8"))
    vectors = np.load(path / "vectors.npy")
    return DenseIndex(idx, path, chunk_ids, vectors, manifest)
