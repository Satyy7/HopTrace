"""Find a config's vector index and load it into Qdrant (shared by evals and live answers)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.config import Settings
from app.data.chunking import Chunk
from app.data.multihop import Article
from app.eval.config import DenseRetrieval
from app.eval.pipelines import chunk_metadata
from app.gateway.models import EMBEDDER
from app.local_models import LOCAL_EMBEDDER, resolve_snapshot
from app.retrieval.index import DenseIndex, index_id, index_inputs, load_index
from app.retrieval.local import EMBEDDER_DIM, EMBEDDER_NAME
from app.retrieval.passages import passage_description
from app.retrieval.qdrant import QdrantStore
from app.retrieval.remote import QWEN3_DIM, QWEN3_NAME, QWEN3_REVISION


class ModelsDirNotSetError(RuntimeError):
    """A command needs the local models, but HOPTRACE_MODELS_DIR is not set."""


def models_dir(settings: Settings) -> Path:
    """Return the local model cache, or raise if it is not configured."""
    if settings.models_dir is None:
        raise ModelsDirNotSetError("HOPTRACE_MODELS_DIR is not set; point it at the model cache")
    return settings.models_dir


def dense_index_inputs(
    settings: Settings, chunkset: str, retrieval: DenseRetrieval
) -> dict[str, Any]:
    """Return what the config's index is built from; its content hash names the index."""
    passage = passage_description(retrieval.headers)
    if retrieval.embedder == QWEN3_NAME:
        return index_inputs(chunkset, EMBEDDER.model, QWEN3_REVISION, QWEN3_DIM, passage)
    revision = resolve_snapshot(models_dir(settings), LOCAL_EMBEDDER).name
    return index_inputs(chunkset, EMBEDDER_NAME, revision, EMBEDDER_DIM, passage)


async def upload_index(
    store: QdrantStore,
    index: DenseIndex,
    chunks: Sequence[Chunk],
    articles: Mapping[str, Article],
) -> bool:
    """Load ``index`` into Qdrant with each chunk's outlet and day; True if it uploaded."""
    metadata = chunk_metadata(chunks, articles)
    return await store.load(index, [metadata[cid] for cid in index.chunk_ids])


async def load_config_index(
    store: QdrantStore,
    settings: Settings,
    chunkset: str,
    retrieval: DenseRetrieval,
    chunks: Sequence[Chunk],
    articles: Mapping[str, Article],
) -> DenseIndex:
    """Read the config's built index from disk and make sure Qdrant holds it."""
    built_from = dense_index_inputs(settings, chunkset, retrieval)
    index = load_index(settings.data_dir / "indexes", index_id(built_from))
    await upload_index(store, index, chunks, articles)
    return index
