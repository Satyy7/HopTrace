"""Locate local models stored in Hugging Face cache layout (read-only)."""

from pathlib import Path

LOCAL_EMBEDDER = "Qdrant/bge-base-en-v1.5-onnx-Q"
LOCAL_RERANKER = "BAAI/bge-reranker-base"


class LocalModelNotFoundError(FileNotFoundError):
    """Raised when a model is missing from the configured models directory."""


def resolve_snapshot(models_dir: Path, repo_id: str) -> Path:
    """Return the snapshot folder for ``repo_id`` inside a Hugging Face-style cache.

    The cache layout is ``models--{org}--{name}/refs/main`` (holding a commit hash)
    and ``models--{org}--{name}/snapshots/{hash}/`` (holding the files).
    """
    model_root = models_dir / f"models--{repo_id.replace('/', '--')}"
    ref_file = model_root / "refs" / "main"
    if not ref_file.is_file():
        raise LocalModelNotFoundError(f"{repo_id}: no refs/main under {model_root}")
    snapshot = model_root / "snapshots" / ref_file.read_text(encoding="utf-8").strip()
    if not snapshot.is_dir():
        raise LocalModelNotFoundError(f"{repo_id}: snapshot folder missing: {snapshot}")
    return snapshot
