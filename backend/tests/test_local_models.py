from pathlib import Path

import pytest

from app.local_models import LocalModelNotFoundError, resolve_snapshot


def _make_cache(root: Path, repo_id: str, commit: str, create_snapshot: bool = True) -> Path:
    model_root = root / f"models--{repo_id.replace('/', '--')}"
    (model_root / "refs").mkdir(parents=True)
    (model_root / "refs" / "main").write_text(commit + "\n", encoding="utf-8")
    snapshot = model_root / "snapshots" / commit
    if create_snapshot:
        snapshot.mkdir(parents=True)
    return snapshot


def test_resolves_snapshot_from_refs_main(tmp_path: Path) -> None:
    expected = _make_cache(tmp_path, "Org/model-x", "abc123")
    assert resolve_snapshot(tmp_path, "Org/model-x") == expected


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(LocalModelNotFoundError, match="no refs/main"):
        resolve_snapshot(tmp_path, "Org/absent")


def test_dangling_ref_raises(tmp_path: Path) -> None:
    _make_cache(tmp_path, "Org/model-x", "abc123", create_snapshot=False)
    with pytest.raises(LocalModelNotFoundError, match="snapshot folder missing"):
        resolve_snapshot(tmp_path, "Org/model-x")
