import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app import artifacts
from app.artifacts import git_sha, write_run_artifact


def test_artifact_has_run_id_timestamp_and_payload(tmp_path: Path) -> None:
    run_id, path = write_run_artifact(tmp_path, "data", "data-validate", {"stats": {"n": 1}})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "data" / f"{run_id}.json"
    assert run_id.startswith("data-validate-") and run_id.endswith("Z")
    assert data["run_id"] == run_id and data["stats"] == {"n": 1}
    assert {"timestamp", "git_sha"} <= set(data)


def test_artifact_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, path = write_run_artifact(tmp_path, "data", "same", {"first": True})
    monkeypatch.setattr(artifacts, "datetime", _FrozenClock(path))
    with pytest.raises(FileExistsError):
        write_run_artifact(tmp_path, "data", "same", {"first": False})
    assert json.loads(path.read_text(encoding="utf-8"))["first"] is True


class _FrozenClock:
    """Returns the instant encoded in an existing artifact's run ID."""

    def __init__(self, path: Path) -> None:
        self._now = datetime.strptime(path.stem.split("-")[-1], "%Y%m%dT%H%M%SZ").replace(
            tzinfo=UTC
        )

    def now(self, tz: object) -> object:
        return self._now


def test_git_sha_is_none_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert git_sha() is None
