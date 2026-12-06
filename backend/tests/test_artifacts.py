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


def test_same_second_runs_get_suffixed_ids_and_nothing_is_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_id, first = write_run_artifact(tmp_path, "data", "same", {"n": 1})
    monkeypatch.setattr(artifacts, "datetime", _FrozenClock(first))
    second_id, second = write_run_artifact(tmp_path, "data", "same", {"n": 2})
    third_id, _ = write_run_artifact(tmp_path, "data", "same", {"n": 3})
    assert (second_id, third_id) == (f"{first_id}-2", f"{first_id}-3")
    assert json.loads(first.read_text(encoding="utf-8"))["n"] == 1
    assert json.loads(second.read_text(encoding="utf-8"))["run_id"] == second_id


def test_gives_up_when_every_suffix_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_taken(self: Path, *args: object, **kwargs: object) -> None:
        raise FileExistsError(self)

    monkeypatch.setattr(Path, "open", always_taken)
    with pytest.raises(FileExistsError, match="no free run ID"):
        write_run_artifact(tmp_path, "data", "x", {})


class _FrozenClock:
    """Returns the instant encoded in an existing artifact's run ID."""

    def __init__(self, path: Path) -> None:
        self._now = datetime.strptime(path.stem.rsplit("-", 1)[-1], "%Y%m%dT%H%M%SZ").replace(
            tzinfo=UTC
        )

    def now(self, tz: object) -> object:
        return self._now


def test_git_sha_is_none_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert git_sha() is None
