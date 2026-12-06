"""Run IDs and JSON run artifacts shared by every command that reports numbers."""

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_sha() -> str | None:
    """Return the current commit SHA, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_dirty() -> bool | None:
    """Return whether tracked files have uncommitted changes, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip())


_MAX_SUFFIX = 1000


def _run_ids(prefix: str, now: datetime) -> list[str]:
    base = f"{prefix}-{now:%Y%m%dT%H%M%SZ}"
    return [base] + [f"{base}-{n}" for n in range(2, _MAX_SUFFIX)]


def _write_new(
    runs_dir: Path, kind: str, prefix: str, extension: str, render: Callable[[str, datetime], str]
) -> tuple[str, Path]:
    now = datetime.now(UTC)
    folder = runs_dir / kind
    folder.mkdir(parents=True, exist_ok=True)
    for run_id in _run_ids(prefix, now):
        path = folder / f"{run_id}{extension}"
        try:
            handle = path.open("x", encoding="utf-8")
        except FileExistsError:
            continue
        with handle:
            handle.write(render(run_id, now))
        return run_id, path
    raise FileExistsError(f"no free run ID for {prefix} in {folder}")


def write_run_artifact(
    runs_dir: Path, kind: str, prefix: str, payload: dict[str, Any]
) -> tuple[str, Path]:
    """Write ``payload`` to ``runs/<kind>/<run_id>.json`` with run ID, timestamp and git SHA.

    The run ID is ``<prefix>-<UTC timestamp>``, with ``-2``, ``-3``... appended when that
    second is already taken. An existing artifact is never overwritten.
    """
    sha = git_sha()

    def render(run_id: str, now: datetime) -> str:
        header = {"run_id": run_id, "timestamp": now.isoformat(timespec="seconds"), "git_sha": sha}
        return json.dumps(header | payload, indent=2, ensure_ascii=False)

    return _write_new(runs_dir, kind, prefix, ".json", render)


def write_run_text(
    runs_dir: Path, kind: str, prefix: str, extension: str, text: str
) -> tuple[str, Path]:
    """Write ``text`` to a new ``runs/<kind>/<run_id><extension>``, named like JSON artifacts."""
    return _write_new(runs_dir, kind, prefix, extension, lambda run_id, now: text)


def create_run_dir(runs_dir: Path, kind: str, prefix: str) -> tuple[str, Path]:
    """Create a new, empty ``runs/<kind>/<run_id>/`` folder, named like ``write_run_artifact``."""
    folder = runs_dir / kind
    folder.mkdir(parents=True, exist_ok=True)
    for run_id in _run_ids(prefix, datetime.now(UTC)):
        try:
            (folder / run_id).mkdir()
        except FileExistsError:
            continue
        return run_id, folder / run_id
    raise FileExistsError(f"no free run ID for {prefix} in {folder}")
