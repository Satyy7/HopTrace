"""Run IDs and JSON run artifacts shared by every command that reports numbers."""

import json
import subprocess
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


def write_run_artifact(
    runs_dir: Path, kind: str, prefix: str, payload: dict[str, Any]
) -> tuple[str, Path]:
    """Write ``payload`` to ``runs/<kind>/<run_id>.json`` with run ID, timestamp and git SHA.

    The run ID is ``<prefix>-<UTC timestamp>``; an existing artifact is never overwritten.
    """
    now = datetime.now(UTC)
    run_id = f"{prefix}-{now:%Y%m%dT%H%M%SZ}"
    path = runs_dir / kind / f"{run_id}.json"
    artifact = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        **payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False)
    return run_id, path
