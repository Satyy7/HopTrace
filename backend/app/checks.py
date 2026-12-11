"""Checks of the local environment: Python, local models, Qdrant and API keys."""

import json
import sys
import urllib.error
import urllib.request
from typing import Literal

from app.config import Settings
from app.local_models import LOCAL_EMBEDDER, LOCAL_RERANKER, resolve_snapshot

Status = Literal["OK", "WARN", "FAIL"]


def probe_qdrant(url: str, timeout: float = 3.0) -> tuple[Status, str]:
    """Check that Qdrant at ``url`` is ready and report its server version."""
    base = url.rstrip("/")
    try:
        # urlopen raises HTTPError for any non-2xx status, so reaching the next line means ready.
        urllib.request.urlopen(f"{base}/readyz", timeout=timeout).close()
        with urllib.request.urlopen(f"{base}/", timeout=timeout) as info:
            version = json.load(info).get("version", "unknown")
    except urllib.error.HTTPError as exc:
        return "FAIL", f"Qdrant at {base} not ready (HTTP {exc.code})"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return "FAIL", f"Qdrant unreachable at {base} ({exc}); run: docker compose up -d"
    return "OK", f"Qdrant {version} ready at {base}"


def run_checks(settings: Settings) -> list[tuple[Status, str]]:
    """Check the local environment and return ``(status, message)`` pairs.

    FAIL means work cannot proceed; WARN means a later step will need it.
    Secret values are never printed, only whether they are set.
    """
    checks: list[tuple[Status, str]] = []

    version = ".".join(map(str, sys.version_info[:3]))
    checks.append(("OK" if sys.version_info[:2] == (3, 13) else "FAIL", f"Python {version}"))

    if settings.models_dir is None:
        checks.append(("FAIL", "HOPTRACE_MODELS_DIR is not set"))
    else:
        for repo_id in (LOCAL_EMBEDDER, LOCAL_RERANKER):
            try:
                snapshot = resolve_snapshot(settings.models_dir, repo_id)
                checks.append(("OK", f"{repo_id} -> {snapshot}"))
            except FileNotFoundError as exc:
                checks.append(("FAIL", str(exc)))

    checks.append(probe_qdrant(settings.qdrant_url))

    for name, value in (
        ("OPENROUTER_API_KEY", settings.openrouter_api_key),
        ("LANGSMITH_API_KEY", settings.langsmith_api_key),
    ):
        is_set = value is not None and bool(value.get_secret_value())
        checks.append(("OK" if is_set else "WARN", f"{name} {'set' if is_set else 'not set'}"))

    return checks
