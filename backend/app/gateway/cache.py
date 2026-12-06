"""Deterministic response cache, keyed by a hash of the full request body.

The request body already contains the model, the pinned provider preferences, every
parameter and the input, so hashing it implements hash(model, provider, params, input).
"""

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def request_key(body: Mapping[str, Any]) -> str:
    """Return the SHA-256 of ``body`` in canonical JSON (sorted keys, no whitespace)."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed store of raw API responses.

    SQLite rather than one file per response: index builds make tens of thousands of
    calls, and many small files are slow on Windows. Entries are never overwritten, so
    the first response for a request is the one every rerun sees.
    """

    def __init__(self, path: Path) -> None:
        """Open (or create) the cache database at ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, "
            "model TEXT NOT NULL, response TEXT NOT NULL, created TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached response for ``key``, or ``None``."""
        row = self._conn.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def __contains__(self, key: str) -> bool:
        """Return whether ``key`` is cached (used by the pre-flight estimator)."""
        return (
            self._conn.execute("SELECT 1 FROM responses WHERE key = ?", (key,)).fetchone()
            is not None
        )

    def put(self, key: str, model: str, response: Mapping[str, Any]) -> None:
        """Store ``response`` under ``key`` unless an entry already exists."""
        self._conn.execute(
            "INSERT OR IGNORE INTO responses (key, model, response, created) VALUES (?, ?, ?, ?)",
            (key, model, json.dumps(response, ensure_ascii=False), datetime.now(UTC).isoformat()),
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
