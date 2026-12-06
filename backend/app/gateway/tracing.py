"""LangSmith tracing with a monthly trace quota and deterministic sampling.

Traces are a debugging aid only; every reported number comes from run artifacts and the
cost ledger. One query = one root trace; every gateway call inside it becomes a child span.
"""

import hashlib
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import truststore
from langsmith import Client
from langsmith.run_helpers import trace, tracing_context
from langsmith.run_trees import RunTree

from app.config import Settings

MONTHLY_TRACE_CAP = 4000  # 80% of LangSmith's free 5k traces/month
EVAL_SAMPLE_RATE = 0.10
TraceKind = Literal["live", "eval"]


def sampled(sample_key: str, rate: float) -> bool:
    """Deterministically decide whether ``sample_key`` falls in the sampled fraction."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    bucket = int(hashlib.sha256(sample_key.encode("utf-8")).hexdigest()[:8], 16)
    return bucket < rate * 0x1_0000_0000


class TraceQuota:
    """Per-month count of root traces sent, stored in SQLite."""

    def __init__(self, path: Path, cap: int = MONTHLY_TRACE_CAP) -> None:
        """Open (or create) the quota database at ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = cap
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS traces (month TEXT PRIMARY KEY, sent INTEGER NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def _month() -> str:
        return datetime.now(UTC).strftime("%Y-%m")

    def used(self, month: str | None = None) -> int:
        """Return how many traces were sent in ``month`` (default: the current UTC month)."""
        row = self._conn.execute(
            "SELECT sent FROM traces WHERE month = ?", (month or self._month(),)
        ).fetchone()
        return 0 if row is None else int(row[0])

    def try_acquire(self, month: str | None = None) -> bool:
        """Count one trace if the month is under the cap; return whether it was counted."""
        month = month or self._month()
        if self.used(month) >= self.cap:
            return False
        self._conn.execute(
            "INSERT INTO traces (month, sent) VALUES (?, 1) "
            "ON CONFLICT(month) DO UPDATE SET sent = sent + 1",
            (month,),
        )
        self._conn.commit()
        return True

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


class Tracer:
    """Decides which queries are traced and opens their root trace."""

    def __init__(
        self,
        client: Client | None,
        quota: TraceQuota | None,
        project: str,
        eval_sample_rate: float = EVAL_SAMPLE_RATE,
    ) -> None:
        """``client=None`` disables tracing entirely (e.g. no LangSmith key configured)."""
        self._client, self._quota, self._project = client, quota, project
        self._rate = eval_sample_rate

    def _should_trace(self, kind: TraceKind, sample_key: str) -> bool:
        if self._client is None or self._quota is None:
            return False
        if kind == "eval" and not sampled(sample_key, self._rate):
            return False
        return self._quota.try_acquire()  # last, so unsampled queries never use quota

    @contextmanager
    def root(
        self,
        name: str,
        *,
        kind: TraceKind,
        sample_key: str,
        inputs: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[RunTree | None]:
        """Open a root trace for one query; yields the run, or ``None`` when not traced.

        Live (playground) queries are always traced while quota remains; eval queries
        only when their ``sample_key`` is sampled, so reruns trace the same queries.
        """
        enabled = self._should_trace(kind, sample_key)
        with tracing_context(enabled=enabled, client=self._client, project_name=self._project):
            if not enabled:
                yield None
                return
            with trace(
                name,
                run_type="chain",
                inputs=dict(inputs),
                metadata={"kind": kind, **(metadata or {})},
            ) as run:
                yield run

    def flush(self) -> None:
        """Block until queued traces are uploaded (call before a short process exits)."""
        if self._client is not None:
            self._client.flush()

    def close(self) -> None:
        """Flush traces and close the quota database."""
        self.flush()
        if self._quota is not None:
            self._quota.close()


def build_tracer(settings: Settings) -> Tracer:
    """Create a tracer from settings; tracing is off when no LangSmith key is set."""
    if settings.langsmith_api_key is None or not settings.langsmith_api_key.get_secret_value():
        return Tracer(client=None, quota=None, project=settings.langsmith_project)
    # langsmith uploads via `requests`, which ignores the OS certificate store by default;
    # route it through truststore so TLS-inspecting proxies work.
    truststore.inject_into_ssl()
    client = Client(api_key=settings.langsmith_api_key.get_secret_value())
    quota = TraceQuota(settings.data_dir / "gateway" / "traces.sqlite")
    return Tracer(client=client, quota=quota, project=settings.langsmith_project)
