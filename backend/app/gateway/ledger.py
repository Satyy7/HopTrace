"""SQLite cost ledger: one row per gateway call. The source of truth for spend."""

import sqlite3
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from app.gateway.budget import Category

CallKind = Literal["chat", "embedding", "rerank", "batch"]
# reported: OpenRouter's usage.cost for this call; cache: served from cache, $0;
# computed: tokens x pinned price, used only when OpenRouter reported no cost.
CostSource = Literal["reported", "cache", "computed"]


@dataclass(frozen=True)
class LedgerEntry:
    """One gateway call, as recorded in the ledger."""

    category: Category
    kind: CallKind
    model: str
    request_hash: str
    cost_usd: float
    cost_source: CostSource
    cache_hit: bool
    provider: str | None = None
    run_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    latency_ms: float | None = None
    generation_id: str | None = None
    ts: str = ""

    def __post_init__(self) -> None:
        """Validate the cost fields and stamp the time if it isn't set."""
        if self.cost_usd < 0:
            raise ValueError("cost_usd must be non-negative")
        if self.cache_hit != (self.cost_source == "cache"):
            raise ValueError("cache_hit must be True exactly when cost_source is 'cache'")
        if self.cache_hit and self.cost_usd != 0:
            raise ValueError("cache hits cost $0")
        if not self.ts:
            object.__setattr__(self, "ts", datetime.now(UTC).isoformat())


_COLUMNS = [f.name for f in fields(LedgerEntry)]
_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    cost_usd REAL NOT NULL CHECK (cost_usd >= 0),
    cost_source TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    provider TEXT,
    run_id TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    latency_ms REAL,
    generation_id TEXT,
    ts TEXT NOT NULL
)
"""
_PAID_INDEX = (
    "CREATE INDEX IF NOT EXISTS paid_by_request ON calls (request_hash) WHERE cache_hit = 0"
)


class Ledger:
    """Append-only store of gateway calls with spend aggregation."""

    def __init__(self, path: Path) -> None:
        """Open (or create) the ledger database at ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute(_SCHEMA)
        self._conn.execute(_PAID_INDEX)
        self._conn.commit()

    def record(self, entry: LedgerEntry) -> None:
        """Append one call. Committed immediately so a crash cannot lose spend."""
        placeholders = ", ".join("?" for _ in _COLUMNS)
        self._conn.execute(
            f"INSERT INTO calls ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
            astuple(entry),
        )
        self._conn.commit()

    def spent_by_category(self) -> dict[Category, float]:
        """Return total spend per category; categories with no spend map to 0."""
        spent = dict.fromkeys(Category, 0.0)
        rows = self._conn.execute("SELECT category, SUM(cost_usd) FROM calls GROUP BY category")
        for category, total in rows:
            spent[Category(category)] = float(total)
        return spent

    def spent_today(self, run_id: str) -> float:
        """Return what ``run_id`` has spent since 00:00 UTC."""
        today = datetime.now(UTC).date().isoformat()
        query = "SELECT TOTAL(cost_usd) FROM calls WHERE run_id = ? AND ts >= ?"
        return float(self._conn.execute(query, (run_id, today)).fetchone()[0])

    def paid_latency_ms(self, request_hash: str) -> float | None:
        """Return the response time of the call that first paid for ``request_hash``."""
        row = self._conn.execute(
            "SELECT latency_ms FROM calls WHERE cache_hit = 0 AND request_hash = ? "
            "ORDER BY id LIMIT 1",
            (request_hash,),
        ).fetchone()
        return None if row is None else row[0]

    def total_spent(self) -> float:
        """Return cumulative spend across all categories."""
        return sum(self.spent_by_category().values())

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
