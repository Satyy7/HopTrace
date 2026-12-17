from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from app.gateway.budget import Category
from app.gateway.ledger import Ledger, LedgerEntry


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    led = Ledger(tmp_path / "ledger.sqlite")
    yield led
    led.close()


def _entry(category: Category, cost: float, *, cache_hit: bool = False) -> LedgerEntry:
    return LedgerEntry(
        category=category,
        kind="chat",
        model="m",
        request_hash="h",
        cost_usd=cost,
        cost_source="cache" if cache_hit else "reported",
        cache_hit=cache_hit,
    )


def test_empty_ledger_reports_zero_for_every_category(ledger: Ledger) -> None:
    assert ledger.spent_by_category() == dict.fromkeys(Category, 0.0)
    assert ledger.total_spent() == 0.0


def test_spend_aggregates_by_category(ledger: Ledger) -> None:
    ledger.record(_entry(Category.GENERATION, 0.25))
    ledger.record(_entry(Category.GENERATION, 0.5))
    ledger.record(_entry(Category.JUDGE, 0.125))
    ledger.record(_entry(Category.JUDGE, 0.0, cache_hit=True))
    spent = ledger.spent_by_category()
    assert spent[Category.GENERATION] == pytest.approx(0.75)
    assert spent[Category.JUDGE] == pytest.approx(0.125)
    assert ledger.total_spent() == pytest.approx(0.875)


def test_spend_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite"
    first = Ledger(path)
    first.record(_entry(Category.DEBUG, 0.001))
    first.close()
    second = Ledger(path)
    assert second.total_spent() == pytest.approx(0.001)
    second.close()


def test_paid_latency_is_that_of_the_first_paid_call(ledger: Ledger) -> None:
    assert ledger.paid_latency_ms("h") is None
    ledger.record(_entry(Category.GENERATION, 0.0, cache_hit=True))
    assert ledger.paid_latency_ms("h") is None
    for latency in (120.0, 900.0):  # the cache keeps the first reply, so its time is the one
        ledger.record(replace(_entry(Category.GENERATION, 0.1), latency_ms=latency))
    assert ledger.paid_latency_ms("h") == 120.0


def test_timestamp_is_set() -> None:
    assert _entry(Category.DEBUG, 0.0).ts


@pytest.mark.parametrize(
    ("cost", "source", "hit", "message"),
    [
        (-0.01, "reported", False, "non-negative"),
        (0.0, "cache", False, "cache_hit must be True"),
        (0.0, "reported", True, "cache_hit must be True"),
        (0.01, "cache", True, r"\$0"),
    ],
)
def test_inconsistent_entries_rejected(cost: float, source: str, hit: bool, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LedgerEntry(
            category=Category.DEBUG,
            kind="chat",
            model="m",
            request_hash="h",
            cost_usd=cost,
            cost_source=source,  # type: ignore[arg-type]
            cache_hit=hit,
        )
