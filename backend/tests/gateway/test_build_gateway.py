import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.gateway.budget import Category
from app.gateway.client import build_gateway
from app.gateway.pricing import Price, PriceSnapshot


def _settings(tmp_path: Path, **values: object) -> Settings:
    return Settings(_env_file=None, HOPTRACE_DATA_DIR=tmp_path, **values)


@pytest.fixture
def with_snapshot(tmp_path: Path) -> Path:
    PriceSnapshot("2026-12-06T00:00:00+00:00", {"m": Price(1e-8, 0.0, 0.0, "p")}).save(
        tmp_path / "gateway" / "prices"
    )
    return tmp_path


def test_builds_with_parsed_cap_approvals(with_snapshot: Path) -> None:
    settings = _settings(
        with_snapshot, OPENROUTER_API_KEY="sk-test", HOPTRACE_CAP_APPROVALS=" judge, debug ,"
    )

    async def build_and_close() -> None:
        async with build_gateway(settings, run_id="r1") as gateway:
            approved = gateway._guard.approved_past_warning
            assert approved == frozenset({Category.JUDGE, Category.DEBUG})
        assert (with_snapshot / "gateway" / "ledger.sqlite").exists()

    asyncio.run(build_and_close())


def test_unknown_approval_category_is_rejected(with_snapshot: Path) -> None:
    settings = _settings(with_snapshot, OPENROUTER_API_KEY="sk-test", HOPTRACE_CAP_APPROVALS="juge")
    with pytest.raises(ValueError, match="juge"):
        build_gateway(settings)


def test_requires_api_key(with_snapshot: Path) -> None:
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        build_gateway(_settings(with_snapshot))


def test_requires_price_snapshot(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="hoptrace prices"):
        build_gateway(_settings(tmp_path, OPENROUTER_API_KEY="sk-test"))
