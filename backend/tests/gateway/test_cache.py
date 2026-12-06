from collections.abc import Iterator
from pathlib import Path

import pytest

from app.gateway.cache import ResponseCache, request_key


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[ResponseCache]:
    c = ResponseCache(tmp_path / "cache.sqlite")
    yield c
    c.close()


def test_key_ignores_dict_order() -> None:
    a = {"model": "m", "provider": {"only": ["p"], "allow_fallbacks": False}, "input": ["x"]}
    b = {"input": ["x"], "provider": {"allow_fallbacks": False, "only": ["p"]}, "model": "m"}
    assert request_key(a) == request_key(b)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"provider": {"only": ["other"], "allow_fallbacks": False}},
        {"temperature": 0.7},
        {"input": ["y"]},
    ],
)
def test_key_changes_with_model_provider_params_or_input(change: dict[str, object]) -> None:
    base = {"model": "m", "provider": {"only": ["p"], "allow_fallbacks": False}, "input": ["x"]}
    assert request_key(base) != request_key({**base, **change})


def test_roundtrip_and_contains(cache: ResponseCache) -> None:
    assert cache.get("k") is None
    assert "k" not in cache
    cache.put("k", "m", {"choices": [{"message": {"content": "héllo"}}]})
    assert "k" in cache
    assert cache.get("k") == {"choices": [{"message": {"content": "héllo"}}]}


def test_never_overwrites(cache: ResponseCache) -> None:
    cache.put("k", "m", {"answer": "first"})
    cache.put("k", "m", {"answer": "second"})
    assert cache.get("k") == {"answer": "first"}


def test_persists_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite"
    first = ResponseCache(path)
    first.put("k", "m", {"v": 1})
    first.close()
    second = ResponseCache(path)
    assert second.get("k") == {"v": 1}
    second.close()
