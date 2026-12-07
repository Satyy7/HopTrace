import pytest

from app.retrieval.diversity import cap_per_article

RANKING = ["d-a:000", "d-a:001", "d-b:000", "d-a:002", "d-c:000", "d-b:001"]


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        (1, ["d-a:000", "d-b:000", "d-c:000", "d-a:001", "d-a:002", "d-b:001"]),
        (2, ["d-a:000", "d-a:001", "d-b:000", "d-c:000", "d-b:001", "d-a:002"]),
        (3, RANKING),
    ],
)
def test_cap_moves_extra_chunks_behind_and_drops_nothing(cap: int, expected: list[str]) -> None:
    assert cap_per_article(RANKING, cap) == tuple(expected)


def test_cap_must_be_positive() -> None:
    assert cap_per_article([], 1) == ()
    with pytest.raises(ValueError, match="at least 1"):
        cap_per_article(RANKING, 0)
