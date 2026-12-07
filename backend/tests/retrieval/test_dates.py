import pytest

from app.retrieval.dates import find_days


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the report published on October 7, 2023 by Wired", ("2023-10-07",)),
        ("on November 13th, 2023 and then", ("2023-11-13",)),
        ("published at '2023-10-04T22:42:00+00:00'", ("2023-10-04",)),
        # Order of first mention, each day once; ISO and long forms mixed.
        (
            "2023-12-01, then September 30, 2023, then December 1, 2023",
            ("2023-12-01", "2023-09-30"),
        ),
        # No year, impossible dates and non-dates are ignored.
        ("on October 7 the team", ()),
        ("February 30, 2023 and 2023-13-01", ()),
        ("version 12023-10-04", ()),
    ],
)
def test_find_days(text: str, expected: tuple[str, ...]) -> None:
    assert find_days(text) == expected
