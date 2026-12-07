import pytest

from app.retrieval.outlets import OutletMatcher

MATCHER = OutletMatcher(
    ["Cnbc | World Business News Leader", "The Age", "Fortune", "Wired", "Polygon: Gaming", "Wired"]
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Did Wired report it?", ("Wired",)),
        ("Per Cnbc | World Business News Leader, yes", ("Cnbc | World Business News Leader",)),
        ("Did Cnbc say so?", ("Cnbc | World Business News Leader",)),
        ("Did CNBC say so?", ("Cnbc | World Business News Leader",)),
        ("Did Polygon review it?", ("Polygon: Gaming",)),
        # Case-sensitive and whole-word: ordinary words and longer words do not match.
        ("In the age of AI, fortune favours the wired.", ()),
        ("Wiredness and Fortunes", ()),
        ("Did cnbc say so?", ()),
        # Order of first mention, each outlet once.
        ("Fortune, then The Age, then Fortune again, then Wired", ("Fortune", "The Age", "Wired")),
    ],
)
def test_find(text: str, expected: tuple[str, ...]) -> None:
    assert MATCHER.find(text) == expected
