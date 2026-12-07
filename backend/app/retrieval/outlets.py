"""Detect the news outlets a question names, for metadata-aware retrieval.

Each corpus outlet is matched by its full name, and by its short form before ``" | "`` or
``": "`` (``"Cnbc"`` from ``"Cnbc | World Business News Leader"``), which is also matched in
capitals (``"CNBC"``). Matching is case-sensitive and whole-word, so outlets named like
ordinary words ("The Age", "Fortune", "Rivals") do not match prose such as "the age of".
"""

import re
from collections.abc import Iterable

_SHORT_FORM = re.compile(r" \| |: ")


def _word(name: str) -> str:
    return rf"(?<!\w){re.escape(name)}(?!\w)"


class OutletMatcher:
    """Finds corpus outlet names in text."""

    def __init__(self, outlets: Iterable[str]) -> None:
        """Compile one pattern per outlet from its full name and short form."""
        self._patterns: dict[str, re.Pattern[str]] = {}
        for outlet in sorted(set(outlets)):
            names = [outlet]
            short = _SHORT_FORM.split(outlet)[0]
            if short != outlet:
                names += [short, short.upper()]
            self._patterns[outlet] = re.compile("|".join(_word(n) for n in names))

    def find(self, text: str) -> tuple[str, ...]:
        """Outlets named in ``text``, in order of first mention."""
        positions = {}
        for outlet, pattern in self._patterns.items():
            match = pattern.search(text)
            if match:
                positions[outlet] = match.start()
        return tuple(sorted(positions, key=lambda o: (positions[o], o)))
