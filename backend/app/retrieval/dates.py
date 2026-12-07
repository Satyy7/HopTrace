"""Find the publication days a question names, for date-aware retrieval.

Questions name days as "October 7, 2023" (also "October 7th, 2023") or in ISO form
("2023-10-04" or "2023-10-04T22:42:00+00:00"). The day is taken as written: in MultiHop-RAG
it is the UTC day of the article's ``published_at``. Month-day mentions without a year are
ignored rather than guessed.
"""

import re
from datetime import date

_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_LONG = re.compile(rf"\b({'|'.join(_MONTHS)}) (\d{{1,2}})(?:st|nd|rd|th)?, (\d{{4}})\b")
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?!\d)")


def find_days(text: str) -> tuple[str, ...]:
    """ISO days (``YYYY-MM-DD``) named in ``text``, in order of first mention.

    Impossible dates ("February 30, 2023") are skipped.
    """
    found: list[tuple[int, int, int, int]] = []  # (position, year, month, day)
    for match in _LONG.finditer(text):
        month = _MONTHS.index(match[1]) + 1
        found.append((match.start(), int(match[3]), month, int(match[2])))
    for match in _ISO.finditer(text):
        found.append((match.start(), int(match[1]), int(match[2]), int(match[3])))
    days: dict[str, None] = {}
    for _, year, month, day in sorted(found):
        try:
            days[date(year, month, day).isoformat()] = None
        except ValueError:
            continue
    return tuple(days)
