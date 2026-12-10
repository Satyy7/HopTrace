"""Rule-based question router: which answering path a question needs, from its text alone.

Three shapes, decided by what the question asks:

- **temporal:** a yes/no question about time: it names a publication day, or it orders
  reports ("before", "after", "later") or asks whether reporting changed or stayed
  consistent, without setting two claims side by side ("while", "compared to", "both").
- **comparison:** any other yes/no question; it sets claims from several reports against
  each other.
- **lookup:** everything else ("who", "which", "what"): the evidence converges on one
  entity, so a single search usually finds it.

The router is free and deterministic, and it never sees the dataset's question type. It has
no "unanswerable" shape on purpose: in MultiHop-RAG those questions share a recognizable
template, so a rule for them would score the template, not the system. They take the lookup
path like any other open question and must be caught by the answerer's own abstention.
"""

import re
from enum import StrEnum

from app.retrieval.dates import find_days

_AUXILIARY = r"(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|should)"
_YES_NO_START = re.compile(rf"\s*{_AUXILIARY}\b", re.IGNORECASE)
# A leading clause ("After the report ..., did ...") can come before the yes/no question.
_LEADING_CLAUSE = re.compile(r"\s*(?:between|after|before|since|following|regarding)\b", re.I)
_YES_NO_AFTER_COMMA = re.compile(rf",\s*{_AUXILIARY}\b", re.IGNORECASE)
_TIME_CUE = re.compile(
    r"\b(?:before|after|since|later|earlier|prior|previous(?:ly)?|subsequent(?:ly)?|"
    r"chang(?:e|ed|es|ing)|shift(?:s|ed|ing)?|remain(?:s|ed)?|consisten(?:t|tly|cy)|"
    r"inconsisten(?:t|tly|cy))\b",
    re.IGNORECASE,
)
_SIDE_BY_SIDE = re.compile(
    r"\b(?:while|whereas|unlike|both|in contrast|compared (?:to|with)|similar(?:ly)? to)\b",
    re.IGNORECASE,
)


class Shape(StrEnum):
    """What a question asks for."""

    TEMPORAL = "temporal"
    COMPARISON = "comparison"
    LOOKUP = "lookup"


def is_yes_no(question: str) -> bool:
    """Whether ``question`` is a yes/no question, possibly after a leading time clause."""
    if _YES_NO_START.match(question):
        return True
    return bool(_LEADING_CLAUSE.match(question) and _YES_NO_AFTER_COMMA.search(question))


def classify(question: str) -> Shape:
    """Return the shape of ``question``."""
    if not is_yes_no(question):
        return Shape.LOOKUP
    if find_days(question):
        return Shape.TEMPORAL
    if _TIME_CUE.search(question) and not _SIDE_BY_SIDE.search(question):
        return Shape.TEMPORAL
    return Shape.COMPARISON
