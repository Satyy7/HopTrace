"""Spend categories, their caps (a $10 total budget) and the guard that enforces them."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


class Category(StrEnum):
    """Every paid call carries exactly one of these tags."""

    EMBEDDINGS = "embeddings"
    ENRICHMENT = "enrichment"
    RERANK = "rerank"
    GENERATION = "generation"
    JUDGE = "judge"
    GUARDRAILS = "guardrails"
    DEBUG = "debug"


CAPS_USD: Mapping[Category, float] = {
    Category.EMBEDDINGS: 0.20,
    Category.ENRICHMENT: 0.70,
    Category.RERANK: 1.00,
    Category.GENERATION: 3.00,
    Category.JUDGE: 2.50,
    Category.GUARDRAILS: 0.60,
    Category.DEBUG: 1.50,
}
HARD_STOP_USD = 9.50
WARN_FRACTION = 0.80
# Float tolerance for threshold comparisons (0.8 * 0.20 != 0.16 in binary floating point).
# One nano-dollar is far below the cheapest real call (~1e-7 USD).
_EPS_USD = 1e-9


class BudgetError(RuntimeError):
    """Base class: a paid call was refused before it was made."""


class HardStopError(BudgetError):
    """The call would take cumulative spend past the hard stop."""


class CategoryCapError(BudgetError):
    """The call would take its category past 100% of the cap."""


class CapApprovalRequiredError(BudgetError):
    """The call would take its category to 80% of the cap or beyond, which needs approval."""


class DailyLimitError(BudgetError):
    """The call would take a run's spend today past its daily limit."""


@dataclass(frozen=True)
class BudgetGuard:
    """Decide, before a call is made, whether its estimated cost is allowed.

    ``approved_past_warning`` lists categories explicitly approved (``HOPTRACE_CAP_APPROVALS``)
    to run between 80% and 100% of their cap. Nothing can pass 100% of a cap or the hard stop.
    """

    caps: Mapping[Category, float] = field(default_factory=lambda: dict(CAPS_USD))
    hard_stop_usd: float = HARD_STOP_USD
    approved_past_warning: frozenset[Category] = frozenset()

    def check(
        self, category: Category, estimate_usd: float, spent: Mapping[Category, float]
    ) -> None:
        """Raise a ``BudgetError`` subclass if the call must not be made."""
        if estimate_usd < 0:
            raise ValueError("estimate_usd must be non-negative")
        total_after = sum(spent.values()) + estimate_usd
        if total_after > self.hard_stop_usd + _EPS_USD:
            raise HardStopError(
                f"hard stop: cumulative ${total_after:.4f} would exceed ${self.hard_stop_usd:.2f}"
            )
        cap = self.caps[category]
        category_after = spent.get(category, 0.0) + estimate_usd
        if category_after > cap + _EPS_USD:
            raise CategoryCapError(
                f"{category}: ${category_after:.4f} would exceed its ${cap:.2f} cap"
            )
        reaches_warning = category_after >= WARN_FRACTION * cap - _EPS_USD
        if reaches_warning and category not in self.approved_past_warning:
            raise CapApprovalRequiredError(
                f"{category}: ${category_after:.4f} reaches {WARN_FRACTION:.0%} of its "
                f"${cap:.2f} cap; to continue, add it to HOPTRACE_CAP_APPROVALS"
            )
