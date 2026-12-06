import pytest

from app.gateway.budget import (
    CAPS_USD,
    HARD_STOP_USD,
    BudgetGuard,
    CapApprovalRequiredError,
    Category,
    CategoryCapError,
    HardStopError,
)

ZERO = dict.fromkeys(Category, 0.0)


def test_caps_cover_every_category_and_sum_to_hard_stop() -> None:
    assert set(CAPS_USD) == set(Category)
    assert sum(CAPS_USD.values()) == pytest.approx(HARD_STOP_USD)
    assert HARD_STOP_USD == 9.50


def test_small_call_is_allowed() -> None:
    BudgetGuard().check(Category.GENERATION, 0.01, ZERO)


def test_hard_stop_triggers_on_cumulative_spend() -> None:
    # Every category is under its own cap, but the total would pass $9.50.
    spent = {c: cap * 0.79 for c, cap in CAPS_USD.items()}  # 7.505 total
    guard = BudgetGuard(caps=dict.fromkeys(Category, 100.0))
    with pytest.raises(HardStopError):
        guard.check(Category.DEBUG, 2.0, spent)


def test_hard_stop_takes_precedence_over_category_errors() -> None:
    spent = {**ZERO, Category.GENERATION: 9.49}
    with pytest.raises(HardStopError):
        BudgetGuard().check(Category.GENERATION, 0.02, spent)


def test_category_cap_blocks_even_when_approved() -> None:
    spent = {**ZERO, Category.EMBEDDINGS: 0.19}
    guard = BudgetGuard(approved_past_warning=frozenset({Category.EMBEDDINGS}))
    with pytest.raises(CategoryCapError):
        guard.check(Category.EMBEDDINGS, 0.02, spent)


@pytest.mark.parametrize(("spent_before", "estimate"), [(0.0, 0.16), (0.15, 0.01), (0.17, 0.0)])
def test_reaching_80_percent_requires_approval(spent_before: float, estimate: float) -> None:
    spent = {**ZERO, Category.EMBEDDINGS: spent_before}  # cap 0.20, so 80% = 0.16
    with pytest.raises(CapApprovalRequiredError):
        BudgetGuard().check(Category.EMBEDDINGS, estimate, spent)


def test_just_below_80_percent_is_allowed() -> None:
    spent = {**ZERO, Category.EMBEDDINGS: 0.15}
    BudgetGuard().check(Category.EMBEDDINGS, 0.0099, spent)


def test_approval_allows_between_80_and_100_percent() -> None:
    spent = {**ZERO, Category.EMBEDDINGS: 0.17}
    guard = BudgetGuard(approved_past_warning=frozenset({Category.EMBEDDINGS}))
    guard.check(Category.EMBEDDINGS, 0.02, spent)


def test_approval_is_per_category() -> None:
    spent = {**ZERO, Category.JUDGE: 2.10}
    guard = BudgetGuard(approved_past_warning=frozenset({Category.GENERATION}))
    with pytest.raises(CapApprovalRequiredError):
        guard.check(Category.JUDGE, 0.01, spent)


def test_spending_exactly_to_the_cap_is_allowed_when_approved() -> None:
    spent = {**ZERO, Category.EMBEDDINGS: 0.1}
    guard = BudgetGuard(approved_past_warning=frozenset({Category.EMBEDDINGS}))
    guard.check(Category.EMBEDDINGS, 0.1, spent)  # 0.1 + 0.1 == 0.2 in intent, not in floats


def test_spending_exactly_to_the_hard_stop_is_allowed() -> None:
    spent = {**ZERO, Category.DEBUG: 0.1, Category.GENERATION: 0.2}
    guard = BudgetGuard(caps=dict.fromkeys(Category, 100.0), hard_stop_usd=0.3)
    guard.check(Category.JUDGE, 0.0, spent)  # 0.1 + 0.2 == 0.30000000000000004


def test_negative_estimate_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        BudgetGuard().check(Category.DEBUG, -0.01, ZERO)
