
import pytest

from hamilton_assistant.context import ContextBudget, estimate_tokens


def test_default_context_budget():
    budget = ContextBudget()

    assert budget.max_context_tokens == 4000
    assert budget.reserved_output_tokens == 500
    assert budget.available_input_tokens == 3500


def test_custom_context_budget():
    budget = ContextBudget(
        max_context_tokens=8000,
        reserved_output_tokens=1000,
    )

    assert budget.available_input_tokens == 7000


def test_estimate_tokens():
    assert estimate_tokens("Hello Hamilton City Assistant") == 4


def test_estimate_tokens_empty_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0


def test_reject_zero_context_budget():
    budget = ContextBudget(max_context_tokens=0)

    with pytest.raises(ValueError):
        budget.validate()


def test_reject_negative_output_reservation():
    budget = ContextBudget(
        max_context_tokens=4000,
        reserved_output_tokens=-100,
    )

    with pytest.raises(ValueError):
        budget.validate()


def test_reject_output_reservation_equal_to_context():
    budget = ContextBudget(
        max_context_tokens=4000,
        reserved_output_tokens=4000,
    )

    with pytest.raises(ValueError):
        budget.validate()
