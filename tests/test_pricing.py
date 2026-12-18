import pytest

from hamilton_assistant.pricing import (
    MODEL_PRICING,
    ModelPricing,
    calculate_cost,
)


def test_calculate_cost():
    MODEL_PRICING["test-model"] = ModelPricing(
        input_price_per_million=2.0,
        output_price_per_million=8.0,
    )

    cost = calculate_cost(
        model="test-model",
        input_tokens=100_000,
        output_tokens=50_000,
    )

    assert cost == pytest.approx(0.6)

    del MODEL_PRICING["test-model"]


def test_unknown_model_returns_none():
    assert (
        calculate_cost(
            model="unknown-model",
            input_tokens=100,
            output_tokens=50,
        )
        is None
    )


def test_negative_token_count_raises_error():
    MODEL_PRICING["test-model"] = ModelPricing(
        input_price_per_million=2.0,
        output_price_per_million=8.0,
    )

    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_cost(
            model="test-model",
            input_tokens=-100,
            output_tokens=50,
        )

    del MODEL_PRICING["test-model"]
