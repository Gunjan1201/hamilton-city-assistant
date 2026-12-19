import pytest

from hamilton_assistant.pricing import (
    MODEL_PRICING,
    ModelPricing,
    calculate_cost,
)


def test_calculate_cost():
    pricing = ModelPricing(
        input_price_per_million=2.0,
        output_price_per_million=8.0,
    )

    assert (
        calculate_cost(
            model="test-model",
            input_tokens=100_000,
            output_tokens=50_000,
        )
        is None
    )

    MODEL_PRICING["test-model"] = pricing

    try:
        cost = calculate_cost(
            model="test-model",
            input_tokens=100_000,
            output_tokens=50_000,
        )
        assert cost == pytest.approx(0.6)
    finally:
        del MODEL_PRICING["test-model"]


def test_gpt_6_luna_pricing():
    cost = calculate_cost(
        model="gpt-6-luna",
        input_tokens=100_000,
        output_tokens=10_000,
    )

    assert cost == pytest.approx(0.015)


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
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_cost(
            model="gpt-6-luna",
            input_tokens=-100,
            output_tokens=50,
        )
