from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """Model pricing in USD per one million tokens."""

    input_price_per_million: float
    output_price_per_million: float


MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-6-luna": ModelPricing(
        input_price_per_million=0.10,
        output_price_per_million=0.50,
    ),
}


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    """
    Calculate estimated model cost in USD.

    Returns None when pricing is not configured.
    """

    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")

    pricing = MODEL_PRICING.get(model)

    if pricing is None:
        return None

    input_cost = (input_tokens * pricing.input_price_per_million) / 1_000_000

    output_cost = (output_tokens * pricing.output_price_per_million) / 1_000_000

    return input_cost + output_cost
