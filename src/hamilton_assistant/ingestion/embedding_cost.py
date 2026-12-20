from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import tiktoken

from hamilton_assistant.embeddings import DEFAULT_EMBEDDING_MODEL

# USD per one million input tokens.
EMBEDDING_MODEL_PRICES = {
    "text-embedding-3-small": Decimal("0.02"),
    "text-embedding-3-large": Decimal("0.13"),
}


@dataclass(frozen=True)
class EmbeddingCostEstimate:
    """Estimated embedding usage and cost."""

    model: str
    chunks: int
    total_tokens: int
    price_per_million_tokens: Decimal
    estimated_cost_usd: Decimal


class EmbeddingCostEstimator:
    """Estimate embedding token usage and cost without API calls."""

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if model not in EMBEDDING_MODEL_PRICES:
            raise ValueError(f"Unsupported embedding model: {model}")

        self.model = model
        self.price = EMBEDDING_MODEL_PRICES[model]

        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in one text string."""

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        if not text.strip():
            raise ValueError("Cannot count tokens for empty text.")

        return len(self.encoding.encode(text))

    def estimate(
        self,
        chunks: Sequence[str],
    ) -> EmbeddingCostEstimate:
        """Estimate token usage and cost for a collection of chunks."""

        total_tokens = 0

        for chunk in chunks:
            total_tokens += self.count_tokens(chunk)

        estimated_cost = Decimal(total_tokens) * self.price / Decimal(1000000)

        estimated_cost = estimated_cost.quantize(
            Decimal("0.00000001"),
            rounding=ROUND_HALF_UP,
        )

        return EmbeddingCostEstimate(
            model=self.model,
            chunks=len(chunks),
            total_tokens=total_tokens,
            price_per_million_tokens=self.price,
            estimated_cost_usd=estimated_cost,
        )
