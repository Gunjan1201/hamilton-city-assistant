from decimal import Decimal

import pytest

from hamilton_assistant.ingestion.embedding_cost import (
    EMBEDDING_MODEL_PRICES,
    EmbeddingCostEstimator,
)


@pytest.fixture
def estimator():
    return EmbeddingCostEstimator()


def test_counts_tokens(estimator):
    assert estimator.count_tokens("Hamilton city services and information") == 5


def test_rejects_empty_text(estimator):
    with pytest.raises(ValueError, match="empty text"):
        estimator.count_tokens("   ")


def test_rejects_non_string_text(estimator):
    with pytest.raises(TypeError, match="string"):
        estimator.count_tokens(123)


def test_estimates_single_chunk(estimator):
    result = estimator.estimate(["Hamilton city services and information"])

    assert result.model == "text-embedding-3-small"
    assert result.chunks == 1
    assert result.total_tokens == 5
    assert result.price_per_million_tokens == Decimal("0.02")
    assert result.estimated_cost_usd == Decimal("0.00000010")


def test_estimates_multiple_chunks(estimator):
    result = estimator.estimate(
        [
            "Hamilton city services",
            "Waste collection information",
        ]
    )

    assert result.chunks == 2
    assert result.total_tokens == (
        estimator.count_tokens("Hamilton city services")
        + estimator.count_tokens("Waste collection information")
    )


def test_estimates_zero_chunks(estimator):
    result = estimator.estimate([])

    assert result.chunks == 0
    assert result.total_tokens == 0
    assert result.estimated_cost_usd == Decimal("0E-8")


def test_supports_large_embedding_model():
    estimator = EmbeddingCostEstimator("text-embedding-3-large")

    assert estimator.price == EMBEDDING_MODEL_PRICES["text-embedding-3-large"]


def test_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unsupported embedding model"):
        EmbeddingCostEstimator("unknown-model")


def test_rejects_empty_model():
    with pytest.raises(ValueError, match="empty"):
        EmbeddingCostEstimator("")


def test_rejects_non_string_model():
    with pytest.raises(ValueError, match="empty"):
        EmbeddingCostEstimator(None)
