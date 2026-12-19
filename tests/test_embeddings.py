from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, BadRequestError

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingResult,
    OpenAIEmbeddingProvider,
    SimulatedEmbeddingProvider,
)
from hamilton_assistant.retry import NonRetryableError


def test_simulated_provider_returns_correct_dimensions() -> None:
    provider = SimulatedEmbeddingProvider()

    results = provider.embed(["Where can I find waste collection information?"])

    assert len(results) == 1
    assert results[0].dimensions == DEFAULT_EMBEDDING_DIMENSIONS
    assert len(results[0].vector) == DEFAULT_EMBEDDING_DIMENSIONS


def test_simulated_provider_returns_deterministic_vectors() -> None:
    provider = SimulatedEmbeddingProvider(dimensions=8)

    first = provider.embed(["City of Hamilton waste collection"])
    second = provider.embed(["City of Hamilton waste collection"])

    assert first[0].vector == second[0].vector


def test_simulated_provider_returns_different_vectors_for_different_text() -> None:
    provider = SimulatedEmbeddingProvider(dimensions=8)

    first = provider.embed(["Waste collection"])
    second = provider.embed(["Property taxes"])

    assert first[0].vector != second[0].vector


def test_simulated_provider_supports_multiple_texts() -> None:
    provider = SimulatedEmbeddingProvider(dimensions=8)

    results = provider.embed(
        [
            "Waste collection",
            "Property taxes",
            "Building permits",
        ]
    )

    assert len(results) == 3
    assert all(result.dimensions == 8 for result in results)


def test_simulated_provider_returns_token_count() -> None:
    provider = SimulatedEmbeddingProvider(dimensions=8)

    results = provider.embed(["Hamilton City waste collection"])

    assert results[0].token_count == 4


def test_simulated_provider_returns_empty_list_for_empty_batch() -> None:
    provider = SimulatedEmbeddingProvider()

    assert provider.embed([]) == []


def test_simulated_provider_rejects_empty_text() -> None:
    provider = SimulatedEmbeddingProvider()

    with pytest.raises(ValueError, match="empty text"):
        provider.embed(["   "])


def test_simulated_provider_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="positive"):
        SimulatedEmbeddingProvider(dimensions=0)


def test_embedding_result_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="Vector length"):
        EmbeddingResult(
            model="test-model",
            vector=[0.1, 0.2],
            dimensions=3,
            token_count=2,
        )


def test_embedding_result_rejects_negative_token_count() -> None:
    with pytest.raises(ValueError, match="negative"):
        EmbeddingResult(
            model="test-model",
            vector=[0.1, 0.2],
            dimensions=2,
            token_count=-1,
        )


def create_embedding_response(
    vectors: list[list[float]],
    total_tokens: int,
):
    return SimpleNamespace(
        data=[
            SimpleNamespace(embedding=vector)
            for vector in vectors
        ],
        usage=SimpleNamespace(total_tokens=total_tokens),
    )


def test_openai_provider_returns_embeddings() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    client.embeddings.create.return_value = create_embedding_response(
        vectors=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        total_tokens=10,
    )

    provider = OpenAIEmbeddingProvider(
        client=client,
        dimensions=3,
    )

    results = provider.embed(["Waste collection", "Property taxes"])

    assert len(results) == 2
    assert results[0].vector == [0.1, 0.2, 0.3]
    assert results[1].vector == [0.4, 0.5, 0.6]

    assert all(result.model == DEFAULT_EMBEDDING_MODEL for result in results)
    assert all(result.dimensions == 3 for result in results)

    assert sum(result.token_count for result in results) == 10

    client.embeddings.create.assert_called_once_with(
        model=DEFAULT_EMBEDDING_MODEL,
        input=["Waste collection", "Property taxes"],
        dimensions=3,
        encoding_format="float",
    )


def test_openai_provider_handles_empty_batch_without_api_call() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    provider = OpenAIEmbeddingProvider(client=client)

    assert provider.embed([]) == []

    client.embeddings.create.assert_not_called()


def test_openai_provider_rejects_empty_text_without_api_call() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    provider = OpenAIEmbeddingProvider(client=client)

    with pytest.raises(ValueError, match="empty text"):
        provider.embed(["Waste collection", " "])

    client.embeddings.create.assert_not_called()


def test_openai_provider_rejects_response_count_mismatch() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    client.embeddings.create.return_value = create_embedding_response(
        vectors=[[0.1, 0.2]],
        total_tokens=4,
    )

    provider = OpenAIEmbeddingProvider(
        client=client,
        dimensions=2,
    )

    with pytest.raises(ValueError, match="does not match"):
        provider.embed(["First", "Second"])


def test_openai_provider_retries_connection_errors() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    client.embeddings.create.side_effect = [
        APIConnectionError(request=MagicMock()),
        create_embedding_response(
            vectors=[[0.1, 0.2]],
            total_tokens=3,
        ),
    ]

    provider = OpenAIEmbeddingProvider(
        client=client,
        dimensions=2,
        max_attempts=2,
    )

    from unittest.mock import patch

    with patch("hamilton_assistant.retry.time.sleep"):
        results = provider.embed(["Waste collection"])

    assert len(results) == 1
    assert results[0].vector == [0.1, 0.2]
    assert client.embeddings.create.call_count == 2



def test_openai_provider_does_not_retry_permanent_errors() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    client.embeddings.create.side_effect = BadRequestError(
        message="Invalid embedding request",
        response=MagicMock(status_code=400, headers={}),
        body={"error": {"message": "Invalid embedding request"}},
    )

    provider = OpenAIEmbeddingProvider(
        client=client,
        dimensions=2,
        max_attempts=3,
    )

    with pytest.raises(NonRetryableError):
        provider.embed(["Waste collection"])

    assert client.embeddings.create.call_count == 1

def test_openai_provider_rejects_invalid_configuration() -> None:
    client = MagicMock()
    client.with_options.return_value = client

    with pytest.raises(ValueError, match="positive"):
        OpenAIEmbeddingProvider(client=client, dimensions=0)

    with pytest.raises(ValueError, match="at least 1"):
        OpenAIEmbeddingProvider(client=client, max_attempts=0)
