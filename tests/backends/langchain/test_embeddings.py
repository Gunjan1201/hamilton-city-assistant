
from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.backends.langchain.embeddings import (
    LangChainEmbeddingProvider,
)
from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingResult,
)


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_empty_api_key(mock_embeddings):
    with pytest.raises(ValueError, match="API key"):
        LangChainEmbeddingProvider(api_key=" ")


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_empty_model(mock_embeddings):
    with pytest.raises(ValueError, match="model"):
        LangChainEmbeddingProvider(
            api_key="test-key",
            model=" ",
        )


@pytest.mark.parametrize(
    ("dimensions", "batch_size"),
    [
        (0, 100),
        (-1, 100),
        (1536, 0),
        (1536, -1),
    ],
)
@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_invalid_configuration(
    mock_embeddings,
    dimensions: int,
    batch_size: int,
):
    with pytest.raises(ValueError):
        LangChainEmbeddingProvider(
            api_key="test-key",
            dimensions=dimensions,
            batch_size=batch_size,
        )


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_non_integer_configuration(mock_embeddings):
    with pytest.raises(TypeError, match="integer"):
        LangChainEmbeddingProvider(
            api_key="test-key",
            dimensions=3.5,
        )

    with pytest.raises(TypeError, match="integer"):
        LangChainEmbeddingProvider(
            api_key="test-key",
            batch_size=True,
        )


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_creates_embedding_client(mock_embeddings):
    provider = LangChainEmbeddingProvider(
        api_key="test-key",
    )

    assert provider.model == DEFAULT_EMBEDDING_MODEL
    assert provider.dimensions == DEFAULT_EMBEDDING_DIMENSIONS
    assert provider.batch_size == 100

    mock_embeddings.assert_called_once_with(
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
        api_key="test-key",
        max_retries=0,
    )


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_embeds_documents_as_embedding_results(mock_embeddings):
    mock_client = MagicMock()

    mock_client.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    mock_embeddings.return_value = mock_client

    provider = LangChainEmbeddingProvider(
        api_key="test-key",
        dimensions=3,
    )

    texts = ["Waste collection", "Recycling information"]
    results = provider.embed(texts)

    assert len(results) == 2
    assert all(isinstance(result, EmbeddingResult) for result in results)

    assert results[0].vector == [0.1, 0.2, 0.3]
    assert results[1].vector == [0.4, 0.5, 0.6]

    assert all(result.model == DEFAULT_EMBEDDING_MODEL for result in results)
    assert all(result.dimensions == 3 for result in results)

    assert results[0].token_count == provider.cost_estimator.count_tokens(texts[0])
    assert results[1].token_count == provider.cost_estimator.count_tokens(texts[1])

    mock_client.embed_documents.assert_called_once_with(texts)


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_handles_empty_input(mock_embeddings):
    provider = LangChainEmbeddingProvider(
        api_key="test-key",
    )

    assert provider.embed([]) == []

    mock_embeddings.return_value.embed_documents.assert_not_called()


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_empty_text(mock_embeddings):
    provider = LangChainEmbeddingProvider(
        api_key="test-key",
    )

    with pytest.raises(ValueError, match="empty text"):
        provider.embed(["Waste collection", " "])

    mock_embeddings.return_value.embed_documents.assert_not_called()


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_non_string_input(mock_embeddings):
    provider = LangChainEmbeddingProvider(
        api_key="test-key",
    )

    with pytest.raises(TypeError, match="string"):
        provider.embed(["Waste collection", 123])

    mock_embeddings.return_value.embed_documents.assert_not_called()


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_processes_documents_in_batches(mock_embeddings):
    mock_client = MagicMock()

    mock_client.embed_documents.side_effect = [
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        [[0.7, 0.8, 0.9]],
    ]

    mock_embeddings.return_value = mock_client

    provider = LangChainEmbeddingProvider(
        api_key="test-key",
        dimensions=3,
        batch_size=2,
    )

    results = provider.embed(
        ["Document one", "Document two", "Document three"]
    )

    assert len(results) == 3
    assert all(isinstance(result, EmbeddingResult) for result in results)

    assert mock_client.embed_documents.call_count == 2


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_wrong_embedding_dimensions(mock_embeddings):
    mock_client = MagicMock()

    mock_client.embed_documents.return_value = [
        [0.1, 0.2],
    ]

    mock_embeddings.return_value = mock_client

    provider = LangChainEmbeddingProvider(
        api_key="test-key",
        dimensions=3,
    )

    with pytest.raises(ValueError, match="dimensions"):
        provider.embed(["Waste collection"])


@patch("hamilton_assistant.backends.langchain.embeddings.OpenAIEmbeddings")
def test_rejects_response_count_mismatch(mock_embeddings):
    mock_client = MagicMock()

    mock_client.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
    ]

    mock_embeddings.return_value = mock_client

    provider = LangChainEmbeddingProvider(
        api_key="test-key",
        dimensions=3,
    )

    with pytest.raises(ValueError, match="count"):
        provider.embed(["First document", "Second document"])


def test_rejects_unsupported_cost_estimation_model():
    with pytest.raises(ValueError, match="Unsupported embedding model"):
        LangChainEmbeddingProvider(
            api_key="test-key",
            model="unsupported-model",
        )
