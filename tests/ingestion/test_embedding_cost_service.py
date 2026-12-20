from unittest.mock import MagicMock

import pytest

from hamilton_assistant.ingestion.embedding_cost import (
    EmbeddingCostEstimator,
)
from hamilton_assistant.ingestion.embedding_cost_service import (
    EmbeddingCostService,
)


@pytest.fixture
def repository():
    mock = MagicMock()
    mock.get_missing_chunks.side_effect = [
        [
            (1, "Hamilton city services and information"),
            (2, "Waste collection and recycling information"),
        ],
        [],
    ]
    return mock


@pytest.fixture
def service(repository):
    return EmbeddingCostService(
        estimator=EmbeddingCostEstimator(),
        repository=repository,
        batch_size=2,
    )


def test_estimates_missing_chunks(service, repository):
    result = service.estimate_missing_embeddings()

    assert result.chunks == 2
    assert result.total_tokens > 0
    assert result.estimated_cost_usd >= 0

    assert repository.get_missing_chunks.call_count == 2

    first_call = repository.get_missing_chunks.call_args_list[0]
    second_call = repository.get_missing_chunks.call_args_list[1]

    assert first_call.kwargs == {
        "model": "text-embedding-3-small",
        "limit": 2,
        "after_chunk_id": 0,
    }

    assert second_call.kwargs == {
        "model": "text-embedding-3-small",
        "limit": 2,
        "after_chunk_id": 2,
    }


def test_processes_multiple_batches(service, repository):
    repository.get_missing_chunks.side_effect = [
        [
            (1, "Hamilton city services"),
            (2, "Waste collection"),
        ],
        [
            (3, "Public health information"),
        ],
    ]

    result = service.estimate_missing_embeddings()

    assert result.chunks == 3
    assert result.total_tokens > 0
    assert repository.get_missing_chunks.call_count == 2

    second_call = repository.get_missing_chunks.call_args_list[1]

    assert second_call.kwargs["after_chunk_id"] == 2


def test_respects_max_chunks(service, repository):
    repository.get_missing_chunks.side_effect = [
        [
            (1, "Hamilton city services"),
            (2, "Waste collection"),
        ],
        [
            (3, "Public health information"),
            (4, "Transit information"),
        ],
    ]

    result = service.estimate_missing_embeddings(max_chunks=3)

    assert result.chunks == 3
    assert repository.get_missing_chunks.call_count == 2

    second_call = repository.get_missing_chunks.call_args_list[1]

    assert second_call.kwargs["limit"] == 1
    assert second_call.kwargs["after_chunk_id"] == 2


def test_returns_zero_when_no_chunks_are_missing(service, repository):
    repository.get_missing_chunks.side_effect = [[]]

    result = service.estimate_missing_embeddings()

    assert result.chunks == 0
    assert result.total_tokens == 0
    assert result.estimated_cost_usd == 0
    assert repository.get_missing_chunks.call_count == 1


def test_respects_max_chunks_when_repository_returns_extra_rows(
    service,
    repository,
):
    repository.get_missing_chunks.side_effect = [
        [
            (1, "Hamilton city services"),
            (2, "Waste collection"),
        ],
        [
            (3, "Public health information"),
            (4, "Transit information"),
        ],
    ]

    result = service.estimate_missing_embeddings(max_chunks=3)

    assert result.chunks == 3


def test_rejects_zero_max_chunks(service):
    with pytest.raises(ValueError, match="greater than zero"):
        service.estimate_missing_embeddings(max_chunks=0)


def test_rejects_boolean_max_chunks(service):
    with pytest.raises(TypeError, match="integer or None"):
        service.estimate_missing_embeddings(max_chunks=True)


def test_rejects_invalid_batch_size(repository):
    with pytest.raises(ValueError, match="greater than zero"):
        EmbeddingCostService(
            repository=repository,
            batch_size=0,
        )


def test_rejects_boolean_batch_size(repository):
    with pytest.raises(TypeError, match="integer"):
        EmbeddingCostService(
            repository=repository,
            batch_size=True,
        )
