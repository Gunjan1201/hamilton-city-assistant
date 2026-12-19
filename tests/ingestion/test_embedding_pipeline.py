
from unittest.mock import MagicMock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion.embedding_pipeline import (
    EmbeddingPipeline,
    EmbeddingPipelineResult,
)


@pytest.fixture
def provider():
    mock = MagicMock()
    mock.embed.side_effect = lambda texts: [
        EmbeddingResult(
            model="text-embedding-3-small",
            vector=[0.1] * 1536,
            dimensions=1536,
            token_count=10,
        )
        for _ in texts
    ]
    return mock


@pytest.fixture
def repository():
    mock = MagicMock()
    mock.save_embeddings.side_effect = lambda chunk_ids, embeddings: len(
        chunk_ids
    )
    return mock

@pytest.fixture
def pipeline(provider, repository):
    return EmbeddingPipeline(
        provider=provider,
        repository=repository,
        batch_size=2,
    )


def test_pipeline_generates_and_saves_embeddings(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.side_effect = [
        [(1, "First chunk."), (2, "Second chunk.")],
        [],
    ]

    result = pipeline.run(model="text-embedding-3-small")

    assert result == EmbeddingPipelineResult(
        model="text-embedding-3-small",
        dry_run=False,
        chunks_found=2,
        chunks_processed=2,
        batches_processed=1,
        total_tokens=20,
    )

    provider.embed.assert_called_once_with(
        ["First chunk.", "Second chunk."]
    )

    repository.save_embeddings.assert_called_once()
    saved_ids, saved_embeddings = (
        repository.save_embeddings.call_args.args
    )

    assert saved_ids == [1, 2]
    assert len(saved_embeddings) == 2


def test_pipeline_processes_multiple_batches(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.side_effect = [
        [(1, "First."), (2, "Second.")],
        [(3, "Third."), (4, "Fourth.")],
        [],
    ]

    result = pipeline.run(model="text-embedding-3-small")

    assert result.chunks_found == 4
    assert result.chunks_processed == 4
    assert result.batches_processed == 2
    assert result.total_tokens == 40

    assert provider.embed.call_count == 2
    assert repository.save_embeddings.call_count == 2


def test_pipeline_respects_max_chunks(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.side_effect = [
        [(1, "First."), (2, "Second.")],
    ]

    result = pipeline.run(
        model="text-embedding-3-small",
        max_chunks=2,
    )

    assert result.chunks_found == 2
    assert result.chunks_processed == 2
    assert result.batches_processed == 1
    assert provider.embed.call_count == 1



def test_pipeline_dry_run_does_not_generate_or_save(
    pipeline,
    provider,
    repository,
):
    repository.count_missing_chunks.return_value = 5

    result = pipeline.run(
        model="text-embedding-3-small",
        dry_run=True,
    )

    assert result == EmbeddingPipelineResult(
        model="text-embedding-3-small",
        dry_run=True,
        chunks_found=5,
        chunks_processed=0,
        batches_processed=0,
        total_tokens=0,
    )

    repository.count_missing_chunks.assert_called_once_with(
        "text-embedding-3-small"
    )
    repository.get_missing_chunks.assert_not_called()
    provider.embed.assert_not_called()
    repository.save_embeddings.assert_not_called()


def test_pipeline_returns_zero_when_no_chunks_are_missing(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.return_value = []

    result = pipeline.run(model="text-embedding-3-small")

    assert result.chunks_found == 0
    assert result.chunks_processed == 0
    assert result.batches_processed == 0
    assert result.total_tokens == 0

    provider.embed.assert_not_called()
    repository.save_embeddings.assert_not_called()


def test_pipeline_rejects_unexpected_embedding_count(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.return_value = [
        (1, "First."),
        (2, "Second."),
    ]

    provider.embed.side_effect = None
    provider.embed.return_value = [
        EmbeddingResult(
            model="text-embedding-3-small",
            vector=[0.1] * 1536,
            dimensions=1536,
            token_count=10,
        )
    ]

    with pytest.raises(ValueError, match="unexpected result count"):
        pipeline.run(model="text-embedding-3-small")

    repository.save_embeddings.assert_not_called()


def test_pipeline_rejects_unexpected_embedding_model(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.return_value = [
        (1, "First."),
    ]

    provider.embed.side_effect = None
    provider.embed.return_value = [
        EmbeddingResult(
            model="another-model",
            vector=[0.1] * 1536,
            dimensions=1536,
            token_count=10,
        )
    ]

    with pytest.raises(ValueError, match="unexpected model"):
        pipeline.run(model="text-embedding-3-small")

    repository.save_embeddings.assert_not_called()


def test_pipeline_rejects_wrong_embedding_dimensions(
    pipeline,
    provider,
    repository,
):
    repository.get_missing_chunks.return_value = [
        (1, "First."),
    ]

    provider.embed.side_effect = None
    provider.embed.return_value = [
        EmbeddingResult(
            model="text-embedding-3-small",
            vector=[0.1] * 100,
            dimensions=100,
            token_count=10,
        )
    ]

    with pytest.raises(ValueError, match="1536-dimensional"):
        pipeline.run(model="text-embedding-3-small")

    repository.save_embeddings.assert_not_called()


def test_pipeline_rejects_incomplete_database_save(
    pipeline,
    repository,
):
    repository.get_missing_chunks.return_value = [
        (1, "First."),
        (2, "Second."),
    ]
    repository.save_embeddings.side_effect = None
    repository.save_embeddings.return_value = 1

    with pytest.raises(RuntimeError, match="Not all generated embeddings"):
        pipeline.run(model="text-embedding-3-small")


def test_pipeline_rejects_invalid_batch_size(provider):
    with pytest.raises(ValueError, match="greater than zero"):
        EmbeddingPipeline(
            provider=provider,
            batch_size=0,
        )


def test_pipeline_rejects_boolean_batch_size(provider):
    with pytest.raises(TypeError, match="Batch size must be an integer"):
        EmbeddingPipeline(
            provider=provider,
            batch_size=True,
        )


def test_pipeline_rejects_empty_model(pipeline):
    with pytest.raises(ValueError, match="model cannot be empty"):
        pipeline.run(model="")


def test_pipeline_rejects_invalid_max_chunks(pipeline):
    with pytest.raises(ValueError, match="greater than zero"):
        pipeline.run(
            model="text-embedding-3-small",
            max_chunks=0,
        )


def test_pipeline_rejects_boolean_max_chunks(pipeline):
    with pytest.raises(TypeError, match="Maximum chunks must be an integer"):
        pipeline.run(
            model="text-embedding-3-small",
            max_chunks=True,
        )


def test_pipeline_rejects_non_boolean_dry_run(pipeline):
    with pytest.raises(TypeError, match="Dry run must be a boolean"):
        pipeline.run(
            model="text-embedding-3-small",
            dry_run=1,
        )
