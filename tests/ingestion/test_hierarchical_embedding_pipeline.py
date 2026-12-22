from unittest.mock import Mock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion.hierarchical_embedding_pipeline import (
    HierarchicalEmbeddingPipeline,
)

MODEL = "text-embedding-3-small"


def make_embedding(
    *,
    model: str = MODEL,
    dimensions: int = 1536,
    token_count: int = 10,
) -> EmbeddingResult:
    return EmbeddingResult(
        model=model,
        vector=[0.01] * dimensions,
        dimensions=dimensions,
        token_count=token_count,
    )


def make_repository(
    missing_chunks: list[tuple[int, str]],
) -> Mock:
    repository = Mock()
    repository.count_missing_children.return_value = len(missing_chunks)
    repository.get_missing_children.side_effect = [
        missing_chunks,
        [],
    ]
    repository.save_child_embeddings.side_effect = lambda child_ids, embeddings: len(
        child_ids
    )
    return repository


def test_dry_run_counts_missing_children_without_embedding() -> None:
    repository = make_repository(
        [
            (1, "First child"),
            (2, "Second child"),
            (3, "Third child"),
        ]
    )
    provider = Mock()
    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
    )

    result = pipeline.run(dry_run=True)

    assert result.model == MODEL
    assert result.dry_run is True
    assert result.chunks_found == 3
    assert result.chunks_processed == 0
    assert result.batches_processed == 0
    assert result.total_tokens == 0

    provider.embed.assert_not_called()
    repository.save_child_embeddings.assert_not_called()


def test_dry_run_respects_max_chunks() -> None:
    repository = make_repository(
        [
            (1, "First child"),
            (2, "Second child"),
            (3, "Third child"),
        ]
    )
    pipeline = HierarchicalEmbeddingPipeline(
        provider=Mock(),
        repository=repository,
    )

    result = pipeline.run(max_chunks=2, dry_run=True)

    assert result.chunks_found == 2
    assert result.chunks_processed == 0


def test_processes_children_in_batches() -> None:
    repository = Mock()
    repository.get_missing_children.side_effect = [
        [(1, "First child"), (2, "Second child")],
        [(3, "Third child")],
        [],
    ]
    repository.save_child_embeddings.side_effect = lambda child_ids, embeddings: len(
        child_ids
    )

    first_batch = [
        make_embedding(token_count=10),
        make_embedding(token_count=20),
    ]
    second_batch = [make_embedding(token_count=30)]

    provider = Mock()
    provider.embed.side_effect = [first_batch, second_batch]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
        batch_size=2,
    )

    result = pipeline.run()

    assert result.dry_run is False
    assert result.chunks_found == 3
    assert result.chunks_processed == 3
    assert result.batches_processed == 2
    assert result.total_tokens == 60

    assert provider.embed.call_count == 2
    assert repository.save_child_embeddings.call_count == 2

    repository.save_child_embeddings.assert_any_call(
        [1, 2],
        first_batch,
    )
    repository.save_child_embeddings.assert_any_call(
        [3],
        second_batch,
    )


def test_max_chunks_limits_processing() -> None:
    repository = Mock()
    repository.get_missing_children.return_value = [
        (1, "First child"),
        (2, "Second child"),
    ]
    repository.save_child_embeddings.side_effect = lambda child_ids, embeddings: len(
        child_ids
    )

    provider = Mock()
    provider.embed.return_value = [
        make_embedding(),
        make_embedding(),
    ]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
        batch_size=10,
    )

    result = pipeline.run(max_chunks=2)

    assert result.chunks_found == 2
    assert result.chunks_processed == 2
    assert result.batches_processed == 1

    repository.get_missing_children.assert_called_once_with(
        model=MODEL,
        limit=2,
    )


def test_rejects_unexpected_embedding_count() -> None:
    repository = Mock()
    repository.get_missing_children.return_value = [
        (1, "First child"),
        (2, "Second child"),
    ]

    provider = Mock()
    provider.embed.return_value = [make_embedding()]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
    )

    with pytest.raises(
        ValueError,
        match="unexpected result count",
    ):
        pipeline.run()

    repository.save_child_embeddings.assert_not_called()


def test_rejects_unexpected_embedding_model() -> None:
    repository = Mock()
    repository.get_missing_children.return_value = [
        (1, "First child"),
    ]

    provider = Mock()
    provider.embed.return_value = [
        make_embedding(model="unexpected-model"),
    ]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
    )

    with pytest.raises(
        ValueError,
        match="unexpected model",
    ):
        pipeline.run()

    repository.save_child_embeddings.assert_not_called()


def test_rejects_unexpected_embedding_dimensions() -> None:
    repository = Mock()
    repository.get_missing_children.return_value = [
        (1, "First child"),
    ]

    provider = Mock()
    provider.embed.return_value = [
        make_embedding(dimensions=1535),
    ]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
    )

    with pytest.raises(
        ValueError,
        match="1536-dimensional",
    ):
        pipeline.run()

    repository.save_child_embeddings.assert_not_called()


def test_rejects_incomplete_embedding_persistence() -> None:
    repository = Mock()
    repository.get_missing_children.return_value = [
        (1, "First child"),
        (2, "Second child"),
    ]
    repository.save_child_embeddings.return_value = 1

    provider = Mock()
    provider.embed.return_value = [
        make_embedding(),
        make_embedding(),
    ]

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
    )

    with pytest.raises(
        RuntimeError,
        match="Not all generated child embeddings were saved",
    ):
        pipeline.run()


@pytest.mark.parametrize(
    ("model", "max_chunks", "dry_run", "exception"),
    [
        ("", None, False, ValueError),
        ("   ", None, False, ValueError),
        (MODEL, 0, False, ValueError),
        (MODEL, -1, False, ValueError),
        (MODEL, True, False, TypeError),
        (MODEL, 1.5, False, TypeError),
        (MODEL, None, "yes", TypeError),
    ],
)
def test_validates_run_arguments(
    model: str,
    max_chunks: int | None,
    dry_run: bool,
    exception: type[Exception],
) -> None:
    pipeline = HierarchicalEmbeddingPipeline(
        provider=Mock(),
        repository=Mock(),
    )

    with pytest.raises(exception):
        pipeline.run(
            model=model,
            max_chunks=max_chunks,
            dry_run=dry_run,
        )


@pytest.mark.parametrize(
    ("batch_size", "exception"),
    [
        (0, ValueError),
        (-1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ],
)
def test_validates_batch_size(
    batch_size: int,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        HierarchicalEmbeddingPipeline(
            provider=Mock(),
            repository=Mock(),
            batch_size=batch_size,
        )
