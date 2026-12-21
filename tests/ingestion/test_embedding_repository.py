from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion.embedding_repository import (
    EmbeddingRepository,
    StoredEmbedding,
)


@pytest.fixture
def repository() -> EmbeddingRepository:
    return EmbeddingRepository()


@pytest.fixture
def sample_embedding() -> EmbeddingResult:
    return EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=12,
    )


def test_save_embeddings_inserts_vectors(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (2,)

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.save_embeddings(
            [1, 2],
            [sample_embedding, sample_embedding],
        )

    assert result == 2
    connection.cursor.return_value.executemany.assert_called_once()

    query, rows = connection.cursor.return_value.executemany.call_args.args

    assert "ON CONFLICT" in query
    assert len(rows) == 2
    assert rows[0][0] == 1
    assert rows[1][0] == 2
    assert rows[0][1] == "text-embedding-3-small"
    assert rows[0][2].startswith("[0.1,")
    assert rows[0][3] == 1536
    assert rows[0][4] == 12


def test_save_embeddings_returns_zero_for_empty_input(
    repository: EmbeddingRepository,
) -> None:
    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        result = repository.save_embeddings([], [])

    assert result == 0
    mock_connection.assert_not_called()


def test_save_embeddings_rejects_non_list_chunk_ids(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    with pytest.raises(TypeError, match="Chunk IDs"):
        repository.save_embeddings(
            (1,),  # type: ignore[arg-type]
            [sample_embedding],
        )


def test_save_embeddings_rejects_non_list_embeddings(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    with pytest.raises(TypeError, match="Embeddings"):
        repository.save_embeddings(
            [1],
            (sample_embedding,),  # type: ignore[arg-type]
        )


def test_save_embeddings_rejects_mismatched_lengths(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    with pytest.raises(ValueError, match="must match"):
        repository.save_embeddings([1, 2], [sample_embedding])


@pytest.mark.parametrize("chunk_id", [0, -1])
def test_save_embeddings_rejects_invalid_chunk_ids(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
    chunk_id: int,
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        repository.save_embeddings([chunk_id], [sample_embedding])


def test_save_embeddings_rejects_boolean_chunk_id(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    with pytest.raises(TypeError, match="integer"):
        repository.save_embeddings([True], [sample_embedding])


def test_save_embeddings_rejects_duplicate_chunk_ids(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    with pytest.raises(ValueError, match="unique"):
        repository.save_embeddings(
            [1, 1],
            [sample_embedding, sample_embedding],
        )


def test_save_embeddings_rejects_invalid_embedding_type(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(TypeError, match="EmbeddingResult"):
        repository.save_embeddings(
            [1],
            ["not an embedding"],  # type: ignore[list-item]
        )


def test_save_embeddings_rejects_wrong_dimensions(
    repository: EmbeddingRepository,
) -> None:
    embedding = EmbeddingResult(
        model="test-model",
        vector=[0.1, 0.2],
        dimensions=2,
        token_count=3,
    )

    with pytest.raises(ValueError, match="1536"):
        repository.save_embeddings([1], [embedding])


def test_save_embeddings_rejects_missing_chunks(
    repository: EmbeddingRepository,
    sample_embedding: EmbeddingResult,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (0,)

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        with pytest.raises(ValueError, match="do not exist"):
            repository.save_embeddings([999], [sample_embedding])

    connection.cursor.return_value.executemany.assert_called_once()


def test_get_embedding_returns_stored_embedding(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (
        10,
        "text-embedding-3-small",
        "[0.1,0.2,0.3]",
        3,
        8,
    )

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.get_embedding(
            10,
            "text-embedding-3-small",
        )

    assert result == StoredEmbedding(
        chunk_id=10,
        model="text-embedding-3-small",
        vector=[0.1, 0.2, 0.3],
        dimensions=3,
        token_count=8,
    )


def test_get_embedding_returns_none_when_not_found(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = None

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.get_embedding(999, "text-embedding-3-small")

    assert result is None


def test_get_embedding_rejects_invalid_chunk_id(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        repository.get_embedding(0, "text-embedding-3-small")


def test_get_embedding_rejects_empty_model(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        repository.get_embedding(1, " ")


def test_get_missing_chunk_ids_returns_ids(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [
        (1,),
        (4,),
        (8,),
    ]

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.get_missing_chunk_ids("text-embedding-3-small")

    assert result == [1, 4, 8]


def test_get_missing_chunk_ids_applies_limit(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [(1,), (2,)]

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.get_missing_chunk_ids(
            "text-embedding-3-small",
            limit=2,
        )

    assert result == [1, 2]

    query, parameters = connection.execute.call_args.args

    assert "LIMIT %s" in query
    assert parameters == ("text-embedding-3-small", 2)


def test_get_missing_chunk_ids_rejects_invalid_limit(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        repository.get_missing_chunk_ids(
            "text-embedding-3-small",
            limit=0,
        )


def test_count_embeddings_returns_count(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (756,)

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as mock_connection:
        mock_connection.return_value.__enter__.return_value = connection

        result = repository.count_embeddings("text-embedding-3-small")

    assert result == 756


def test_count_embeddings_rejects_empty_model(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        repository.count_embeddings(" ")


def test_get_missing_chunks_returns_ids_and_content(
    repository: EmbeddingRepository,
) -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [
        (101, "Garbage collection information."),
        (102, "Recycling collection information."),
    ]

    with patch(
        "hamilton_assistant.ingestion.embedding_repository.get_ingestion_connection"
    ) as get_connection:
        get_connection.return_value.__enter__.return_value = connection

        result = repository.get_missing_chunks(
            "text-embedding-3-small",
            limit=10,
            after_chunk_id=100,
        )

    assert result == [
        (101, "Garbage collection information."),
        (102, "Recycling collection information."),
    ]

    query, parameters = connection.execute.call_args.args

    assert "chunks.content" in query
    assert "chunks.id > %s" in query
    assert "LIMIT %s" in query
    assert parameters == ("text-embedding-3-small", 100, 10)


def test_get_missing_chunks_rejects_empty_model(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="model cannot be empty"):
        repository.get_missing_chunks("")


def test_get_missing_chunks_rejects_invalid_limit(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        repository.get_missing_chunks(
            "text-embedding-3-small",
            limit=0,
        )


def test_get_missing_chunks_rejects_boolean_limit(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(TypeError, match="Limit must be an integer"):
        repository.get_missing_chunks(
            "text-embedding-3-small",
            limit=True,
        )


def test_get_missing_chunks_rejects_boolean_cursor(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(
        TypeError,
        match="After chunk ID must be an integer",
    ):
        repository.get_missing_chunks(
            "text-embedding-3-small",
            after_chunk_id=True,
        )


def test_get_missing_chunks_rejects_negative_cursor(
    repository: EmbeddingRepository,
) -> None:
    with pytest.raises(
        ValueError,
        match="After chunk ID cannot be negative",
    ):
        repository.get_missing_chunks(
            "text-embedding-3-small",
            after_chunk_id=-1,
        )
