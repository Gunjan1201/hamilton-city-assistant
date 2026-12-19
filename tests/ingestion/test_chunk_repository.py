
import hashlib
from unittest.mock import MagicMock

import pytest

from hamilton_assistant.ingestion.chunker import DocumentChunk
from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.repository import DocumentNotFoundError


@pytest.fixture
def repository(monkeypatch):
    connection = MagicMock()
    connection.__enter__.return_value = connection

    monkeypatch.setattr(
        "hamilton_assistant.ingestion.chunk_repository.get_admin_connection",
        lambda: connection,
    )

    return ChunkRepository(), connection


def test_replace_chunks_stores_chunks_with_metadata(repository):
    repo, connection = repository

    connection.execute.return_value.fetchone.return_value = (
        "https://www.hamilton.ca/test",
        "Test Page",
        {"category": "waste_recycling", "priority": 1},
    )

    chunks = [
        DocumentChunk(
            chunk_index=0,
            content="First chunk",
            start_char=0,
            end_char=11,
        ),
        DocumentChunk(
            chunk_index=1,
            content="Second chunk",
            start_char=100,
            end_char=112,
        ),
    ]

    result = repo.replace_chunks(10, chunks)

    assert result == 2

    delete_calls = [
        call_args
        for call_args in connection.execute.call_args_list
        if "DELETE FROM document_chunks" in call_args.args[0]
    ]

    assert len(delete_calls) == 1
    assert delete_calls[0].args[1] == (10,)

    cursor = connection.cursor.return_value
    inserted_rows = cursor.executemany.call_args.args[1]

    assert len(inserted_rows) == 2
    assert inserted_rows[0][0:5] == (10, 0, "First chunk", 0, 11)
    assert inserted_rows[1][0:5] == (10, 1, "Second chunk", 100, 112)

    metadata = inserted_rows[0][5].obj

    assert metadata["source_document_id"] == 10
    assert metadata["source_url"] == "https://www.hamilton.ca/test"
    assert metadata["title"] == "Test Page"
    assert metadata["category"] == "waste_recycling"
    assert metadata["chunk_index"] == 0


def test_replace_chunks_generates_sha256_hashes(repository):
    repo, connection = repository

    connection.execute.return_value.fetchone.return_value = (
        "https://www.hamilton.ca/test",
        "Test Page",
        {},
    )

    chunk = DocumentChunk(
        chunk_index=0,
        content="Hamilton waste collection",
        start_char=0,
        end_char=26,
    )

    repo.replace_chunks(10, [chunk])

    inserted_rows = connection.cursor.return_value.executemany.call_args.args[1]
    stored_hash = inserted_rows[0][6]

    expected_hash = hashlib.sha256(
        b"Hamilton waste collection"
    ).hexdigest()

    assert stored_hash == expected_hash


def test_replace_chunks_with_empty_list_deletes_existing_chunks(repository):
    repo, connection = repository

    connection.execute.return_value.fetchone.return_value = (
        "https://www.hamilton.ca/test",
        "Test Page",
        {},
    )

    result = repo.replace_chunks(10, [])

    assert result == 0

    delete_calls = [
        call_args
        for call_args in connection.execute.call_args_list
        if "DELETE FROM document_chunks" in call_args.args[0]
    ]

    assert len(delete_calls) == 1
    assert delete_calls[0].args[1] == (10,)

    connection.cursor.return_value.executemany.assert_not_called()


def test_replace_chunks_raises_for_missing_document(repository):
    repo, connection = repository

    connection.execute.return_value.fetchone.return_value = None

    with pytest.raises(DocumentNotFoundError):
        repo.replace_chunks(999, [])

    connection.cursor.return_value.executemany.assert_not_called()


@pytest.mark.parametrize("document_id", [0, -1, True, "10"])
def test_replace_chunks_rejects_invalid_document_id(repository, document_id):
    repo, connection = repository

    with pytest.raises((TypeError, ValueError)):
        repo.replace_chunks(document_id, [])

    connection.execute.assert_not_called()


def test_replace_chunks_rejects_non_list(repository):
    repo, connection = repository

    with pytest.raises(TypeError, match="list"):
        repo.replace_chunks(10, "not a list")

    connection.execute.assert_not_called()


def test_replace_chunks_rejects_invalid_chunk(repository):
    repo, connection = repository

    with pytest.raises(TypeError, match="DocumentChunk"):
        repo.replace_chunks(10, ["invalid"])

    connection.execute.assert_not_called()


def test_get_chunks_returns_stored_chunks(repository):
    repo, connection = repository

    connection.execute.return_value.fetchall.return_value = [
        (
            1,
            10,
            0,
            "First chunk",
            0,
            11,
            {"category": "waste_recycling"},
            "a" * 64,
        ),
        (
            2,
            10,
            1,
            "Second chunk",
            100,
            112,
            {"category": "waste_recycling"},
            "b" * 64,
        ),
    ]

    chunks = repo.get_chunks(10)

    assert len(chunks) == 2
    assert chunks[0].id == 1
    assert chunks[0].content == "First chunk"
    assert chunks[0].chunk_index == 0
    assert chunks[0].metadata["category"] == "waste_recycling"
    assert chunks[1].content == "Second chunk"
    assert chunks[1].content_hash == "b" * 64


def test_get_chunks_returns_empty_list(repository):
    repo, connection = repository

    connection.execute.return_value.fetchall.return_value = []

    assert repo.get_chunks(10) == []


def test_count_chunks_returns_database_count(repository):
    repo, connection = repository

    connection.execute.return_value.fetchone.return_value = (25,)

    assert repo.count_chunks(10) == 25
