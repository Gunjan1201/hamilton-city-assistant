
from contextlib import contextmanager
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion import chunk_repository as chunk_repository_module
from hamilton_assistant.ingestion import repository as repository_module
from hamilton_assistant.ingestion.chunker import DocumentChunk
from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.repository import SourceDocumentRepository


@pytest.mark.integration
def test_chunk_repository_database_lifecycle(monkeypatch):
    """
    Test chunk insertion, retrieval, replacement, and deletion.

    All operations share one database transaction that is rolled back
    after the test.
    """
    connection = get_admin_connection()

    @contextmanager
    def shared_connection():
        yield connection

    monkeypatch.setattr(
        chunk_repository_module,
        "get_admin_connection",
        shared_connection,
    )

    monkeypatch.setattr(
        repository_module,
        "get_admin_connection",
        shared_connection,
    )

    source_repository = SourceDocumentRepository()
    chunk_repository = ChunkRepository()

    source_url = (
        f"https://www.hamilton.ca/__chunk_integration_test__/{uuid4()}"
    )

    try:
        # 1. Create a source document.
        document_id = source_repository.save_document(
            source_url=source_url,
            title="Chunk Integration Test",
            content="Original document content.",
            content_hash="a" * 64,
            content_type="text/html",
            etag=None,
            last_modified=None,
            raw_file_path="data/raw/chunk-integration.html",
            processed_file_path="data/processed/chunk-integration.txt",
            source_metadata={
                "category": "waste_recycling",
                "priority": 1,
            },
        )

        assert document_id > 0

        # 2. Insert two chunks.
        original_chunks = [
            DocumentChunk(
                chunk_index=0,
                content="Garbage collection information.",
                start_char=0,
                end_char=33,
            ),
            DocumentChunk(
                chunk_index=1,
                content="Recycling collection information.",
                start_char=100,
                end_char=134,
            ),
        ]

        inserted_count = chunk_repository.replace_chunks(
            document_id,
            original_chunks,
        )

        assert inserted_count == 2
        assert chunk_repository.count_chunks(document_id) == 2

        stored_chunks = chunk_repository.get_chunks(document_id)

        assert len(stored_chunks) == 2

        first_chunk = stored_chunks[0]

        assert first_chunk.chunk_index == 0
        assert first_chunk.content == "Garbage collection information."
        assert first_chunk.source_document_id == document_id
        assert first_chunk.metadata["source_url"] == source_url
        assert first_chunk.metadata["title"] == "Chunk Integration Test"
        assert first_chunk.metadata["category"] == "waste_recycling"
        assert first_chunk.content_hash.strip() != ""
        assert len(first_chunk.content_hash.strip()) == 64

        # 3. Verify the database stored the expected hash and JSONB metadata.
        database_rows = connection.execute(
            """
            SELECT content_hash, metadata
            FROM document_chunks
            WHERE source_document_id = %s
            ORDER BY chunk_index
            """,
            (document_id,),
        ).fetchall()

        assert len(database_rows) == 2
        assert len(database_rows[0][0].strip()) == 64
        assert database_rows[0][1]["category"] == "waste_recycling"

        # 4. Replace the original chunks with a new set.
        replacement_chunks = [
            DocumentChunk(
                chunk_index=0,
                content="Updated waste collection information.",
                start_char=0,
                end_char=38,
            )
        ]

        replacement_count = chunk_repository.replace_chunks(
            document_id,
            replacement_chunks,
        )

        assert replacement_count == 1
        assert chunk_repository.count_chunks(document_id) == 1

        replaced_chunks = chunk_repository.get_chunks(document_id)

        assert len(replaced_chunks) == 1
        assert replaced_chunks[0].content == (
            "Updated waste collection information."
        )
        assert replaced_chunks[0].chunk_index == 0

        # 5. Replacing with an empty list removes all chunks.
        deleted_count = chunk_repository.replace_chunks(document_id, [])

        assert deleted_count == 0
        assert chunk_repository.count_chunks(document_id) == 0
        assert chunk_repository.get_chunks(document_id) == []

        # 6. The source document remains intact.
        source = connection.execute(
            """
            SELECT content, source_metadata
            FROM source_documents
            WHERE id = %s
            """,
            (document_id,),
        ).fetchone()

        assert source[0] == "Original document content."
        assert source[1]["category"] == "waste_recycling"

    finally:
        # Nothing from this test remains in the database.
        connection.rollback()
        connection.close()
