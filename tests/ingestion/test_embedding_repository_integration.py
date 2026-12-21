from contextlib import contextmanager
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion import chunk_repository as chunk_repository_module
from hamilton_assistant.ingestion import (
    embedding_repository as embedding_repository_module,
)
from hamilton_assistant.ingestion import repository as repository_module
from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.chunker import DocumentChunk
from hamilton_assistant.ingestion.embedding_repository import EmbeddingRepository
from hamilton_assistant.ingestion.repository import SourceDocumentRepository


@pytest.mark.integration
def test_embedding_repository_database_lifecycle(monkeypatch):
    """Test embedding insertion, retrieval, replacement, and cascade deletion."""

    connection = get_admin_connection()

    @contextmanager
    def shared_connection():
        yield connection

    monkeypatch.setattr(
        embedding_repository_module,
        "get_ingestion_connection",
        shared_connection,
    )
    monkeypatch.setattr(
        chunk_repository_module,
        "get_ingestion_connection",
        shared_connection,
    )
    monkeypatch.setattr(
        repository_module,
        "get_ingestion_connection",
        shared_connection,
    )

    source_repository = SourceDocumentRepository()
    chunk_repository = ChunkRepository()
    embedding_repository = EmbeddingRepository()

    source_url = f"https://www.hamilton.ca/__embedding_integration_test__/{uuid4()}"
    model = "text-embedding-3-small"

    try:
        # 1. Create a source document.
        document_id = source_repository.save_document(
            source_url=source_url,
            title="Embedding Integration Test",
            content="Waste collection and recycling information.",
            content_hash="b" * 64,
            content_type="text/html",
            etag=None,
            last_modified=None,
            raw_file_path="data/raw/embedding-integration.html",
            processed_file_path="data/processed/embedding-integration.txt",
            source_metadata={
                "category": "waste_recycling",
                "priority": 1,
            },
        )

        assert document_id > 0

        # 2. Create two chunks.
        chunks = [
            DocumentChunk(
                chunk_index=0,
                content="Garbage collection information.",
                start_char=0,
                end_char=33,
            ),
            DocumentChunk(
                chunk_index=1,
                content="Recycling collection information.",
                start_char=34,
                end_char=68,
            ),
        ]

        assert chunk_repository.replace_chunks(document_id, chunks) == 2

        stored_chunks = chunk_repository.get_chunks(document_id)
        assert len(stored_chunks) == 2

        chunk_ids = [chunk.id for chunk in stored_chunks]

        # 3. Verify both test chunks initially need embeddings.
        missing_ids = set(embedding_repository.get_missing_chunk_ids(model))
        assert set(chunk_ids).issubset(missing_ids)

        # 4. Save two embeddings.
        embeddings = [
            EmbeddingResult(
                model=model,
                vector=[0.1] * 1536,
                dimensions=1536,
                token_count=10,
            ),
            EmbeddingResult(
                model=model,
                vector=[0.2] * 1536,
                dimensions=1536,
                token_count=12,
            ),
        ]

        saved_count = embedding_repository.save_embeddings(
            chunk_ids,
            embeddings,
        )

        assert saved_count == 2

        stored_test_embeddings = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_chunk_embeddings
            WHERE chunk_id = ANY(%s)
              AND embedding_model = %s
            """,
            (chunk_ids, model),
        ).fetchone()[0]

        assert stored_test_embeddings == 2

        missing_ids = set(embedding_repository.get_missing_chunk_ids(model))
        assert not set(chunk_ids).intersection(missing_ids)

        # 5. Retrieve and verify the first embedding.
        stored_embedding = embedding_repository.get_embedding(
            chunk_ids[0],
            model,
        )

        assert stored_embedding is not None
        assert stored_embedding.chunk_id == chunk_ids[0]
        assert stored_embedding.model == model
        assert stored_embedding.dimensions == 1536
        assert stored_embedding.token_count == 10
        assert len(stored_embedding.vector) == 1536
        assert stored_embedding.vector[0] == pytest.approx(0.1)

        # 6. Verify the database stored the expected vector.
        database_row = connection.execute(
            """
            SELECT
                embedding_model,
                dimensions,
                token_count,
                vector_dims(embedding)
            FROM document_chunk_embeddings
            WHERE chunk_id = %s
            """,
            (chunk_ids[0],),
        ).fetchone()

        assert database_row == (model, 1536, 10, 1536)

        # 7. Save an updated embedding for the first chunk.
        updated_embedding = EmbeddingResult(
            model=model,
            vector=[0.3] * 1536,
            dimensions=1536,
            token_count=15,
        )

        assert (
            embedding_repository.save_embeddings(
                [chunk_ids[0]],
                [updated_embedding],
            )
            == 1
        )

        stored_test_embeddings = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_chunk_embeddings
            WHERE chunk_id = ANY(%s)
              AND embedding_model = %s
            """,
            (chunk_ids, model),
        ).fetchone()[0]

        assert stored_test_embeddings == 2

        updated_stored = embedding_repository.get_embedding(
            chunk_ids[0],
            model,
        )

        assert updated_stored is not None
        assert updated_stored.vector[0] == pytest.approx(0.3)
        assert updated_stored.token_count == 15

        # 8. Verify the missing-embedding query supports a limit.
        another_model = "integration-test-model"

        limited_missing_ids = embedding_repository.get_missing_chunk_ids(
            another_model,
            limit=1,
        )

        assert len(limited_missing_ids) == 1

        # 9. Replace the document chunks.
        # ON DELETE CASCADE should remove their embeddings.
        replacement_chunks = [
            DocumentChunk(
                chunk_index=0,
                content="Updated waste collection information.",
                start_char=0,
                end_char=38,
            )
        ]

        assert (
            chunk_repository.replace_chunks(
                document_id,
                replacement_chunks,
            )
            == 1
        )

        remaining_test_embeddings = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_chunk_embeddings
            WHERE chunk_id = ANY(%s)
              AND embedding_model = %s
            """,
            (chunk_ids, model),
        ).fetchone()[0]

        assert remaining_test_embeddings == 0

        assert (
            embedding_repository.get_embedding(
                chunk_ids[0],
                model,
            )
            is None
        )

        # 10. The replacement chunk should need an embedding.
        replacement_stored_chunks = chunk_repository.get_chunks(document_id)

        assert len(replacement_stored_chunks) == 1

        replacement_id = replacement_stored_chunks[0].id

        missing_ids = set(embedding_repository.get_missing_chunk_ids(model))
        assert replacement_id in missing_ids

    finally:
        # Roll back all test data.
        connection.rollback()
        connection.close()
