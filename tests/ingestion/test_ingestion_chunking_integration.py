
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion import chunk_repository as chunk_repository_module
from hamilton_assistant.ingestion import repository as repository_module
from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.extractor import ExtractedPage
from hamilton_assistant.ingestion.orchestrator import DocumentIngestionService
from hamilton_assistant.ingestion.repository import SourceDocumentRepository


def make_fetch_result(
    *,
    html="<html>City content</html>",
    not_modified=False,
    etag='"integration-version"',
):
    return SimpleNamespace(
        status_code=304 if not_modified else 200,
        url="https://www.hamilton.ca/integration-test",
        html=html,
        content_type="text/html",
        etag=etag,
        last_modified=None,
        not_modified=not_modified,
    )


@pytest.mark.integration
def test_ingestion_and_chunking_database_lifecycle(monkeypatch):
    """
    Test document creation, updates, unchanged content, and chunk backfill.

    Uses real PostgreSQL repositories and one shared transaction.
    The transaction is rolled back after the test.
    """
    connection = get_admin_connection()

    @contextmanager
    def shared_connection():
        yield connection

    monkeypatch.setattr(
        repository_module,
        "get_admin_connection",
        shared_connection,
    )

    monkeypatch.setattr(
        chunk_repository_module,
        "get_admin_connection",
        shared_connection,
    )

    source_repository = SourceDocumentRepository()
    chunk_repository = ChunkRepository()

    source_url = (
        f"https://www.hamilton.ca/__chunk_ingestion_test__/{uuid4()}"
    )

    fetcher = Mock()
    fetcher.fetch.side_effect = [
        make_fetch_result(etag='"version-1"'),
        make_fetch_result(etag='"version-2"'),
        make_fetch_result(etag='"version-3"'),
        make_fetch_result(not_modified=True, html=None, etag='"version-3"'),
    ]

    extractor = Mock(
        side_effect=[
            ExtractedPage(
                title="Integration Test",
                content="Original City information.",
                metadata={"description": "Original content"},
            ),
            ExtractedPage(
                title="Updated Integration Test",
                content="Updated City information about waste collection.",
                metadata={"description": "Updated content"},
            ),
            ExtractedPage(
                title="Updated Integration Test",
                content="Updated City information about waste collection.",
                metadata={"description": "Updated content"},
            ),
        ]
    )

    storage = Mock()
    storage.store.return_value = SimpleNamespace(
        raw_file_path=Path("data/raw/integration-test.html"),
        processed_file_path=Path("data/processed/integration-test.txt"),
    )

    service = DocumentIngestionService(
        fetcher=fetcher,
        extractor=extractor,
        storage=storage,
        repository=source_repository,
        chunk_repository=chunk_repository,
    )

    source_metadata = {
        "category": "waste_recycling",
        "priority": 1,
    }

    try:
        # 1. Ingest a new source document and create its chunks.
        created = service.ingest(
            source_url,
            source_metadata=source_metadata,
        )

        assert created.outcome == "created"
        assert created.document_id is not None

        document_id = created.document_id

        original_chunks = chunk_repository.get_chunks(document_id)

        assert len(original_chunks) == 1
        assert original_chunks[0].content == "Original City information."
        assert original_chunks[0].chunk_index == 0
        assert original_chunks[0].metadata["category"] == "waste_recycling"
        assert len(original_chunks[0].content_hash) == 64

        # 2. Update the source document and replace its chunks.
        updated = service.ingest(
            source_url,
            source_metadata=source_metadata,
        )

        assert updated.outcome == "updated"
        assert updated.document_id == document_id

        updated_chunks = chunk_repository.get_chunks(document_id)

        assert len(updated_chunks) == 1
        assert updated_chunks[0].content == (
            "Updated City information about waste collection."
        )

        assert updated_chunks[0].content != original_chunks[0].content

        # 3. Ingest identical content.
        # Existing chunks must be preserved rather than replaced.
        unchanged = service.ingest(
            source_url,
            source_metadata=source_metadata,
        )

        assert unchanged.outcome == "unchanged"
        assert unchanged.document_id == document_id

        unchanged_chunks = chunk_repository.get_chunks(document_id)

        assert len(unchanged_chunks) == 1
        assert unchanged_chunks[0].id == updated_chunks[0].id
        assert unchanged_chunks[0].content == updated_chunks[0].content

        # 4. Simulate a document that has not been chunked yet.
        # Delete its chunks directly, then simulate an HTTP 304 response.
        connection.execute(
            """
            DELETE FROM document_chunks
            WHERE source_document_id = %s
            """,
            (document_id,),
        )

        assert chunk_repository.count_chunks(document_id) == 0

        not_modified = service.ingest(
            source_url,
            source_metadata=source_metadata,
        )

        assert not_modified.outcome == "not_modified"
        assert not_modified.document_id is None

        # The orchestrator should backfill chunks using stored DB content.
        backfilled_chunks = chunk_repository.get_chunks(document_id)

        assert len(backfilled_chunks) == 1
        assert backfilled_chunks[0].content == (
            "Updated City information about waste collection."
        )
        assert backfilled_chunks[0].metadata["source_document_id"] == document_id
        assert backfilled_chunks[0].metadata["source_url"] == source_url
        assert backfilled_chunks[0].metadata["category"] == "waste_recycling"

        # 5. Verify the original source document remains intact.
        stored_document = connection.execute(
            """
            SELECT title, content, source_metadata
            FROM source_documents
            WHERE id = %s
            """,
            (document_id,),
        ).fetchone()

        assert stored_document[0] == "Updated Integration Test"
        assert stored_document[1] == (
            "Updated City information about waste collection."
        )
        assert stored_document[2]["category"] == "waste_recycling"

        # 6. Verify that the 304 response did not trigger extraction or storage.
        assert fetcher.fetch.call_count == 4
        assert extractor.call_count == 3
        assert storage.store.call_count == 3

    finally:
        # Roll back the source document and all its chunks.
        connection.rollback()
        connection.close()
