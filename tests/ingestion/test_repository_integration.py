from contextlib import contextmanager
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion import repository as repository_module
from hamilton_assistant.ingestion.repository import SourceDocumentRepository


@pytest.mark.integration
def test_source_document_database_lifecycle(monkeypatch):
    """
    Test insert, unchanged content, changed content, and HTTP 304.

    All operations share one database transaction that is rolled back
    after the test.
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

    repository = SourceDocumentRepository()

    source_url = f"https://www.hamilton.ca/__integration_test__/{uuid4()}"

    try:
        # 1. Insert a new document.
        document_id = repository.save_document(
            source_url=source_url,
            title="Integration Test",
            content="Original City content.",
            content_hash="a" * 64,
            content_type="text/html",
            etag='"version-1"',
            last_modified=None,
            raw_file_path="data/raw/integration.html",
            processed_file_path="data/processed/integration.txt",
        )

        assert document_id > 0

        existing = repository.get_existing(source_url)

        assert existing is not None
        assert existing.content_hash == "a" * 64
        assert existing.etag == '"version-1"'

        initial = connection.execute(
            """
            SELECT content, fetched_at, updated_at
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        assert initial[0] == "Original City content."

        # 2. Save identical content after a short delay.
        connection.execute("SELECT pg_sleep(0.05)")

        repository.save_document(
            source_url=source_url,
            title="Integration Test",
            content="Original City content.",
            content_hash="a" * 64,
            content_type="text/html",
            etag='"version-2"',
            last_modified=None,
            raw_file_path="data/raw/integration.html",
            processed_file_path="data/processed/integration.txt",
        )

        unchanged = connection.execute(
            """
            SELECT fetched_at, updated_at
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        assert unchanged[0] > initial[1]
        assert unchanged[1] == initial[2]

        # 3. Save changed content.
        connection.execute("SELECT pg_sleep(0.05)")

        repository.save_document(
            source_url=source_url,
            title="Updated Integration Test",
            content="Updated City content.",
            content_hash="b" * 64,
            content_type="text/html",
            etag='"version-3"',
            last_modified=None,
            raw_file_path="data/raw/integration.html",
            processed_file_path="data/processed/integration.txt",
        )

        changed = connection.execute(
            """
            SELECT content, content_hash, updated_at
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        assert changed[0] == "Updated City content."
        assert changed[1].strip() == "b" * 64
        assert changed[2] > unchanged[1]

        # 4. Simulate HTTP 304 Not Modified.
        connection.execute("SELECT pg_sleep(0.05)")

        repository.mark_not_modified(
            source_url,
            etag='"version-3"',
        )

        not_modified = connection.execute(
            """
            SELECT content, content_hash, fetched_at, updated_at, etag
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        assert not_modified[0] == "Updated City content."
        assert not_modified[1].strip() == "b" * 64
        assert not_modified[2] > not_modified[3]
        assert not_modified[3] == changed[2]
        assert not_modified[4] == '"version-3"'

                # 5. Update inventory metadata without changing content timestamps.
        before_metadata_update = connection.execute(
            """
            SELECT content_hash, fetched_at, updated_at, source_metadata
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        repository.update_source_metadata(
            source_url,
            {
                "category": "water_wastewater",
                "priority": 9,
                "inventory_title": "Integration Test",
            },
        )

        after_metadata_update = connection.execute(
            """
            SELECT content_hash, fetched_at, updated_at, source_metadata
            FROM source_documents
            WHERE source_url = %s
            """,
            (source_url,),
        ).fetchone()

        assert after_metadata_update[0] == before_metadata_update[0]
        assert after_metadata_update[1] == before_metadata_update[1]
        assert after_metadata_update[2] == before_metadata_update[2]
        assert after_metadata_update[3]["category"] == "water_wastewater"
        assert after_metadata_update[3]["priority"] == 9


    finally:
        # Nothing from this test remains in the database.
        connection.rollback()
        connection.close()
