from unittest.mock import patch

import pytest
from psycopg.types.json import Jsonb

from hamilton_assistant.ingestion.repository import (
    DocumentNotFoundError,
    SourceDocumentRepository,
)

SOURCE_URL = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"


class FakeCursor:
    def __init__(self, row=None, rowcount=1):
        self.row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, cursor):
        self.cursor = cursor
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params=None):
        self.queries.append((query, params))
        return self.cursor


def test_get_existing_returns_document_metadata():
    fake_connection = FakeConnection(
        FakeCursor(
            (
                42,
                "a" * 64,
                '"etag-123"',
                "Wed, 17 Dec 2026 10:00:00 GMT",
            )
        )
    )

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        result = SourceDocumentRepository().get_existing(SOURCE_URL)

    assert result is not None
    assert result.id == 42
    assert result.content_hash == "a" * 64
    assert result.etag == '"etag-123"'
    assert result.last_modified == "Wed, 17 Dec 2026 10:00:00 GMT"


def test_get_existing_returns_none_when_document_missing():
    fake_connection = FakeConnection(FakeCursor(None))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        result = SourceDocumentRepository().get_existing(SOURCE_URL)

    assert result is None


def test_save_document_returns_database_id():
    fake_connection = FakeConnection(FakeCursor((42,)))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        result = SourceDocumentRepository().save_document(
            source_url=SOURCE_URL,
            title="Waste Services",
            content="Collection schedules and services.",
            content_hash="a" * 64,
            content_type="text/html",
            etag='"etag-123"',
            last_modified=None,
            raw_file_path="data/raw/example.html",
            processed_file_path="data/processed/example.txt",
            source_metadata={"description": "Waste information"},
        )

    assert result == 42


def test_save_document_uses_jsonb_metadata():
    fake_connection = FakeConnection(FakeCursor((42,)))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        SourceDocumentRepository().save_document(
            source_url=SOURCE_URL,
            title="Waste Services",
            content="Collection schedules.",
            content_hash="a" * 64,
            content_type="text/html",
            etag=None,
            last_modified=None,
            raw_file_path="raw.html",
            processed_file_path="processed.txt",
            source_metadata={"description": "Waste information"},
        )

    params = fake_connection.queries[0][1]

    assert isinstance(params[9], Jsonb)


def test_save_document_updates_only_when_content_changes():
    fake_connection = FakeConnection(FakeCursor((42,)))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        SourceDocumentRepository().save_document(
            source_url=SOURCE_URL,
            title="Waste Services",
            content="Collection schedules.",
            content_hash="a" * 64,
            content_type="text/html",
            etag=None,
            last_modified=None,
            raw_file_path="raw.html",
            processed_file_path="processed.txt",
        )

    query = fake_connection.queries[0][0]

    assert "IS DISTINCT FROM EXCLUDED.content_hash" in query
    assert "updated_at = CASE" in query


def test_mark_not_modified_updates_fetch_metadata():
    fake_connection = FakeConnection(FakeCursor(rowcount=1))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        SourceDocumentRepository().mark_not_modified(
            SOURCE_URL,
            etag='"etag-456"',
        )

    query, params = fake_connection.queries[0]

    assert "fetched_at = clock_timestamp()" in query
    assert params == ('"etag-456"', None, SOURCE_URL)


def test_mark_not_modified_raises_when_document_missing():
    fake_connection = FakeConnection(FakeCursor(rowcount=0))

    with (
        patch(
            "hamilton_assistant.ingestion.repository.get_ingestion_connection",
            return_value=fake_connection,
        ),
        pytest.raises(DocumentNotFoundError),
    ):
        SourceDocumentRepository().mark_not_modified(SOURCE_URL)


def test_update_source_metadata_merges_jsonb_metadata():
    fake_connection = FakeConnection(FakeCursor(rowcount=1))

    metadata = {
        "category": "water_wastewater",
        "priority": 9,
        "inventory_title": "Water Rates",
    }

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        SourceDocumentRepository().update_source_metadata(
            SOURCE_URL,
            metadata,
        )

    query, params = fake_connection.queries[0]

    assert "source_metadata = COALESCE(source_metadata, '{}'::jsonb)" in query
    assert "|| %s" in query
    assert isinstance(params[0], Jsonb)
    assert params[1] == SOURCE_URL


def test_update_source_metadata_raises_when_document_missing():
    fake_connection = FakeConnection(FakeCursor(rowcount=0))

    with (
        patch(
            "hamilton_assistant.ingestion.repository.get_ingestion_connection",
            return_value=fake_connection,
        ),
        pytest.raises(DocumentNotFoundError),
    ):
        SourceDocumentRepository().update_source_metadata(
            SOURCE_URL,
            {"category": "waste_recycling"},
        )


def test_get_content_returns_stored_document_content():
    fake_connection = FakeConnection(FakeCursor(("Stored City webpage content.",)))

    with patch(
        "hamilton_assistant.ingestion.repository.get_ingestion_connection",
        return_value=fake_connection,
    ):
        result = SourceDocumentRepository().get_content(42)

    assert result == "Stored City webpage content."
    assert fake_connection.queries[0][1] == (42,)


def test_get_content_raises_when_document_missing():
    fake_connection = FakeConnection(FakeCursor(None))

    with (
        patch(
            "hamilton_assistant.ingestion.repository.get_ingestion_connection",
            return_value=fake_connection,
        ),
        pytest.raises(DocumentNotFoundError),
    ):
        SourceDocumentRepository().get_content(999)
