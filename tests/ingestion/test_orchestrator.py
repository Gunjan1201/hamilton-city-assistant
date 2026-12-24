from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from hamilton_assistant.ingestion.extractor import ExtractedPage
from hamilton_assistant.ingestion.orchestrator import (
    DocumentIngestionService,
)
from hamilton_assistant.ingestion.repository import ExistingDocument

SOURCE_URL = "https://www.hamilton.ca/test-page"


def make_fetch_result(
    *,
    status_code=200,
    html="<html>City content</html>",
):
    return SimpleNamespace(
        status_code=status_code,
        url=SOURCE_URL,
        html=html,
        content_type="text/html",
        etag='"etag-123"',
        last_modified="Wed, 18 Dec 2026 10:00:00 GMT",
        not_modified=status_code == 304,
    )


def make_service(*, existing=None, fetch_result=None):
    fetcher = Mock()
    fetcher.fetch.return_value = fetch_result or make_fetch_result()

    extractor = Mock(
        return_value=ExtractedPage(
            title="City Page",
            content="New city content",
            metadata={"description": "Test page"},
        )
    )

    storage = Mock()
    storage.store.return_value = SimpleNamespace(
        raw_file_path=Path("data/raw/test.html"),
        processed_file_path=Path("data/processed/test.txt"),
    )

    repository = Mock()
    repository.get_existing.return_value = existing
    repository.save_document.return_value = 42

    chunk_repository = Mock()
    chunk_repository.count_chunks.return_value = 0

    service = DocumentIngestionService(
        fetcher=fetcher,
        extractor=extractor,
        storage=storage,
        repository=repository,
        chunk_repository=chunk_repository,
    )

    return (
        service,
        fetcher,
        extractor,
        storage,
        repository,
        chunk_repository,
    )


def test_ingest_creates_new_document():
    service, fetcher, extractor, storage, repository, _ = make_service()

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "created"
    assert result.source_url == SOURCE_URL
    assert result.content_hash is not None
    assert result.document_id == 42

    repository.get_existing.assert_called_once_with(SOURCE_URL)
    fetcher.fetch.assert_called_once_with(
        SOURCE_URL,
        etag=None,
        last_modified=None,
    )
    extractor.assert_called_once()
    storage.store.assert_called_once()
    repository.save_document.assert_called_once()


def test_ingest_updates_changed_document():
    existing = ExistingDocument(
        content_hash="old-hash",
        etag='"old-etag"',
        last_modified="Tue, 17 Dec 2026 10:00:00 GMT",
    )

    service, fetcher, _, storage, repository, _ = make_service(existing=existing)

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "updated"
    assert result.document_id == 42

    fetcher.fetch.assert_called_once_with(
        SOURCE_URL,
        etag='"old-etag"',
        last_modified="Tue, 17 Dec 2026 10:00:00 GMT",
    )
    storage.store.assert_called_once()
    repository.save_document.assert_called_once()


def test_ingest_handles_unchanged_content():
    from hamilton_assistant.ingestion.hashing import (
        calculate_content_hash,
        normalize_content,
    )

    content = normalize_content("New city content")
    existing = ExistingDocument(
        content_hash=calculate_content_hash(content),
        etag='"old-etag"',
        last_modified=None,
    )

    service, _, _, storage, repository, _ = make_service(existing=existing)

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "unchanged"
    assert result.document_id == 42

    storage.store.assert_called_once()
    repository.save_document.assert_called_once()


def test_ingest_handles_not_modified_response():
    existing = ExistingDocument(
        content_hash="existing-hash",
        etag='"existing-etag"',
        last_modified="Tue, 17 Dec 2026 10:00:00 GMT",
    )

    service, _, extractor, storage, repository, _ = make_service(
        existing=existing,
        fetch_result=make_fetch_result(
            status_code=304,
            html=None,
        ),
    )

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "not_modified"
    assert result.content_hash == "existing-hash"
    assert result.document_id is None

    repository.mark_not_modified.assert_called_once_with(
        SOURCE_URL,
        etag='"etag-123"',
        last_modified="Wed, 18 Dec 2026 10:00:00 GMT",
    )

    extractor.assert_not_called()
    storage.store.assert_not_called()
    repository.save_document.assert_not_called()


def test_ingest_combines_page_and_inventory_metadata():
    service, _, _, _, repository, _ = make_service()

    inventory_metadata = {
        "category": "water_wastewater",
        "priority": 9,
        "inventory_title": "Water Rates",
    }

    result = service.ingest(
        SOURCE_URL,
        source_metadata=inventory_metadata,
    )

    assert result.outcome == "created"

    saved_metadata = repository.save_document.call_args.kwargs["source_metadata"]

    assert saved_metadata == {
        "description": "Test page",
        "category": "water_wastewater",
        "priority": 9,
        "inventory_title": "Water Rates",
    }


def test_ingest_updates_inventory_metadata_on_304():
    existing = ExistingDocument(
        content_hash="existing-hash",
        etag='"existing-etag"',
        last_modified=None,
    )

    service, _, extractor, storage, repository, _ = make_service(
        existing=existing,
        fetch_result=make_fetch_result(
            status_code=304,
            html=None,
        ),
    )

    metadata = {
        "category": "water_wastewater",
        "priority": 9,
    }

    result = service.ingest(
        SOURCE_URL,
        source_metadata=metadata,
    )

    assert result.outcome == "not_modified"

    repository.update_source_metadata.assert_called_once_with(
        SOURCE_URL,
        metadata,
    )
    repository.mark_not_modified.assert_called_once()

    extractor.assert_not_called()
    storage.store.assert_not_called()
    repository.save_document.assert_not_called()


def test_ingest_creates_chunks_for_new_document():
    service, _, _, _, _, chunk_repository = make_service()

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "created"
    chunk_repository.replace_chunks.assert_called_once()

    document_id, chunks = chunk_repository.replace_chunks.call_args.args

    assert document_id == 42
    assert len(chunks) > 0
    assert chunks[0].content == "New city content"


def test_ingest_replaces_chunks_for_updated_document():
    existing = ExistingDocument(
        content_hash="old-hash",
        etag='"old-etag"',
        last_modified=None,
        id=42,
    )

    service, _, _, _, _, chunk_repository = make_service(existing=existing)

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "updated"
    chunk_repository.replace_chunks.assert_called_once_with(
        42,
        service.chunker("New city content"),
    )
    chunk_repository.count_chunks.assert_not_called()


def test_ingest_backfills_chunks_for_unchanged_document():
    from hamilton_assistant.ingestion.hashing import (
        calculate_content_hash,
        normalize_content,
    )

    content = normalize_content("New city content")

    existing = ExistingDocument(
        content_hash=calculate_content_hash(content),
        etag='"old-etag"',
        last_modified=None,
        id=42,
    )

    service, _, _, _, _, chunk_repository = make_service(existing=existing)

    chunk_repository.count_chunks.return_value = 0

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "unchanged"
    chunk_repository.count_chunks.assert_called_once_with(42)
    chunk_repository.replace_chunks.assert_called_once()


def test_ingest_does_not_replace_existing_chunks():
    from hamilton_assistant.ingestion.hashing import (
        calculate_content_hash,
        normalize_content,
    )

    content = normalize_content("New city content")

    existing = ExistingDocument(
        content_hash=calculate_content_hash(content),
        etag='"old-etag"',
        last_modified=None,
        id=42,
    )

    service, _, _, _, _, chunk_repository = make_service(existing=existing)

    chunk_repository.count_chunks.return_value = 5

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "unchanged"
    chunk_repository.count_chunks.assert_called_once_with(42)
    chunk_repository.replace_chunks.assert_not_called()


def test_ingest_backfills_chunks_after_not_modified_response():
    existing = ExistingDocument(
        content_hash="existing-hash",
        etag='"existing-etag"',
        last_modified=None,
        id=42,
    )

    service, _, extractor, storage, repository, chunk_repository = make_service(
        existing=existing,
        fetch_result=make_fetch_result(
            status_code=304,
            html=None,
        ),
    )

    storage.read_raw_html.return_value = "<html>Previously stored City content.</html>"
    chunk_repository.count_chunks.return_value = 0

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "not_modified"
    assert result.document_id is None

    storage.read_raw_html.assert_called_once_with(SOURCE_URL)
    extractor.assert_called_once_with("<html>Previously stored City content.</html>")
    chunk_repository.replace_chunks.assert_called_once()

    document_id, chunks = chunk_repository.replace_chunks.call_args.args

    assert document_id == 42
    assert chunks[0].content == "New city content"

    repository.get_content.assert_not_called()
    storage.store.assert_not_called()


def test_ingest_skips_backfill_after_not_modified_when_chunks_exist():
    existing = ExistingDocument(
        content_hash="existing-hash",
        etag='"existing-etag"',
        last_modified=None,
        id=42,
    )

    service, _, extractor, storage, repository, chunk_repository = make_service(
        existing=existing,
        fetch_result=make_fetch_result(
            status_code=304,
            html=None,
        ),
    )

    chunk_repository.count_chunks.return_value = 5

    result = service.ingest(SOURCE_URL)

    assert result.outcome == "not_modified"
    chunk_repository.count_chunks.assert_called_once_with(42)

    repository.get_content.assert_not_called()
    chunk_repository.replace_chunks.assert_not_called()

    extractor.assert_not_called()
    storage.store.assert_not_called()
