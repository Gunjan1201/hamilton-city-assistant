import hashlib
from pathlib import Path

import pytest

from hamilton_assistant.ingestion.storage import (
    DocumentFileStorage,
    StorageError,
)

SOURCE_URL = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"


def test_stores_raw_and_processed_content(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    raw_html = "<html><body><h1>Waste Services</h1></body></html>"
    processed = "Waste Services"

    result = storage.store(SOURCE_URL, raw_html, processed)

    assert result.raw_file_path.exists()
    assert result.processed_file_path.exists()

    assert result.raw_file_path.read_text(encoding="utf-8") == raw_html
    assert result.processed_file_path.read_text(encoding="utf-8") == processed


def test_uses_deterministic_filenames(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    first = storage.store(SOURCE_URL, "<html>First</html>", "First")
    second = storage.store(SOURCE_URL, "<html>Second</html>", "Second")

    assert first.raw_file_path == second.raw_file_path
    assert first.processed_file_path == second.processed_file_path


def test_filename_is_sha256_of_normalized_source_url(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    result = storage.store(SOURCE_URL, "<html>Page</html>", "Page")

    expected_id = hashlib.sha256(SOURCE_URL.encode("utf-8")).hexdigest()

    assert result.raw_file_path.name == f"{expected_id}.html"
    assert result.processed_file_path.name == f"{expected_id}.txt"


def test_creates_storage_directories_when_missing(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    result = storage.store(SOURCE_URL, "<html>Page</html>", "Page")

    assert result.raw_file_path.parent.is_dir()
    assert result.processed_file_path.parent.is_dir()


def test_rejects_empty_raw_html(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    with pytest.raises(StorageError, match="Raw HTML"):
        storage.store(SOURCE_URL, "  ", "Processed content")


def test_rejects_empty_processed_content(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    with pytest.raises(StorageError, match="Processed content"):
        storage.store(SOURCE_URL, "<html>Page</html>", "  ")


def test_rejects_unapproved_source_url(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    with pytest.raises(ValueError):
        storage.store(
            "https://example.com/page",
            "<html>Page</html>",
            "Page",
        )


def test_replaces_existing_files(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    first = storage.store(SOURCE_URL, "<html>Old</html>", "Old")
    second = storage.store(SOURCE_URL, "<html>New</html>", "New")

    assert first.raw_file_path.read_text(encoding="utf-8") == ("<html>New</html>")
    assert second.processed_file_path.read_text(encoding="utf-8") == "New"


def test_stores_unicode_content(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    content = "City of Hamilton – Déchets et recyclage"

    result = storage.store(SOURCE_URL, "<html>City</html>", content)

    assert result.processed_file_path.read_text(encoding="utf-8") == content


def test_reads_previously_stored_raw_html(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)
    raw_html = "<html><body><h1>Waste Services</h1></body></html>"

    storage.store(SOURCE_URL, raw_html, "Waste Services")

    assert storage.read_raw_html(SOURCE_URL) == raw_html


def test_read_raw_html_rejects_missing_file(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)

    with pytest.raises(StorageError, match="does not exist"):
        storage.read_raw_html(SOURCE_URL)


def test_read_raw_html_rejects_empty_file(tmp_path: Path):
    storage = DocumentFileStorage(tmp_path)
    storage.raw_dir.mkdir(parents=True)

    source_id = storage._source_id(SOURCE_URL)
    (storage.raw_dir / f"{source_id}.html").write_text(
        "  ",
        encoding="utf-8",
    )

    with pytest.raises(StorageError, match="empty"):
        storage.read_raw_html(SOURCE_URL)
