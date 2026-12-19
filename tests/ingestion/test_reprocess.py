
from pathlib import Path
from types import SimpleNamespace

import pytest

from hamilton_assistant.ingestion import reprocess

SAMPLE_HTML = """
<html>
    <head>
        <title>Old Page Title</title>
    </head>
    <body>
        <nav>Navigation that should be removed</nav>
        <main>
            <h1>Garbage &amp; Recycling</h1>
            <p>Place garbage at the curb on your scheduled collection day.</p>
            <div class="alert-message">Temporary holiday alert</div>
        </main>
    </body>
</html>
"""


class FakeStorage:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.store_calls = []

    def store(self, source_url, html, content):
        self.store_calls.append((source_url, html, content))

        return SimpleNamespace(
            processed_file_path=self.base_dir / "processed" / "document.txt"
        )


class FakeRepository:
    def __init__(self):
        self.update_calls = []

    def update_extracted_content(self, **kwargs):
        self.update_calls.append(kwargs)


def prepare_document(tmp_path, monkeypatch):
    raw_path = tmp_path / "raw.html"
    raw_path.write_text(SAMPLE_HTML, encoding="utf-8")

    document = (
        22,
        "https://www.hamilton.ca/home-neighbourhood/garbage-recycling",
        "Old Page Title",
        str(raw_path),
        "Old content that needs reprocessing.",
    )

    monkeypatch.setattr(
        reprocess,
        "load_documents",
        lambda document_ids: [document],
    )

    storage = FakeStorage(tmp_path)
    repository = FakeRepository()

    monkeypatch.setattr(
        reprocess,
        "DocumentFileStorage",
        lambda base_dir: storage,
    )
    monkeypatch.setattr(
        reprocess,
        "SourceDocumentRepository",
        lambda: repository,
    )

    return storage, repository


def test_dry_run_does_not_write_files_or_update_database(
    tmp_path,
    monkeypatch,
):
    storage, repository = prepare_document(tmp_path, monkeypatch)

    results = reprocess.reprocess_documents(
        document_ids=[22],
        project_root=tmp_path,
        apply=False,
    )

    assert len(results) == 1
    assert results[0].document_id == 22
    assert results[0].title == "Garbage & Recycling"
    assert results[0].changed is True

    assert storage.store_calls == []
    assert repository.update_calls == []


def test_apply_updates_existing_document(
    tmp_path,
    monkeypatch,
):
    storage, repository = prepare_document(tmp_path, monkeypatch)

    results = reprocess.reprocess_documents(
        document_ids=[22],
        project_root=tmp_path,
        apply=True,
    )

    assert len(results) == 1
    assert len(storage.store_calls) == 1
    assert len(repository.update_calls) == 1

    update = repository.update_calls[0]

    assert update["document_id"] == 22
    assert update["title"] == "Garbage & Recycling"
    assert "scheduled collection day" in update["content"]
    assert "Temporary holiday alert" not in update["content"]
    assert update["content_hash"] == results[0].content_hash


def test_reprocessing_requires_document_ids():
    with pytest.raises(ValueError, match="At least one"):
        reprocess.reprocess_documents(
            document_ids=[],
            project_root=Path("."),
        )


def test_reprocessing_rejects_duplicate_document_ids():
    with pytest.raises(ValueError, match="must be unique"):
        reprocess.reprocess_documents(
            document_ids=[22, 22],
            project_root=Path("."),
        )


def test_reprocessing_rejects_missing_raw_html(
    tmp_path,
    monkeypatch,
):
    missing_path = tmp_path / "missing.html"

    monkeypatch.setattr(
        reprocess,
        "load_documents",
        lambda document_ids: [
            (
                22,
                "https://www.hamilton.ca/example",
                "Example",
                str(missing_path),
                "Old content",
            )
        ],
    )

    with pytest.raises(FileNotFoundError, match="Raw HTML"):
        reprocess.reprocess_documents(
            document_ids=[22],
            project_root=tmp_path,
        )
