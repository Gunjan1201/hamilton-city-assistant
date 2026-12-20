
import hashlib
import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from hamilton_assistant.backends.langchain.document_loader import (
    CityDocumentLoader,
    LangChainDocumentLoaderError,
)


SOURCE_URL = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"


def create_inventory(tmp_path: Path, sources: list[dict]) -> Path:
    inventory_path = tmp_path / "ingestion_sources.json"
    inventory_path.write_text(
        json.dumps({"sources": sources}),
        encoding="utf-8",
    )
    return inventory_path


def create_processed_file(
    processed_dir: Path,
    source_url: str,
    content: str,
) -> str:
    source_id = hashlib.sha256(source_url.encode("utf-8")).hexdigest()
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / f"{source_id}.txt").write_text(
        content,
        encoding="utf-8",
    )
    return source_id


def test_loads_local_document_with_source_metadata(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    source_id = create_processed_file(
        processed_dir,
        SOURCE_URL,
        "Waste collection information.",
    )
    inventory_path = create_inventory(
        tmp_path,
        [
            {
                "url": SOURCE_URL,
                "title": "Waste collection",
                "category": "waste_recycling",
                "enabled": True,
            }
        ],
    )

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=processed_dir,
    )

    documents = loader.load()

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "Waste collection information."
    assert documents[0].metadata == {
        "source_id": source_id,
        "source_url": SOURCE_URL,
        "title": "Waste collection",
        "category": "waste_recycling",
    }


def test_loads_all_120_project_sources():
    loader = CityDocumentLoader()

    documents = loader.load()

    assert len(documents) == 120
    assert all(isinstance(document, Document) for document in documents)
    assert all(document.page_content.strip() for document in documents)
    assert all(
        {
            "source_id",
            "source_url",
            "title",
            "category",
        }.issubset(document.metadata)
        for document in documents
    )


def test_skips_disabled_sources(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    inventory_path = create_inventory(
        tmp_path,
        [
            {
                "url": SOURCE_URL,
                "title": "Disabled page",
                "category": "waste_recycling",
                "enabled": False,
            }
        ],
    )

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=processed_dir,
    )

    assert loader.load() == []


def test_rejects_missing_processed_file(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    inventory_path = create_inventory(
        tmp_path,
        [
            {
                "url": SOURCE_URL,
                "title": "Waste collection",
                "category": "waste_recycling",
            }
        ],
    )

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=processed_dir,
    )

    with pytest.raises(
        LangChainDocumentLoaderError,
        match="missing or unreadable",
    ):
        loader.load()


def test_rejects_unmatched_processed_file(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    (processed_dir / "unmatched.txt").write_text(
        "Unexpected content",
        encoding="utf-8",
    )

    inventory_path = create_inventory(tmp_path, [])

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=processed_dir,
    )

    with pytest.raises(
        LangChainDocumentLoaderError,
        match="unmatched",
    ):
        loader.load()


def test_rejects_unapproved_source_url(tmp_path: Path):
    inventory_path = create_inventory(
        tmp_path,
        [
            {
                "url": "https://example.com/page",
                "title": "External page",
                "category": "other",
            }
        ],
    )

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=tmp_path / "processed",
    )

    with pytest.raises(
        LangChainDocumentLoaderError,
        match="Invalid inventory source URL",
    ):
        loader.load()


def test_rejects_empty_processed_content(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    create_processed_file(processed_dir, SOURCE_URL, "   ")

    inventory_path = create_inventory(
        tmp_path,
        [
            {
                "url": SOURCE_URL,
                "title": "Waste collection",
                "category": "waste_recycling",
            }
        ],
    )

    loader = CityDocumentLoader(
        inventory_path=inventory_path,
        processed_dir=processed_dir,
    )

    with pytest.raises(
        LangChainDocumentLoaderError,
        match="empty",
    ):
        loader.load()
