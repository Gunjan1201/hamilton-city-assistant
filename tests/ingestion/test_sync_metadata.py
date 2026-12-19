
import json
from pathlib import Path

import pytest

from hamilton_assistant.ingestion.repository import DocumentNotFoundError
from hamilton_assistant.ingestion.sync_metadata import sync_inventory_metadata

SOURCE_URL = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"


class FakeRepository:
    def __init__(
        self,
        *,
        existing_urls: set[str] | None = None,
        raise_on_update: bool = False,
    ) -> None:
        self.existing_urls = existing_urls or set()
        self.raise_on_update = raise_on_update
        self.updated_metadata: list[tuple[str, dict]] = []

    def get_existing(self, source_url: str):
        if source_url in self.existing_urls:
            return object()

        return None

    def update_source_metadata(
        self,
        source_url: str,
        source_metadata: dict,
    ) -> None:
        if self.raise_on_update:
            raise DocumentNotFoundError(source_url)

        self.updated_metadata.append((source_url, source_metadata))


@pytest.fixture
def inventory_path(tmp_path: Path) -> Path:
    inventory = {
        "version": 1,
        "description": "Test inventory",
        "allowed_domains": [
            "www.hamilton.ca",
            "hamilton.ca",
        ],
        "sources": [
            {
                "url": SOURCE_URL,
                "title": "Garbage and Recycling",
                "category": "waste_recycling",
                "enabled": True,
                "priority": 1,
            }
        ],
    }

    path = tmp_path / "ingestion_sources.json"
    path.write_text(
        json.dumps(inventory),
        encoding="utf-8",
    )

    return path


def test_dry_run_does_not_update_metadata(
    inventory_path: Path,
    capsys,
) -> None:
    repository = FakeRepository(
        existing_urls={SOURCE_URL},
    )

    result = sync_inventory_metadata(
        inventory_path=inventory_path,
        repository=repository,
        apply=False,
    )

    assert result == (1, 0, 0)
    assert repository.updated_metadata == []

    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "[MATCHED]" in output


def test_apply_updates_matching_document_metadata(
    inventory_path: Path,
) -> None:
    repository = FakeRepository(
        existing_urls={SOURCE_URL},
    )

    result = sync_inventory_metadata(
        inventory_path=inventory_path,
        repository=repository,
        apply=True,
    )

    assert result == (1, 1, 0)
    assert len(repository.updated_metadata) == 1

    updated_url, metadata = repository.updated_metadata[0]

    assert updated_url == SOURCE_URL
    assert metadata == {
        "category": "waste_recycling",
        "priority": 1,
        "inventory_title": "Garbage and Recycling",
    }


def test_missing_document_is_counted(
    inventory_path: Path,
) -> None:
    repository = FakeRepository()

    result = sync_inventory_metadata(
        inventory_path=inventory_path,
        repository=repository,
        apply=True,
    )

    assert result == (0, 0, 1)
    assert repository.updated_metadata == []


def test_document_missing_during_update_is_counted(
    inventory_path: Path,
) -> None:
    repository = FakeRepository(
        existing_urls={SOURCE_URL},
        raise_on_update=True,
    )

    result = sync_inventory_metadata(
        inventory_path=inventory_path,
        repository=repository,
        apply=True,
    )

    assert result == (0, 0, 1)
    assert repository.updated_metadata == []
