
import json
from pathlib import Path

import pytest

from hamilton_assistant.ingestion.batch import (
    load_enabled_sources,
    run_batch,
)
from hamilton_assistant.ingestion.orchestrator import IngestionResult


def write_inventory(path: Path, sources: list[dict]) -> Path:
    inventory = {
        "version": 1,
        "sources": sources,
    }

    path.write_text(
        json.dumps(inventory),
        encoding="utf-8",
    )

    return path


def make_source(url: str, enabled: bool = True) -> dict:
    return {
        "url": url,
        "enabled": enabled,
    }


class FakeIngestionService:
    def __init__(
        self,
        *,
        failures: set[str] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.failures = failures or set()

    def ingest(self, source_url: str) -> IngestionResult:
        self.calls.append(source_url)

        if source_url in self.failures:
            raise RuntimeError("Simulated ingestion failure")

        return IngestionResult(
            source_url=source_url,
            outcome="created",
            content_hash="test-hash",
            document_id=len(self.calls),
        )


def test_load_enabled_sources_returns_only_enabled_urls(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                "https://www.hamilton.ca/page-one",
                enabled=True,
            ),
            make_source(
                "https://www.hamilton.ca/page-two",
                enabled=False,
            ),
            make_source(
                "https://www.hamilton.ca/page-three",
                enabled=True,
            ),
        ],
    )

    urls = load_enabled_sources(inventory_path)

    assert urls == [
        "https://www.hamilton.ca/page-one",
        "https://www.hamilton.ca/page-three",
    ]


def test_load_enabled_sources_rejects_duplicate_urls(
    tmp_path: Path,
) -> None:
    url = "https://www.hamilton.ca/page-one"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(url),
            make_source(url),
        ],
    )

    with pytest.raises(ValueError, match="Duplicate source URL"):
        load_enabled_sources(inventory_path)


def test_load_enabled_sources_rejects_invalid_enabled_type(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            {
                "url": "https://www.hamilton.ca/page-one",
                "enabled": "true",
            }
        ],
    )

    with pytest.raises(TypeError, match="boolean enabled"):
        load_enabled_sources(inventory_path)


def test_run_batch_processes_all_urls_and_applies_delay(
    tmp_path: Path,
) -> None:
    urls = [
        "https://www.hamilton.ca/page-one",
        "https://www.hamilton.ca/page-two",
        "https://www.hamilton.ca/page-three",
    ]

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source(url) for url in urls],
    )

    service = FakeIngestionService()
    recorded_delays: list[float] = []

    summary = run_batch(
        inventory_path=inventory_path,
        service=service,
        delay_seconds=1.0,
        sleeper=recorded_delays.append,
    )

    assert service.calls == urls
    assert summary.successful_count == 3
    assert summary.failed_count == 0
    assert recorded_delays == [1.0, 1.0]


def test_run_batch_continues_after_individual_failure(
    tmp_path: Path,
) -> None:
    urls = [
        "https://www.hamilton.ca/page-one",
        "https://www.hamilton.ca/page-two",
        "https://www.hamilton.ca/page-three",
    ]

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source(url) for url in urls],
    )

    service = FakeIngestionService(
        failures={urls[1]},
    )

    summary = run_batch(
        inventory_path=inventory_path,
        service=service,
        delay_seconds=0,
    )

    assert service.calls == urls
    assert summary.successful_count == 2
    assert summary.failed_count == 1
    assert summary.failures[0].source_url == urls[1]
    assert "Simulated ingestion failure" in summary.failures[0].error


def test_run_batch_rejects_negative_delay(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [],
    )

    with pytest.raises(ValueError, match="Delay cannot be negative"):
        run_batch(
            inventory_path=inventory_path,
            delay_seconds=-1,
        )
