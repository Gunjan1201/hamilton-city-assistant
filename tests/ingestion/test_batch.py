import json
from pathlib import Path
from typing import Any

import pytest

from hamilton_assistant.ingestion.batch import (
    load_enabled_source_entries,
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


def make_source(
    url: str,
    enabled: bool = True,
    category: str = "waste_recycling",
    title: str = "Test Page",
    priority: int = 1,
) -> dict:
    return {
        "url": url,
        "enabled": enabled,
        "category": category,
        "title": title,
        "priority": priority,
    }


class FakeIngestionService:
    def __init__(
        self,
        *,
        failures: set[str] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.metadata_calls: list[dict[str, Any]] = []
        self.failures = failures or set()

    def ingest(
        self,
        source_url: str,
        *,
        source_metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        self.calls.append(source_url)
        self.metadata_calls.append(source_metadata or {})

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
            make_source("https://www.hamilton.ca/page-one"),
            make_source(
                "https://www.hamilton.ca/page-two",
                enabled=False,
            ),
            make_source("https://www.hamilton.ca/page-three"),
        ],
    )

    urls = load_enabled_sources(inventory_path)

    assert urls == [
        "https://www.hamilton.ca/page-one",
        "https://www.hamilton.ca/page-three",
    ]


def test_load_enabled_source_entries_includes_inventory_metadata(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                "https://www.hamilton.ca/water",
                category="water_wastewater",
                title="Water Rates",
                priority=9,
            ),
        ],
    )

    sources = load_enabled_source_entries(inventory_path)

    assert len(sources) == 1
    assert sources[0].url == "https://www.hamilton.ca/water"
    assert sources[0].metadata == {
        "category": "water_wastewater",
        "priority": 9,
        "inventory_title": "Water Rates",
    }


def test_load_enabled_sources_filters_by_category(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                "https://www.hamilton.ca/waste",
                category="waste_recycling",
            ),
            make_source(
                "https://www.hamilton.ca/water",
                category="water_wastewater",
            ),
            make_source(
                "https://www.hamilton.ca/disabled",
                enabled=False,
                category="water_wastewater",
            ),
        ],
    )

    urls = load_enabled_sources(
        inventory_path,
        category="water_wastewater",
    )

    assert urls == ["https://www.hamilton.ca/water"]


def test_load_enabled_sources_returns_empty_for_unknown_category(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source("https://www.hamilton.ca/waste")],
    )

    urls = load_enabled_sources(
        inventory_path,
        category="unknown_category",
    )

    assert urls == []


def test_load_enabled_sources_rejects_empty_category(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [],
    )

    with pytest.raises(ValueError, match="non-empty string"):
        load_enabled_sources(
            inventory_path,
            category=" ",
        )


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


def test_load_enabled_source_entries_rejects_invalid_priority(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                "https://www.hamilton.ca/page-one",
                priority=0,
            )
        ],
    )

    with pytest.raises(ValueError, match="invalid priority"):
        load_enabled_source_entries(inventory_path)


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


def test_run_batch_passes_inventory_metadata_to_service(
    tmp_path: Path,
) -> None:
    url = "https://www.hamilton.ca/water"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                url,
                category="water_wastewater",
                title="Water Rates",
                priority=11,
            )
        ],
    )

    service = FakeIngestionService()

    summary = run_batch(
        inventory_path=inventory_path,
        service=service,
        delay_seconds=0,
    )

    assert summary.successful_count == 1
    assert service.metadata_calls == [
        {
            "category": "water_wastewater",
            "priority": 11,
            "inventory_title": "Water Rates",
        }
    ]


def test_run_batch_filters_by_category(
    tmp_path: Path,
) -> None:
    waste_url = "https://www.hamilton.ca/waste"
    water_url = "https://www.hamilton.ca/water"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(waste_url, category="waste_recycling"),
            make_source(water_url, category="water_wastewater"),
        ],
    )

    service = FakeIngestionService()

    summary = run_batch(
        inventory_path=inventory_path,
        service=service,
        delay_seconds=0,
        category="water_wastewater",
    )

    assert service.calls == [water_url]
    assert summary.successful_count == 1
    assert summary.failed_count == 0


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


def test_load_enabled_sources_filters_by_exact_url_allowlist(
    tmp_path: Path,
) -> None:
    first_url = "https://www.hamilton.ca/page-one"
    second_url = "https://www.hamilton.ca/page-two"
    third_url = "https://www.hamilton.ca/page-three"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(first_url),
            make_source(second_url),
            make_source(third_url),
        ],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        f"{third_url}\n{first_url}\n",
        encoding="utf-8",
    )

    urls = load_enabled_sources(
        inventory_path,
        urls_file=urls_file,
    )

    assert urls == [first_url, third_url]


def test_load_enabled_sources_rejects_unknown_allowlist_url(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source("https://www.hamilton.ca/page-one")],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://www.hamilton.ca/not-in-inventory\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing from the inventory"):
        load_enabled_sources(
            inventory_path,
            urls_file=urls_file,
        )


def test_load_enabled_sources_rejects_disabled_allowlist_url(
    tmp_path: Path,
) -> None:
    disabled_url = "https://www.hamilton.ca/page-one"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source(disabled_url, enabled=False)],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(disabled_url, encoding="utf-8")

    with pytest.raises(ValueError, match="disabled inventory URLs"):
        load_enabled_sources(
            inventory_path,
            urls_file=urls_file,
        )


def test_load_enabled_sources_rejects_duplicate_allowlist_urls(
    tmp_path: Path,
) -> None:
    url = "https://www.hamilton.ca/page-one"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source(url)],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(f"{url}\n{url}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate URL in allowlist"):
        load_enabled_sources(
            inventory_path,
            urls_file=urls_file,
        )


def test_load_enabled_sources_normalizes_trailing_slash(
    tmp_path: Path,
) -> None:
    inventory_url = "https://www.hamilton.ca/"
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source(inventory_url)],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://www.hamilton.ca\n",
        encoding="utf-8",
    )

    assert load_enabled_sources(
        inventory_path,
        urls_file=urls_file,
    ) == [inventory_url]


def test_run_batch_uses_exact_url_allowlist_and_metadata(
    tmp_path: Path,
) -> None:
    selected_url = "https://www.hamilton.ca/selected"
    other_url = "https://www.hamilton.ca/other"

    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [
            make_source(
                selected_url,
                category="city_government",
                title="Selected Page",
                priority=2,
            ),
            make_source(other_url),
        ],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(selected_url, encoding="utf-8")

    service = FakeIngestionService()

    summary = run_batch(
        inventory_path=inventory_path,
        service=service,
        delay_seconds=0,
        urls_file=urls_file,
    )

    assert service.calls == [selected_url]
    assert summary.successful_count == 1
    assert summary.failed_count == 0
    assert service.metadata_calls == [
        {
            "category": "city_government",
            "priority": 2,
            "inventory_title": "Selected Page",
        }
    ]


def test_load_enabled_sources_rejects_combined_filters(
    tmp_path: Path,
) -> None:
    inventory_path = write_inventory(
        tmp_path / "sources.json",
        [make_source("https://www.hamilton.ca/page-one")],
    )

    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://www.hamilton.ca/page-one",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot be used together"):
        load_enabled_sources(
            inventory_path,
            category="city_government",
            urls_file=urls_file,
        )
