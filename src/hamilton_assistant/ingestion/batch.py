import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hamilton_assistant.ingestion.orchestrator import (
    DocumentIngestionService,
    IngestionResult,
)
from hamilton_assistant.ingestion.url_policy import validate_city_url


@dataclass(frozen=True)
class InventorySource:
    url: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BatchFailure:
    source_url: str
    error: str


@dataclass(frozen=True)
class BatchSummary:
    results: tuple[IngestionResult, ...]
    failures: tuple[BatchFailure, ...]

    @property
    def successful_count(self) -> int:
        return len(self.results)

    @property
    def failed_count(self) -> int:
        return len(self.failures)


def load_url_allowlist(urls_file: Path) -> set[str]:
    """Load and validate a JSON array of approved City URLs."""

    if not urls_file.is_file():
        raise FileNotFoundError(f"URL allowlist not found: {urls_file}")

    try:
        urls: Any = json.loads(urls_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("URL allowlist contains invalid JSON.") from exc

    if not isinstance(urls, list):
        raise TypeError("URL allowlist must contain a JSON list.")

    validated_urls: set[str] = set()

    for index, url in enumerate(urls):
        if not isinstance(url, str):
            raise TypeError(f"URL allowlist entry {index + 1} must be a string.")

        validated_url = validate_city_url(url)

        if validated_url in validated_urls:
            raise ValueError(f"Duplicate URL in allowlist: {validated_url}")

        validated_urls.add(validated_url)

    if not validated_urls:
        raise ValueError("URL allowlist cannot be empty.")

    return validated_urls


def load_enabled_source_entries(
    inventory_path: Path,
    category: str | None = None,
) -> list[InventorySource]:
    """Load enabled sources and their validated inventory metadata."""

    if category is not None and (not isinstance(category, str) or not category.strip()):
        raise ValueError("Category must be a non-empty string.")

    if not inventory_path.is_file():
        raise FileNotFoundError(f"Source inventory not found: {inventory_path}")

    try:
        inventory: Any = json.loads(inventory_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Source inventory contains invalid JSON.") from exc

    if not isinstance(inventory, dict):
        raise TypeError("Source inventory must contain a JSON object.")

    if inventory.get("version") != 1:
        raise ValueError("Unsupported source inventory version.")

    sources = inventory.get("sources")

    if not isinstance(sources, list):
        raise TypeError("Source inventory must contain a sources list.")

    enabled_sources: list[InventorySource] = []
    seen_urls: set[str] = set()

    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise TypeError(f"Source entry {index + 1} must be a JSON object.")

        url = source.get("url")

        if not isinstance(url, str):
            raise TypeError(f"Source entry {index + 1} must contain a string URL.")

        validated_url = validate_city_url(url)

        if validated_url in seen_urls:
            raise ValueError(f"Duplicate source URL: {validated_url}")

        seen_urls.add(validated_url)

        enabled = source.get("enabled")

        if not isinstance(enabled, bool):
            raise TypeError(
                f"Source entry {index + 1} must have a boolean enabled value."
            )

        source_category = source.get("category")

        if source_category is not None and (
            not isinstance(source_category, str) or not source_category.strip()
        ):
            raise ValueError(f"Source entry {index + 1} has an invalid category.")

        title = source.get("title")

        if title is not None and (not isinstance(title, str) or not title.strip()):
            raise ValueError(f"Source entry {index + 1} has an invalid title.")

        priority = source.get("priority")

        if priority is not None and (
            isinstance(priority, bool) or not isinstance(priority, int) or priority < 1
        ):
            raise ValueError(f"Source entry {index + 1} has an invalid priority.")

        if not enabled:
            continue

        if category is not None and source_category != category:
            continue

        metadata: dict[str, Any] = {}

        if source_category is not None:
            metadata["category"] = source_category

        if priority is not None:
            metadata["priority"] = priority

        if title is not None:
            metadata["inventory_title"] = title.strip()

        enabled_sources.append(
            InventorySource(
                url=validated_url,
                metadata=metadata,
            )
        )

    return enabled_sources


def load_enabled_sources(
    inventory_path: Path,
    category: str | None = None,
) -> list[str]:
    """Load enabled URLs, optionally filtering by category."""

    return [
        source.url
        for source in load_enabled_source_entries(
            inventory_path,
            category=category,
        )
    ]


def run_batch(
    *,
    inventory_path: Path,
    service: DocumentIngestionService | None = None,
    delay_seconds: float = 1.0,
    sleeper: Callable[[float], None] = time.sleep,
    category: str | None = None,
    urls_file: Path | None = None,
) -> BatchSummary:
    """Ingest enabled inventory sources with their metadata."""

    if delay_seconds < 0:
        raise ValueError("Delay cannot be negative.")

    sources = load_enabled_source_entries(
        inventory_path,
        category=category,
    )

    if urls_file is not None:
        allowed_urls = load_url_allowlist(urls_file)
        inventory_urls = {source.url for source in sources}

        unmatched_urls = allowed_urls - inventory_urls

        if unmatched_urls:
            examples = sorted(unmatched_urls)[:5]
            raise ValueError(
                f"{len(unmatched_urls)} allowlist URL(s) are not enabled "
                f"in the inventory. Examples: {examples}"
            )

        sources = [
            source for source in sources
            if source.url in allowed_urls
        ]

    ingestion_service = service or DocumentIngestionService()

    results: list[IngestionResult] = []
    failures: list[BatchFailure] = []

    for index, source in enumerate(sources):
        if index > 0 and delay_seconds > 0:
            sleeper(delay_seconds)

        try:
            result = ingestion_service.ingest(
                source.url,
                source_metadata=source.metadata,
            )
            results.append(result)
        except Exception as exc:  # noqa: BLE001
            failures.append(
                BatchFailure(
                    source_url=source.url,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return BatchSummary(
        results=tuple(results),
        failures=tuple(failures),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest approved City of Hamilton website sources."
    )
    parser.add_argument(
        "--category",
        help="Only ingest enabled sources belonging to this category.",
    )
    parser.add_argument(
        "--urls-file",
        type=Path,
        help="JSON file containing the exact URLs to ingest.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    inventory_path = project_root / "config" / "ingestion_sources.json"

    print("Hamilton City Assistant - Batch Ingestion")
    print(f"Inventory: {inventory_path}")
    print(f"Category: {args.category or 'ALL ENABLED SOURCES'}")
    print(f"URL allowlist: {args.urls_file or 'NONE'}")
    print("Starting ingestion...\n")

    summary = run_batch(
        inventory_path=inventory_path,
        category=args.category,
        urls_file=args.urls_file,
    )

    print("\nIngestion Results")
    print("-" * 60)

    for result in summary.results:
        print(f"[{result.outcome.upper()}] {result.source_url}")
        print(f"  Document ID: {result.document_id}")
        print(f"  Content hash: {result.content_hash}")

    for failure in summary.failures:
        print(f"[FAILED] {failure.source_url}")
        print(f"  Error: {failure.error}")

    print("\nBatch Summary")
    print("-" * 60)
    print(f"Successful: {summary.successful_count}")
    print(f"Failed:     {summary.failed_count}")

    if summary.failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()