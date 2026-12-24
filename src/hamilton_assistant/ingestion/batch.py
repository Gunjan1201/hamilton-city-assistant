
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
    """Load, validate, and normalize URLs from a plain-text allowlist."""

    if not urls_file.is_file():
        raise FileNotFoundError(f"URL allowlist not found: {urls_file}")

    requested_urls: set[str] = set()

    for line_number, line in enumerate(
        urls_file.read_text(encoding="utf-8-sig").splitlines(),
        start=1,
    ):
        value = line.strip()

        if not value or value.startswith("#"):
            continue

        url = validate_city_url(value)

        if url in requested_urls:
            raise ValueError(
                f"Duplicate URL in allowlist at line {line_number}: {url}"
            )

        requested_urls.add(url)

    if not requested_urls:
        raise ValueError("URL allowlist contains no URLs.")

    return requested_urls


def load_enabled_source_entries(
    inventory_path: Path,
    category: str | None = None,
    urls_file: Path | None = None,
) -> list[InventorySource]:
    """Load enabled inventory sources, optionally filtered by category or URL."""

    if category is not None and (
        not isinstance(category, str) or not category.strip()
    ):
        raise ValueError("Category must be a non-empty string.")

    if category is not None and urls_file is not None:
        raise ValueError(
            "Category and URL allowlist filters cannot be used together."
        )

    requested_urls = (
        load_url_allowlist(urls_file)
        if urls_file is not None
        else None
    )

    if not inventory_path.is_file():
        raise FileNotFoundError(f"Source inventory not found: {inventory_path}")

    try:
        inventory: Any = json.loads(
            inventory_path.read_text(encoding="utf-8-sig")
        )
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
    enabled_urls: set[str] = set()
    disabled_urls: set[str] = set()

    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise TypeError(
                f"Source entry {index + 1} must be a JSON object."
            )

        url = source.get("url")

        if not isinstance(url, str):
            raise TypeError(
                f"Source entry {index + 1} must contain a string URL."
            )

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
            not isinstance(source_category, str)
            or not source_category.strip()
        ):
            raise ValueError(
                f"Source entry {index + 1} has an invalid category."
            )

        title = source.get("title")

        if title is not None and (
            not isinstance(title, str) or not title.strip()
        ):
            raise ValueError(
                f"Source entry {index + 1} has an invalid title."
            )

        priority = source.get("priority")

        if priority is not None and (
            isinstance(priority, bool)
            or not isinstance(priority, int)
            or priority < 1
        ):
            raise ValueError(
                f"Source entry {index + 1} has an invalid priority."
            )

        if enabled:
            enabled_urls.add(validated_url)
        else:
            disabled_urls.add(validated_url)

        if not enabled:
            continue

        if category is not None and source_category != category:
            continue

        if (
            requested_urls is not None
            and validated_url not in requested_urls
        ):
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

    if requested_urls is not None:
        unknown_urls = requested_urls - seen_urls
        disabled_requested_urls = requested_urls & disabled_urls
        missing_enabled_urls = (
            requested_urls - enabled_urls - unknown_urls
        )

        if unknown_urls:
            raise ValueError(
                "Allowlist contains URLs missing from the inventory: "
                + ", ".join(sorted(unknown_urls))
            )

        if disabled_requested_urls:
            raise ValueError(
                "Allowlist contains disabled inventory URLs: "
                + ", ".join(sorted(disabled_requested_urls))
            )

        if missing_enabled_urls:
            raise ValueError(
                "Allowlist URLs were not selected: "
                + ", ".join(sorted(missing_enabled_urls))
            )

        if len(enabled_sources) != len(requested_urls):
            raise ValueError(
                "Allowlist selection count does not match the requested URL count."
            )

    return enabled_sources


def load_enabled_sources(
    inventory_path: Path,
    category: str | None = None,
    urls_file: Path | None = None,
) -> list[str]:
    """Load enabled URLs, optionally filtering by category or URL."""

    return [
        source.url
        for source in load_enabled_source_entries(
            inventory_path,
            category=category,
            urls_file=urls_file,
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
        urls_file=urls_file,
    )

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
    filters = parser.add_mutually_exclusive_group()

    filters.add_argument(
        "--category",
        help="Only ingest enabled sources belonging to this category.",
    )
    filters.add_argument(
        "--urls-file",
        type=Path,
        help="Only ingest enabled URLs listed in this UTF-8 text file.",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    inventory_path = project_root / "config" / "ingestion_sources.json"

    print("Hamilton City Assistant - Batch Ingestion")
    print(f"Inventory: {inventory_path}")

    if args.urls_file:
        print(f"URL allowlist: {args.urls_file}")
    else:
        print(f"Category: {args.category or 'ALL ENABLED SOURCES'}")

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
