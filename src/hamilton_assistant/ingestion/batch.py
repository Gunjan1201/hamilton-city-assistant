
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


def load_enabled_sources(inventory_path: Path) -> list[str]:
    """Load and validate enabled URLs from the source inventory."""

    if not inventory_path.is_file():
        raise FileNotFoundError(
            f"Source inventory not found: {inventory_path}"
        )

    try:
        inventory: Any = json.loads(
            inventory_path.read_text(encoding="utf-8")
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

    enabled_urls: list[str] = []
    seen_urls: set[str] = set()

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

        if enabled:
            enabled_urls.append(validated_url)

    return enabled_urls


def run_batch(
    *,
    inventory_path: Path,
    service: DocumentIngestionService | None = None,
    delay_seconds: float = 1.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> BatchSummary:
    """Ingest enabled inventory URLs with controlled pacing."""

    if delay_seconds < 0:
        raise ValueError("Delay cannot be negative.")

    urls = load_enabled_sources(inventory_path)
    ingestion_service = service or DocumentIngestionService()

    results: list[IngestionResult] = []
    failures: list[BatchFailure] = []

    for index, url in enumerate(urls):
        if index > 0 and delay_seconds > 0:
            sleeper(delay_seconds)

        try:
            result = ingestion_service.ingest(url)
            results.append(result)
        except Exception as exc:  # noqa: BLE001
            # Isolate failures so one unavailable page does not stop the batch.
            failures.append(
                BatchFailure(
                    source_url=url,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return BatchSummary(
        results=tuple(results),
        failures=tuple(failures),
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    inventory_path = project_root / "config" / "ingestion_sources.json"

    print("Hamilton City Assistant - Batch Ingestion")
    print(f"Inventory: {inventory_path}")
    print("Starting ingestion...\n")

    summary = run_batch(inventory_path=inventory_path)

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
