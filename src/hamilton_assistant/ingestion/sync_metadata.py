import argparse
from pathlib import Path

from hamilton_assistant.ingestion.batch import load_enabled_source_entries
from hamilton_assistant.ingestion.repository import (
    DocumentNotFoundError,
    SourceDocumentRepository,
)


def sync_inventory_metadata(
    *,
    inventory_path: Path,
    repository: SourceDocumentRepository | None = None,
    apply: bool = False,
) -> tuple[int, int, int]:
    """
    Synchronize inventory metadata with existing database documents.

    Returns:
        (matched_count, updated_count, missing_count)
    """
    sources = load_enabled_source_entries(inventory_path)
    document_repository = repository or SourceDocumentRepository()

    matched_count = 0
    updated_count = 0
    missing_count = 0

    mode = "APPLY" if apply else "DRY RUN"

    print(f"Metadata synchronization: {mode}")
    print(f"Inventory sources: {len(sources)}")
    print()

    for source in sources:
        existing = document_repository.get_existing(source.url)

        if existing is None:
            missing_count += 1
            print(f"[NOT FOUND] {source.url}")
            continue

        matched_count += 1

        if not source.metadata:
            print(f"[NO METADATA] {source.url}")
            continue

        print(f"[MATCHED] {source.url}")
        print(f"  Metadata: {source.metadata}")

        if apply:
            try:
                document_repository.update_source_metadata(
                    source.url,
                    source.metadata,
                )
                updated_count += 1
                print("  Status: UPDATED")
            except DocumentNotFoundError:
                missing_count += 1
                matched_count -= 1
                print("  Status: NOT FOUND DURING UPDATE")

    return matched_count, updated_count, missing_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronize City source inventory metadata."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write inventory metadata to existing database records.",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    inventory_path = project_root / "config" / "ingestion_sources.json"

    matched, updated, missing = sync_inventory_metadata(
        inventory_path=inventory_path,
        apply=args.apply,
    )

    print()
    print("-" * 60)
    print(f"Matched records: {matched}")
    print(f"Updated records: {updated}")
    print(f"Missing records: {missing}")

    if not args.apply:
        print()
        print("Dry run only. No database records were changed.")
        print("Use --apply to write the metadata.")


if __name__ == "__main__":
    main()
