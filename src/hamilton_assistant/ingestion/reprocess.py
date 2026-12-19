
import argparse
from dataclasses import dataclass
from pathlib import Path

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion.extractor import extract_page
from hamilton_assistant.ingestion.hashing import (
    calculate_content_hash,
    normalize_content,
)
from hamilton_assistant.ingestion.repository import (
    SourceDocumentRepository,
)
from hamilton_assistant.ingestion.storage import DocumentFileStorage


@dataclass(frozen=True)
class ReprocessingResult:
    document_id: int
    source_url: str
    title: str
    old_length: int
    new_length: int
    content_hash: str
    changed: bool


def load_documents(
    document_ids: list[int],
) -> list[tuple[int, str, str, str, str]]:
    """Load existing document records and their saved HTML paths."""
    query = """
        SELECT
            id,
            source_url,
            title,
            raw_file_path,
            content
        FROM source_documents
        WHERE id = ANY(%s)
        ORDER BY id
    """

    with get_admin_connection() as connection:
        rows = connection.execute(
            query,
            (document_ids,),
        ).fetchall()

    found_ids = {row[0] for row in rows}
    missing_ids = sorted(set(document_ids) - found_ids)

    if missing_ids:
        raise ValueError(
            f"Document IDs not found: {missing_ids}"
        )

    return rows


def reprocess_documents(
    *,
    document_ids: list[int],
    project_root: Path,
    apply: bool = False,
) -> list[ReprocessingResult]:
    """Re-extract saved HTML and optionally update existing records."""
    if not document_ids:
        raise ValueError("At least one document ID is required.")

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Document IDs must be unique.")

    rows = load_documents(document_ids)

    storage = DocumentFileStorage(base_dir=project_root)
    repository = SourceDocumentRepository()

    results = []

    for (
        document_id,
        source_url,
        old_title,
        raw_file_path,
        old_content,
    ) in rows:
        raw_path = Path(raw_file_path)

        if not raw_path.is_absolute():
            raw_path = project_root / raw_path

        if not raw_path.is_file():
            raise FileNotFoundError(
                f"Raw HTML for document {document_id} not found: "
                f"{raw_path}"
            )

        html = raw_path.read_text(encoding="utf-8")
        extracted = extract_page(html)
        content = normalize_content(extracted.content)

        if not content:
            raise ValueError(
                f"Extraction produced empty content for document "
                f"{document_id}."
            )

        content_hash = calculate_content_hash(content)
        changed = (
            extracted.title != old_title
            or content != normalize_content(old_content)
        )

        result = ReprocessingResult(
            document_id=document_id,
            source_url=source_url,
            title=extracted.title,
            old_length=len(old_content),
            new_length=len(content),
            content_hash=content_hash,
            changed=changed,
        )

        results.append(result)

        if apply:
            stored = storage.store(
                source_url,
                html,
                content,
            )

            repository.update_extracted_content(
                document_id=document_id,
                title=extracted.title,
                content=content,
                content_hash=content_hash,
                processed_file_path=str(
                    stored.processed_file_path
                ),
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reprocess saved Hamilton City webpage HTML."
    )

    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        required=True,
        help="Existing source document IDs to reprocess.",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write updated processed files and database content.",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]

    mode = "APPLY" if args.apply else "DRY RUN"

    print("Hamilton City Assistant - Document Reprocessing")
    print(f"Mode: {mode}")
    print(f"Document IDs: {args.ids}")
    print()

    results = reprocess_documents(
        document_ids=args.ids,
        project_root=project_root,
        apply=args.apply,
    )

    for result in results:
        status = "CHANGED" if result.changed else "UNCHANGED"

        print(f"[{status}] Document {result.document_id}")
        print(f"  URL: {result.source_url}")
        print(f"  Title: {result.title}")
        print(f"  Previous characters: {result.old_length}")
        print(f"  New characters:      {result.new_length}")
        print(f"  Hash: {result.content_hash}")
        print()

    print(f"Documents inspected: {len(results)}")

    if args.apply:
        print("Database and processed files updated.")
    else:
        print("Dry run only. No files or database records changed.")
        print("Add --apply to save these changes.")


if __name__ == "__main__":
    main()
