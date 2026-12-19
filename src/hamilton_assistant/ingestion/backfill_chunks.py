
import argparse
from dataclasses import dataclass

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.chunker import chunk_text


@dataclass(frozen=True)
class BackfillResult:
    document_id: int
    source_url: str
    chunk_count: int


@dataclass(frozen=True)
class BackfillSummary:
    candidates: int
    processed: tuple[BackfillResult, ...]
    skipped: tuple[int, ...]


def load_documents_missing_chunks() -> list[tuple[int, str, str]]:
    """Load source documents that do not currently have any chunks."""

    query = """
        SELECT
            documents.id,
            documents.source_url,
            documents.content
        FROM source_documents AS documents
        LEFT JOIN document_chunks AS chunks
            ON chunks.source_document_id = documents.id
        WHERE documents.is_active = TRUE
        GROUP BY
            documents.id,
            documents.source_url,
            documents.content
        HAVING COUNT(chunks.id) = 0
        ORDER BY documents.id
    """

    with get_admin_connection() as connection:
        return connection.execute(query).fetchall()


def backfill_missing_chunks(
    *,
    apply: bool = False,
    repository: ChunkRepository | None = None,
) -> BackfillSummary:
    """
    Generate chunks for active source documents that have none.

    Dry-run mode calculates the chunks but does not write to the database.
    Apply mode persists chunks through ChunkRepository.
    """

    documents = load_documents_missing_chunks()
    chunk_repository = repository or ChunkRepository()

    processed: list[BackfillResult] = []
    skipped: list[int] = []

    for document_id, source_url, content in documents:
        chunks = chunk_text(content)

        if not chunks:
            raise ValueError(
                f"Document {document_id} has no usable content to chunk."
            )

        if apply:
            # Recheck before writing to avoid replacing chunks created
            # by another process after the initial candidate query.
            if chunk_repository.count_chunks(document_id) > 0:
                skipped.append(document_id)
                continue

            chunk_repository.replace_chunks(document_id, chunks)

        processed.append(
            BackfillResult(
                document_id=document_id,
                source_url=source_url,
                chunk_count=len(chunks),
            )
        )

    return BackfillSummary(
        candidates=len(documents),
        processed=tuple(processed),
        skipped=tuple(skipped),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill missing chunks from stored City documents."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Persist generated chunks. Without this option, run a dry run.",
    )

    args = parser.parse_args()

    mode = "APPLY" if args.apply else "DRY RUN"

    print("Hamilton City Assistant - Chunk Backfill")
    print(f"Mode: {mode}")
    print("Source: Existing database content only")
    print("External website requests: None\n")

    summary = backfill_missing_chunks(apply=args.apply)

    print("Backfill Results")
    print("-" * 60)
    print(f"Documents without chunks: {summary.candidates}")
    print(f"Documents processed:      {len(summary.processed)}")
    print(f"Documents skipped:        {len(summary.skipped)}")
    print(
        "Chunks generated:         "
        f"{sum(result.chunk_count for result in summary.processed)}"
    )

    if summary.processed:
        print("\nDocument Details")

        for result in summary.processed:
            print(
                f"[{'SAVED' if args.apply else 'PLANNED'}] "
                f"Document {result.document_id}: "
                f"{result.chunk_count} chunks"
            )
            print(f"  {result.source_url}")

    if summary.skipped:
        print("\nSkipped document IDs:", summary.skipped)

    if not args.apply:
        print("\nDry run only. No database records were changed.")
        print("Run with --apply to save the generated chunks.")
    else:
        print("\nChunk backfill completed.")


if __name__ == "__main__":
    main()
