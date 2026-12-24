import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from dotenv import dotenv_values
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from hamilton_assistant.ingestion.chunker import DocumentChunk
from hamilton_assistant.ingestion.hashing import (
    calculate_content_hash,
    normalize_content,
)
from hamilton_assistant.ingestion.url_policy import validate_city_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROCESSED_DIR / "structured"
EXCLUSIONS_PATH = PROJECT_ROOT / "config" / "ingestion_exclusions.json"

ARTIFACT_SCHEMA_VERSION = 1
MAX_CHUNK_SIZE = 1200

EXPECTED_ACTIVE_SOURCES = 1541
EXPECTED_EXCLUDED_SOURCES = 28
EXPECTED_ELIGIBLE_SOURCES = 1513
EXPECTED_BLOCKS = 53132
EXPECTED_CHUNKS = 15258


@dataclass(frozen=True)
class SourceRecord:
    id: int
    source_url: str
    old_title: str
    source_metadata: dict[str, Any]


@dataclass(frozen=True)
class PreparedDocument:
    id: int
    source_url: str
    title: str
    content: str
    content_hash: str
    processed_file_path: str
    source_metadata: dict[str, Any]
    block_count: int
    chunks: list[DocumentChunk]


def build_neon_conninfo() -> str:
    settings = dotenv_values(PROJECT_ROOT / ".env")

    required = {
        "POSTGRES_HOST": settings.get("POSTGRES_HOST"),
        "POSTGRES_DB": settings.get("POSTGRES_DB"),
        "POSTGRES_INGEST_USER": settings.get("POSTGRES_INGEST_USER"),
        "POSTGRES_INGEST_PASSWORD": settings.get("POSTGRES_INGEST_PASSWORD"),
    }

    missing = [key for key, value in required.items() if not value]
    if missing:
        raise RuntimeError("Missing Neon settings in .env: " + ", ".join(missing))

    return make_conninfo(
        host=required["POSTGRES_HOST"],
        port=int(settings.get("POSTGRES_PORT") or "5432"),
        dbname=required["POSTGRES_DB"],
        user=required["POSTGRES_INGEST_USER"],
        password=required["POSTGRES_INGEST_PASSWORD"],
        sslmode=settings.get("POSTGRES_SSLMODE") or "require",
    )


def load_exclusions() -> set[str]:
    if not EXCLUSIONS_PATH.is_file():
        raise FileNotFoundError(EXCLUSIONS_PATH)

    data = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))
    urls = data.get("excluded_urls")

    if not isinstance(urls, list):
        raise TypeError("Exclusion JSON must contain an excluded_urls list.")

    if not all(isinstance(url, str) and url.strip() for url in urls):
        raise ValueError("Every excluded URL must be a non-empty string.")

    exclusions = set(urls)
    if len(exclusions) != len(urls):
        raise ValueError("Duplicate exclusion URLs were found.")

    return exclusions


def load_active_sources(conninfo: str) -> list[SourceRecord]:
    query = """
        SELECT id, source_url, title, source_metadata
        FROM source_documents
        WHERE is_active = TRUE
        ORDER BY id
    """

    with psycopg.connect(conninfo) as connection:
        rows = connection.execute(query).fetchall()

    return [
        SourceRecord(
            id=row[0],
            source_url=row[1],
            old_title=row[2] or "",
            source_metadata=row[3] or {},
        )
        for row in rows
    ]


def source_hash(source_url: str) -> str:
    normalized_url = validate_city_url(source_url)
    return hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()


def processed_path_for_url(source_url: str) -> Path:
    return PROCESSED_DIR / f"{source_hash(source_url)}.txt"


def artifact_path_for_url(source_url: str) -> Path:
    return ARTIFACT_DIR / f"{source_hash(source_url)}.json"


def relative_processed_path(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def load_artifact(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot read JSON artifact: {exc}") from exc

    if not isinstance(data, dict):
        raise TypeError("Artifact root must be a JSON object.")

    if data.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported artifact schema version: {data.get('schema_version')!r}"
        )

    return data


def prepare_document(source: SourceRecord) -> PreparedDocument:
    artifact_path = artifact_path_for_url(source.source_url)
    processed_path = processed_path_for_url(source.source_url)

    if not artifact_path.is_file():
        raise FileNotFoundError(f"Structured artifact missing: {artifact_path}")

    if not processed_path.is_file():
        raise FileNotFoundError(f"Processed TXT missing: {processed_path}")

    artifact = load_artifact(artifact_path)

    if artifact.get("source_id") != source.id:
        raise ValueError(
            f"Artifact source ID mismatch: "
            f"{artifact.get('source_id')!r} != {source.id!r}"
        )

    if artifact.get("source_url") != source.source_url:
        raise ValueError("Artifact source URL does not match Neon.")

    title = artifact.get("title")
    content = artifact.get("content")
    content_hash = artifact.get("content_hash")
    blocks = artifact.get("blocks")
    chunk_data = artifact.get("chunks")
    artifact_source_metadata = artifact.get("source_metadata")

    if not isinstance(title, str) or not title.strip():
        raise ValueError("Artifact title is missing or invalid.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Artifact content is missing or invalid.")

    if normalize_content(content) != content:
        raise ValueError("Artifact content is not normalized.")

    calculated_hash = calculate_content_hash(content)
    if content_hash != calculated_hash:
        raise ValueError("Artifact content hash mismatch.")

    processed_content = normalize_content(processed_path.read_text(encoding="utf-8"))
    if processed_content != content:
        raise ValueError("Processed TXT content does not match the JSON artifact.")

    if artifact_source_metadata != source.source_metadata:
        raise ValueError(
            "Artifact source metadata differs from the current Neon record."
        )

    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Artifact contains no structured blocks.")

    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise TypeError(f"Invalid block at index {index}.")
        if not isinstance(block.get("block_type"), str):
            raise TypeError(f"Invalid block type at index {index}.")
        if not isinstance(block.get("content"), str):
            raise TypeError(f"Invalid block content at index {index}.")
        if not isinstance(block.get("heading_path"), list):
            raise TypeError(f"Invalid heading path at index {index}.")
        if not isinstance(block.get("metadata"), dict):
            raise TypeError(f"Invalid block metadata at index {index}.")

    if not isinstance(chunk_data, list) or not chunk_data:
        raise ValueError("Artifact contains no chunks.")

    chunks: list[DocumentChunk] = []

    for expected_index, item in enumerate(chunk_data):
        if not isinstance(item, dict):
            raise TypeError(f"Invalid chunk data at index {expected_index}.")

        chunk = DocumentChunk(
            chunk_index=item["chunk_index"],
            content=item["content"],
            start_char=item["start_char"],
            end_char=item["end_char"],
            metadata=item.get("metadata", {}),
        )

        if chunk.chunk_index != expected_index:
            raise ValueError(
                f"Non-sequential chunk index: expected {expected_index}, "
                f"found {chunk.chunk_index}."
            )

        if not isinstance(chunk.content, str) or not chunk.content.strip():
            raise ValueError(f"Empty or invalid chunk {expected_index}.")

        if len(chunk.content) > MAX_CHUNK_SIZE:
            raise ValueError(
                f"Chunk {expected_index} exceeds {MAX_CHUNK_SIZE} characters."
            )

        if (
            not isinstance(chunk.start_char, int)
            or not isinstance(chunk.end_char, int)
            or chunk.end_char <= chunk.start_char
        ):
            raise ValueError(f"Invalid character offsets for chunk {expected_index}.")

        if not isinstance(chunk.metadata, dict):
            raise TypeError(f"Invalid metadata for chunk {expected_index}.")

        chunks.append(chunk)

    return PreparedDocument(
        id=source.id,
        source_url=source.source_url,
        title=title,
        content=content,
        content_hash=calculated_hash,
        processed_file_path=relative_processed_path(processed_path),
        source_metadata=source.source_metadata,
        block_count=len(blocks),
        chunks=chunks,
    )


def prepare_corpus(
    sources: list[SourceRecord],
    exclusions: set[str],
) -> tuple[list[PreparedDocument], int, int]:
    prepared: list[PreparedDocument] = []
    excluded_count = 0
    missing_count = 0
    failures: list[str] = []

    for index, source in enumerate(sources, start=1):
        if source.source_url in exclusions:
            excluded_count += 1
            continue

        artifact_path = artifact_path_for_url(source.source_url)
        processed_path = processed_path_for_url(source.source_url)

        if not artifact_path.is_file() or not processed_path.is_file():
            missing_count += 1
            continue

        try:
            prepared.append(prepare_document(source))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failures.append(
                f"ID {source.id} | {source.source_url} | {type(exc).__name__}: {exc}"
            )

        if index % 100 == 0 or index == len(sources):
            print(f"Validated source records {index:,}/{len(sources):,}...")

    if failures:
        print("\nARTIFACT VALIDATION FAILURES")
        for failure in failures[:20]:
            print(f"- {failure}")
        if len(failures) > 20:
            print(f"... and {len(failures) - 20} more.")
        raise RuntimeError(
            f"{len(failures)} documents failed validation. "
            "No database writes were performed."
        )

    return prepared, excluded_count, missing_count


def validate_corpus_counts(
    sources: list[SourceRecord],
    prepared: list[PreparedDocument],
    excluded_count: int,
    missing_count: int,
) -> None:
    checks = (
        (len(sources), EXPECTED_ACTIVE_SOURCES, "active sources"),
        (excluded_count, EXPECTED_EXCLUDED_SOURCES, "excluded sources"),
        (missing_count, 0, "missing local files"),
        (len(prepared), EXPECTED_ELIGIBLE_SOURCES, "prepared documents"),
    )

    for actual, expected, label in checks:
        if actual != expected:
            raise RuntimeError(f"Expected {expected:,} {label}; found {actual:,}.")

    total_blocks = sum(document.block_count for document in prepared)
    total_chunks = sum(len(document.chunks) for document in prepared)

    if total_blocks != EXPECTED_BLOCKS:
        raise RuntimeError(
            f"Expected {EXPECTED_BLOCKS:,} blocks; found {total_blocks:,}."
        )

    if total_chunks != EXPECTED_CHUNKS:
        raise RuntimeError(
            f"Expected {EXPECTED_CHUNKS:,} chunks; found {total_chunks:,}."
        )


def print_summary(
    sources: list[SourceRecord],
    prepared: list[PreparedDocument],
    excluded_count: int,
    missing_count: int,
) -> None:
    chunk_lengths = [
        len(chunk.content) for document in prepared for chunk in document.chunks
    ]

    total_chunks = len(chunk_lengths)
    total_blocks = sum(document.block_count for document in prepared)

    print("\n" + "=" * 68)
    print("HAMILTON CITY ASSISTANT - ARTIFACT DATABASE REBUILD")
    print("=" * 68)
    print(f"Active Neon source records: {len(sources):,}")
    print(f"Excluded records:           {excluded_count:,}")
    print(f"Missing local files:        {missing_count:,}")
    print(f"Prepared documents:         {len(prepared):,}")
    print(f"Saved structured blocks:    {total_blocks:,}")
    print(
        f"Reconstructed content:      "
        f"{sum(len(doc.content) for doc in prepared):,} characters"
    )
    print(f"Saved chunks:                {total_chunks:,}")

    if chunk_lengths:
        print(f"Smallest chunk:              {min(chunk_lengths)} characters")
        print(f"Largest chunk:               {max(chunk_lengths)} characters")
        print(
            f"Average chunk:               "
            f"{sum(chunk_lengths) / total_chunks:.1f} characters"
        )

    print("=" * 68)


def write_database(
    conninfo: str,
    documents: list[PreparedDocument],
) -> None:
    if not documents:
        raise ValueError("No prepared documents are available.")

    document_ids = [document.id for document in documents]
    expected_sources = {document.id: document.source_url for document in documents}

    source_update_query = """
        UPDATE source_documents
        SET
            title = %s,
            content = %s,
            content_hash = %s,
            processed_file_path = %s,
            updated_at = CASE
                WHEN content_hash IS DISTINCT FROM %s
                THEN clock_timestamp()
                ELSE updated_at
            END
        WHERE id = %s
          AND is_active = TRUE
    """

    insert_chunks_query = """
        INSERT INTO document_chunks (
            source_document_id,
            chunk_index,
            content,
            start_char,
            end_char,
            metadata,
            content_hash
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    """

    source_rows = [
        (
            document.title,
            document.content,
            document.content_hash,
            document.processed_file_path,
            document.content_hash,
            document.id,
        )
        for document in documents
    ]

    chunk_rows = []

    for document in documents:
        category = document.source_metadata.get("category")

        for chunk in document.chunks:
            metadata = {
                **chunk.metadata,
                "source_document_id": document.id,
                "source_url": document.source_url,
                "title": document.title,
                "category": category,
                "chunk_index": chunk.chunk_index,
            }

            chunk_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()

            chunk_rows.append(
                (
                    document.id,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.start_char,
                    chunk.end_char,
                    Jsonb(metadata),
                    chunk_hash,
                )
            )

    with psycopg.connect(conninfo) as connection:
        current_rows = connection.execute(
            """
            SELECT id, source_url
            FROM source_documents
            WHERE id = ANY(%s)
              AND is_active = TRUE
            FOR UPDATE
            """,
            (document_ids,),
        ).fetchall()

        current_sources = {row[0]: row[1] for row in current_rows}
        if current_sources != expected_sources:
            raise RuntimeError(
                "Source records changed after preparation. The rebuild was stopped."
            )

        embedding_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_chunk_embeddings AS e
            JOIN document_chunks AS c ON c.id = e.chunk_id
            WHERE c.source_document_id = ANY(%s)
            """,
            (document_ids,),
        ).fetchone()[0]

        print(f"\nExisting embeddings for eligible documents: {embedding_count:,}")

        if embedding_count:
            raise RuntimeError(
                "Existing embeddings were found. Stopping to protect them."
            )

        print("Updating source document content...")
        cursor = connection.cursor()
        cursor.executemany(source_update_query, source_rows)

        if cursor.rowcount != len(documents):
            raise RuntimeError(
                f"Expected to update {len(documents)} sources; "
                f"updated {cursor.rowcount}."
            )

        print("Deleting old chunks for eligible documents...")
        connection.execute(
            """
            DELETE FROM document_chunks
            WHERE source_document_id = ANY(%s)
            """,
            (document_ids,),
        )

        print(f"Inserting {len(chunk_rows):,} saved structured chunks...")
        cursor.executemany(insert_chunks_query, chunk_rows)

        actual_chunks, actual_documents = connection.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT source_document_id)
            FROM document_chunks
            WHERE source_document_id = ANY(%s)
            """,
            (document_ids,),
        ).fetchone()

        if actual_chunks != len(chunk_rows):
            raise RuntimeError(
                f"Chunk count mismatch: expected {len(chunk_rows)}, "
                f"found {actual_chunks}."
            )

        if actual_documents != len(documents):
            raise RuntimeError(
                f"Document count mismatch: expected {len(documents)}, "
                f"found {actual_documents}."
            )

        remaining_embeddings = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_chunk_embeddings AS e
            JOIN document_chunks AS c ON c.id = e.chunk_id
            WHERE c.source_document_id = ANY(%s)
            """,
            (document_ids,),
        ).fetchone()[0]

        if remaining_embeddings:
            raise RuntimeError("Unexpected embeddings found after chunk replacement.")

        print("\nVERIFICATION BEFORE COMMIT")
        print(f"Documents updated: {len(documents):,}")
        print(f"Chunks inserted:   {actual_chunks:,}")
        print(f"Documents chunked: {actual_documents:,}")
        print(f"Embeddings:        {remaining_embeddings:,}")

    print("\nSUCCESS: Neon database rebuild committed.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild Neon source content and chunks from saved local "
            "structured JSON artifacts. Does not read raw HTML."
        )
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate artifacts without database writes.",
    )
    mode.add_argument(
        "--write-database",
        action="store_true",
        help="Write validated content and chunks to Neon.",
    )

    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required with --write-database.",
    )

    args = parser.parse_args()

    if args.write_database and not args.confirm:
        parser.error("--write-database requires --confirm.")

    if args.dry_run and args.confirm:
        parser.error("--confirm cannot be used with --dry-run.")

    try:
        conninfo = build_neon_conninfo()
        exclusions = load_exclusions()

        print("Reading active source records from Neon...")
        sources = load_active_sources(conninfo)

        print(f"Active source records: {len(sources):,}")
        print(f"Excluded URLs:         {len(exclusions):,}")

        print("\nReading saved structured JSON artifacts...")
        print("Reading processed TXT files for content verification...")
        print("No raw HTML extraction or chunking will be performed.")

        prepared, excluded_count, missing_count = prepare_corpus(
            sources,
            exclusions,
        )

        validate_corpus_counts(
            sources,
            prepared,
            excluded_count,
            missing_count,
        )

        print_summary(
            sources,
            prepared,
            excluded_count,
            missing_count,
        )

        if args.dry_run:
            print("\nDRY RUN ONLY")
            print("No database records were changed.")
            print("No local files were written or modified.")
            print("Structured JSON artifacts were read locally.")
            print("Processed TXT files were read for comparison.")
            print("Raw HTML files were not read.")
            print("No extraction or chunking was performed.")
            print("No crawling or network fetching was performed.")
            print("No embedding API was called.")
            return 0

        print("\nDATABASE WRITE MODE")
        print("Existing chunks for eligible documents will be replaced.")
        print("The script will stop if existing embeddings are found.")
        print("Excluded source records will remain untouched.")

        write_database(conninfo, prepared)
        return 0

    except (psycopg.Error, ValueError, TypeError, KeyError, OSError) as exc:
        print(
            f"\nERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        print(
            "Any active database transaction was rolled back.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
