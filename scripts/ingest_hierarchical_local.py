
import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

import psycopg

import hamilton_assistant.ingestion.hierarchical_repository as repository_module
from hamilton_assistant.ingestion.hierarchical_chunker import (
    chunk_parent_section,
)
from hamilton_assistant.ingestion.hierarchical_extractor import (
    extract_hierarchical_file,
)
from hamilton_assistant.ingestion.hierarchical_repository import (
    HierarchicalRepository,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_local_database_url() -> str:
    """Require the explicitly configured local Docker database."""
    database_url = os.environ.get("LOCAL_TEST_DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "LOCAL_TEST_DATABASE_URL is not set. "
            "Refusing to use any other database configuration."
        )

    parsed = urlsplit(database_url)

    if (
        parsed.hostname not in {"localhost", "127.0.0.1"}
        or parsed.port != 5433
        or parsed.path.lstrip("/") != "hamilton_assistant"
    ):
        raise RuntimeError(
            "Refusing database connection. Expected localhost:5433/"
            "hamilton_assistant."
        )

    return database_url


def local_connection():
    """Connect exclusively to the verified local Docker database."""
    return psycopg.connect(
        get_local_database_url(),
        sslmode="disable",
    )


def load_source_documents() -> list[tuple[int, str, str]]:
    """Read source document IDs, URLs, and raw HTML paths locally."""
    with local_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, source_url, raw_file_path
            FROM source_documents
            WHERE is_active = TRUE
                AND source_url LIKE 'https://www.hamilton.ca/%'
            ORDER BY id
            """
        ).fetchall()

    return rows


def resolve_raw_file(raw_file_path: str) -> Path:
    """Resolve a stored raw HTML path inside the project directory."""
    path = (PROJECT_ROOT / raw_file_path).resolve()

    if not path.is_relative_to(PROJECT_ROOT):
        raise RuntimeError(
            f"Raw file path escapes the project directory: {raw_file_path}"
        )

    if not path.is_file():
        raise FileNotFoundError(f"Raw HTML file not found: {path}")

    return path


def prepare_document(raw_file_path: str):
    """Extract parent sections and split them into child chunks."""
    html_path = resolve_raw_file(raw_file_path)
    document = extract_hierarchical_file(html_path)

    children_by_section = {
        section.section_index: chunk_parent_section(section)
        for section in document.sections
    }

    return document, children_by_section


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest hierarchical content into the local Docker database."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Persist hierarchical sections and child chunks.",
    )
    args = parser.parse_args()

    get_local_database_url()
    print("Database target: localhost:5433/hamilton_assistant")
    print(f"Mode: {'EXECUTE' if args.execute else 'DRY RUN'}")

    # Replace the repository's connection function at runtime.
    # This prevents it from using the deployed database credentials in .env.
    repository_module.get_ingestion_connection = local_connection

    sources = load_source_documents()

    if not sources:
        raise RuntimeError("No active source documents were found.")

    print(f"Active source documents: {len(sources)}")

    repository = HierarchicalRepository()

    total_sections = 0
    total_children = 0

    for index, (document_id, source_url, raw_file_path) in enumerate(
        sources,
        start=1,
    ):
        document, children_by_section = prepare_document(raw_file_path)

        section_count = len(document.sections)
        child_count = sum(
            len(children)
            for children in children_by_section.values()
        )

        if section_count == 0 or child_count == 0:
            raise RuntimeError(
                f"Document {document_id} produced no usable hierarchical content: "
                f"{source_url}"
            )

        total_sections += section_count
        total_children += child_count

        if args.execute:
            inserted = repository.replace_document(
                document_id=document_id,
                document=document,
                children_by_section=children_by_section,
            )

            if inserted != child_count:
                raise RuntimeError(
                    f"Document {document_id}: expected {child_count} children, "
                    f"but inserted {inserted}."
                )

        print(
            f"[{index}/{len(sources)}] "
            f"Document {document_id}: "
            f"{section_count} parent sections, "
            f"{child_count} child chunks"
        )

    print("\nHierarchical ingestion summary")
    print(f"Documents:       {len(sources)}")
    print(f"Parent sections: {total_sections}")
    print(f"Child chunks:    {total_children}")

    if args.execute:
        with local_connection() as connection:
            stored_sections = connection.execute(
                "SELECT COUNT(*) FROM document_parent_sections"
            ).fetchone()[0]

            stored_children = connection.execute(
                "SELECT COUNT(*) FROM document_child_chunks"
            ).fetchone()[0]

        print(f"Stored sections: {stored_sections}")
        print(f"Stored children: {stored_children}")

        if stored_sections != total_sections:
            raise RuntimeError("Stored parent section count does not match.")

        if stored_children != total_children:
            raise RuntimeError("Stored child chunk count does not match.")

        print("\nLocal hierarchical ingestion completed successfully.")
    else:
        print("\nDry run only. No database records were changed.")
        print("Review the totals before running with --execute.")


if __name__ == "__main__":
    main()
