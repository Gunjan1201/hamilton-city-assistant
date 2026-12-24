import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import psycopg
from dotenv import dotenv_values
from psycopg.conninfo import make_conninfo

from hamilton_assistant.ingestion.chunker import chunk_blocks, chunk_text
from hamilton_assistant.ingestion.extractor import extract_page
from hamilton_assistant.ingestion.hashing import (
    calculate_content_hash,
    normalize_content,
)
from hamilton_assistant.ingestion.url_policy import validate_city_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROCESSED_DIR / "structured"
EXCLUSIONS_FILE = PROJECT_ROOT / "config" / "ingestion_exclusions.json"

ARTIFACT_SCHEMA_VERSION = 1
MAX_CHUNK_SIZE = 1200


def build_neon_conninfo() -> str:
    settings = dotenv_values(PROJECT_ROOT / ".env")

    required = (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_INGEST_USER",
        "POSTGRES_INGEST_PASSWORD",
    )

    missing = [key for key in required if not settings.get(key)]
    if missing:
        raise RuntimeError("Missing Neon settings in .env: " + ", ".join(missing))

    return make_conninfo(
        host=settings["POSTGRES_HOST"],
        port=int(settings["POSTGRES_PORT"]),
        dbname=settings["POSTGRES_DB"],
        user=settings["POSTGRES_INGEST_USER"],
        password=settings["POSTGRES_INGEST_PASSWORD"],
        sslmode="require",
    )


def load_exclusions() -> set[str]:
    with EXCLUSIONS_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    urls = data.get("excluded_urls")
    if not isinstance(urls, list):
        raise TypeError("'excluded_urls' must be a list.")

    exclusions = set(urls)
    if len(exclusions) != len(urls):
        raise ValueError("Duplicate URLs found in exclusion file.")

    return exclusions


def load_neon_sources() -> list[dict]:
    with psycopg.connect(build_neon_conninfo()) as connection:
        rows = connection.execute(
            """
            SELECT id, source_url, title, source_metadata
            FROM source_documents
            WHERE is_active = TRUE
            ORDER BY id
            """
        ).fetchall()

    return [
        {
            "id": row[0],
            "source_url": row[1],
            "title": row[2] or "",
            "source_metadata": row[3] or {},
        }
        for row in rows
    ]


def source_id_for_url(source_url: str) -> str:
    normalized_url = validate_city_url(source_url)
    return hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()


def raw_file_for_url(source_url: str) -> Path:
    return RAW_DIR / f"{source_id_for_url(source_url)}.html"


def processed_file_for_url(source_url: str) -> Path:
    return PROCESSED_DIR / f"{source_id_for_url(source_url)}.txt"


def artifact_file_for_url(source_url: str) -> Path:
    return ARTIFACT_DIR / f"{source_id_for_url(source_url)}.json"


def process_source(source: dict) -> dict:
    raw_path = raw_file_for_url(source["source_url"])

    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw HTML missing: {raw_path}")

    html = raw_path.read_text(encoding="utf-8")
    page = extract_page(html)
    content = normalize_content(page.content)

    if not content:
        raise ValueError("Extractor returned empty content.")

    chunks = (
        chunk_blocks(page.blocks, max_chars=MAX_CHUNK_SIZE)
        if page.blocks
        else chunk_text(content, max_chars=MAX_CHUNK_SIZE)
    )

    if not chunks:
        raise ValueError("No chunks generated.")

    for chunk in chunks:
        if not chunk.content.strip():
            raise ValueError("An empty chunk was generated.")
        if len(chunk.content) > MAX_CHUNK_SIZE:
            raise ValueError(
                f"Chunk exceeds {MAX_CHUNK_SIZE} characters: {len(chunk.content)}"
            )
        if chunk.end_char <= chunk.start_char:
            raise ValueError("Invalid chunk character offsets.")

    title = page.title or source["title"]
    content_hash = calculate_content_hash(content)

    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "source_id": source["id"],
        "source_url": source["source_url"],
        "title": title,
        "content": content,
        "content_hash": content_hash,
        "page_metadata": page.metadata,
        "source_metadata": source["source_metadata"],
        "blocks": [asdict(block) for block in page.blocks],
        "chunks": [asdict(chunk) for chunk in chunks],
    }

    # Validate JSON serialization before any files are written.
    json.dumps(artifact, ensure_ascii=False)

    return {
        "source": source,
        "title": title,
        "content": content,
        "content_hash": content_hash,
        "chunks": chunks,
        "blocks": len(page.blocks),
        "processed_path": processed_file_for_url(source["source_url"]),
        "artifact_path": artifact_file_for_url(source["source_url"]),
        "artifact": artifact,
    }


def write_atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    except Exception:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise


def write_processed_file(path: Path, content: str) -> None:
    write_atomic_text(path, content)


def write_artifact_file(path: Path, artifact: dict) -> None:
    serialized = (
        json.dumps(
            artifact,
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    write_atomic_text(path, serialized)


def run(write_files: bool = False) -> None:
    exclusions = load_exclusions()
    sources = load_neon_sources()

    excluded = [source for source in sources if source["source_url"] in exclusions]
    eligible = [source for source in sources if source["source_url"] not in exclusions]

    print("=" * 72)
    print("HAMILTON CITY ASSISTANT - LOCAL STRUCTURED PROCESSING")
    print("=" * 72)
    print(f"Active Neon records: {len(sources)}")
    print(f"Excluded records: {len(excluded)}")
    print(f"Eligible records: {len(eligible)}")

    if len(excluded) != 28 or len(eligible) != 1513:
        raise RuntimeError(
            "Unexpected source counts. Expected 28 excluded and "
            "1,513 eligible records. No files were written."
        )

    results = []
    failures = []

    for index, source in enumerate(eligible, start=1):
        try:
            results.append(process_source(source))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failures.append((source["source_url"], f"{type(exc).__name__}: {exc}"))

        if index % 100 == 0 or index == len(eligible):
            print(f"Processed {index}/{len(eligible)} source records...")

    if failures:
        print(f"\nValidation failures: {len(failures)}")
        for url, error in failures[:20]:
            print(f"- {url}\n  {error}")
        if len(failures) > 20:
            print(f"... and {len(failures) - 20} more.")
        raise RuntimeError(
            "Validation failed. No processed files or artifacts were written."
        )

    total_blocks = sum(item["blocks"] for item in results)
    total_chunks = sum(len(item["chunks"]) for item in results)

    print("\nValidation passed.")
    print(f"Pages: {len(results):,}")
    print(f"Extracted blocks: {total_blocks:,}")
    print(f"Generated chunks: {total_chunks:,}")

    if not write_files:
        print("Dry run only. No files were written.")
        return

    written_txt = 0
    written_json = 0

    for index, result in enumerate(results, start=1):
        write_processed_file(
            result["processed_path"],
            result["content"],
        )
        written_txt += 1

        write_artifact_file(
            result["artifact_path"],
            result["artifact"],
        )
        written_json += 1

        if index % 100 == 0 or index == len(results):
            print(f"Written {index}/{len(results)} TXT and JSON pairs...")

    print("\nLOCAL WRITE SUMMARY")
    print(f"Processed TXT files written: {written_txt:,}")
    print(f"Structured JSON artifacts written: {written_json:,}")
    print(f"Processed directory: {PROCESSED_DIR}")
    print(f"Artifact directory: {ARTIFACT_DIR}")
    print("Raw HTML files were not modified.")
    print("Neon source records and chunks were not modified.")
    print("No embedding API was called.")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--write-processed", action="store_true")
    args = parser.parse_args()

    run(write_files=args.write_processed)


if __name__ == "__main__":
    main()
