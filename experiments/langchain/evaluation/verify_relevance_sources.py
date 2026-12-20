
import asyncio
import hashlib
import json
import os
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

from hamilton_assistant.ingestion.url_policy import validate_city_url


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MAPPING_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "langchain"
    / "evaluation"
    / "source_relevance_mapping.json"
)

SOURCES_PATH = PROJECT_ROOT / "config" / "ingestion_sources.json"

TABLE = "langchain_city_chunks"
EXPECTED_DATABASE = "hamilton_langchain_experiment"
EXPECTED_USER = "langchain_experiment"


def load_relevant_source_ids() -> set[str]:
    """Resolve relevant source URLs to their deterministic source IDs."""

    with MAPPING_PATH.open(encoding="utf-8-sig") as file:
        mapping = json.load(file)

    with SOURCES_PATH.open(encoding="utf-8-sig") as file:
        inventory = json.load(file)

    source_id_by_url: dict[str, str] = {}

    sources = (
        inventory.get("sources", inventory)
        if isinstance(inventory, dict)
        else inventory
    )

    if not isinstance(sources, list):
        raise RuntimeError("Unexpected ingestion inventory format.")

    for source in sources:
        if not isinstance(source, dict):
            continue

        url = source.get("url")
        if not isinstance(url, str):
            continue

        normalized_url = validate_city_url(url)

        # Repeated inventory URLs are allowed. They resolve to the
        # same normalized URL and therefore the same deterministic ID.
        source_id = hashlib.sha256(
            normalized_url.encode("utf-8")
        ).hexdigest()

        source_id_by_url[normalized_url] = source_id

    relevant_urls = {
        validate_city_url(url)
        for case in mapping["cases"]
        for url in case["relevant_source_urls"]
    }

    missing_urls = sorted(
        relevant_urls - set(source_id_by_url)
    )

    if missing_urls:
        raise RuntimeError(
            f"Relevant URLs missing from ingestion inventory: {missing_urls}"
        )

    return {
        source_id_by_url[url]
        for url in relevant_urls
    }


async def main() -> None:
    load_dotenv()

    relevant_source_ids = load_relevant_source_ids()

    print("Relevant source documents:", len(relevant_source_ids))
    print("\nConnecting to isolated LangChain database...")

    connection = await asyncpg.connect(
        host="localhost",
        port=int(os.environ["LANGCHAIN_POSTGRES_PORT"]),
        database=os.environ["LANGCHAIN_POSTGRES_DB"],
        user=os.environ["LANGCHAIN_POSTGRES_USER"],
        password=os.environ["LANGCHAIN_POSTGRES_PASSWORD"],
    )

    try:
        identity = await connection.fetchrow(
            """
            SELECT
                current_database() AS database,
                current_user AS username
            """
        )

        if (
            identity["database"] != EXPECTED_DATABASE
            or identity["username"] != EXPECTED_USER
        ):
            raise RuntimeError("Unexpected database identity.")

        rows = await connection.fetch(
            """
            SELECT DISTINCT langchain_metadata->>'source_id' AS source_id
            FROM langchain_city_chunks
            WHERE langchain_metadata->>'source_id' = ANY($1::text[])
            """,
            list(sorted(relevant_source_ids)),
        )

        found_source_ids = {
            row["source_id"]
            for row in rows
        }

        missing_source_ids = sorted(
            relevant_source_ids - found_source_ids
        )

        print("Database:", identity["database"])
        print("User:", identity["username"])
        print("Table:", TABLE)
        print("Relevant source IDs expected:", len(relevant_source_ids))
        print("Relevant source IDs found:", len(found_source_ids))
        print("Missing relevant source IDs:", len(missing_source_ids))

        if missing_source_ids:
            print("\nMissing source IDs:")
            for source_id in missing_source_ids:
                print("-", source_id)

            raise RuntimeError(
                "Some relevant sources are missing from LangChain storage."
            )

        print("\nCross-system relevance source verification: PASSED")

    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())
