
import asyncio
import os

import asyncpg
from dotenv import load_dotenv


TABLE = "langchain_city_chunks"


async def main() -> None:
    load_dotenv()

    connection = await asyncpg.connect(
        host="localhost",
        port=int(os.environ["LANGCHAIN_POSTGRES_PORT"]),
        database=os.environ["LANGCHAIN_POSTGRES_DB"],
        user=os.environ["LANGCHAIN_POSTGRES_USER"],
        password=os.environ["LANGCHAIN_POSTGRES_PASSWORD"],
    )

    try:
        identity = await connection.fetchrow(
            "SELECT current_database() AS database, "
            "current_user AS username"
        )

        if (
            identity["database"] != "hamilton_langchain_experiment"
            or identity["username"] != "langchain_experiment"
        ):
            raise RuntimeError("Unexpected database identity.")

        result = await connection.fetchrow(
            """
            SELECT
                COUNT(*) AS total_chunks,
                COUNT(DISTINCT langchain_metadata->>'source_id')
                    AS distinct_sources,
                MIN(vector_dims(embedding)) AS minimum_dimensions,
                MAX(vector_dims(embedding)) AS maximum_dimensions,
                COUNT(*) FILTER (
                    WHERE content IS NULL OR BTRIM(content) = ''
                ) AS empty_chunks,
                COUNT(*) FILTER (
                    WHERE langchain_metadata->>'source_id' IS NULL
                ) AS missing_source_ids,
                COUNT(*) FILTER (
                    WHERE langchain_metadata->>'chunk_index' IS NULL
                ) AS missing_chunk_indexes
            FROM langchain_city_chunks
            """
        )

        print("Database:", identity["database"])
        print("User:", identity["username"])
        print("Table:", TABLE)
        print("Total chunks:", result["total_chunks"])
        print("Distinct sources:", result["distinct_sources"])
        print("Minimum vector dimensions:", result["minimum_dimensions"])
        print("Maximum vector dimensions:", result["maximum_dimensions"])
        print("Empty chunks:", result["empty_chunks"])
        print("Missing source IDs:", result["missing_source_ids"])
        print("Missing chunk indexes:", result["missing_chunk_indexes"])

        assert result["total_chunks"] == 743
        assert result["distinct_sources"] == 120
        assert result["minimum_dimensions"] == 1536
        assert result["maximum_dimensions"] == 1536
        assert result["empty_chunks"] == 0
        assert result["missing_source_ids"] == 0
        assert result["missing_chunk_indexes"] == 0

        print("\nDatabase ingestion verification: PASSED")

    finally:
        await connection.close()


if __name__ == "__main__":
    asyncio.run(main())
