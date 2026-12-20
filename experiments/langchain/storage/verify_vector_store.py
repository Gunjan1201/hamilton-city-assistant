
import asyncio
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sqlalchemy.engine import URL

from langchain_postgres import PGEngine

from hamilton_assistant.backends.langchain.vector_store import (
    LangChainCityVectorStore,
)


TEST_TABLE = "langchain_vector_store_smoke_test"
TEST_DIMENSIONS = 8


class FakeEmbeddings(Embeddings):
    """Deterministic local embeddings for database integration tests."""

    def _embed(self, text: str) -> list[float]:
        normalized = text.lower()

        vector = [0.0] * TEST_DIMENSIONS

        if "waste" in normalized:
            vector[0] = 1.0
        elif "transit" in normalized:
            vector[1] = 1.0
        else:
            vector[2] = 1.0

        vector[7] = 0.1

        return vector

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def main() -> None:
    load_dotenv()

    required = [
        "LANGCHAIN_POSTGRES_DB",
        "LANGCHAIN_POSTGRES_USER",
        "LANGCHAIN_POSTGRES_PASSWORD",
        "LANGCHAIN_POSTGRES_PORT",
    ]

    missing = [name for name in required if not os.getenv(name)]

    if missing:
        raise RuntimeError(
            f"Missing LangChain database configuration: {missing}"
        )

    database_url = URL.create(
        drivername="postgresql+asyncpg",
        username=os.environ["LANGCHAIN_POSTGRES_USER"],
        password=os.environ["LANGCHAIN_POSTGRES_PASSWORD"],
        host="localhost",
        port=int(os.environ["LANGCHAIN_POSTGRES_PORT"]),
        database=os.environ["LANGCHAIN_POSTGRES_DB"],
    )

    engine = PGEngine.from_connection_string(
        url=database_url,
    )

    table_created = False

    try:
        print("Creating temporary vector table...")

        LangChainCityVectorStore.initialize_table(
            engine,
            table_name=TEST_TABLE,
            vector_dimensions=TEST_DIMENSIONS,
        )

        table_created = True
        print("Temporary table created.")

        vector_store = LangChainCityVectorStore.connect(
            engine=engine,
            embedding_service=FakeEmbeddings(),
            table_name=TEST_TABLE,
            k=2,
        )

        documents = [
            Document(
                page_content="Hamilton waste collection schedules.",
                metadata={
                    "source_id": "test-source-waste",
                    "source_url": "https://www.hamilton.ca/example-waste",
                    "title": "Waste collection",
                    "category": "waste",
                    "chunk_index": 0,
                    "chunk_count": 1,
                },
            ),
            Document(
                page_content="Hamilton public transit information.",
                metadata={
                    "source_id": "test-source-transit",
                    "source_url": "https://www.hamilton.ca/example-transit",
                    "title": "Public transit",
                    "category": "transit",
                    "chunk_index": 0,
                    "chunk_count": 1,
                },
            ),
        ]

        print("Inserting test documents...")

        first_ids = vector_store.add_documents(documents)

        print(f"Inserted documents: {len(first_ids)}")

        print("Testing repeat ingestion...")

        second_ids = vector_store.add_documents(documents)

        assert first_ids == second_ids
        print("Stable IDs and upsert behavior verified.")

        print("Testing similarity search...")

        results = vector_store.similarity_search(
            "Hamilton waste collection",
            k=1,
        )

        assert results
        assert "waste" in results[0].page_content.lower()

        print("Similarity search returned the expected document.")
        print(f"Result: {results[0].page_content}")

        print("PostgreSQL vector-store integration: PASSED")

    finally:
        if table_created:
            print("Removing temporary test table...")
            engine.drop_table(TEST_TABLE)
            print("Temporary test table removed.")

        asyncio.run(engine.close())


if __name__ == "__main__":
    main()
