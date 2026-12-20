
import asyncio
import os
from threading import Lock

import asyncpg
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from openai import OpenAI
from langchain_postgres import PGEngine
from sqlalchemy.engine import URL

from hamilton_assistant.backends.langchain.document_loader import (
    CityDocumentLoader,
)
from hamilton_assistant.backends.langchain.document_splitter import (
    LangChainDocumentSplitter,
)
from hamilton_assistant.backends.langchain.vector_store import (
    DEFAULT_LANGCHAIN_TABLE,
    LangChainCityVectorStore,
)
from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost import (
    EmbeddingCostEstimator,
)


BATCH_SIZE = 100


class ProjectLangChainEmbeddings(Embeddings):
    """Adapt the existing project embedding provider to LangChain."""

    def __init__(self, provider: OpenAIEmbeddingProvider) -> None:
        self.provider = provider
        self.actual_tokens = 0
        self.api_requests = 0
        self._lock = Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            results = self.provider.embed(batch)

            with self._lock:
                self.actual_tokens += sum(
                    result.token_count for result in results
                )
                self.api_requests += 1

            vectors.extend(result.vector for result in results)

        return vectors

    def embed_query(self, text: str) -> list[float]:
        results = self.provider.embed([text])

        with self._lock:
            self.actual_tokens += sum(
                result.token_count for result in results
            )
            self.api_requests += 1

        return results[0].vector


async def verify_database_identity() -> None:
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

        database = identity["database"]
        username = identity["username"]

        print(f"Connected database: {database}")
        print(f"Connected user: {username}")

        if database != "hamilton_langchain_experiment":
            raise RuntimeError("Unexpected database. Ingestion cancelled.")

        if username != "langchain_experiment":
            raise RuntimeError("Unexpected database user. Ingestion cancelled.")

    finally:
        await connection.close()


def main() -> None:
    load_dotenv()

    required = [
        "OPENAI_API_KEY",
        "LANGCHAIN_POSTGRES_DB",
        "LANGCHAIN_POSTGRES_USER",
        "LANGCHAIN_POSTGRES_PASSWORD",
        "LANGCHAIN_POSTGRES_PORT",
    ]

    missing = [name for name in required if not os.getenv(name)]

    if missing:
        raise RuntimeError(
            f"Missing required configuration: {missing}"
        )

    print("Loading local City of Hamilton documents...")

    documents = CityDocumentLoader().load()

    chunks = LangChainDocumentSplitter().split_documents(documents)

    print(f"Source documents: {len(documents)}")
    print(f"Chunks to embed: {len(chunks)}")

    estimator = EmbeddingCostEstimator(
        model=DEFAULT_EMBEDDING_MODEL
    )

    estimate = estimator.estimate(
        [chunk.page_content for chunk in chunks]
    )

    print(f"Estimated tokens: {estimate.total_tokens}")
    print(f"Estimated cost: ${estimate.estimated_cost_usd} USD")

    print("\nVerifying isolated database identity...")

    asyncio.run(verify_database_identity())

    database_url = URL.create(
        drivername="postgresql+asyncpg",
        username=os.environ["LANGCHAIN_POSTGRES_USER"],
        password=os.environ["LANGCHAIN_POSTGRES_PASSWORD"],
        host="localhost",
        port=int(os.environ["LANGCHAIN_POSTGRES_PORT"]),
        database=os.environ["LANGCHAIN_POSTGRES_DB"],
    )

    engine = PGEngine.from_connection_string(
        url=database_url
    )

    try:
        print("\nInitializing LangChain vector table...")

        LangChainCityVectorStore.initialize_table(
            engine,
            table_name=DEFAULT_LANGCHAIN_TABLE,
            vector_dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
        )

        openai_client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            max_retries=0,
        )

        provider = OpenAIEmbeddingProvider(
            client=openai_client,
            model=DEFAULT_EMBEDDING_MODEL,
            dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
            max_attempts=1,
        )

        embeddings = ProjectLangChainEmbeddings(provider)

        vector_store = LangChainCityVectorStore.connect(
            engine=engine,
            embedding_service=embeddings,
            table_name=DEFAULT_LANGCHAIN_TABLE,
            k=4,
        )

        print("\nStarting live OpenAI embedding requests...")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
        print(f"Dimensions: {DEFAULT_EMBEDDING_DIMENSIONS}")

        ids = vector_store.add_documents(chunks)

        if len(ids) != len(chunks):
            raise RuntimeError(
                "Stored ID count does not match chunk count."
            )

        print("\nIngestion completed.")

        print(f"Stored chunk IDs: {len(ids)}")
        print(f"Embedding API requests: {embeddings.api_requests}")
        print(f"Actual reported input tokens: {embeddings.actual_tokens}")
        print(f"Estimated input tokens: {estimate.total_tokens}")

        if embeddings.actual_tokens:
            actual_cost = (
                embeddings.actual_tokens
                * estimate.price_per_million_tokens
                / 1_000_000
            )

            print(f"Estimated cost from actual usage: ${actual_cost:.8f} USD")

        print(f"Vector table: {DEFAULT_LANGCHAIN_TABLE}")
        print("Database: hamilton_langchain_experiment")

    finally:
        engine._run_as_sync(engine.close())


if __name__ == "__main__":
    main()
