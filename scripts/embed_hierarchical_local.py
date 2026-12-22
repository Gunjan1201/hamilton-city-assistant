
import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

import hamilton_assistant.ingestion.hierarchical_repository as repository_module
from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.hierarchical_embedding_pipeline import (
    HierarchicalEmbeddingPipeline,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate hierarchical embeddings in the local database."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Make live embedding API calls and persist embeddings.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")

    get_local_database_url()

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    # Prevent the repository from using deployed database credentials.
    repository_module.get_ingestion_connection = local_connection

    repository = HierarchicalRepository()

    client = OpenAI()
    provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
    )

    pipeline = HierarchicalEmbeddingPipeline(
        provider=provider,
        repository=repository,
        batch_size=100,
    )

    print("Database target: localhost:5433/hamilton_assistant")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print("Embedding dimensions: 1536")
    print(f"Mode: {'EXECUTE' if args.execute else 'DRY RUN'}")

    result = pipeline.run(
        model=DEFAULT_EMBEDDING_MODEL,
        dry_run=not args.execute,
    )

    print("\nHierarchical embedding summary")
    print(f"Chunks found:      {result.chunks_found}")
    print(f"Chunks processed:  {result.chunks_processed}")
    print(f"Batches processed: {result.batches_processed}")
    print(f"Total tokens:      {result.total_tokens:,}")

    if not args.execute:
        print("\nDry run only. No API calls were made.")
        print("No database records were changed.")
        print("Review the workload before using --execute.")
    else:
        print("\nLocal hierarchical embedding completed.")


if __name__ == "__main__":
    main()
