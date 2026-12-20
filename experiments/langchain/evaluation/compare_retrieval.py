
"""Compare custom hybrid retrieval with LangChain vector retrieval.

Default execution is a dry run. Live embedding requests require --execute.
Both retrieval backends are used read-only.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import asyncpg
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine
from openai import OpenAI
from sqlalchemy.engine import URL

from hamilton_assistant.backends.langchain.vector_store import (
    DEFAULT_LANGCHAIN_TABLE,
    LangChainCityVectorStore,
)
from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingResult,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost import (
    EmbeddingCostEstimator,
)
from hamilton_assistant.ingestion.url_policy import validate_city_url
from hamilton_assistant.retrieval.evaluation import RetrievalMetrics
from hamilton_assistant.retrieval.retrieval_service import RetrievalService
from hamilton_assistant.retrieval.source_evaluation import (
    SourceRetrievalEvaluator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CASES_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "langchain"
    / "evaluation"
    / "source_relevance_mapping.json"
)

DEFAULT_RESULT_LIMIT = 5
DEFAULT_CANDIDATE_LIMIT = 20

EXPECTED_DATABASE = "hamilton_langchain_experiment"
EXPECTED_DATABASE_USER = "langchain_experiment"


class RetrievalComparisonError(RuntimeError):
    """Raised when comparison inputs or connections are invalid."""


class DisabledLangChainEmbeddings(Embeddings):
    """Prevent accidental embedding API calls through LangChain."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError(
            "Document embedding is disabled during retrieval evaluation."
        )

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError(
            "Query embedding is disabled. Supply a precomputed vector."
        )


def source_id_from_url(source_url: str) -> str:
    """Return the normalized City URL's SHA-256 source identity."""
    normalized_url = validate_city_url(source_url)

    return hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()


def load_evaluation_cases(
    path: Path = DEFAULT_CASES_PATH,
) -> list[dict[str, Any]]:
    """Load and validate source-level evaluation cases."""
    if not path.is_file():
        raise RetrievalComparisonError(
            f"Evaluation mapping file not found: {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise RetrievalComparisonError(str(error)) from error

    if not isinstance(data, dict):
        raise RetrievalComparisonError("Mapping must be a JSON object.")

    if data.get("tenant_id") != "hamilton-city":
        raise RetrievalComparisonError("Unexpected evaluation tenant.")

    if data.get("source_identity") != "source_url":
        raise RetrievalComparisonError("Unexpected source identity.")

    cases = data.get("cases")

    if not isinstance(cases, list) or not cases:
        raise RetrievalComparisonError("No evaluation cases found.")

    validated = []
    seen_ids = set()

    for case in cases:
        if not isinstance(case, dict):
            raise RetrievalComparisonError("Invalid evaluation case.")

        case_id = case.get("id")
        query = case.get("query")
        urls = case.get("relevant_source_urls")

        if not isinstance(case_id, str) or not case_id.strip():
            raise RetrievalComparisonError("Invalid case ID.")

        if case_id in seen_ids:
            raise RetrievalComparisonError(
                f"Duplicate evaluation case ID: {case_id}"
            )

        if not isinstance(query, str) or not query.strip():
            raise RetrievalComparisonError(
                f"Invalid query in evaluation case: {case_id}"
            )

        if not isinstance(urls, list) or not urls:
            raise RetrievalComparisonError(
                f"Missing relevant sources in evaluation case: {case_id}"
            )

        if any(not isinstance(url, str) or not url.strip() for url in urls):
            raise RetrievalComparisonError(
                f"Invalid relevant source URL in case: {case_id}"
            )

        if len(urls) != len(set(urls)):
            raise RetrievalComparisonError(
                f"Duplicate relevant source URLs in case: {case_id}"
            )

        seen_ids.add(case_id)

        validated.append({
            "id": case_id,
            "query": query,
            "relevant_source_urls": urls,
            "relevant_source_ids": {
                source_id_from_url(url) for url in urls
            },
        })

    return validated


def validate_comparison_configuration(
    *,
    result_limit: int = DEFAULT_RESULT_LIMIT,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    model: str = DEFAULT_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> None:
    """Validate shared retrieval configuration."""
    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit < 1
    ):
        raise ValueError("Result limit must be positive.")

    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or candidate_limit < result_limit
    ):
        raise ValueError("Candidate limit must be >= result limit.")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("Embedding model cannot be empty.")

    if (
        not isinstance(dimensions, int)
        or isinstance(dimensions, bool)
        or dimensions != DEFAULT_EMBEDDING_DIMENSIONS
    ):
        raise ValueError(
            f"Expected {DEFAULT_EMBEDDING_DIMENSIONS} dimensions."
        )


def estimate_query_embedding_cost(
    cases: list[dict[str, Any]],
) -> Any:
    """Estimate the cost of embedding all evaluation queries."""
    estimator = EmbeddingCostEstimator(
        model=DEFAULT_EMBEDDING_MODEL
    )

    return estimator.estimate(
        [case["query"] for case in cases]
    )


def run_dry_run() -> None:
    """Validate inputs and estimate cost without API or database calls."""
    validate_comparison_configuration()
    cases = load_evaluation_cases()
    estimate = estimate_query_embedding_cost(cases)

    unique_sources = {
        source_id
        for case in cases
        for source_id in case["relevant_source_ids"]
    }

    print("Retrieval comparison dry run")
    print("----------------------------")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Dimensions: {DEFAULT_EMBEDDING_DIMENSIONS}")
    print(f"Evaluation cutoff: {DEFAULT_RESULT_LIMIT} unique sources")
    print(f"Candidate chunks per backend: {DEFAULT_CANDIDATE_LIMIT}")
    print(f"Evaluation cases: {len(cases)}")
    print(f"Unique relevant sources: {len(unique_sources)}")
    print(f"Estimated query tokens: {estimate.total_tokens}")
    print(
        f"Estimated query embedding cost: "
        f"${estimate.estimated_cost_usd:.8f} USD"
    )
    print()
    print("No API requests or database connections were made.")
    print("Dry run: PASSED")


async def verify_langchain_database_identity() -> None:
    """Verify the isolated experimental database before connecting."""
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

        if identity["database"] != EXPECTED_DATABASE:
            raise RetrievalComparisonError(
                "Unexpected LangChain database. Evaluation cancelled."
            )

        if identity["username"] != EXPECTED_DATABASE_USER:
            raise RetrievalComparisonError(
                "Unexpected LangChain database user. Evaluation cancelled."
            )

        print(f"Verified LangChain database: {identity['database']}")
        print(f"Verified LangChain user: {identity['username']}")

    finally:
        await connection.close()


def run_custom_retrieval(
    *,
    service: RetrievalService,
    query: str,
    embedding: EmbeddingResult,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> list[str]:
    """Retrieve candidate chunks and return their ranked source IDs."""
    results = service.retrieve_with_embedding(
        query_text=query,
        embedding=embedding,
        limit=candidate_limit,
    )

    return [
        source_id_from_url(result.chunk.source_url)
        for result in results
    ]


def run_langchain_retrieval(
    *,
    vector_store: LangChainCityVectorStore,
    embedding: EmbeddingResult,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> list[str]:
    """Retrieve candidate chunks using the shared query vector."""
    documents = vector_store.similarity_search_by_vector(
        embedding.vector,
        k=candidate_limit,
    )

    source_ids = []

    for document in documents:
        source_id = document.metadata.get("source_id")

        if not isinstance(source_id, str) or not source_id.strip():
            raise RetrievalComparisonError(
                "LangChain result has no valid source_id metadata."
            )

        source_ids.append(source_id)

    return source_ids


def print_metrics(
    name: str,
    evaluations: list[RetrievalMetrics],
) -> None:
    """Print the aggregate metrics for one retrieval backend."""
    summary = SourceRetrievalEvaluator.summarize(evaluations)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Queries:       {summary.query_count}")
    print(f"Hit Rate:      {summary.hit_rate:.4f}")
    print(f"Precision@5:   {summary.precision_at_k:.4f}")
    print(f"Recall@5:      {summary.recall_at_k:.4f}")
    print(f"MRR:           {summary.mean_reciprocal_rank:.4f}")


def run_benchmark() -> None:
    """Execute the read-only retrieval comparison."""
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
        raise RetrievalComparisonError(
            f"Missing required configuration: {missing}"
        )

    validate_comparison_configuration()
    cases = load_evaluation_cases()

    print("Verifying isolated LangChain database...")
    asyncio.run(verify_langchain_database_identity())

    database_url = URL.create(
        drivername="postgresql+asyncpg",
        username=os.environ["LANGCHAIN_POSTGRES_USER"],
        password=os.environ["LANGCHAIN_POSTGRES_PASSWORD"],
        host="localhost",
        port=int(os.environ["LANGCHAIN_POSTGRES_PORT"]),
        database=os.environ["LANGCHAIN_POSTGRES_DB"],
    )

    engine = PGEngine.from_connection_string(url=database_url)

    openai_client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        max_retries=0,
    )

    try:
        print("\nConnecting to existing LangChain vector table...")

        vector_store = LangChainCityVectorStore.connect(
            engine=engine,
            embedding_service=DisabledLangChainEmbeddings(),
            table_name=DEFAULT_LANGCHAIN_TABLE,
            k=DEFAULT_CANDIDATE_LIMIT,
        )

        print("Connecting to custom hybrid retrieval...")
        embedding_provider = OpenAIEmbeddingProvider(
            client=openai_client,
            model=DEFAULT_EMBEDDING_MODEL,
            dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
            max_attempts=1,
        )

        custom_service = RetrievalService(
            embedding_provider=embedding_provider,
            candidate_limit=DEFAULT_CANDIDATE_LIMIT,
        )

        queries = [case["query"] for case in cases]

        print(
            f"\nGenerating {len(queries)} shared query embeddings "
            "in one API request..."
        )

        embeddings = embedding_provider.embed(queries)

        if len(embeddings) != len(cases):
            raise RetrievalComparisonError(
                "Query embedding count does not match evaluation cases."
            )

        custom_evaluations = []
        langchain_evaluations = []

        print("\nRunning retrieval comparisons...")

        for case, embedding in zip(cases, embeddings, strict=True):
            if embedding.model != DEFAULT_EMBEDDING_MODEL:
                raise RetrievalComparisonError(
                    "Unexpected query embedding model."
                )

            if embedding.dimensions != DEFAULT_EMBEDDING_DIMENSIONS:
                raise RetrievalComparisonError(
                    "Unexpected query embedding dimensions."
                )

            custom_sources = run_custom_retrieval(
                service=custom_service,
                query=case["query"],
                embedding=embedding,
            )

            langchain_sources = run_langchain_retrieval(
                vector_store=vector_store,
                embedding=embedding,
            )

            custom_metrics = SourceRetrievalEvaluator.evaluate_query(
                retrieved_source_ids=custom_sources,
                relevant_source_ids=case["relevant_source_ids"],
                k=DEFAULT_RESULT_LIMIT,
            )

            langchain_metrics = SourceRetrievalEvaluator.evaluate_query(
                retrieved_source_ids=langchain_sources,
                relevant_source_ids=case["relevant_source_ids"],
                k=DEFAULT_RESULT_LIMIT,
            )

            custom_evaluations.append(custom_metrics)
            langchain_evaluations.append(langchain_metrics)

            print(
                f"{case['id']}: "
                f"Custom R@5={custom_metrics.recall_at_k:.3f}, "
                f"LangChain R@5={langchain_metrics.recall_at_k:.3f}"
            )

        print("\nRETRIEVAL COMPARISON RESULTS")
        print("============================")

        print_metrics("Custom hybrid retrieval", custom_evaluations)
        print_metrics("LangChain vector retrieval", langchain_evaluations)

        print("\nEmbedding usage")
        print("----------------")
        print(f"Model: {DEFAULT_EMBEDDING_MODEL}")
        print(f"Queries embedded: {len(embeddings)}")
        print(
            "Actual reported input tokens: "
            f"{sum(item.token_count for item in embeddings)}"
        )
        print("Embedding requests: 1")

        print("\nComparison completed.")

    finally:
        openai_client.close()
        engine._run_as_sync(engine.close())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare custom and LangChain retrieval."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the live benchmark using one embedding API request.",
    )

    args = parser.parse_args()

    if args.execute:
        run_benchmark()
    else:
        run_dry_run()


if __name__ == "__main__":
    main()
