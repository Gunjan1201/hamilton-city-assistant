import argparse
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost import EmbeddingCostEstimator
from hamilton_assistant.retrieval.hierarchical_retrieval_service import (
    HierarchicalRetrievalService,
)
from hamilton_assistant.retrieval.source_benchmark import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_DATASET_PATH,
    DEFAULT_OUTPUT_DIR,
    calculate_ndcg_at_k,
    load_source_cases,
)
from hamilton_assistant.retrieval.source_evaluation import SourceRetrievalEvaluator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATABASE_PORT = 5433
LOCAL_DATABASE_NAME = "hamilton_assistant"

BASELINE_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "evaluation"
    / "source_retrieval_baseline_20261221T222751Z.json"
)


def get_local_database_url() -> str:
    """Require a connection to the isolated local development database."""

    database_url = os.getenv("LOCAL_TEST_DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "LOCAL_TEST_DATABASE_URL is required. "
            "Set it to the local Docker database connection."
        )

    parsed = urlsplit(database_url)

    if (
        parsed.hostname not in {"localhost", "127.0.0.1"}
        or parsed.port != LOCAL_DATABASE_PORT
        or parsed.path.lstrip("/") != LOCAL_DATABASE_NAME
    ):
        raise RuntimeError(
            "Refusing database connection. Expected localhost:5433/hamilton_assistant."
        )

    return database_url


def local_connection(tenant_id: str = "hamilton-city") -> psycopg.Connection:
    """Open a local-only database connection."""

    del tenant_id
    return psycopg.connect(
        get_local_database_url(),
        sslmode="disable",
    )


def configure_local_repositories() -> None:
    """Force all hierarchical repositories to use the local database."""

    import hamilton_assistant.retrieval.hierarchical_keyword_repository as keyword
    import hamilton_assistant.retrieval.hierarchical_parent_repository as parent
    import hamilton_assistant.retrieval.hierarchical_semantic_repository as semantic

    keyword.get_connection = local_connection
    parent.get_connection = local_connection
    semantic.get_connection = local_connection


def build_source_id_mapping(
    relevant_ids: set[int],
    baseline_path: Path = BASELINE_PATH,
) -> dict[int, dict[str, Any]]:
    """Map original benchmark IDs to active local IDs using canonical URLs."""

    if not baseline_path.is_file():
        raise RuntimeError(f"Baseline artifact was not found: {baseline_path}")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    original_sources: dict[int, dict[str, str]] = {}

    for result in baseline.get("results", []):
        for source in result.get("ranked_sources", []):
            original_id = source["source_document_id"]
            source_info = {
                "title": source["title"],
                "source_url": source["source_url"],
            }

            existing = original_sources.get(original_id)

            if existing is not None and existing != source_info:
                raise RuntimeError(
                    "Conflicting baseline source information for "
                    f"original document ID {original_id}."
                )

            original_sources[original_id] = source_info

    missing_original_ids = relevant_ids - original_sources.keys()

    if missing_original_ids:
        raise RuntimeError(
            "The baseline artifact does not contain ranked source details "
            "for these relevance IDs: "
            f"{sorted(missing_original_ids)}"
        )

    required_urls = {
        original_sources[original_id]["source_url"] for original_id in relevant_ids
    }

    with local_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id, source_url
            FROM source_documents
            WHERE is_active = TRUE
              AND source_url = ANY(%s)
            """,
            (sorted(required_urls),),
        )
        local_rows = cursor.fetchall()

    local_by_url: dict[str, list[int]] = {}

    for local_id, source_url in local_rows:
        local_by_url.setdefault(source_url, []).append(local_id)

    mapping: dict[int, dict[str, Any]] = {}

    for original_id in sorted(relevant_ids):
        source_info = original_sources[original_id]
        source_url = source_info["source_url"]
        matching_local_ids = local_by_url.get(source_url, [])

        if len(matching_local_ids) != 1:
            raise RuntimeError(
                f"Expected exactly one active local document for "
                f"original ID {original_id} ({source_url}), "
                f"but found {len(matching_local_ids)}."
            )

        mapping[original_id] = {
            "original_source_document_id": original_id,
            "local_source_document_id": matching_local_ids[0],
            "title": source_info["title"],
            "source_url": source_url,
        }

    return mapping


def run_hierarchical_benchmark(
    cases: list[Any],
    retrieval_service: HierarchicalRetrievalService,
    source_id_mapping: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate hierarchical retrieval using unique source documents."""

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if retrieval_service.candidate_limit < 20:
        raise ValueError("The retrieval candidate limit must be at least 20.")

    results: list[dict[str, Any]] = []

    for case in cases:
        started_at = time.perf_counter()

        retrieved_sections = retrieval_service.retrieve(
            query_text=case.query,
            limit=20,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000

        ranked_sources: list[dict[str, Any]] = []
        seen_source_ids: set[int] = set()

        for result in retrieved_sections:
            parent = result.parent
            source_id = parent.source_document_id

            if source_id in seen_source_ids:
                continue

            seen_source_ids.add(source_id)

            ranked_sources.append(
                {
                    "rank": len(ranked_sources) + 1,
                    "source_document_id": source_id,
                    "title": parent.title,
                    "source_url": parent.source_url,
                    "category": parent.category,
                    "parent_section_id": parent.parent_section_id,
                    "section_index": parent.section_index,
                    "heading": parent.heading,
                    "heading_path": list(parent.heading_path),
                    "matching_child_chunk_id": (result.matching_child.child_chunk_id),
                    "fused_score": result.score,
                }
            )

        ranked_source_ids = [item["source_document_id"] for item in ranked_sources]

        original_relevant_ids = set(case.relevant_source_document_ids)

        missing_mapping_ids = original_relevant_ids - source_id_mapping.keys()

        if missing_mapping_ids:
            raise RuntimeError(
                "Missing local ID mappings for benchmark case "
                f"{case.case_id}: {sorted(missing_mapping_ids)}"
            )

        local_relevant_ids = {
            source_id_mapping[original_id]["local_source_document_id"]
            for original_id in original_relevant_ids
        }

        metrics_at_5 = SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=[str(source_id) for source_id in ranked_source_ids],
            relevant_source_ids={str(source_id) for source_id in local_relevant_ids},
            k=5,
        )

        metrics_at_20 = SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=[str(source_id) for source_id in ranked_source_ids],
            relevant_source_ids={str(source_id) for source_id in local_relevant_ids},
            k=20,
        )

        ranked_sections = [
            {
                "rank": rank,
                "parent_section_id": result.parent.parent_section_id,
                "source_document_id": result.parent.source_document_id,
                "section_index": result.parent.section_index,
                "heading": result.parent.heading,
                "heading_path": list(result.parent.heading_path),
                "matching_child_chunk_id": (result.matching_child.child_chunk_id),
                "child_index": result.matching_child.child_index,
                "fused_score": result.score,
                "semantic_rank": result.semantic_rank,
                "keyword_rank": result.keyword_rank,
                "semantic_score": result.semantic_score,
                "keyword_score": result.keyword_score,
            }
            for rank, result in enumerate(retrieved_sections, start=1)
        ]

        results.append(
            {
                "case_id": case.case_id,
                "query": case.query,
                "relevant_source_document_ids": sorted(original_relevant_ids),
                "local_relevant_source_document_ids": sorted(local_relevant_ids),
                "ranked_source_document_ids": ranked_source_ids,
                "hit_rate_at_5": metrics_at_5.hit_rate,
                "precision_at_5": metrics_at_5.precision_at_k,
                "recall_at_5": metrics_at_5.recall_at_k,
                "mrr_at_5": metrics_at_5.reciprocal_rank,
                "ndcg_at_5": calculate_ndcg_at_k(
                    ranked_source_ids,
                    local_relevant_ids,
                    5,
                ),
                "recall_at_20": metrics_at_20.recall_at_k,
                "latency_ms": latency_ms,
                "unique_sources_returned": len(ranked_source_ids),
                "ranked_sources": ranked_sources,
                "ranked_sections": ranked_sections,
            }
        )

    return results


def summarize_results(
    results: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Calculate aggregate hierarchical retrieval metrics."""

    if not results:
        raise ValueError("Cannot summarize an empty benchmark.")

    latencies = [result["latency_ms"] for result in results]

    metric_names = (
        "hit_rate_at_5",
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5",
        "recall_at_20",
        "unique_sources_returned",
    )

    summary: dict[str, float | int] = {
        "query_count": len(results),
    }

    for name in metric_names:
        summary[f"average_{name}"] = statistics.mean(
            float(result[name]) for result in results
        )

    summary["average_latency_ms"] = statistics.mean(latencies)
    summary["median_latency_ms"] = statistics.median(latencies)

    return summary


def save_results(
    results: list[dict[str, Any]],
    output_path: Path,
    model: str,
    dimensions: int,
    candidate_limit: int,
    source_id_mapping: dict[int, dict[str, Any]],
) -> None:
    """Save hierarchical benchmark results without touching the baseline."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "benchmark_version": 2,
        "retrieval_strategy": "hierarchical_child_search_parent_expansion",
        "created_at": datetime.now(UTC).isoformat(),
        "database": "local_docker_only",
        "relevance_mapping": {
            "method": "original_source_url_to_local_source_document_id",
            "baseline_artifact": str(BASELINE_PATH.relative_to(PROJECT_ROOT)),
            "entries": [
                source_id_mapping[original_id]
                for original_id in sorted(source_id_mapping)
            ],
        },
        "retrieval_configuration": {
            "embedding_model": model,
            "embedding_dimensions": dimensions,
            "candidate_limit": candidate_limit,
            "unique_source_metrics": True,
        },
        "summary": summarize_results(results),
        "results": results,
    }

    output_path.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark hierarchical Hamilton City retrieval."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run embedding API requests and local read-only retrieval.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        help="Optional limit for a smaller test run.",
    )
    return parser


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = build_parser()
    args = parser.parse_args()

    if not args.execute:
        parser.error("Pass --execute to run the benchmark.")

    try:
        cases = load_source_cases(args.dataset)

        if args.max_queries is not None:
            if args.max_queries <= 0 or args.max_queries > len(cases):
                parser.error(f"--max-queries must be between 1 and {len(cases)}.")
            cases = cases[: args.max_queries]

        database_url = get_local_database_url()
        parsed = urlsplit(database_url)

        relevant_ids = {
            source_id
            for case in cases
            for source_id in case.relevant_source_document_ids
        }

        source_id_mapping = build_source_id_mapping(relevant_ids)

    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
        parser.error(str(error))

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    estimate = EmbeddingCostEstimator(model=DEFAULT_EMBEDDING_MODEL).estimate(
        [case.query for case in cases]
    )

    print("\nHamilton City Assistant - Hierarchical Retrieval Benchmark")
    print("----------------------------------------------------------")
    print(f"Questions: {len(cases)}")
    print(f"Database: {parsed.hostname}:{parsed.port}/{LOCAL_DATABASE_NAME}")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Dimensions: {DEFAULT_EMBEDDING_DIMENSIONS}")
    print(f"Candidate limit: {DEFAULT_CANDIDATE_LIMIT}")
    print("Scoring: unique source documents")
    print(f"Verified source ID mappings: {len(source_id_mapping)}")
    print(f"Estimated embedding tokens: {estimate.total_tokens:,}")
    print(f"Estimated embedding cost: ${estimate.estimated_cost_usd} USD")
    print("\nDatabase access is local and read-only.")
    print("No documents, chunks, or embeddings will be modified.")

    confirmation = input(
        f"\nRun the hierarchical benchmark for {len(cases)} questions? Type 'yes': "
    )

    if confirmation.strip().lower() != "yes":
        print("Cancelled. No benchmark was run.")
        return

    configure_local_repositories()

    client = OpenAI(timeout=30.0)
    provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
    )

    retrieval_service = HierarchicalRetrievalService(
        embedding_provider=provider,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
    )

    results = run_hierarchical_benchmark(
        cases,
        retrieval_service,
        source_id_mapping,
    )
    summary = summarize_results(results)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output or (
        DEFAULT_OUTPUT_DIR / f"source_retrieval_hierarchical_{timestamp}.json"
    )

    save_results(
        results=results,
        output_path=output_path,
        model=provider.model,
        dimensions=provider.dimensions,
        candidate_limit=retrieval_service.candidate_limit,
        source_id_mapping=source_id_mapping,
    )

    print("\nHierarchical benchmark results")
    print("------------------------------")
    print(f"Questions: {summary['query_count']}")
    print(f"Hit Rate@5: {summary['average_hit_rate_at_5']:.3f}")
    print(f"Precision@5: {summary['average_precision_at_5']:.3f}")
    print(f"Recall@5: {summary['average_recall_at_5']:.3f}")
    print(f"Recall@20: {summary['average_recall_at_20']:.3f}")
    print(f"MRR@5: {summary['average_mrr_at_5']:.3f}")
    print(f"nDCG@5: {summary['average_ndcg_at_5']:.3f}")
    print(f"Average latency: {summary['average_latency_ms']:.1f} ms")
    print(f"Median latency: {summary['median_latency_ms']:.1f} ms")
    print(f"Average unique sources: {summary['average_unique_sources_returned']:.2f}")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
