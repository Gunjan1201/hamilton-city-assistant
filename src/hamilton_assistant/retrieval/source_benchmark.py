import argparse
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost import EmbeddingCostEstimator
from hamilton_assistant.retrieval.retrieval_service import RetrievalService
from hamilton_assistant.retrieval.source_evaluation import SourceRetrievalEvaluator

DEFAULT_DATASET_PATH = Path("config/evaluation/retrieval_evaluation_cases.json")
DEFAULT_OUTPUT_DIR = Path("artifacts/evaluation")
DEFAULT_CANDIDATE_LIMIT = 20
DEFAULT_K = 5


@dataclass(frozen=True, slots=True)
class SourceBenchmarkCase:
    """One benchmark question and its relevant source document IDs."""

    case_id: str
    query: str
    relevant_source_document_ids: frozenset[int]


@dataclass(frozen=True, slots=True)
class SourceBenchmarkResult:
    """Ranked retrieval results and metrics for one benchmark question."""

    case_id: str
    query: str
    relevant_source_document_ids: list[int]
    ranked_source_document_ids: list[int]
    hit_rate_at_5: float
    precision_at_5: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    recall_at_20: float
    latency_ms: float
    unique_sources_returned: int
    ranked_sources: list[dict[str, Any]]
    ranked_chunks: list[dict[str, Any]]


def load_source_cases(path: Path) -> list[SourceBenchmarkCase]:
    """Load and validate source-document benchmark cases."""

    if not path.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(data, list) or not data:
        raise ValueError("Benchmark dataset must contain a non-empty JSON list.")

    cases: list[SourceBenchmarkCase] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise TypeError(f"Benchmark case at index {index} must be an object.")

        case_id = item.get("id")
        query = item.get("query")
        relevant_ids = item.get("relevant_source_document_ids")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Benchmark case at index {index} has an invalid ID.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case ID: {case_id}")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Benchmark case '{case_id}' has an invalid query.")

        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(
                f"Benchmark case '{case_id}' must have relevant source document IDs."
            )

        if any(
            not isinstance(source_id, int)
            or isinstance(source_id, bool)
            or source_id <= 0
            for source_id in relevant_ids
        ):
            raise ValueError(
                f"Benchmark case '{case_id}' has invalid source document IDs."
            )

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Benchmark case '{case_id}' contains duplicate source document IDs."
            )

        cases.append(
            SourceBenchmarkCase(
                case_id=case_id,
                query=query.strip(),
                relevant_source_document_ids=frozenset(relevant_ids),
            )
        )
        seen_ids.add(case_id)

    return cases


def _dcg(relevant: set[int], ranked: list[int], k: int) -> float:
    """Calculate binary discounted cumulative gain."""

    return sum(
        1.0 / math.log2(rank + 1)
        for rank, source_id in enumerate(ranked[:k], start=1)
        if source_id in relevant
    )


def calculate_ndcg_at_k(
    ranked_source_ids: list[int],
    relevant_source_ids: set[int],
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain."""

    if not relevant_source_ids:
        return 0.0

    actual_dcg = _dcg(relevant_source_ids, ranked_source_ids, k)
    ideal_count = min(len(relevant_source_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    return actual_dcg / ideal_dcg if ideal_dcg else 0.0


def run_source_benchmark(
    cases: list[SourceBenchmarkCase],
    retrieval_service: RetrievalService,
) -> list[SourceBenchmarkResult]:
    """Evaluate hybrid retrieval using unique source document IDs."""

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if retrieval_service.candidate_limit < 20:
        raise ValueError(
            "The retrieval candidate limit must be at least 20 for this benchmark."
        )

    results: list[SourceBenchmarkResult] = []

    for case in cases:
        started_at = time.perf_counter()

        retrieved_chunks = retrieval_service.retrieve(
            query_text=case.query,
            limit=20,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000

        # Preserve the first-ranked chunk for each source document.
        ranked_sources: list[dict[str, Any]] = []
        seen_source_ids: set[int] = set()

        for result in retrieved_chunks:
            chunk = result.chunk
            source_id = chunk.source_document_id

            if source_id in seen_source_ids:
                continue

            seen_source_ids.add(source_id)
            ranked_sources.append(
                {
                    "rank": len(ranked_sources) + 1,
                    "source_document_id": source_id,
                    "title": chunk.title,
                    "source_url": chunk.source_url,
                    "category": chunk.category,
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "fused_score": result.score,
                }
            )

        ranked_source_ids = [item["source_document_id"] for item in ranked_sources]
        relevant_ids = set(case.relevant_source_document_ids)

        metrics_at_5 = SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=[str(source_id) for source_id in ranked_source_ids],
            relevant_source_ids={str(source_id) for source_id in relevant_ids},
            k=5,
        )

        metrics_at_20 = SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=[str(source_id) for source_id in ranked_source_ids],
            relevant_source_ids={str(source_id) for source_id in relevant_ids},
            k=20,
        )

        ranked_chunks = [
            {
                "rank": rank,
                "chunk_id": result.chunk.chunk_id,
                "source_document_id": result.chunk.source_document_id,
                "chunk_index": result.chunk.chunk_index,
                "title": result.chunk.title,
                "source_url": result.chunk.source_url,
                "fused_score": result.score,
                "semantic_rank": result.semantic_rank,
                "keyword_rank": result.keyword_rank,
                "semantic_score": result.semantic_score,
                "keyword_score": result.keyword_score,
            }
            for rank, result in enumerate(retrieved_chunks, start=1)
        ]

        results.append(
            SourceBenchmarkResult(
                case_id=case.case_id,
                query=case.query,
                relevant_source_document_ids=sorted(relevant_ids),
                ranked_source_document_ids=ranked_source_ids,
                hit_rate_at_5=metrics_at_5.hit_rate,
                precision_at_5=metrics_at_5.precision_at_k,
                recall_at_5=metrics_at_5.recall_at_k,
                mrr_at_5=metrics_at_5.reciprocal_rank,
                ndcg_at_5=calculate_ndcg_at_k(
                    ranked_source_ids,
                    relevant_ids,
                    5,
                ),
                recall_at_20=metrics_at_20.recall_at_k,
                latency_ms=latency_ms,
                unique_sources_returned=len(ranked_source_ids),
                ranked_sources=ranked_sources,
                ranked_chunks=ranked_chunks,
            )
        )

    return results


def summarize_results(
    results: list[SourceBenchmarkResult],
) -> dict[str, float | int]:
    """Calculate aggregate benchmark metrics."""

    if not results:
        raise ValueError("Cannot summarize an empty benchmark.")

    def average(attribute: str) -> float:
        return statistics.mean(float(getattr(result, attribute)) for result in results)

    latencies = [result.latency_ms for result in results]

    return {
        "query_count": len(results),
        "hit_rate_at_5": average("hit_rate_at_5"),
        "precision_at_5": average("precision_at_5"),
        "recall_at_5": average("recall_at_5"),
        "mrr_at_5": average("mrr_at_5"),
        "ndcg_at_5": average("ndcg_at_5"),
        "recall_at_20": average("recall_at_20"),
        "average_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "average_unique_sources_returned": average("unique_sources_returned"),
    }


def save_benchmark(
    results: list[SourceBenchmarkResult],
    output_path: Path,
    model: str,
    dimensions: int,
    candidate_limit: int,
) -> None:
    """Save raw rankings and aggregate metrics as a JSON artifact."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "benchmark_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "retrieval_configuration": {
            "strategy": "hybrid_semantic_keyword_rrf",
            "embedding_model": model,
            "embedding_dimensions": dimensions,
            "candidate_limit": candidate_limit,
            "unique_source_metrics": True,
        },
        "summary": summarize_results(results),
        "results": [asdict(result) for result in results],
    }

    output_path.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Hamilton City Assistant retrieval by source document."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run live embeddings and read-only database retrieval.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Source-document benchmark dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON benchmark artifact.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        help="Optional limit for a smaller test run.",
    )
    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()

    if not args.execute:
        parser.error("Pass --execute to run the live benchmark.")

    try:
        cases = load_source_cases(args.dataset)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        parser.error(str(error))

    if args.max_queries is not None:
        if args.max_queries <= 0 or args.max_queries > len(cases):
            parser.error(f"--max-queries must be between 1 and {len(cases)}.")
        cases = cases[: args.max_queries]

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    estimate = EmbeddingCostEstimator(model=DEFAULT_EMBEDDING_MODEL).estimate(
        [case.query for case in cases]
    )

    print("\nHamilton City Assistant - Source Retrieval Benchmark")
    print("----------------------------------------------------")
    print(f"Questions: {len(cases)}")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Dimensions: {DEFAULT_EMBEDDING_DIMENSIONS}")
    print(f"Candidate limit: {DEFAULT_CANDIDATE_LIMIT}")
    print("Scoring: unique source documents")
    print(f"Estimated embedding tokens: {estimate.total_tokens:,}")
    print(f"Estimated embedding cost: ${estimate.estimated_cost_usd} USD")
    print("\nThis run performs embedding API requests and database retrieval.")
    print("It does not modify documents, chunks, or embeddings.")

    confirmation = input(
        f"\nRun the benchmark for {len(cases)} questions? Type 'yes': "
    )
    if confirmation.strip().lower() != "yes":
        print("Cancelled. No benchmark was run.")
        return

    client = OpenAI(timeout=30.0)
    provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
    )
    retrieval_service = RetrievalService(
        embedding_provider=provider,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
    )

    results = run_source_benchmark(cases, retrieval_service)
    summary = summarize_results(results)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output or (
        DEFAULT_OUTPUT_DIR / f"source_retrieval_baseline_{timestamp}.json"
    )

    save_benchmark(
        results=results,
        output_path=output_path,
        model=provider.model,
        dimensions=provider.dimensions,
        candidate_limit=retrieval_service.candidate_limit,
    )

    print("\nBenchmark results")
    print("-----------------")
    print(f"Questions: {summary['query_count']}")
    print(f"Hit Rate@5: {summary['hit_rate_at_5']:.3f}")
    print(f"Precision@5: {summary['precision_at_5']:.3f}")
    print(f"Recall@5: {summary['recall_at_5']:.3f}")
    print(f"Recall@20: {summary['recall_at_20']:.3f}")
    print(f"MRR@5: {summary['mrr_at_5']:.3f}")
    print(f"nDCG@5: {summary['ndcg_at_5']:.3f}")
    print(f"Average latency: {summary['average_latency_ms']:.1f} ms")
    print(f"Median latency: {summary['median_latency_ms']:.1f} ms")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
