import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingResult,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_cost import EmbeddingCostEstimator
from hamilton_assistant.retrieval.evaluation import (
    RetrievalEvaluationSummary,
    RetrievalEvaluator,
    RetrievalMetrics,
)
from hamilton_assistant.retrieval.models import HybridRankedChunk, RetrievalFilters
from hamilton_assistant.retrieval.retrieval_service import RetrievalService

DEFAULT_DATASET_PATH = Path("config/evaluation/retrieval_evaluation_cases.json")
DEFAULT_K = 5
DEFAULT_CANDIDATE_LIMIT = 20

CATEGORY_FILTERS = {
    "garbage_collection": ("waste_recycling",),
    "water_billing": ("water_wastewater",),
    "property_taxes": ("property_taxes",),
    "accessible_transit": ("transit",),
    "building_permits": ("construction_permits",),
    "affordable_housing": ("housing", "cityhousing"),
    "pet_adoption": ("animals_pets",),
    "child_care_subsidy": ("early_years",),
    "beach_water_quality": ("parks",),
    "recreation_memberships": ("recreation",),
}


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One question and its manually verified relevant chunk IDs."""

    case_id: str
    query: str
    relevant_chunk_ids: frozenset[int]


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Baseline and metadata-filtered evaluation results."""

    baseline_evaluations: list[tuple[str, RetrievalMetrics]]
    baseline_summary: RetrievalEvaluationSummary
    filtered_evaluations: list[tuple[str, RetrievalMetrics]]
    filtered_summary: RetrievalEvaluationSummary


def print_retrieval_results(
    case: BenchmarkCase,
    results: Sequence[HybridRankedChunk],
) -> None:
    """Print retrieved chunks and indicate ground-truth relevance."""

    relevant_ids = case.relevant_chunk_ids

    print(f"\n{case.case_id}")
    print("-" * len(case.case_id))

    if not results:
        print("No results retrieved.")
        return

    for result in sorted(results, key=lambda item: item.rank):
        chunk = result.chunk
        relevance = (
            "RELEVANT"
            if chunk.chunk_id in relevant_ids
            else "NOT RELEVANT"
        )

        print(
            f"Rank: {result.rank} | "
            f"Chunk ID: {chunk.chunk_id} | "
            f"{relevance}"
        )
        print(f"Title: {chunk.title}")
        print(f"Category: {chunk.category}")
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Source URL: {chunk.source_url}")

def load_cases(path: Path) -> list[BenchmarkCase]:
    """Load and validate benchmark cases from a JSON file."""

    if not path.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(data, list) or not data:
        raise ValueError("Benchmark dataset must contain a non-empty JSON list.")

    cases: list[BenchmarkCase] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise TypeError(f"Benchmark case at index {index} must be an object.")

        case_id = item.get("id")
        query = item.get("query")
        relevant_ids = item.get("relevant_chunk_ids")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Benchmark case at index {index} has an invalid ID.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case ID: {case_id}")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Benchmark case '{case_id}' has an invalid query.")

        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(
                f"Benchmark case '{case_id}' must have relevant chunk IDs."
            )

        if any(
            not isinstance(chunk_id, int) or isinstance(chunk_id, bool) or chunk_id <= 0
            for chunk_id in relevant_ids
        ):
            raise ValueError(f"Benchmark case '{case_id}' has invalid chunk IDs.")

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Benchmark case '{case_id}' contains duplicate chunk IDs."
            )

        cases.append(
            BenchmarkCase(
                case_id=case_id,
                query=query.strip(),
                relevant_chunk_ids=frozenset(relevant_ids),
            )
        )
        seen_ids.add(case_id)

    return cases


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    retrieval_service: RetrievalService,
    evaluator: RetrievalEvaluator,
    k: int = DEFAULT_K,
) -> tuple[list[tuple[str, RetrievalMetrics]], RetrievalEvaluationSummary]:
    """Run the original unfiltered retrieval benchmark."""

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    evaluations: list[tuple[str, RetrievalMetrics]] = []

    for case in cases:
        results = retrieval_service.retrieve(
            query_text=case.query,
            limit=k,
        )

        metrics = evaluator.evaluate_query(
            results=results,
            relevant_chunk_ids=set(case.relevant_chunk_ids),
            k=k,
        )

        evaluations.append((case.case_id, metrics))

    summary = evaluator.summarize([metrics for _, metrics in evaluations])

    return evaluations, summary


def run_comparison(
    cases: Sequence[BenchmarkCase],
    retrieval_service: RetrievalService,
    embedding_provider: OpenAIEmbeddingProvider,
    evaluator: RetrievalEvaluator,
    k: int = DEFAULT_K,
    show_results: bool = False,
) -> BenchmarkComparison:
    """Compare unfiltered and category-filtered retrieval using shared embeddings."""

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    baseline_evaluations: list[tuple[str, RetrievalMetrics]] = []
    filtered_evaluations: list[tuple[str, RetrievalMetrics]] = []

    for case in cases:
        categories = CATEGORY_FILTERS.get(case.case_id)

        if categories is None:
            raise ValueError(
                f"No metadata category filter configured for '{case.case_id}'."
            )

        embeddings = embedding_provider.embed([case.query])

        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Embedding provider must return exactly one embedding.")

        embedding = embeddings[0]

        if not isinstance(embedding, EmbeddingResult):
            raise TypeError("Embedding provider must return an EmbeddingResult.")

        baseline_results = retrieval_service.retrieve_with_embedding(
            query_text=case.query,
            embedding=embedding,
            limit=k,
        )

        filtered_results = retrieval_service.retrieve_with_embedding(
            query_text=case.query,
            embedding=embedding,
            limit=k,
            filters=RetrievalFilters(categories=categories),
        )

        if show_results:
            print("\nBASELINE RESULTS")
            print_retrieval_results(case, baseline_results)

            print("\nMETADATA-FILTERED RESULTS")
            print_retrieval_results(case, filtered_results)

        baseline_metrics = evaluator.evaluate_query(
            results=baseline_results,
            relevant_chunk_ids=set(case.relevant_chunk_ids),
            k=k,
        )

        filtered_metrics = evaluator.evaluate_query(
            results=filtered_results,
            relevant_chunk_ids=set(case.relevant_chunk_ids),
            k=k,
        )

        baseline_evaluations.append((case.case_id, baseline_metrics))
        filtered_evaluations.append((case.case_id, filtered_metrics))

    baseline_summary = evaluator.summarize(
        [metrics for _, metrics in baseline_evaluations]
    )
    filtered_summary = evaluator.summarize(
        [metrics for _, metrics in filtered_evaluations]
    )

    return BenchmarkComparison(
        baseline_evaluations=baseline_evaluations,
        baseline_summary=baseline_summary,
        filtered_evaluations=filtered_evaluations,
        filtered_summary=filtered_summary,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Hamilton City Assistant hybrid retrieval."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run live retrieval using the embedding API. Default is dry-run.",
    )

    parser.add_argument(
        "--max-queries",
        type=int,
        help="Maximum benchmark questions to execute.",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the benchmark JSON dataset.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="Number of retrieved results evaluated per query. Default: 5.",
    )

    parser.add_argument(
        "--compare-filters",
        action="store_true",
        help="Compare unfiltered and category-filtered retrieval.",
    )

    parser.add_argument(
        "--show-results",
        action="store_true",
        help="Display retrieved chunks and their ground-truth relevance.",
    )

    return parser


def main() -> None:
    load_dotenv()

    parser = build_parser()
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be greater than zero.")

    if args.max_queries is not None and args.max_queries <= 0:
        parser.error("--max-queries must be greater than zero.")

    if args.execute and args.max_queries is None:
        parser.error("Live execution requires --max-queries.")

    if args.compare_filters and not args.execute:
        parser.error("--compare-filters requires --execute.")

    try:
        cases = load_cases(args.dataset)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    if args.max_queries is not None:
        if args.max_queries > len(cases):
            parser.error(
                f"--max-queries cannot exceed the {len(cases)} available cases."
            )
        selected_cases = cases[: args.max_queries]
    else:
        selected_cases = cases

    if args.compare_filters:
        missing_filters = [
            case.case_id
            for case in selected_cases
            if case.case_id not in CATEGORY_FILTERS
        ]
        if missing_filters:
            parser.error("Missing category filters for: " + ", ".join(missing_filters))

    estimator = EmbeddingCostEstimator(model=DEFAULT_EMBEDDING_MODEL)
    estimate = estimator.estimate([case.query for case in selected_cases])

    print("\nHamilton City Assistant - Retrieval Evaluation")
    print("----------------------------------------------")
    print(f"Model: {estimate.model}")
    print(f"Benchmark questions: {len(selected_cases)}")
    print(f"Tokens estimated: {estimate.total_tokens:,}")
    print(f"Estimated embedding cost: ${estimate.estimated_cost_usd} USD")
    print(f"Retrieval results evaluated per question: {args.k}")
    print(f"Candidate limit: {DEFAULT_CANDIDATE_LIMIT}")

    if args.compare_filters:
        print("Evaluation mode: baseline vs metadata-filtered")
    else:
        print("Evaluation mode: baseline only")

    if not args.execute:
        print("\nDRY RUN: No API requests or retrieval queries performed.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    print(
        "\nLive execution will send the benchmark questions to the "
        "OpenAI Embeddings API and perform read-only database retrieval."
    )

    confirmation = input(f"Evaluate {len(selected_cases)} questions? Type 'yes': ")

    if confirmation.strip().lower() != "yes":
        print("Cancelled. No API requests or retrieval queries were made.")
        return

    client = OpenAI(timeout=30.0)

    provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=1536,
    )

    retrieval_service = RetrievalService(
        embedding_provider=provider,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
    )

    evaluator = RetrievalEvaluator()

    if args.compare_filters:
        comparison = run_comparison(
            cases=selected_cases,
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=evaluator,
            k=args.k,
            show_results=args.show_results,
        )

        print("\nIndividual query comparison")
        print("---------------------------")

        baseline_by_id = dict(comparison.baseline_evaluations)
        filtered_by_id = dict(comparison.filtered_evaluations)

        for case in selected_cases:
            baseline = baseline_by_id[case.case_id]
            filtered = filtered_by_id[case.case_id]

            print(
                f"{case.case_id}: "
                f"Hit {baseline.hit_rate:.2f} -> {filtered.hit_rate:.2f}, "
                f"Recall@{args.k} {baseline.recall_at_k:.2f} "
                f"-> {filtered.recall_at_k:.2f}, "
                f"MRR {baseline.reciprocal_rank:.2f} "
                f"-> {filtered.reciprocal_rank:.2f}"
            )

        print("\nBenchmark comparison")
        print("--------------------")

        for label, summary in (
            ("Baseline", comparison.baseline_summary),
            ("Metadata-filtered", comparison.filtered_summary),
        ):
            print(f"\n{label}")
            print(f"Hit Rate: {summary.hit_rate:.3f}")
            print(f"Recall@{args.k}: {summary.recall_at_k:.3f}")
            print(f"Mean Reciprocal Rank: {summary.mean_reciprocal_rank:.3f}")

        print("\nChange after metadata filtering")
        print("--------------------------------")
        print(
            f"Hit Rate: "
            f"{comparison.filtered_summary.hit_rate - comparison.baseline_summary.hit_rate:+.3f}"
        )
        print(
            f"Recall@{args.k}: "
            f"{comparison.filtered_summary.recall_at_k - comparison.baseline_summary.recall_at_k:+.3f}"
        )
        print(
            f"MRR: "
            f"{comparison.filtered_summary.mean_reciprocal_rank - comparison.baseline_summary.mean_reciprocal_rank:+.3f}"
        )

    else:
        evaluations, summary = run_benchmark(
            cases=selected_cases,
            retrieval_service=retrieval_service,
            evaluator=evaluator,
            k=args.k,
        )

        print("\nIndividual query results")
        print("------------------------")

        for case_id, metrics in evaluations:
            print(
                f"{case_id}: "
                f"Hit={metrics.hit_rate:.2f}, "
                f"Recall@{args.k}={metrics.recall_at_k:.2f}, "
                f"RR={metrics.reciprocal_rank:.2f}, "
                f"Relevant={metrics.retrieved_relevant_count}/"
                f"{metrics.relevant_count}"
            )

        print("\nBenchmark summary")
        print("-----------------")
        print(f"Queries evaluated: {summary.query_count}")
        print(f"Hit Rate: {summary.hit_rate:.3f}")
        print(f"Recall@{args.k}: {summary.recall_at_k:.3f}")
        print(f"Mean Reciprocal Rank: {summary.mean_reciprocal_rank:.3f}")

    print(f"\nEstimated embedding cost: ${estimate.estimated_cost_usd} USD")


if __name__ == "__main__":
    main()
