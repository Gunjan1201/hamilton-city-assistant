import argparse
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
from hamilton_assistant.retrieval.models import RetrievalFilters
from hamilton_assistant.retrieval.retrieval_benchmark import (
    CATEGORY_FILTERS,
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_DATASET_PATH,
    DEFAULT_K,
    BenchmarkCase,
    load_cases,
)
from hamilton_assistant.retrieval.retrieval_service import RetrievalService


@dataclass(frozen=True, slots=True)
class StrategyEvaluation:
    """Evaluation results for one retrieval strategy."""

    evaluations: list[tuple[str, RetrievalMetrics]]
    summary: RetrievalEvaluationSummary


@dataclass(frozen=True, slots=True)
class FourWayBenchmarkComparison:
    """Results for all four retrieval strategies."""

    semantic_only: StrategyEvaluation
    keyword_only: StrategyEvaluation
    hybrid_rrf: StrategyEvaluation
    hybrid_rrf_filtered: StrategyEvaluation


def run_four_way_comparison(
    cases: Sequence[BenchmarkCase],
    retrieval_service: RetrievalService,
    embedding_provider: OpenAIEmbeddingProvider,
    evaluator: RetrievalEvaluator,
    k: int = DEFAULT_K,
) -> FourWayBenchmarkComparison:
    """Compare semantic, keyword, hybrid, and filtered hybrid retrieval.

    One embedding is generated per question and reused by semantic-only,
    hybrid, and filtered hybrid retrieval. Keyword-only does not use embeddings.

    Each repository retrieves up to the configured candidate limit.
    Evaluation uses the top k results.
    """

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if k > retrieval_service.candidate_limit:
        raise ValueError("k cannot exceed the retrieval candidate limit.")

    strategies: dict[str, list[tuple[str, RetrievalMetrics]]] = {
        "semantic_only": [],
        "keyword_only": [],
        "hybrid_rrf": [],
        "hybrid_rrf_filtered": [],
    }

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

        candidate_limit = retrieval_service.candidate_limit
        filters = RetrievalFilters(categories=categories)

        # 1. Semantic-only retrieval.
        semantic_results = retrieval_service.semantic_repository.search(
            query_vector=embedding.vector,
            model=embedding.model,
            limit=candidate_limit,
        )

        # 2. Keyword-only retrieval.
        keyword_results = retrieval_service.keyword_repository.search(
            query_text=case.query,
            limit=candidate_limit,
        )

        # 3. Hybrid retrieval using Reciprocal Rank Fusion.
        hybrid_results = retrieval_service.ranker.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            limit=k,
        )

        # 4. Hybrid retrieval with metadata filtering applied before ranking.
        filtered_semantic_results = retrieval_service.semantic_repository.search(
            query_vector=embedding.vector,
            model=embedding.model,
            limit=candidate_limit,
            filters=filters,
        )

        filtered_keyword_results = retrieval_service.keyword_repository.search(
            query_text=case.query,
            limit=candidate_limit,
            filters=filters,
        )

        filtered_hybrid_results = retrieval_service.ranker.fuse(
            semantic_results=filtered_semantic_results,
            keyword_results=filtered_keyword_results,
            limit=k,
        )

        result_sets = {
            "semantic_only": semantic_results[:k],
            "keyword_only": keyword_results[:k],
            "hybrid_rrf": hybrid_results,
            "hybrid_rrf_filtered": filtered_hybrid_results,
        }

        for strategy_name, results in result_sets.items():
            metrics = evaluator.evaluate_query(
                results=results,
                relevant_chunk_ids=set(case.relevant_chunk_ids),
                k=k,
            )

            strategies[strategy_name].append((case.case_id, metrics))

    evaluated_strategies = {}

    for strategy_name, evaluations in strategies.items():
        summary = evaluator.summarize([metrics for _, metrics in evaluations])

        evaluated_strategies[strategy_name] = StrategyEvaluation(
            evaluations=evaluations,
            summary=summary,
        )

    return FourWayBenchmarkComparison(
        semantic_only=evaluated_strategies["semantic_only"],
        keyword_only=evaluated_strategies["keyword_only"],
        hybrid_rrf=evaluated_strategies["hybrid_rrf"],
        hybrid_rrf_filtered=evaluated_strategies["hybrid_rrf_filtered"],
    )


def print_comparison_report(
    comparison: FourWayBenchmarkComparison,
    k: int,
) -> None:
    """Print a comparable summary of all four strategies."""

    strategies = (
        ("Semantic-only", comparison.semantic_only),
        ("Keyword-only", comparison.keyword_only),
        ("Hybrid RRF", comparison.hybrid_rrf),
        ("Hybrid RRF + metadata filters", comparison.hybrid_rrf_filtered),
    )

    print("\nFour-way retrieval comparison")
    print("=" * 76)
    print(
        f"{'Strategy':<34}"
        f"{'Precision@' + str(k):>12}"
        f"{'Hit Rate':>12}"
        f"{'Recall@' + str(k):>12}"
        f"{'MRR':>8}"
    )
    print("-" * 76)

    for label, result in strategies:
        summary = result.summary

        print(
            f"{label:<34}"
            f"{summary.precision_at_k:>12.3f}"
            f"{summary.hit_rate:>12.3f}"
            f"{summary.recall_at_k:>12.3f}"
            f"{summary.mean_reciprocal_rank:>8.3f}"
        )

    print("\nPer-question results")
    print("-" * 76)

    results_by_strategy = {
        "Semantic": dict(comparison.semantic_only.evaluations),
        "Keyword": dict(comparison.keyword_only.evaluations),
        "Hybrid": dict(comparison.hybrid_rrf.evaluations),
        "Filtered": dict(comparison.hybrid_rrf_filtered.evaluations),
    }

    case_ids = list(results_by_strategy["Semantic"])

    for case_id in case_ids:
        print(f"\n{case_id}")

        for strategy_name, results in results_by_strategy.items():
            metrics = results[case_id]

            print(
                f"  {strategy_name:<10}"
                f"Precision={metrics.precision_at_k:.2f}  "
                f"Hit={metrics.hit_rate:.2f}  "
                f"Recall={metrics.recall_at_k:.2f}  "
                f"MRR={metrics.reciprocal_rank:.2f}  "
                f"Relevant={metrics.retrieved_relevant_count}/"
                f"{metrics.relevant_count}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare four Hamilton City Assistant retrieval strategies."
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
        help="Number of retrieved results evaluated per question.",
    )

    return parser


def main() -> None:
    load_dotenv()

    parser = build_parser()
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be greater than zero.")

    if args.k > DEFAULT_CANDIDATE_LIMIT:
        parser.error(
            f"--k cannot exceed the candidate limit of {DEFAULT_CANDIDATE_LIMIT}."
        )

    if args.max_queries is not None and args.max_queries <= 0:
        parser.error("--max-queries must be greater than zero.")

    if args.execute and args.max_queries is None:
        parser.error("Live execution requires --max-queries.")

    try:
        cases = load_cases(args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.max_queries is not None:
        if args.max_queries > len(cases):
            parser.error(
                f"--max-queries cannot exceed the {len(cases)} available cases."
            )

        selected_cases = cases[: args.max_queries]
    else:
        selected_cases = cases

    missing_filters = [
        case.case_id for case in selected_cases if case.case_id not in CATEGORY_FILTERS
    ]

    if missing_filters:
        parser.error("Missing category filters for: " + ", ".join(missing_filters))

    estimator = EmbeddingCostEstimator(model=DEFAULT_EMBEDDING_MODEL)
    estimate = estimator.estimate([case.query for case in selected_cases])

    print("\nHamilton City Assistant - Four-Way Retrieval Benchmark")
    print("------------------------------------------------------")
    print(f"Questions: {len(selected_cases)}")
    print(f"Embedding model: {estimate.model}")
    print(f"Estimated embedding tokens: {estimate.total_tokens:,}")
    print(f"Estimated embedding cost: ${estimate.estimated_cost_usd} USD")
    print(f"Candidate limit: {DEFAULT_CANDIDATE_LIMIT}")
    print(f"Evaluation cutoff: {args.k}")
    print("Strategies: semantic, keyword, hybrid RRF, filtered hybrid RRF")

    if not args.execute:
        print("\nDRY RUN: No API requests or database queries performed.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    print(
        "\nLive execution will generate one embedding per question and perform "
        "read-only retrieval queries against the Hamilton City database."
    )

    confirmation = input(
        f"Run the four-way comparison for {len(selected_cases)} questions? Type 'yes': "
    )

    if confirmation.strip().lower() != "yes":
        print("Cancelled. No API requests or database queries were made.")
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

    comparison = run_four_way_comparison(
        cases=selected_cases,
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=RetrievalEvaluator(),
        k=args.k,
    )

    print_comparison_report(comparison, args.k)
    print(f"\nEstimated embedding cost: ${estimate.estimated_cost_usd} USD")


if __name__ == "__main__":
    main()
