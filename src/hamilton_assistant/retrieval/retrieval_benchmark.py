import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import atexit
import sys

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.query_preprocessing import (
    QueryPreprocessor,
)

from hamilton_assistant.api.answer_generation import (
    format_retrieved_evidence_with_ids,
)
from hamilton_assistant.context_pipeline import ContextPipeline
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
from hamilton_assistant.retrieval.retrieval_service import RetrievalService

DEFAULT_DATASET_PATH = Path("config/evaluation/retrieval_evaluation_cases.json")
DEFAULT_K = 5
DEFAULT_CANDIDATE_LIMIT = 20

class TeeOutput:
    """Write output to both the terminal and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message: str) -> int:
        for stream in self.streams:
            stream.write(message)
            stream.flush()
        return len(message)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(stream.isatty() for stream in self.streams)


def enable_output_file(path: Path) -> None:
    """Duplicate terminal output into a UTF-8 log file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    log_file = path.open("w", encoding="utf-8", buffering=1)

    sys.stdout = TeeOutput(sys.stdout, log_file)
    sys.stderr = TeeOutput(sys.stderr, log_file)

    atexit.register(log_file.close)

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


@dataclass(frozen=True, slots=True)
class BenchmarkTrace:
    """Retrieval stages and exact context assembly for one benchmark query."""

    case_id: str
    query: str
    metrics: RetrievalMetrics
    semantic_chunk_ids: list[int]
    keyword_chunk_ids: list[int]
    fused_chunk_ids: list[int]
    selected_chunk_ids: list[int]
    included_chunk_ids: list[int]
    dropped_chunk_ids: list[int]
    estimated_input_tokens: int
    reranking_status: str
    reranking_model: str | None
    reranking_latency_ms: int
    reranking_tokens: int
    preprocessing_status: str = "disabled"
    rewritten_query: str | None = None
    preprocessing_latency_ms: float | None = None
    preprocessing_input_tokens: int | None = None
    preprocessing_output_tokens: int | None = None
    preprocessing_cost_usd: float | None = None
    preprocessing_error: str | None = None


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


def run_traced_benchmark(
    cases: Sequence[BenchmarkCase],
    retrieval_service: RetrievalService,
    evaluator: RetrievalEvaluator,
    context_pipeline: ContextPipeline,
    k: int = DEFAULT_K,
    query_preprocessor: QueryPreprocessor | None = None,
) -> tuple[list[BenchmarkTrace], RetrievalEvaluationSummary]:
    """Evaluate retrieval and trace evidence and optional query preprocessing."""

    if not cases:
        raise ValueError("At least one benchmark case is required.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    traces: list[BenchmarkTrace] = []

    for case in cases:
        retrieval_query = case.query
        preprocessing_status = (
            "disabled" if query_preprocessor is None else "pending"
        )
        rewritten_query = None
        preprocessing_latency_ms = None
        preprocessing_input_tokens = None
        preprocessing_output_tokens = None
        preprocessing_cost_usd = None
        preprocessing_error = None

        if query_preprocessor is not None:
            try:
                preprocessing_run = query_preprocessor.preprocess_with_metrics(
                    case.query
                )

                if preprocessing_run is None:
                    preprocessing_status = "skipped"
                else:
                    preprocessing_status = "success"
                    rewritten_query = (
                        preprocessing_run.result.rewritten_query.strip()
                    )

                    if rewritten_query:
                        retrieval_query = rewritten_query

                    preprocessing_latency_ms = preprocessing_run.latency_ms
                    preprocessing_input_tokens = (
                        preprocessing_run.input_tokens
                    )
                    preprocessing_output_tokens = (
                        preprocessing_run.output_tokens
                    )

                    if preprocessing_run.estimated_cost_usd is not None:
                        preprocessing_cost_usd = float(
                            preprocessing_run.estimated_cost_usd
                        )

            except Exception as error:
                preprocessing_status = "failed"
                preprocessing_error = (
                    f"{type(error).__name__}: {error}"
                )
                print(
                    f"WARNING: Query preprocessing failed for "
                    f"'{case.case_id}'. Using original query. "
                    f"{preprocessing_error}"
                )

        outcome = retrieval_service.retrieve_detailed(
            query_text=retrieval_query,
            limit=k,
        )

        selected_results = outcome.selected_results or outcome.fused_results[:k]

        metrics = evaluator.evaluate_query(
            results=selected_results,
            relevant_chunk_ids=set(case.relevant_chunk_ids),
            k=k,
        )

        evidence, _, evidence_chunk_ids = format_retrieved_evidence_with_ids(
            selected_results
        )

        # Keep the original question for context assembly. This experiment
        # changes retrieval query rewriting only.
        context_result = context_pipeline.prepare(
            question=case.query,
            history=[],
            retrieved_chunks=evidence,
        )

        assembly = context_result.assembly

        included_chunk_ids = [
            evidence_chunk_ids[index] for index in assembly.included_retrieved_indices
        ]

        dropped_chunk_ids = [
            evidence_chunk_ids[index] for index in assembly.dropped_retrieved_indices
        ]

        traces.append(
            BenchmarkTrace(
                case_id=case.case_id,
                query=case.query,
                metrics=metrics,
                semantic_chunk_ids=[
                    result.chunk.chunk_id for result in outcome.semantic_results
                ],
                keyword_chunk_ids=[
                    result.chunk.chunk_id for result in outcome.keyword_results
                ],
                fused_chunk_ids=[
                    result.chunk.chunk_id for result in outcome.fused_results
                ],
                selected_chunk_ids=[
                    result.chunk.chunk_id for result in selected_results
                ],
                included_chunk_ids=included_chunk_ids,
                dropped_chunk_ids=dropped_chunk_ids,
                estimated_input_tokens=assembly.estimated_input_tokens,
                reranking_status=outcome.reranking_status,
                reranking_model=outcome.reranking_model,
                reranking_latency_ms=outcome.reranking_latency_ms,
                reranking_tokens=outcome.reranking_tokens,
                preprocessing_status=preprocessing_status,
                rewritten_query=rewritten_query,
                preprocessing_latency_ms=preprocessing_latency_ms,
                preprocessing_input_tokens=preprocessing_input_tokens,
                preprocessing_output_tokens=preprocessing_output_tokens,
                preprocessing_cost_usd=preprocessing_cost_usd,
                preprocessing_error=preprocessing_error,
            )
        )

    summary = evaluator.summarize([trace.metrics for trace in traces])

    return traces, summary

def print_benchmark_traces(
    traces: Sequence[BenchmarkTrace],
    k: int,
) -> None:
    """Print chunk IDs for each retrieval and context stage."""

    for trace in traces:
        print("\n" + "=" * 78)
        print(f"Query: {trace.case_id}")
        print(f"Question: {trace.query}")
        print("=" * 78)
        print(f"\nQuery preprocessing: {trace.preprocessing_status}")

        if trace.rewritten_query:
            print(f"Rewritten retrieval query: {trace.rewritten_query}")

        if trace.preprocessing_latency_ms is not None:
            print(
                "Preprocessing latency: "
                f"{trace.preprocessing_latency_ms:.2f} ms"
            )

        print(
            "Preprocessing input tokens: "
            f"{trace.preprocessing_input_tokens if trace.preprocessing_input_tokens is not None else 'unavailable'}"
        )
        print(
            "Preprocessing output tokens: "
            f"{trace.preprocessing_output_tokens if trace.preprocessing_output_tokens is not None else 'unavailable'}"
        )
        print(
            "Preprocessing estimated cost: "
            f"${trace.preprocessing_cost_usd:.8f}"
            if trace.preprocessing_cost_usd is not None
            else "Preprocessing estimated cost: unavailable"
        )

        if trace.preprocessing_error:
            print(f"Preprocessing error: {trace.preprocessing_error}")

        print(f"\nSemantic candidates ({len(trace.semantic_chunk_ids)}):")
        print(trace.semantic_chunk_ids)

        print(f"\nKeyword candidates ({len(trace.keyword_chunk_ids)}):")
        print(trace.keyword_chunk_ids)

        print(f"\nRRF fused candidates ({len(trace.fused_chunk_ids)}):")
        print(trace.fused_chunk_ids)

        print(f"\nReranking status: {trace.reranking_status}")
        print(f"Reranking model: {trace.reranking_model or 'None'}")
        print(f"Reranking latency: {trace.reranking_latency_ms} ms")
        print(f"Reranking tokens: {trace.reranking_tokens}")

        print(
            f"\nPost-reranking selected candidates ({len(trace.selected_chunk_ids)}):"
        )
        print(trace.selected_chunk_ids)

        print(f"\nChunks included in model context ({len(trace.included_chunk_ids)}):")
        print(trace.included_chunk_ids)

        print(f"\nChunks dropped by context budget ({len(trace.dropped_chunk_ids)}):")
        print(trace.dropped_chunk_ids)

        print(f"\nEstimated model input tokens: {trace.estimated_input_tokens}")

        metrics = trace.metrics

        print("\nRetrieval metrics")
        print(f"Hit Rate: {metrics.hit_rate:.3f}")
        print(f"Precision@{k}: {metrics.precision_at_k:.3f}")
        print(f"Recall@{k}: {metrics.recall_at_k:.3f}")
        print(f"MRR: {metrics.reciprocal_rank:.3f}")
        print(f"nDCG@{k}: {metrics.ndcg_at_k:.3f}")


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
        "--output-file",
        type=Path,
        help="Optional path to save benchmark output.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="Number of retrieved results evaluated per query. Default: 5.",
    )

    parser.add_argument(
        "--query-preprocessing",
        action="store_true",
        help="Rewrite benchmark queries before retrieval.",
    )

    parser.add_argument(
        "--compare-filters",
        action="store_true",
        help="Compare unfiltered and category-filtered retrieval.",
    )

    return parser


def main() -> None:
    load_dotenv(override=True)

    parser = build_parser()
    args = parser.parse_args()
    if args.output_file:
        enable_output_file(args.output_file)

    if args.k <= 0:
        parser.error("--k must be greater than zero.")

    if args.max_queries is not None and args.max_queries <= 0:
        parser.error("--max-queries must be greater than zero.")

    if args.execute and args.max_queries is None:
        parser.error("Live execution requires --max-queries.")

    if args.compare_filters and not args.execute:
        parser.error("--compare-filters requires --execute.")

    if args.query_preprocessing and args.compare_filters:
        parser.error(
            "--query-preprocessing cannot be combined with --compare-filters."
        )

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
    elif args.query_preprocessing:
        print("Evaluation mode: traced retrieval with query preprocessing")
    else:
        print("Evaluation mode: traced baseline")

    if not args.execute:
        print("\nDRY RUN: No API requests or retrieval queries performed.")
        return

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY was not found.")

    query_preprocessing_model = None

    if args.query_preprocessing:
        from hamilton_assistant.api.service import (
            get_model_config,
            get_provider_name,
        )

        try:
            provider_name = get_provider_name()

            if provider_name not in {"openai", "cheap"}:
                parser.error(
                    "--query-preprocessing requires the configured "
                    "OpenAI or cheap provider."
                )

            model_config = get_model_config(provider_name)
            query_preprocessing_model = model_config.model

        except ValueError as error:
            parser.error(str(error))

    from hamilton_assistant.api.service import get_reranking_enabled

    try:
        reranking_enabled = get_reranking_enabled()
    except ValueError as error:
        parser.error(str(error))

    if reranking_enabled and not os.getenv("VOYAGE_API_KEY", "").strip():
        parser.error("VOYAGE_API_KEY is required when reranking is enabled.")

    prompt_environment = (
        os.getenv(
            "PROMPT_ENVIRONMENT",
            "development",
        )
        .strip()
        .lower()
    )

    if prompt_environment not in {"development", "production"}:
        parser.error("PROMPT_ENVIRONMENT must be 'development' or 'production'.")

    print(
        "\nLive execution will:"
        "\n- Send benchmark questions to the OpenAI Embeddings API."
        "\n- Perform read-only database retrieval."
        f"\n- Use Voyage reranking: "
        f"{'enabled' if reranking_enabled else 'disabled'}."
        f"\n- Assemble context using the {prompt_environment} prompt environment."
        f"\n- Query preprocessing: "
        f"{'enabled (' + query_preprocessing_model + ')' if args.query_preprocessing else 'disabled'}."
    )

    if reranking_enabled:
        print("WARNING: Voyage API requests may incur additional charges.")

    if args.query_preprocessing:
        print(
            "WARNING: Query preprocessing sends each benchmark question "
            "to the configured model. Additional API charges may apply. "
            "Actual usage and estimated cost will be recorded."
        )

    confirmation = input(f"Evaluate {len(selected_cases)} questions? Type 'yes': ")

    if confirmation.strip().lower() != "yes":
        print("Cancelled. No API requests or retrieval queries were made.")
        return

    client = OpenAI(timeout=30.0)
    query_preprocessor = None

    if args.query_preprocessing:
        query_preprocessor = QueryPreprocessor(
            client=client,
            model=query_preprocessing_model,
        )

    provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=1536,
    )

    reranker = None

    if reranking_enabled:
        from hamilton_assistant.retrieval.voyage_reranker import (
            VoyageReranker,
        )

        reranker = VoyageReranker()

    retrieval_service = RetrievalService(
        embedding_provider=provider,
        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
        reranker=reranker,
    )

    context_pipeline = ContextPipeline(
        environment=prompt_environment,
    )

    evaluator = RetrievalEvaluator()

    if args.compare_filters:
        comparison = run_comparison(
            cases=selected_cases,
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=evaluator,
            k=args.k,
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
                f"Precision@{args.k} "
                f"{baseline.precision_at_k:.2f} "
                f"-> {filtered.precision_at_k:.2f}, "
                f"Recall@{args.k} {baseline.recall_at_k:.2f} "
                f"-> {filtered.recall_at_k:.2f}, "
                f"MRR {baseline.reciprocal_rank:.2f} "
                f"-> {filtered.reciprocal_rank:.2f}, "
                f"nDCG@{args.k} {baseline.ndcg_at_k:.2f} "
                f"-> {filtered.ndcg_at_k:.2f}"
            )

        print("\nBenchmark comparison")
        print("--------------------")

        for label, summary in (
            ("Baseline", comparison.baseline_summary),
            ("Metadata-filtered", comparison.filtered_summary),
        ):
            print(f"\n{label}")
            print(f"Hit Rate: {summary.hit_rate:.3f}")
            print(f"Precision@{args.k}: {summary.precision_at_k:.3f}")
            print(f"Recall@{args.k}: {summary.recall_at_k:.3f}")
            print(f"Mean Reciprocal Rank: {summary.mean_reciprocal_rank:.3f}")
            print(f"nDCG@{args.k}: {summary.ndcg_at_k:.3f}")

        print("\nChange after metadata filtering")
        print("--------------------------------")
        print(
            f"Hit Rate: "
            f"{comparison.filtered_summary.hit_rate - comparison.baseline_summary.hit_rate:+.3f}"
        )
        print(
            f"Precision@{args.k}: "
            f"{comparison.filtered_summary.precision_at_k - comparison.baseline_summary.precision_at_k:+.3f}"
        )
        print(
            f"Recall@{args.k}: "
            f"{comparison.filtered_summary.recall_at_k - comparison.baseline_summary.recall_at_k:+.3f}"
        )
        print(
            f"MRR: "
            f"{comparison.filtered_summary.mean_reciprocal_rank - comparison.baseline_summary.mean_reciprocal_rank:+.3f}"
        )
        print(
            f"nDCG@{args.k}: "
            f"{comparison.filtered_summary.ndcg_at_k - comparison.baseline_summary.ndcg_at_k:+.3f}"
        )

    else:
        traces, summary = run_traced_benchmark(
            cases=selected_cases,
            retrieval_service=retrieval_service,
            evaluator=evaluator,
            context_pipeline=context_pipeline,
            query_preprocessor=query_preprocessor,
            k=args.k,
        )

        print_benchmark_traces(
            traces=traces,
            k=args.k,
        )

        print("\nBenchmark summary")
        print("-----------------")
        print(f"Queries evaluated: {summary.query_count}")
        print(f"Hit Rate: {summary.hit_rate:.3f}")
        print(f"Precision@{args.k}: {summary.precision_at_k:.3f}")
        print(f"Recall@{args.k}: {summary.recall_at_k:.3f}")
        print(f"Mean Reciprocal Rank: {summary.mean_reciprocal_rank:.3f}")
        print(f"nDCG@{args.k}: {summary.ndcg_at_k:.3f}")

        print("\nContext usage")
        print("-------------")

        total_included = sum(len(trace.included_chunk_ids) for trace in traces)
        total_dropped = sum(len(trace.dropped_chunk_ids) for trace in traces)
        average_tokens = sum(trace.estimated_input_tokens for trace in traces) / len(
            traces
        )

        print(f"Chunks included: {total_included}")
        print(f"Chunks dropped: {total_dropped}")
        print(f"Average estimated input tokens: {average_tokens:.1f}")

    print(f"\nEstimated embedding cost: ${estimate.estimated_cost_usd} USD")

    if query_preprocessor is not None:
            print("\nQuery preprocessing usage")
            print("-------------------------")

            successful = sum(
                trace.preprocessing_status == "success" for trace in traces
            )
            skipped = sum(
                trace.preprocessing_status == "skipped" for trace in traces
            )
            failed = sum(
                trace.preprocessing_status == "failed" for trace in traces
            )

            input_tokens = sum(
                trace.preprocessing_input_tokens or 0 for trace in traces
            )
            output_tokens = sum(
                trace.preprocessing_output_tokens or 0 for trace in traces
            )
            total_preprocessing_cost = sum(
                trace.preprocessing_cost_usd or 0.0 for trace in traces
            )

            measured_latencies = [
                trace.preprocessing_latency_ms
                for trace in traces
                if trace.preprocessing_latency_ms is not None
            ]

            print(f"Successful: {successful}")
            print(f"Skipped: {skipped}")
            print(f"Failed: {failed}")
            print(f"Input tokens: {input_tokens:,}")
            print(f"Output tokens: {output_tokens:,}")
            print(f"Estimated preprocessing cost: ${total_preprocessing_cost:.8f} USD")

            if measured_latencies:
                print(
                    "Average preprocessing latency: "
                    f"{sum(measured_latencies) / len(measured_latencies):.2f} ms"
                )


if __name__ == "__main__":
    main()
