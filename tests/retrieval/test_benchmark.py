
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.retrieval.evaluation import (
    RetrievalEvaluationSummary,
    RetrievalEvaluator,
    RetrievalMetrics,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievedChunk,
    RetrievalFilters,
)
from hamilton_assistant.retrieval.retrieval_benchmark import (
    CATEGORY_FILTERS,
    BenchmarkCase,
    BenchmarkTrace,
    load_cases,
    print_benchmark_traces,
    run_benchmark,
    run_comparison,
    run_traced_benchmark,
)


def make_ranked_chunk(
    chunk_id: int,
    rank: int = 1,
    score: float = 0.9,
) -> RankedChunk:
    """Create a valid ranked retrieval result for benchmark tests."""
    return RankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=1,
            chunk_index=chunk_id - 1,
            content=f"Test content for chunk {chunk_id}",
            source_url="https://www.hamilton.ca/test",
            title="Test document",
            category="general",
        ),
        rank=rank,
        score=score,
    )


def make_traced_outcome(result: RankedChunk):
    """Create a minimal detailed retrieval outcome."""
    return type(
        "RetrievalOutcomeMock",
        (),
        {
            "selected_results": [result],
            "fused_results": [result],
            "semantic_results": [result],
            "keyword_results": [result],
            "reranking_status": "disabled",
            "reranking_model": None,
            "reranking_latency_ms": 0,
            "reranking_tokens": 0,
        },
    )()


def make_context_pipeline():
    """Create a context pipeline mock with one included result."""
    context_pipeline = Mock()
    context_pipeline.prepare.return_value = type(
        "ContextResultMock",
        (),
        {
            "assembly": type(
                "AssemblyMock",
                (),
                {
                    "included_retrieved_indices": [0],
                    "dropped_retrieved_indices": [],
                    "estimated_input_tokens": 100,
                },
            )()
        },
    )()
    return context_pipeline


def test_load_cases_reads_valid_dataset(tmp_path: Path) -> None:
    dataset = [
        {
            "id": "garbage",
            "query": "When is garbage collected?",
            "relevant_chunk_ids": [13, 29],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    cases = load_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == "garbage"
    assert cases[0].query == "When is garbage collected?"
    assert cases[0].relevant_chunk_ids == frozenset({13, 29})


def test_load_cases_rejects_empty_dataset(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty"):
        load_cases(path)


def test_load_cases_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    dataset = [
        {"id": "same", "query": "Question one", "relevant_chunk_ids": [1]},
        {"id": "same", "query": "Question two", "relevant_chunk_ids": [2]},
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(path)


def test_load_cases_rejects_invalid_chunk_ids(tmp_path: Path) -> None:
    dataset = [
        {
            "id": "invalid",
            "query": "Question",
            "relevant_chunk_ids": [1, -2],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid chunk IDs"):
        load_cases(path)


def test_load_cases_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    dataset = [
        {
            "id": "duplicate",
            "query": "Question",
            "relevant_chunk_ids": [1, 1],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate chunk IDs"):
        load_cases(path)


def test_run_benchmark_evaluates_all_cases() -> None:
    cases = [
        BenchmarkCase(
            case_id="first",
            query="First question",
            relevant_chunk_ids=frozenset({1}),
        ),
        BenchmarkCase(
            case_id="second",
            query="Second question",
            relevant_chunk_ids=frozenset({2}),
        ),
    ]

    retrieval_service = Mock()
    retrieval_service.retrieve.return_value = []

    evaluator = RetrievalEvaluator()

    evaluations, summary = run_benchmark(
        cases=cases,
        retrieval_service=retrieval_service,
        evaluator=evaluator,
        k=5,
    )

    assert [case_id for case_id, _ in evaluations] == ["first", "second"]
    assert summary.query_count == 2
    assert summary.hit_rate == 0.0
    assert summary.recall_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0
    assert retrieval_service.retrieve.call_count == 2


def test_run_benchmark_passes_query_and_limit() -> None:
    case = BenchmarkCase(
        case_id="first",
        query="How do I recycle?",
        relevant_chunk_ids=frozenset({13}),
    )

    retrieval_service = Mock()
    retrieval_service.retrieve.return_value = []

    run_benchmark(
        cases=[case],
        retrieval_service=retrieval_service,
        evaluator=RetrievalEvaluator(),
        k=5,
    )

    retrieval_service.retrieve.assert_called_once_with(
        query_text="How do I recycle?",
        limit=5,
    )


def test_run_benchmark_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="At least one"):
        run_benchmark(
            cases=[],
            retrieval_service=Mock(),
            evaluator=RetrievalEvaluator(),
        )


def test_run_benchmark_rejects_invalid_k() -> None:
    case = BenchmarkCase(
        case_id="first",
        query="Question",
        relevant_chunk_ids=frozenset({1}),
    )

    with pytest.raises(ValueError, match="positive integer"):
        run_benchmark(
            cases=[case],
            retrieval_service=Mock(),
            evaluator=RetrievalEvaluator(),
            k=0,
        )


def test_category_filters_cover_all_benchmark_cases() -> None:
    cases = [
        "garbage_collection",
        "water_billing",
        "property_taxes",
        "accessible_transit",
        "building_permits",
        "affordable_housing",
        "pet_adoption",
        "child_care_subsidy",
        "beach_water_quality",
        "recreation_memberships",
    ]

    assert set(CATEGORY_FILTERS) == set(cases)
    assert CATEGORY_FILTERS["affordable_housing"] == (
        "housing",
        "cityhousing",
    )


def test_run_comparison_reuses_one_embedding_for_both_searches() -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="When is garbage collected?",
        relevant_chunk_ids=frozenset({13, 29}),
    )

    embedding = EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=8,
    )

    provider = Mock()
    provider.embed.return_value = [embedding]

    retrieval_service = Mock()
    baseline_results = [Mock()]
    filtered_results = [Mock()]
    retrieval_service.retrieve_with_embedding.side_effect = [
        baseline_results,
        filtered_results,
    ]

    baseline_metrics = RetrievalMetrics(
        precision_at_k=0.2,
        hit_rate=1.0,
        recall_at_k=0.5,
        reciprocal_rank=1.0,
        relevant_count=2,
        retrieved_relevant_count=1,
        ndcg_at_k=0.4,
    )
    filtered_metrics = RetrievalMetrics(
        precision_at_k=0.4,
        hit_rate=1.0,
        recall_at_k=1.0,
        reciprocal_rank=1.0,
        relevant_count=2,
        retrieved_relevant_count=2,
        ndcg_at_k=0.8,
    )

    evaluator = Mock()
    evaluator.evaluate_query.side_effect = [
        baseline_metrics,
        filtered_metrics,
    ]
    evaluator.summarize.side_effect = [
        RetrievalEvaluationSummary(
            precision_at_k=0.2,
            query_count=1,
            hit_rate=1.0,
            recall_at_k=0.5,
            mean_reciprocal_rank=1.0,
            ndcg_at_k=0.4,
        ),
        RetrievalEvaluationSummary(
            precision_at_k=0.4,
            query_count=1,
            hit_rate=1.0,
            recall_at_k=1.0,
            mean_reciprocal_rank=1.0,
            ndcg_at_k=0.8,
        ),
    ]

    comparison = run_comparison(
        cases=[case],
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=evaluator,
        k=5,
    )

    provider.embed.assert_called_once_with([case.query])
    assert retrieval_service.retrieve_with_embedding.call_count == 2

    baseline_call, filtered_call = (
        retrieval_service.retrieve_with_embedding.call_args_list
    )

    assert baseline_call.kwargs["embedding"] is embedding
    assert filtered_call.kwargs["embedding"] is embedding
    assert baseline_call.kwargs.get("filters") is None
    assert filtered_call.kwargs["filters"] == RetrievalFilters(
        categories=("waste_recycling",)
    )

    assert comparison.baseline_evaluations == [
        ("garbage_collection", baseline_metrics)
    ]
    assert comparison.filtered_evaluations == [
        ("garbage_collection", filtered_metrics)
    ]

    assert comparison.baseline_summary.recall_at_k == 0.5
    assert comparison.filtered_summary.recall_at_k == 1.0
    assert comparison.baseline_summary.ndcg_at_k == 0.4
    assert comparison.filtered_summary.ndcg_at_k == 0.8


def test_run_comparison_supports_multiple_category_filters() -> None:
    case = BenchmarkCase(
        case_id="affordable_housing",
        query="How do I apply for subsidized housing?",
        relevant_chunk_ids=frozenset({424, 441}),
    )

    embedding = EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=8,
    )

    provider = Mock()
    provider.embed.return_value = [embedding]

    retrieval_service = Mock()
    retrieval_service.retrieve_with_embedding.return_value = []

    evaluator = Mock()
    evaluator.evaluate_query.return_value = RetrievalMetrics(
        precision_at_k=0.0,
        hit_rate=0.0,
        recall_at_k=0.0,
        reciprocal_rank=0.0,
        relevant_count=2,
        retrieved_relevant_count=0,
        ndcg_at_k=0.0,
    )
    evaluator.summarize.return_value = RetrievalEvaluationSummary(
        precision_at_k=0.0,
        query_count=1,
        hit_rate=0.0,
        recall_at_k=0.0,
        mean_reciprocal_rank=0.0,
        ndcg_at_k=0.0,
    )

    run_comparison(
        cases=[case],
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=evaluator,
    )

    filtered_call = retrieval_service.retrieve_with_embedding.call_args_list[1]

    assert filtered_call.kwargs["filters"] == RetrievalFilters(
        categories=("housing", "cityhousing")
    )


def test_run_comparison_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="At least one"):
        run_comparison(
            cases=[],
            retrieval_service=Mock(),
            embedding_provider=Mock(),
            evaluator=Mock(),
        )


def test_run_comparison_rejects_invalid_k() -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="Question",
        relevant_chunk_ids=frozenset({13}),
    )

    with pytest.raises(ValueError, match="positive integer"):
        run_comparison(
            cases=[case],
            retrieval_service=Mock(),
            embedding_provider=Mock(),
            evaluator=Mock(),
            k=0,
        )


def test_run_comparison_rejects_missing_category_mapping() -> None:
    case = BenchmarkCase(
        case_id="unknown_case",
        query="Question",
        relevant_chunk_ids=frozenset({1}),
    )

    provider = Mock()

    with pytest.raises(ValueError, match="No metadata category filter"):
        run_comparison(
            cases=[case],
            retrieval_service=Mock(),
            embedding_provider=provider,
            evaluator=Mock(),
        )

    provider.embed.assert_not_called()


def test_run_comparison_rejects_invalid_embedding_response() -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="Question",
        relevant_chunk_ids=frozenset({13}),
    )

    provider = Mock()
    provider.embed.return_value = []

    with pytest.raises(ValueError, match="exactly one embedding"):
        run_comparison(
            cases=[case],
            retrieval_service=Mock(),
            embedding_provider=provider,
            evaluator=Mock(),
        )


def test_run_comparison_rejects_non_embedding_result() -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="Question",
        relevant_chunk_ids=frozenset({13}),
    )

    provider = Mock()
    provider.embed.return_value = ["invalid"]

    with pytest.raises(TypeError, match="EmbeddingResult"):
        run_comparison(
            cases=[case],
            retrieval_service=Mock(),
            embedding_provider=provider,
            evaluator=Mock(),
        )


def test_run_traced_benchmark_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="At least one"):
        run_traced_benchmark(
            cases=[],
            retrieval_service=Mock(),
            evaluator=RetrievalEvaluator(),
            context_pipeline=Mock(),
        )


def test_run_traced_benchmark_rejects_invalid_k() -> None:
    case = BenchmarkCase(
        case_id="first",
        query="Question",
        relevant_chunk_ids=frozenset({1}),
    )

    with pytest.raises(ValueError, match="positive integer"):
        run_traced_benchmark(
            cases=[case],
            retrieval_service=Mock(),
            evaluator=RetrievalEvaluator(),
            context_pipeline=Mock(),
            k=0,
        )


def test_print_benchmark_traces(capsys) -> None:
    metrics = RetrievalMetrics(
        hit_rate=1.0,
        precision_at_k=0.2,
        recall_at_k=0.5,
        reciprocal_rank=1.0,
        retrieved_relevant_count=1,
        relevant_count=2,
        ndcg_at_k=0.8,
    )

    trace = BenchmarkTrace(
        case_id="garbage_collection",
        query="When is garbage collected?",
        metrics=metrics,
        semantic_chunk_ids=[1, 2],
        keyword_chunk_ids=[2, 3],
        fused_chunk_ids=[2, 1, 3],
        selected_chunk_ids=[2, 1],
        included_chunk_ids=[2],
        dropped_chunk_ids=[1],
        estimated_input_tokens=1200,
        reranking_status="disabled",
        reranking_model=None,
        reranking_latency_ms=0,
        reranking_tokens=0,
    )

    print_benchmark_traces([trace], k=5)

    output = capsys.readouterr().out

    assert "Semantic candidates" in output
    assert "Keyword candidates" in output
    assert "RRF fused candidates" in output
    assert "Post-reranking selected candidates" in output
    assert "Chunks included in model context" in output
    assert "Chunks dropped by context budget" in output
    assert "Estimated model input tokens: 1200" in output
    assert "nDCG@5" in output


def test_traced_benchmark_uses_rewritten_query_but_original_context():
    case = BenchmarkCase(
        case_id="garbage",
        query="How do I report garbage that was not collected?",
        relevant_chunk_ids=frozenset({1}),
    )

    result = make_ranked_chunk(chunk_id=1)
    outcome = make_traced_outcome(result)

    retrieval_service = Mock()
    retrieval_service.retrieve_detailed.return_value = outcome

    context_pipeline = make_context_pipeline()

    preprocessing_result = type(
        "PreprocessingRunMock",
        (),
        {
            "result": type(
                "PreprocessingResultMock",
                (),
                {
                    "rewritten_query": (
                        "How to report missed garbage collection?"
                    )
                },
            )(),
            "latency_ms": 125.0,
            "input_tokens": 50,
            "output_tokens": 20,
            "estimated_cost_usd": 0.0001,
        },
    )()

    query_preprocessor = Mock()
    query_preprocessor.preprocess_with_metrics.return_value = preprocessing_result

    traces, _ = run_traced_benchmark(
        cases=[case],
        retrieval_service=retrieval_service,
        evaluator=RetrievalEvaluator(),
        context_pipeline=context_pipeline,
        query_preprocessor=query_preprocessor,
    )

    retrieval_service.retrieve_detailed.assert_called_once_with(
        query_text="How to report missed garbage collection?",
        limit=5,
    )

    context_pipeline.prepare.assert_called_once()
    assert context_pipeline.prepare.call_args.kwargs["question"] == case.query
    assert context_pipeline.prepare.call_args.kwargs["retrieved_chunks"] == [
        result
    ]

    assert traces[0].query == case.query
    assert traces[0].rewritten_query == (
        "How to report missed garbage collection?"
    )
    assert traces[0].preprocessing_status == "success"
    assert traces[0].preprocessing_input_tokens == 50
    assert traces[0].preprocessing_output_tokens == 20
    assert traces[0].preprocessing_cost_usd == 0.0001


def test_traced_benchmark_falls_back_when_preprocessing_fails():
    case = BenchmarkCase(
        case_id="garbage",
        query="How do I report missed collection?",
        relevant_chunk_ids=frozenset({1}),
    )

    result = make_ranked_chunk(chunk_id=1)
    outcome = make_traced_outcome(result)

    retrieval_service = Mock()
    retrieval_service.retrieve_detailed.return_value = outcome

    context_pipeline = make_context_pipeline()

    query_preprocessor = Mock()
    query_preprocessor.preprocess_with_metrics.side_effect = RuntimeError(
        "Temporary API error"
    )

    traces, _ = run_traced_benchmark(
        cases=[case],
        retrieval_service=retrieval_service,
        evaluator=RetrievalEvaluator(),
        context_pipeline=context_pipeline,
        query_preprocessor=query_preprocessor,
    )

    retrieval_service.retrieve_detailed.assert_called_once_with(
        query_text=case.query,
        limit=5,
    )

    assert traces[0].preprocessing_status == "failed"
    assert "Temporary API error" in traces[0].preprocessing_error


def test_traced_benchmark_without_preprocessing_keeps_original_query():
    case = BenchmarkCase(
        case_id="garbage",
        query="When is garbage collected?",
        relevant_chunk_ids=frozenset({1}),
    )

    result = make_ranked_chunk(chunk_id=1)
    outcome = make_traced_outcome(result)

    retrieval_service = Mock()
    retrieval_service.retrieve_detailed.return_value = outcome

    context_pipeline = make_context_pipeline()

    traces, _ = run_traced_benchmark(
        cases=[case],
        retrieval_service=retrieval_service,
        evaluator=RetrievalEvaluator(),
        context_pipeline=context_pipeline,
    )

    retrieval_service.retrieve_detailed.assert_called_once_with(
        query_text=case.query,
        limit=5,
    )
    assert traces[0].preprocessing_status == "disabled"


