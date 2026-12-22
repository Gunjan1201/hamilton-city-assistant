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
    RetrievalFilters,
    RetrievedChunk,
)
from hamilton_assistant.retrieval.retrieval_benchmark import (
    CATEGORY_FILTERS,
    BenchmarkCase,
    load_cases,
    print_retrieval_results,
    run_benchmark,
    run_comparison,
)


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

    assert [case_id for case_id, _ in evaluations] == [
        "first",
        "second",
    ]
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
    )
    filtered_metrics = RetrievalMetrics(
        precision_at_k=0.4,
        hit_rate=1.0,
        recall_at_k=1.0,
        reciprocal_rank=1.0,
        relevant_count=2,
        retrieved_relevant_count=2,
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
        ),
        RetrievalEvaluationSummary(
            precision_at_k=0.4,
            query_count=1,
            hit_rate=1.0,
            recall_at_k=1.0,
            mean_reciprocal_rank=1.0,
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

    assert comparison.baseline_evaluations == [("garbage_collection", baseline_metrics)]
    assert comparison.filtered_evaluations == [("garbage_collection", filtered_metrics)]

    assert comparison.baseline_summary.recall_at_k == 0.5
    assert comparison.filtered_summary.recall_at_k == 1.0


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
    )
    evaluator.summarize.return_value = RetrievalEvaluationSummary(
        precision_at_k=0.0,
        query_count=1,
        hit_rate=0.0,
        recall_at_k=0.0,
        mean_reciprocal_rank=0.0,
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

def test_print_retrieval_results_displays_chunk_details_and_relevance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="When is garbage collected?",
        relevant_chunk_ids=frozenset({101}),
    )

    relevant_chunk = RetrievedChunk(
        chunk_id=101,
        source_document_id=10,
        chunk_index=0,
        content="Garbage collection schedule information.",
        source_url="https://www.hamilton.ca/garbage",
        title="Waste Collection Schedule",
        category="waste_recycling",
    )

    irrelevant_chunk = RetrievedChunk(
        chunk_id=102,
        source_document_id=10,
        chunk_index=1,
        content="Other waste information.",
        source_url="https://www.hamilton.ca/garbage",
        title="Waste Collection Schedule",
        category="waste_recycling",
    )

    results = [
        HybridRankedChunk(
            chunk=irrelevant_chunk,
            rank=2,
            score=0.02,
        ),
        HybridRankedChunk(
            chunk=relevant_chunk,
            rank=1,
            score=0.03,
        ),
    ]

    print_retrieval_results(case, results)

    output = capsys.readouterr().out

    assert "garbage_collection" in output
    assert "Chunk ID: 101" in output
    assert "RELEVANT" in output
    assert "Chunk ID: 102" in output
    assert "NOT RELEVANT" in output
    assert "Waste Collection Schedule" in output
    assert "waste_recycling" in output
    assert "https://www.hamilton.ca/garbage" in output

def test_print_retrieval_results_handles_empty_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = BenchmarkCase(
        case_id="garbage_collection",
        query="When is garbage collected?",
        relevant_chunk_ids=frozenset({101}),
    )

    print_retrieval_results(case, [])

    assert "No results retrieved." in capsys.readouterr().out