import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hamilton_assistant.retrieval.evaluation import RetrievalEvaluator
from hamilton_assistant.retrieval.retrieval_benchmark import (
    BenchmarkCase,
    load_cases,
    run_benchmark,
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
