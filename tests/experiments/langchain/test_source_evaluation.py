
import pytest

from hamilton_assistant.retrieval.evaluation import RetrievalMetrics
from hamilton_assistant.retrieval.source_evaluation import SourceRetrievalEvaluator


def test_evaluates_relevant_sources():
    metrics = SourceRetrievalEvaluator.evaluate_query(
        retrieved_source_ids=["source-a", "source-b", "source-c"],
        relevant_source_ids={"source-a", "source-c", "source-d"},
        k=5,
    )

    assert metrics.hit_rate == 1.0
    assert metrics.precision_at_k == 0.4
    assert metrics.recall_at_k == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank == 1.0
    assert metrics.relevant_count == 3
    assert metrics.retrieved_relevant_count == 2


def test_deduplicates_sources_before_evaluating():
    metrics = SourceRetrievalEvaluator.evaluate_query(
        retrieved_source_ids=[
            "source-a",
            "source-a",
            "source-a",
            "source-b",
            "source-c",
            "source-d",
        ],
        relevant_source_ids={"source-b", "source-d"},
        k=5,
    )

    assert metrics.retrieved_relevant_count == 2
    assert metrics.precision_at_k == 0.4
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 0.5


def test_uses_first_relevant_source_rank():
    metrics = SourceRetrievalEvaluator.evaluate_query(
        retrieved_source_ids=[
            "source-a",
            "source-b",
            "source-c",
        ],
        relevant_source_ids={"source-b", "source-c"},
        k=5,
    )

    assert metrics.reciprocal_rank == 0.5


def test_returns_zero_metrics_when_no_relevant_sources_are_found():
    metrics = SourceRetrievalEvaluator.evaluate_query(
        retrieved_source_ids=["source-a", "source-b"],
        relevant_source_ids={"source-c", "source-d"},
        k=5,
    )

    assert metrics.hit_rate == 0.0
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0
    assert metrics.retrieved_relevant_count == 0


def test_summarizes_multiple_queries():
    evaluator = SourceRetrievalEvaluator()

    first = evaluator.evaluate_query(
        retrieved_source_ids=["source-a", "source-b"],
        relevant_source_ids={"source-a"},
        k=5,
    )

    second = evaluator.evaluate_query(
        retrieved_source_ids=["source-c", "source-d"],
        relevant_source_ids={"source-e"},
        k=5,
    )

    summary = evaluator.summarize([first, second])

    assert summary.query_count == 2
    assert summary.hit_rate == 0.5
    assert summary.precision_at_k == 0.1
    assert summary.recall_at_k == 0.5
    assert summary.mean_reciprocal_rank == 0.5


def test_rejects_empty_relevant_sources():
    with pytest.raises(ValueError, match="non-empty set"):
        SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=["source-a"],
            relevant_source_ids=set(),
        )


def test_rejects_invalid_k():
    with pytest.raises(ValueError, match="positive integer"):
        SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=["source-a"],
            relevant_source_ids={"source-a"},
            k=0,
        )


def test_rejects_invalid_source_ids():
    with pytest.raises(ValueError, match="non-empty strings"):
        SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=[""],
            relevant_source_ids={"source-a"},
        )

    with pytest.raises(ValueError, match="non-empty strings"):
        SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids=["source-a"],
            relevant_source_ids={""},
        )


def test_rejects_string_instead_of_source_sequence():
    with pytest.raises(TypeError, match="sequence of source IDs"):
        SourceRetrievalEvaluator.evaluate_query(
            retrieved_source_ids="source-a",
            relevant_source_ids={"source-a"},
        )
