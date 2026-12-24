import pytest

from hamilton_assistant.retrieval.evaluation import (
    RetrievalEvaluator,
    RetrievalMetrics,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievedChunk,
)


def make_chunk(chunk_id: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_document_id=1,
        chunk_index=chunk_id - 1,
        content=f"Test content for chunk {chunk_id}",
        source_url="https://www.hamilton.ca/test",
        title="Test document",
        category="waste_recycling",
    )


def make_result(chunk_id: int, rank: int) -> HybridRankedChunk:
    return HybridRankedChunk(
        chunk=make_chunk(chunk_id),
        rank=rank,
        score=1.0 / (60 + rank),
    )


def make_ranked_result(chunk_id: int, rank: int) -> RankedChunk:
    return RankedChunk(
        chunk=make_chunk(chunk_id),
        rank=rank,
        score=1.0 / rank,
    )


def test_evaluate_query_calculates_all_metrics():
    results = [
        make_result(10, 1),
        make_result(20, 2),
        make_result(30, 3),
        make_result(40, 4),
    ]

    metrics = RetrievalEvaluator.evaluate_query(
        results,
        relevant_chunk_ids={20, 30, 50},
        k=3,
    )

    assert metrics.hit_rate == 1.0
    assert metrics.precision_at_k == pytest.approx(2 / 3)
    assert metrics.recall_at_k == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank == 0.5
    assert metrics.relevant_count == 3
    assert metrics.retrieved_relevant_count == 2


def test_evaluate_query_accepts_individual_ranked_chunks():
    results = [
        make_ranked_result(10, 1),
        make_ranked_result(20, 2),
        make_ranked_result(30, 3),
    ]

    metrics = RetrievalEvaluator.evaluate_query(
        results,
        relevant_chunk_ids={20, 30},
        k=3,
    )

    assert metrics.hit_rate == 1.0
    assert metrics.precision_at_k == pytest.approx(2 / 3)
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 0.5


def test_evaluate_query_uses_fixed_k_when_fewer_results_are_returned():
    results = [
        make_ranked_result(20, 1),
        make_ranked_result(30, 2),
    ]

    metrics = RetrievalEvaluator.evaluate_query(
        results,
        relevant_chunk_ids={20, 30, 40},
        k=5,
    )

    assert metrics.precision_at_k == pytest.approx(2 / 5)
    assert metrics.recall_at_k == pytest.approx(2 / 3)


def test_evaluate_query_returns_zero_when_no_relevant_results():
    results = [
        make_result(10, 1),
        make_result(20, 2),
    ]

    metrics = RetrievalEvaluator.evaluate_query(
        results,
        relevant_chunk_ids={30, 40},
        k=5,
    )

    assert metrics.hit_rate == 0.0
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0


def test_evaluate_query_respects_k():
    results = [
        make_result(10, 1),
        make_result(20, 2),
        make_result(30, 3),
    ]

    metrics = RetrievalEvaluator.evaluate_query(
        results,
        relevant_chunk_ids={30},
        k=2,
    )

    assert metrics.hit_rate == 0.0
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0


def test_evaluate_query_rejects_empty_relevant_ids():
    with pytest.raises(ValueError, match="non-empty set"):
        RetrievalEvaluator.evaluate_query([], set())


def test_evaluate_query_rejects_invalid_k():
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalEvaluator.evaluate_query([], {10}, k=0)


def test_evaluate_query_rejects_duplicate_chunk_ids():
    results = [
        make_result(10, 1),
        make_result(10, 2),
    ]

    with pytest.raises(ValueError, match="chunk IDs must be unique"):
        RetrievalEvaluator.evaluate_query(results, {10})


def test_evaluate_query_rejects_duplicate_ranks():
    results = [
        make_result(10, 1),
        make_result(20, 1),
    ]

    with pytest.raises(ValueError, match="ranks must be unique"):
        RetrievalEvaluator.evaluate_query(results, {10})


def test_summarize_calculates_average_metrics():
    first = RetrievalMetrics(
        hit_rate=1.0,
        precision_at_k=0.5,
        recall_at_k=0.5,
        reciprocal_rank=1.0,
        ndcg_at_k=0.8,
        relevant_count=2,
        retrieved_relevant_count=1,
    )

    second = RetrievalMetrics(
        hit_rate=0.0,
        precision_at_k=0.0,
        recall_at_k=0.0,
        reciprocal_rank=0.0,
        ndcg_at_k=0.2,
        relevant_count=2,
        retrieved_relevant_count=0,
    )

    summary = RetrievalEvaluator.summarize([first, second])

    assert summary.query_count == 2
    assert summary.hit_rate == 0.5
    assert summary.precision_at_k == 0.25
    assert summary.recall_at_k == 0.25
    assert summary.mean_reciprocal_rank == 0.5
    assert summary.ndcg_at_k == 0.5


def test_summarize_rejects_empty_evaluations():
    with pytest.raises(ValueError, match="At least one evaluation"):
        RetrievalEvaluator.summarize([])
