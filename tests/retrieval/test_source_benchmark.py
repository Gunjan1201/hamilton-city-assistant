import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hamilton_assistant.retrieval.source_benchmark import (
    calculate_ndcg_at_k,
    load_source_cases,
    run_source_benchmark,
    save_benchmark,
    summarize_results,
)


class FakeRetrievalService:
    candidate_limit = 20

    def __init__(self, results):
        self.results = results

    def retrieve(self, query_text, limit):
        assert limit == 20
        return self.results


def make_result(
    chunk_id,
    source_id,
    rank,
    title=None,
):
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        source_document_id=source_id,
        chunk_index=rank - 1,
        title=title or f"Document {source_id}",
        source_url=f"https://example.com/{source_id}",
        category="test",
    )

    return SimpleNamespace(
        chunk=chunk,
        score=1 / rank,
        semantic_rank=rank,
        keyword_rank=rank,
        semantic_score=0.8,
        keyword_score=0.7,
    )


def test_load_source_cases_reads_source_document_ids(tmp_path):
    dataset = [
        {
            "id": "garbage",
            "query": "How does garbage collection work?",
            "relevant_source_document_ids": [2, 3],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    cases = load_source_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == "garbage"
    assert cases[0].query == "How does garbage collection work?"
    assert cases[0].relevant_source_document_ids == frozenset({2, 3})


def test_load_source_cases_rejects_chunk_id_dataset(tmp_path):
    dataset = [
        {
            "id": "garbage",
            "query": "How does garbage collection work?",
            "relevant_chunk_ids": [10, 11],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="relevant source document IDs"):
        load_source_cases(path)


def test_load_source_cases_rejects_duplicate_case_ids(tmp_path):
    dataset = [
        {
            "id": "duplicate",
            "query": "Question one",
            "relevant_source_document_ids": [2],
        },
        {
            "id": "duplicate",
            "query": "Question two",
            "relevant_source_document_ids": [3],
        },
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate benchmark case ID"):
        load_source_cases(path)


def test_load_source_cases_rejects_invalid_source_ids(tmp_path):
    dataset = [
        {
            "id": "invalid",
            "query": "Question",
            "relevant_source_document_ids": [2, True],
        }
    ]

    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid source document IDs"):
        load_source_cases(path)


def test_ndcg_rewards_relevant_documents_at_higher_ranks():
    relevant = {2, 3}

    good_ranking = [2, 3, 4, 5]
    poor_ranking = [4, 5, 2, 3]

    good_score = calculate_ndcg_at_k(good_ranking, relevant, 5)
    poor_score = calculate_ndcg_at_k(poor_ranking, relevant, 5)

    assert good_score == pytest.approx(1.0)
    assert 0 < poor_score < good_score


def test_ndcg_returns_zero_when_no_relevant_documents_are_retrieved():
    assert calculate_ndcg_at_k([4, 5, 6], {2, 3}, 5) == 0.0


def test_run_source_benchmark_deduplicates_source_documents():
    cases = [
        SimpleNamespace(
            case_id="garbage",
            query="How does garbage collection work?",
            relevant_source_document_ids=frozenset({2, 3}),
        )
    ]

    retrieval_service = FakeRetrievalService(
        [
            make_result(100, 2, 1),
            make_result(101, 2, 2),
            make_result(102, 3, 3),
            make_result(103, 4, 4),
        ]
    )

    results = run_source_benchmark(cases, retrieval_service)

    assert len(results) == 1

    result = results[0]

    assert result.ranked_source_document_ids == [2, 3, 4]
    assert result.unique_sources_returned == 3
    assert result.hit_rate_at_5 == 1.0
    assert result.recall_at_5 == 1.0
    assert result.mrr_at_5 == 1.0
    assert result.ndcg_at_5 == pytest.approx(1.0)
    assert len(result.ranked_chunks) == 4


def test_run_source_benchmark_rejects_candidate_limit_below_20():
    cases = [
        SimpleNamespace(
            case_id="garbage",
            query="Question",
            relevant_source_document_ids=frozenset({2}),
        )
    ]

    retrieval_service = FakeRetrievalService([])
    retrieval_service.candidate_limit = 10

    with pytest.raises(ValueError, match="at least 20"):
        run_source_benchmark(cases, retrieval_service)


def test_summarize_results_returns_aggregate_metrics():
    cases = [
        SimpleNamespace(
            case_id="garbage",
            query="Question",
            relevant_source_document_ids=frozenset({2}),
        )
    ]

    retrieval_service = FakeRetrievalService(
        [
            make_result(100, 2, 1),
            make_result(101, 3, 2),
        ]
    )

    results = run_source_benchmark(cases, retrieval_service)
    summary = summarize_results(results)

    assert summary["query_count"] == 1
    assert summary["hit_rate_at_5"] == 1.0
    assert summary["recall_at_5"] == 1.0
    assert summary["average_unique_sources_returned"] == 2.0


def test_save_benchmark_writes_configuration_and_rankings(tmp_path):
    cases = [
        SimpleNamespace(
            case_id="garbage",
            query="Question",
            relevant_source_document_ids=frozenset({2}),
        )
    ]

    retrieval_service = FakeRetrievalService([make_result(100, 2, 1)])

    results = run_source_benchmark(cases, retrieval_service)
    output_path = tmp_path / "baseline.json"

    save_benchmark(
        results=results,
        output_path=output_path,
        model="text-embedding-3-small",
        dimensions=1536,
        candidate_limit=20,
    )

    artifact = json.loads(output_path.read_text(encoding="utf-8"))

    assert artifact["benchmark_version"] == 1
    assert artifact["retrieval_configuration"]["embedding_model"] == (
        "text-embedding-3-small"
    )
    assert artifact["retrieval_configuration"]["candidate_limit"] == 20
    assert artifact["summary"]["query_count"] == 1
    assert artifact["results"][0]["ranked_source_document_ids"] == [2]


def test_current_30_question_dataset_loads():
    dataset_path = Path("config/evaluation/retrieval_evaluation_cases.json")

    cases = load_source_cases(dataset_path)

    assert len(cases) == 30
    assert all(case.relevant_source_document_ids for case in cases)
