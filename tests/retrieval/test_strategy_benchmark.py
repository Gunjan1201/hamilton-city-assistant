from unittest.mock import Mock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.retrieval.evaluation import (
    RetrievalEvaluationSummary,
    RetrievalMetrics,
)
from hamilton_assistant.retrieval.models import RetrievalFilters
from hamilton_assistant.retrieval.retrieval_benchmark import BenchmarkCase
from hamilton_assistant.retrieval.strategy_benchmark import (
    FourWayBenchmarkComparison,
    StrategyEvaluation,
    print_comparison_report,
    run_four_way_comparison,
)


def create_case(
    case_id: str = "garbage_collection",
    query: str = "When is garbage collected?",
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        query=query,
        relevant_chunk_ids=frozenset({13, 29}),
    )


def create_embedding() -> EmbeddingResult:
    return EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=8,
    )


def create_metrics(
    precision: float = 0.2,
    hit_rate: float = 1.0,
    recall: float = 0.5,
    reciprocal_rank: float = 1.0,
    ndcg: float = 0.7,
) -> RetrievalMetrics:
    return RetrievalMetrics(
        precision_at_k=precision,
        hit_rate=hit_rate,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        ndcg_at_k=ndcg,
        relevant_count=2,
        retrieved_relevant_count=1,
    )


def create_summary(
    precision: float = 0.2,
    hit_rate: float = 1.0,
    recall: float = 0.5,
    reciprocal_rank: float = 1.0,
    ndcg: float = 0.7,
) -> RetrievalEvaluationSummary:
    return RetrievalEvaluationSummary(
        precision_at_k=precision,
        query_count=1,
        hit_rate=hit_rate,
        recall_at_k=recall,
        mean_reciprocal_rank=reciprocal_rank,
        ndcg_at_k=ndcg,
    )


def create_test_dependencies():
    embedding = create_embedding()

    provider = Mock()
    provider.embed.return_value = [embedding]

    semantic_repository = Mock()
    keyword_repository = Mock()
    ranker = Mock()

    semantic_results = [Mock(name="semantic_result")]
    keyword_results = [Mock(name="keyword_result")]
    hybrid_results = [Mock(name="hybrid_result")]
    filtered_semantic_results = [Mock(name="filtered_semantic_result")]
    filtered_keyword_results = [Mock(name="filtered_keyword_result")]
    filtered_hybrid_results = [Mock(name="filtered_hybrid_result")]

    semantic_repository.search.side_effect = [
        semantic_results,
        filtered_semantic_results,
    ]

    keyword_repository.search.side_effect = [
        keyword_results,
        filtered_keyword_results,
    ]

    ranker.fuse.side_effect = [
        hybrid_results,
        filtered_hybrid_results,
    ]

    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20
    retrieval_service.semantic_repository = semantic_repository
    retrieval_service.keyword_repository = keyword_repository
    retrieval_service.ranker = ranker

    evaluator = Mock()
    evaluator.evaluate_query.side_effect = [
        create_metrics(precision=0.2),
        create_metrics(precision=0.4),
        create_metrics(precision=0.6),
        create_metrics(precision=0.8),
    ]
    evaluator.summarize.side_effect = [
        create_summary(precision=0.2),
        create_summary(precision=0.4),
        create_summary(precision=0.6),
        create_summary(precision=0.8),
    ]

    return (
        embedding,
        provider,
        retrieval_service,
        semantic_repository,
        keyword_repository,
        ranker,
        evaluator,
        semantic_results,
        keyword_results,
        hybrid_results,
        filtered_semantic_results,
        filtered_keyword_results,
        filtered_hybrid_results,
    )


def test_run_four_way_comparison_evaluates_all_four_strategies() -> None:
    dependencies = create_test_dependencies()

    (
        _,
        provider,
        retrieval_service,
        _,
        _,
        _,
        evaluator,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = dependencies

    comparison = run_four_way_comparison(
        cases=[create_case()],
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=evaluator,
        k=5,
    )

    assert isinstance(comparison, FourWayBenchmarkComparison)

    assert comparison.semantic_only.evaluations[0][0] == "garbage_collection"
    assert comparison.keyword_only.evaluations[0][0] == "garbage_collection"
    assert comparison.hybrid_rrf.evaluations[0][0] == "garbage_collection"
    assert comparison.hybrid_rrf_filtered.evaluations[0][0] == "garbage_collection"

    assert comparison.semantic_only.summary.precision_at_k == 0.2
    assert comparison.keyword_only.summary.precision_at_k == 0.4
    assert comparison.hybrid_rrf.summary.precision_at_k == 0.6
    assert comparison.hybrid_rrf_filtered.summary.precision_at_k == 0.8

    assert evaluator.evaluate_query.call_count == 4
    assert evaluator.summarize.call_count == 4


def test_run_four_way_comparison_generates_one_embedding_per_case() -> None:
    dependencies = create_test_dependencies()

    _, provider, retrieval_service, _, _, _, evaluator, *_ = dependencies

    cases = [
        create_case(),
        create_case(
            case_id="water_billing",
            query="How do I pay my water bill?",
        ),
    ]

    second_embedding = create_embedding()
    provider.embed.side_effect = [
        [dependencies[0]],
        [second_embedding],
    ]

    semantic_repository = retrieval_service.semantic_repository
    semantic_repository.search.side_effect = [[], [], [], []]

    retrieval_service.keyword_repository.search.side_effect = [
        [],
        [],
        [],
        [],
    ]

    retrieval_service.ranker.fuse.side_effect = [[], [], [], []]

    evaluator.evaluate_query.side_effect = [create_metrics() for _ in range(8)]
    evaluator.summarize.side_effect = [create_summary() for _ in range(4)]

    run_four_way_comparison(
        cases=cases,
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=evaluator,
        k=5,
    )

    assert provider.embed.call_count == 2
    provider.embed.assert_any_call([cases[0].query])
    provider.embed.assert_any_call([cases[1].query])


def test_run_four_way_comparison_reuses_embedding_for_semantic_searches() -> None:
    dependencies = create_test_dependencies()

    (
        embedding,
        provider,
        retrieval_service,
        semantic_repository,
        _,
        _,
        evaluator,
        *_,
    ) = dependencies

    run_four_way_comparison(
        cases=[create_case()],
        retrieval_service=retrieval_service,
        embedding_provider=provider,
        evaluator=evaluator,
        k=5,
    )

    assert semantic_repository.search.call_count == 2

    for call in semantic_repository.search.call_args_list:
        assert call.kwargs["query_vector"] is embedding.vector
        assert call.kwargs["model"] == embedding.model


def test_run_four_way_comparison_uses_keyword_search_without_embedding_argument() -> (
    None
):
    dependencies = create_test_dependencies()

    (
        _,
        _,
        retrieval_service,
        _,
        keyword_repository,
        _,
        evaluator,
        *_,
    ) = dependencies

    case = create_case()

    run_four_way_comparison(
        cases=[case],
        retrieval_service=retrieval_service,
        embedding_provider=dependencies[1],
        evaluator=evaluator,
        k=5,
    )

    assert keyword_repository.search.call_count == 2

    for call in keyword_repository.search.call_args_list:
        assert call.kwargs["query_text"] == case.query
        assert call.kwargs["limit"] == 20
        assert "embedding" not in call.kwargs


def test_run_four_way_comparison_applies_metadata_filters_only_to_filtered_searches() -> (
    None
):
    dependencies = create_test_dependencies()

    (
        _,
        _,
        _,
        semantic_repository,
        keyword_repository,
        _,
        evaluator,
        *_,
    ) = dependencies

    run_four_way_comparison(
        cases=[create_case()],
        retrieval_service=dependencies[2],
        embedding_provider=dependencies[1],
        evaluator=evaluator,
        k=5,
    )

    expected_filters = RetrievalFilters(categories=("waste_recycling",))

    semantic_calls = semantic_repository.search.call_args_list
    keyword_calls = keyword_repository.search.call_args_list

    assert semantic_calls[0].kwargs.get("filters") is None
    assert semantic_calls[1].kwargs["filters"] == expected_filters

    assert keyword_calls[0].kwargs.get("filters") is None
    assert keyword_calls[1].kwargs["filters"] == expected_filters


def test_run_four_way_comparison_uses_candidate_limit_and_evaluation_cutoff() -> None:
    dependencies = create_test_dependencies()

    (
        _,
        _,
        retrieval_service,
        semantic_repository,
        keyword_repository,
        ranker,
        evaluator,
        *_,
    ) = dependencies

    run_four_way_comparison(
        cases=[create_case()],
        retrieval_service=retrieval_service,
        embedding_provider=dependencies[1],
        evaluator=evaluator,
        k=5,
    )

    for call in semantic_repository.search.call_args_list:
        assert call.kwargs["limit"] == 20

    for call in keyword_repository.search.call_args_list:
        assert call.kwargs["limit"] == 20

    for call in ranker.fuse.call_args_list:
        assert call.kwargs["limit"] == 5

    for call in evaluator.evaluate_query.call_args_list:
        assert call.kwargs["k"] == 5


def test_run_four_way_comparison_passes_correct_results_to_evaluator() -> None:
    dependencies = create_test_dependencies()

    (
        _,
        _,
        retrieval_service,
        _,
        _,
        _,
        evaluator,
        semantic_results,
        keyword_results,
        hybrid_results,
        _,
        _,
        filtered_hybrid_results,
    ) = dependencies

    run_four_way_comparison(
        cases=[create_case()],
        retrieval_service=retrieval_service,
        embedding_provider=dependencies[1],
        evaluator=evaluator,
        k=5,
    )

    calls = evaluator.evaluate_query.call_args_list

    assert calls[0].kwargs["results"] == semantic_results
    assert calls[1].kwargs["results"] == keyword_results
    assert calls[2].kwargs["results"] == hybrid_results
    assert calls[3].kwargs["results"] == filtered_hybrid_results

    for call in calls:
        assert call.kwargs["relevant_chunk_ids"] == {13, 29}


def test_run_four_way_comparison_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="At least one"):
        run_four_way_comparison(
            cases=[],
            retrieval_service=Mock(),
            embedding_provider=Mock(),
            evaluator=Mock(),
        )


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_run_four_way_comparison_rejects_invalid_k(k: int) -> None:
    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20

    with pytest.raises(ValueError, match="positive integer"):
        run_four_way_comparison(
            cases=[create_case()],
            retrieval_service=retrieval_service,
            embedding_provider=Mock(),
            evaluator=Mock(),
            k=k,
        )


def test_run_four_way_comparison_rejects_k_above_candidate_limit() -> None:
    retrieval_service = Mock()
    retrieval_service.candidate_limit = 5

    with pytest.raises(ValueError, match="candidate limit"):
        run_four_way_comparison(
            cases=[create_case()],
            retrieval_service=retrieval_service,
            embedding_provider=Mock(),
            evaluator=Mock(),
            k=6,
        )


def test_run_four_way_comparison_rejects_missing_category_mapping() -> None:
    provider = Mock()

    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20

    with pytest.raises(ValueError, match="No metadata category filter"):
        run_four_way_comparison(
            cases=[create_case(case_id="unknown_case")],
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=Mock(),
        )

    provider.embed.assert_not_called()


@pytest.mark.parametrize("embedding_response", [[], None, "invalid"])
def test_run_four_way_comparison_rejects_invalid_embedding_response(
    embedding_response: object,
) -> None:
    provider = Mock()
    provider.embed.return_value = embedding_response

    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20

    with pytest.raises(ValueError, match="exactly one embedding"):
        run_four_way_comparison(
            cases=[create_case()],
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=Mock(),
        )

    retrieval_service.semantic_repository.search.assert_not_called()


def test_run_four_way_comparison_rejects_multiple_embeddings() -> None:
    provider = Mock()
    provider.embed.return_value = [create_embedding(), create_embedding()]

    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20

    with pytest.raises(ValueError, match="exactly one embedding"):
        run_four_way_comparison(
            cases=[create_case()],
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=Mock(),
        )


def test_run_four_way_comparison_rejects_non_embedding_result() -> None:
    provider = Mock()
    provider.embed.return_value = ["invalid"]

    retrieval_service = Mock()
    retrieval_service.candidate_limit = 20

    with pytest.raises(TypeError, match="EmbeddingResult"):
        run_four_way_comparison(
            cases=[create_case()],
            retrieval_service=retrieval_service,
            embedding_provider=provider,
            evaluator=Mock(),
        )


def test_print_comparison_report_displays_all_four_strategies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = create_metrics()

    strategy = StrategyEvaluation(
        evaluations=[("garbage_collection", metrics)],
        summary=create_summary(),
    )

    comparison = FourWayBenchmarkComparison(
        semantic_only=strategy,
        keyword_only=strategy,
        hybrid_rrf=strategy,
        hybrid_rrf_filtered=strategy,
    )

    print_comparison_report(comparison, k=5)

    output = capsys.readouterr().out

    assert "Semantic-only" in output
    assert "Keyword-only" in output
    assert "Hybrid RRF" in output
    assert "Hybrid RRF + metadata filters" in output
    assert "garbage_collection" in output
    assert "Recall@5" in output
