from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievalFilters,
    RetrievedChunk,
)
from hamilton_assistant.retrieval.retrieval_service import RetrievalService


@pytest.fixture
def embedding_result():
    return EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=5,
    )


@pytest.fixture
def repositories():
    semantic = MagicMock()
    keyword = MagicMock()
    ranker = MagicMock()

    ranker.fuse.return_value = []

    return semantic, keyword, ranker


@pytest.fixture
def service(embedding_result, repositories):
    semantic, keyword, ranker = repositories
    provider = MagicMock()
    provider.embed.return_value = [embedding_result]

    return RetrievalService(
        embedding_provider=provider,
        semantic_repository=semantic,
        keyword_repository=keyword,
        ranker=ranker,
    )


def test_retrieve_calls_embedding_provider_once(
    service,
    embedding_result,
):
    service.retrieve("When is garbage collection?")

    service.embedding_provider.embed.assert_called_once_with(
        ["When is garbage collection?"]
    )


def test_retrieve_calls_both_search_repositories(
    service,
    embedding_result,
    repositories,
):
    semantic, keyword, _ = repositories

    service.retrieve("When is garbage collection?")

    semantic.search.assert_called_once_with(
        query_vector=embedding_result.vector,
        model=embedding_result.model,
        limit=30,
        filters=None,
    )
    keyword.search.assert_called_once_with(
        query_text="When is garbage collection?",
        limit=30,
        filters=None,
    )


def test_retrieve_passes_identical_metadata_filters_to_both_repositories(
    service,
    repositories,
):
    semantic, keyword, _ = repositories

    filters = RetrievalFilters(
        categories=("waste_recycling", "transportation"),
        source_urls=("https://www.hamilton.ca/home-neighbourhood/garbage-recycling",),
    )

    service.retrieve(
        "When is garbage collection?",
        filters=filters,
    )

    assert semantic.search.call_args.kwargs["filters"] is filters
    assert keyword.search.call_args.kwargs["filters"] is filters


def test_retrieve_rejects_invalid_filters_before_embedding(service):
    with pytest.raises(TypeError, match="RetrievalFilters"):
        service.retrieve(
            "When is garbage collection?",
            filters="invalid",  # type: ignore[arg-type]
        )

    service.embedding_provider.embed.assert_not_called()


def test_retrieve_passes_results_to_ranker(
    service,
    repositories,
):
    semantic, keyword, ranker = repositories
    semantic_results = [MagicMock(spec=RankedChunk)]
    keyword_results = [MagicMock(spec=RankedChunk)]

    semantic.search.return_value = semantic_results
    keyword.search.return_value = keyword_results

    service.retrieve("City recreation programs", limit=5)

    ranker.fuse.assert_called_once_with(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        limit=20,
    )


def test_retrieve_returns_hybrid_results(service, repositories):
    _, _, ranker = repositories

    chunk = RetrievedChunk(
        chunk_id=1,
        source_document_id=10,
        chunk_index=0,
        content="City waste collection information.",
        source_url="https://www.hamilton.ca/example",
        title="Waste collection",
        category="waste_recycling",
    )
    expected = [
        HybridRankedChunk(
            chunk=chunk,
            rank=1,
            score=1 / 61,
            semantic_rank=1,
            keyword_rank=None,
            final_selection_rank=1,
        )
    ]
    ranker.fuse.return_value = [
        HybridRankedChunk(
            chunk=chunk,
            rank=1,
            score=1 / 61,
            semantic_rank=1,
            keyword_rank=None,
        )
    ]

    result = service.retrieve("Waste collection")

    assert result == expected


def test_retrieve_uses_configured_candidate_limit(
    embedding_result,
    repositories,
):
    semantic, keyword, ranker = repositories
    semantic.search.return_value = []
    keyword.search.return_value = []

    provider = MagicMock()
    provider.embed.return_value = [embedding_result]

    service = RetrievalService(
        embedding_provider=provider,
        candidate_limit=30,
        semantic_repository=semantic,
        keyword_repository=keyword,
        ranker=ranker,
    )

    service.retrieve("Property tax", limit=10)

    assert semantic.search.call_args.kwargs["limit"] == 30
    assert keyword.search.call_args.kwargs["limit"] == 30
    assert ranker.fuse.call_args.kwargs["limit"] == 30
    assert service.candidate_limit == 30


def test_retrieve_rejects_empty_query(service):
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        service.retrieve("   ")


def test_retrieve_rejects_invalid_limit(service):
    with pytest.raises(TypeError, match="Limit must be an integer"):
        service.retrieve("Waste collection", limit=True)

    with pytest.raises(ValueError, match="Limit must be between"):
        service.retrieve("Waste collection", limit=0)


def test_retrieve_rejects_limit_above_candidate_limit(service):
    with pytest.raises(
        ValueError,
        match="cannot exceed the candidate limit",
    ):
        service.retrieve("Waste collection", limit=21)


def test_retrieve_rejects_missing_embedding(service):
    service.embedding_provider.embed.return_value = []

    with pytest.raises(
        ValueError,
        match="exactly one query embedding",
    ):
        service.retrieve("Waste collection")


def test_retrieve_rejects_multiple_embeddings(service, embedding_result):
    service.embedding_provider.embed.return_value = [
        embedding_result,
        embedding_result,
    ]

    with pytest.raises(
        ValueError,
        match="exactly one query embedding",
    ):
        service.retrieve("Waste collection")


def test_retrieve_rejects_non_embedding_result(service):
    service.embedding_provider.embed.return_value = ["invalid"]

    with pytest.raises(TypeError, match="EmbeddingResult"):
        service.retrieve("Waste collection")


def test_retrieve_rejects_non_list_embedding_response(service):
    service.embedding_provider.embed.return_value = None

    with pytest.raises(TypeError, match="must return a list"):
        service.retrieve("Waste collection")


def test_constructor_rejects_invalid_candidate_limit():
    provider = MagicMock()

    with pytest.raises(TypeError, match="Candidate limit must be an integer"):
        RetrievalService(
            embedding_provider=provider,
            candidate_limit=True,
        )

    with pytest.raises(ValueError, match="Candidate limit must be between"):
        RetrievalService(
            embedding_provider=provider,
            candidate_limit=0,
        )


def test_constructor_rejects_empty_tenant():
    with pytest.raises(ValueError, match="Tenant ID cannot be empty"):
        RetrievalService(
            embedding_provider=MagicMock(),
            tenant_id=" ",
        )


def test_constructor_rejects_invalid_provider():
    with pytest.raises(TypeError, match="implement embed"):
        RetrievalService(embedding_provider=object())


def make_reranking_candidates():
    """Create three distinct RRF candidates for reranking tests."""
    candidates = []

    for chunk_id in range(1, 4):
        chunk = RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=10,
            chunk_index=chunk_id - 1,
            content=f"City information document {chunk_id}.",
            source_url=f"https://www.hamilton.ca/example/{chunk_id}",
            title=f"Document {chunk_id}",
            category="waste_recycling",
        )

        candidates.append(
            HybridRankedChunk(
                chunk=chunk,
                rank=chunk_id,
                score=1 / (60 + chunk_id),
                semantic_rank=chunk_id,
                keyword_rank=None,
            )
        )

    return candidates


def selected_result_identity(results):
    """Return stable identity and selection rank for selected chunks."""
    return [
        (
            item.chunk.chunk_id,
            item.rank,
            item.final_selection_rank,
        )
        for item in results
    ]


def test_voyage_reranking_selects_results_in_provider_order(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    reranker = MagicMock()
    reranker.MODEL = "rerank-3"
    reranker.rerank.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(index=2, relevance_score=0.98),
            SimpleNamespace(index=0, relevance_score=0.85),
            SimpleNamespace(index=1, relevance_score=0.40),
        ],
        total_tokens=150,
    )
    service.reranker = reranker

    outcome = service.retrieve_detailed(
        "Which City information is most relevant?",
        limit=2,
    )

    assert [item.chunk.chunk_id for item in outcome.fused_results] == [1, 2, 3]
    assert [item.chunk.chunk_id for item in outcome.selected_results] == [3, 1]
    assert [item.rank for item in outcome.selected_results] == [1, 2]
    assert [item.final_selection_rank for item in outcome.selected_results] == [1, 2]

    assert outcome.reranking_model == "rerank-3"
    assert outcome.reranking_status == "success"
    assert outcome.reranking_tokens == 150
    assert outcome.reranking_latency_ms >= 0

    assert outcome.reranking_scores == [
        {
            "chunk_id": 3,
            "rank": 1,
            "relevance_score": 0.98,
            "cross_encoder_score": 0.98,
            "final_selection_rank": 1,
        },
        {
            "chunk_id": 1,
            "rank": 2,
            "relevance_score": 0.85,
            "cross_encoder_score": 0.85,
            "final_selection_rank": 2,
        },
        {
            "chunk_id": 2,
            "rank": 3,
            "relevance_score": 0.40,
            "cross_encoder_score": 0.40,
            "final_selection_rank": None,
        },
    ]

    reranker.rerank.assert_called_once_with(
        query="Which City information is most relevant?",
        documents=[
            (
                f"Document: {candidate.chunk.title}\n"
                f"Category: {candidate.chunk.category}\n\n"
                f"{candidate.chunk.content}"
            )
            for candidate in candidates
        ],
        top_k=3,
    )


def test_voyage_failure_falls_back_to_rrf_results(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    reranker = MagicMock()
    reranker.MODEL = "rerank-3"
    reranker.rerank.side_effect = RuntimeError("Voyage service unavailable")
    service.reranker = reranker

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert selected_result_identity(outcome.selected_results) == [
        (1, 1, 1),
        (2, 2, 2),
    ]
    assert outcome.reranking_model == "rerank-3"
    assert outcome.reranking_status == "fallback"
    assert outcome.reranking_latency_ms >= 0
    assert outcome.reranking_tokens == 0
    assert outcome.reranking_scores == []


def test_incomplete_voyage_response_falls_back_to_all_rrf_candidates(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    reranker = MagicMock()
    reranker.MODEL = "rerank-3"
    reranker.rerank.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(index=2, relevance_score=0.98),
            SimpleNamespace(index=0, relevance_score=0.85),
        ],
        total_tokens=150,
    )
    service.reranker = reranker

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert outcome.fused_results == candidates
    assert selected_result_identity(outcome.selected_results) == [
        (1, 1, 1),
        (2, 2, 2),
    ]

    assert outcome.reranking_status == "fallback"
    assert outcome.reranking_tokens == 150
    assert outcome.reranking_scores == []


def test_reranking_disabled_preserves_rrf_results(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert selected_result_identity(outcome.selected_results) == [
        (1, 1, 1),
        (2, 2, 2),
    ]
    assert outcome.reranking_status == "disabled"
    assert outcome.reranking_model is None
    assert outcome.reranking_latency_ms == 0
    assert outcome.reranking_tokens == 0
    assert outcome.reranking_scores == []


def test_voyage_failure_does_not_change_fused_candidates(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    reranker = MagicMock()
    reranker.MODEL = "rerank-3"
    reranker.rerank.side_effect = TimeoutError("Voyage request timed out")
    service.reranker = reranker

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert outcome.fused_results == candidates
    assert selected_result_identity(outcome.selected_results) == [
        (1, 1, 1),
        (2, 2, 2),
    ]

    # The original RRF ranks and scores remain unchanged.
    assert [item.rank for item in outcome.fused_results] == [1, 2, 3]
    assert [item.score for item in outcome.fused_results] == [
        candidate.score for candidate in candidates
    ]

    assert outcome.reranking_status == "fallback"


def test_direct_top_k_selection_does_not_apply_evidence_token_budget(
    service,
    repositories,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    # Deliberately set a budget below the size of the selected evidence.
    service.evidence_token_budget = 1

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert [item.chunk.chunk_id for item in outcome.selected_results] == [1, 2]
    assert [item.final_selection_rank for item in outcome.selected_results] == [
        1,
        2,
    ]

    assert outcome.evidence_tokens_used > service.evidence_token_budget
    assert outcome.evidence_selection["method"] == "ranked_top_k"
    assert outcome.evidence_selection["ranking_stage"] == "rrf"
    assert outcome.evidence_selection["token_budget_enforced"] is False
    assert outcome.evidence_selection["selected_count"] == 2
    assert outcome.evidence_selection["selected_chunk_ids"] == [1, 2]


def test_multi_query_retrieval_batches_embeddings_and_reranks_original_question(
    service,
    embedding_result,
    repositories,
):
    semantic, keyword, ranker = repositories

    primary_query = "What goes in Hamilton's green bin?"
    alternative_query = "Hamilton accepted food scraps and organics"

    def make_ranked_chunk(chunk_id, rank=1):
        chunk = RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=100 + chunk_id,
            chunk_index=0,
            content=f"Waste information for chunk {chunk_id}.",
            source_url=f"https://www.hamilton.ca/example/{chunk_id}",
            title=f"Waste document {chunk_id}",
            category="waste_recycling",
        )
        return RankedChunk(chunk=chunk, rank=rank, score=0.5)

    primary_semantic = [make_ranked_chunk(1)]
    alternative_semantic = [make_ranked_chunk(2)]
    primary_keyword = [make_ranked_chunk(3)]
    alternative_keyword = [make_ranked_chunk(4)]

    semantic.search.side_effect = [
        primary_semantic,
        alternative_semantic,
    ]
    keyword.search.side_effect = [
        primary_keyword,
        alternative_keyword,
    ]

    candidates = [
        HybridRankedChunk(
            chunk=result.chunk,
            rank=index,
            score=1 / 61,
        )
        for index, result in enumerate(
            [
                primary_semantic[0],
                alternative_semantic[0],
                primary_keyword[0],
                alternative_keyword[0],
            ],
            start=1,
        )
    ]
    ranker.fuse_rankings.return_value = candidates

    reranker = SimpleNamespace(
        MODEL="rerank-3",
        rerank=MagicMock(
            return_value=SimpleNamespace(
                results=[
                    SimpleNamespace(index=1, relevance_score=0.95),
                    SimpleNamespace(index=0, relevance_score=0.90),
                    SimpleNamespace(index=2, relevance_score=0.80),
                    SimpleNamespace(index=3, relevance_score=0.70),
                ],
                total_tokens=100,
            )
        ),
    )
    service.reranker = reranker

    service.embedding_provider.embed.return_value = [
        embedding_result,
        embedding_result,
    ]

    outcome = service.retrieve_detailed(
        query_text=primary_query,
        alternative_queries=[alternative_query],
        rerank_query=primary_query,
        limit=2,
    )

    service.embedding_provider.embed.assert_called_once_with(
        [primary_query, alternative_query]
    )

    assert semantic.search.call_count == 2
    assert keyword.search.call_count == 2

    assert [call.kwargs["query_text"] for call in keyword.search.call_args_list] == [
        primary_query,
        alternative_query,
    ]

    assert outcome.semantic_results == primary_semantic
    assert outcome.keyword_results == primary_keyword

    ranker.fuse_rankings.assert_called_once_with(
        semantic_rankings=[
            primary_semantic,
            alternative_semantic,
        ],
        keyword_rankings=[
            primary_keyword,
            alternative_keyword,
        ],
        limit=20,
    )

    reranker.rerank.assert_called_once_with(
        query=primary_query,
        documents=[
            (
                f"Document: {candidate.chunk.title}\n"
                f"Category: {candidate.chunk.category}\n\n"
                f"{candidate.chunk.content}"
            )
            for candidate in candidates
        ],
        top_k=4,
    )

    assert [item.chunk.chunk_id for item in outcome.selected_results] == [2, 1]
    assert outcome.reranking_status == "success"

    assert len(outcome.query_retrievals) == 2
    assert outcome.query_retrievals[0]["query_type"] == "primary"
    assert outcome.query_retrievals[1]["query_type"] == "alternative"

    diagnostics = str(outcome.query_retrievals)
    assert primary_query not in diagnostics
    assert alternative_query not in diagnostics


def test_multi_query_retrieval_deduplicates_empty_and_repeated_alternatives(
    service,
    repositories,
):
    _, _, ranker = repositories

    service.embedding_provider.embed.return_value = (
        service.embedding_provider.embed.return_value * 2
    )

    primary_query = "Hamilton green bin"
    service.retrieve_detailed(
        query_text=primary_query,
        alternative_queries=[
            "  Hamilton green bin  ",
            "",
            "Hamilton food scraps",
            "   ",
            "HAMILTON FOOD SCRAPS",
        ],
    )

    service.embedding_provider.embed.assert_called_once_with(
        [
            primary_query,
            "Hamilton food scraps",
        ]
    )

    assert len(service.embedding_provider.embed.call_args.args[0]) == 2
    ranker.fuse.assert_not_called()
    ranker.fuse_rankings.assert_called_once()

    assert len(ranker.fuse_rankings.call_args.kwargs["semantic_rankings"]) == 2
    assert len(ranker.fuse_rankings.call_args.kwargs["keyword_rankings"]) == 2


@pytest.mark.parametrize(
    "invalid_score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "invalid",
        True,
    ],
)
def test_invalid_voyage_scores_fall_back_to_rrf(
    service,
    repositories,
    invalid_score,
):
    _, _, ranker = repositories
    candidates = make_reranking_candidates()
    ranker.fuse.return_value = candidates

    reranker = MagicMock()
    reranker.MODEL = "rerank-3"
    reranker.rerank.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(index=0, relevance_score=invalid_score),
            SimpleNamespace(index=1, relevance_score=0.85),
            SimpleNamespace(index=2, relevance_score=0.40),
        ],
        total_tokens=100,
    )
    service.reranker = reranker

    outcome = service.retrieve_detailed(
        "City information",
        limit=2,
    )

    assert outcome.reranking_status == "fallback"
    assert outcome.reranking_scores == []
    assert [item.chunk.chunk_id for item in outcome.selected_results] == [1, 2]
