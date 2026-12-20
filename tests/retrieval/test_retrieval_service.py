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
        limit=20,
        filters=None,
    )
    keyword.search.assert_called_once_with(
        query_text="When is garbage collection?",
        limit=20,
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
        limit=5,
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
        )
    ]
    ranker.fuse.return_value = expected

    result = service.retrieve("Waste collection")

    assert result == expected


def test_retrieve_uses_configured_candidate_limit(
    embedding_result,
    repositories,
):
    semantic, keyword, _ = repositories
    semantic.search.return_value = []
    keyword.search.return_value = []

    provider = MagicMock()
    provider.embed.return_value = [embedding_result]

    service = RetrievalService(
        embedding_provider=provider,
        candidate_limit=30,
        semantic_repository=semantic,
        keyword_repository=keyword,
    )

    service.retrieve("Property tax", limit=10)

    assert semantic.search.call_args.kwargs["limit"] == 30
    assert keyword.search.call_args.kwargs["limit"] == 30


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
