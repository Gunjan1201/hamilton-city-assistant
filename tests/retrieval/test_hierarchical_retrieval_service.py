from unittest.mock import MagicMock

import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.retrieval.hierarchical_models import (
    HybridRankedChild,
    RetrievedChild,
)
from hamilton_assistant.retrieval.hierarchical_retrieval_service import (
    HierarchicalRetrievalService,
)
from hamilton_assistant.retrieval.models import RetrievalFilters


@pytest.fixture
def embedding() -> EmbeddingResult:
    return EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.1] * 1536,
        dimensions=1536,
        token_count=5,
    )


@pytest.fixture
def fused_child() -> HybridRankedChild:
    child = RetrievedChild(
        child_chunk_id=10,
        parent_section_id=101,
        source_document_id=1,
        child_index=0,
        content="Garbage collection information",
        source_url="https://example.com/waste",
        title="Waste services",
        category="waste",
        metadata={},
    )

    return HybridRankedChild(
        child=child,
        rank=1,
        score=0.03,
        semantic_rank=1,
        keyword_rank=2,
        semantic_score=0.1,
        keyword_score=0.2,
    )


@pytest.fixture
def dependencies() -> dict[str, MagicMock]:
    return {
        "embedding_provider": MagicMock(),
        "semantic_repository": MagicMock(),
        "keyword_repository": MagicMock(),
        "parent_repository": MagicMock(),
        "ranker": MagicMock(),
        "expander": MagicMock(),
    }


def make_service(
    dependencies: dict[str, MagicMock],
    candidate_limit: int = 20,
) -> HierarchicalRetrievalService:
    return HierarchicalRetrievalService(
        embedding_provider=dependencies["embedding_provider"],
        candidate_limit=candidate_limit,
        semantic_repository=dependencies["semantic_repository"],
        keyword_repository=dependencies["keyword_repository"],
        parent_repository=dependencies["parent_repository"],
        ranker=dependencies["ranker"],
        expander=dependencies["expander"],
    )


def test_retrieve_embeds_query_and_delegates(
    dependencies: dict[str, MagicMock],
    embedding: EmbeddingResult,
) -> None:
    service = make_service(dependencies)
    expected = [MagicMock()]
    dependencies["embedding_provider"].embed.return_value = [embedding]
    dependencies["expander"].expand.return_value = expected

    results = service.retrieve("When is garbage collected?")

    dependencies["embedding_provider"].embed.assert_called_once_with(
        ["When is garbage collected?"]
    )
    dependencies["semantic_repository"].search.assert_called_once()
    dependencies["keyword_repository"].search.assert_called_once()
    assert results == expected


def test_retrieve_with_embedding_does_not_call_embedding_provider(
    dependencies: dict[str, MagicMock],
    embedding: EmbeddingResult,
    fused_child: HybridRankedChild,
) -> None:
    service = make_service(dependencies)
    dependencies["ranker"].fuse.return_value = [fused_child]
    dependencies["parent_repository"].get_by_child_ids.return_value = {101: MagicMock()}
    dependencies["expander"].expand.return_value = ["result"]

    results = service.retrieve_with_embedding(
        query_text="When is garbage collected?",
        embedding=embedding,
        limit=5,
    )

    dependencies["embedding_provider"].embed.assert_not_called()
    dependencies["semantic_repository"].search.assert_called_once_with(
        query_vector=embedding.vector,
        model=embedding.model,
        limit=20,
        filters=None,
    )
    dependencies["keyword_repository"].search.assert_called_once_with(
        query_text="When is garbage collected?",
        limit=20,
        filters=None,
    )
    dependencies["ranker"].fuse.assert_called_once_with(
        semantic_results=dependencies["semantic_repository"].search.return_value,
        keyword_results=dependencies["keyword_repository"].search.return_value,
        limit=20,
    )
    dependencies["parent_repository"].get_by_child_ids.assert_called_once_with([10])
    dependencies["expander"].expand.assert_called_once_with(
        fused_children=[fused_child],
        parents_by_id=dependencies["parent_repository"].get_by_child_ids.return_value,
        limit=5,
    )
    assert results == ["result"]


def test_passes_same_filters_to_both_repositories(
    dependencies: dict[str, MagicMock],
    embedding: EmbeddingResult,
    fused_child: HybridRankedChild,
) -> None:
    service = make_service(dependencies)
    filters = RetrievalFilters(categories=("waste",))
    dependencies["ranker"].fuse.return_value = [fused_child]
    dependencies["parent_repository"].get_by_child_ids.return_value = {}

    service.retrieve_with_embedding(
        query_text="garbage collection",
        embedding=embedding,
        filters=filters,
    )

    assert (
        dependencies["semantic_repository"].search.call_args.kwargs["filters"]
        is filters
    )
    assert (
        dependencies["keyword_repository"].search.call_args.kwargs["filters"] is filters
    )


def test_returns_empty_when_no_child_matches(
    dependencies: dict[str, MagicMock],
    embedding: EmbeddingResult,
) -> None:
    service = make_service(dependencies)
    dependencies["ranker"].fuse.return_value = []

    results = service.retrieve_with_embedding(
        query_text="garbage collection",
        embedding=embedding,
    )

    assert results == []
    dependencies["parent_repository"].get_by_child_ids.assert_not_called()
    dependencies["expander"].expand.assert_not_called()


def test_uses_configured_candidate_limit(
    dependencies: dict[str, MagicMock],
    embedding: EmbeddingResult,
) -> None:
    service = make_service(dependencies, candidate_limit=35)

    service.retrieve_with_embedding(
        query_text="garbage collection",
        embedding=embedding,
    )

    assert dependencies["semantic_repository"].search.call_args.kwargs["limit"] == 35
    assert dependencies["keyword_repository"].search.call_args.kwargs["limit"] == 35


@pytest.mark.parametrize("query", ["", "   "])
def test_rejects_empty_query(
    dependencies: dict[str, MagicMock],
    query: str,
) -> None:
    service = make_service(dependencies)

    with pytest.raises(ValueError):
        service.retrieve(query)


def test_rejects_non_string_query(
    dependencies: dict[str, MagicMock],
) -> None:
    service = make_service(dependencies)

    with pytest.raises(TypeError):
        service.retrieve(None)


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_rejects_invalid_limits(
    dependencies: dict[str, MagicMock],
    limit: int,
) -> None:
    service = make_service(dependencies)

    with pytest.raises(ValueError):
        service.retrieve("garbage collection", limit=limit)


@pytest.mark.parametrize("limit", [True, 1.5, "5"])
def test_rejects_invalid_limit_types(
    dependencies: dict[str, MagicMock],
    limit: object,
) -> None:
    service = make_service(dependencies)

    with pytest.raises(TypeError):
        service.retrieve("garbage collection", limit=limit)


def test_rejects_invalid_filters(
    dependencies: dict[str, MagicMock],
) -> None:
    service = make_service(dependencies)

    with pytest.raises(TypeError):
        service.retrieve("garbage collection", filters="waste")


def test_rejects_invalid_embedding(
    dependencies: dict[str, MagicMock],
) -> None:
    service = make_service(dependencies)

    with pytest.raises(TypeError):
        service.retrieve_with_embedding(
            query_text="garbage collection",
            embedding=None,
        )


def test_rejects_embedding_provider_returning_wrong_count(
    dependencies: dict[str, MagicMock],
) -> None:
    service = make_service(dependencies)
    dependencies["embedding_provider"].embed.return_value = []

    with pytest.raises(ValueError, match="exactly one embedding"):
        service.retrieve("garbage collection")


def test_rejects_invalid_candidate_limit(
    dependencies: dict[str, MagicMock],
) -> None:
    with pytest.raises(ValueError):
        make_service(dependencies, candidate_limit=0)


def test_rejects_invalid_candidate_limit_type(
    dependencies: dict[str, MagicMock],
) -> None:
    with pytest.raises(TypeError):
        make_service(dependencies, candidate_limit=True)
