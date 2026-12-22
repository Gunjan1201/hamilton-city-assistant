from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.retrieval.hierarchical_keyword_repository import (
    HierarchicalKeywordSearchRepository,
)
from hamilton_assistant.retrieval.hierarchical_models import (
    RankedChild,
    RetrievedChild,
)
from hamilton_assistant.retrieval.models import RetrievalFilters


@pytest.fixture
def repository() -> HierarchicalKeywordSearchRepository:
    return HierarchicalKeywordSearchRepository()


@pytest.fixture
def database_cursor() -> MagicMock:
    cursor = MagicMock()
    cursor.fetchall.return_value = [
        (
            101,
            10,
            1,
            0,
            "The City tests drinking water for lead.",
            "https://www.hamilton.ca/water",
            "Lead in Your Drinking Water",
            "water_wastewater",
            {"category": "water_wastewater"},
            0.75,
        )
    ]
    return cursor


def mock_database_connection(cursor: MagicMock) -> MagicMock:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value

    cursor_context = connection.cursor.return_value
    cursor_context.__enter__.return_value = cursor

    return connection_context


def test_search_returns_ranked_children(
    repository: HierarchicalKeywordSearchRepository,
    database_cursor: MagicMock,
) -> None:
    connection_context = mock_database_connection(database_cursor)

    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
        return_value=connection_context,
    ) as get_connection_mock:
        results = repository.search("drinking water lead")

    assert len(results) == 1
    assert isinstance(results[0], RankedChild)
    assert isinstance(results[0].child, RetrievedChild)

    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.75)

    assert results[0].child.child_chunk_id == 101
    assert results[0].child.parent_section_id == 10
    assert results[0].child.source_document_id == 1
    assert results[0].child.child_index == 0
    assert results[0].child.content == "The City tests drinking water for lead."
    assert results[0].child.title == "Lead in Your Drinking Water"
    assert results[0].child.category == "water_wastewater"

    get_connection_mock.assert_called_once_with("hamilton-city")


def test_search_uses_hierarchical_tables(
    repository: HierarchicalKeywordSearchRepository,
    database_cursor: MagicMock,
) -> None:
    connection_context = mock_database_connection(database_cursor)

    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
        return_value=connection_context,
    ):
        repository.search("drinking water lead")

    sql = database_cursor.execute.call_args.args[0]

    assert "document_child_chunks" in sql
    assert "document_parent_sections" in sql
    assert "source_documents" in sql
    assert "documents.is_active = TRUE" in sql
    assert "to_tsvector('english', child.content)" in sql
    assert "websearch_to_tsquery('english', %s)" in sql


def test_search_applies_category_and_source_url_filters(
    repository: HierarchicalKeywordSearchRepository,
    database_cursor: MagicMock,
) -> None:
    connection_context = mock_database_connection(database_cursor)

    filters = RetrievalFilters(
        categories=("water_wastewater",),
        source_urls=("https://www.hamilton.ca/water",),
    )

    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
        return_value=connection_context,
    ):
        repository.search("drinking water", filters=filters)

    params = database_cursor.execute.call_args.args[1]

    assert params[2] == ["water_wastewater"]
    assert params[3] == ["water_wastewater"]
    assert params[4] == ["https://www.hamilton.ca/water"]
    assert params[5] == ["https://www.hamilton.ca/water"]


def test_search_passes_requested_limit(
    repository: HierarchicalKeywordSearchRepository,
    database_cursor: MagicMock,
) -> None:
    connection_context = mock_database_connection(database_cursor)

    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
        return_value=connection_context,
    ):
        repository.search("drinking water", limit=7)

    params = database_cursor.execute.call_args.args[1]
    assert params[-1] == 7


def test_search_returns_empty_list_when_no_matches(
    repository: HierarchicalKeywordSearchRepository,
    database_cursor: MagicMock,
) -> None:
    database_cursor.fetchall.return_value = []
    connection_context = mock_database_connection(database_cursor)

    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
        return_value=connection_context,
    ):
        results = repository.search("drinking water")

    assert results == []


@pytest.mark.parametrize("query_text", ["", "   ", "!!!", "???"])
def test_search_returns_empty_list_for_queries_without_terms(
    repository: HierarchicalKeywordSearchRepository,
    query_text: str,
) -> None:
    with patch(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository.get_connection",
    ) as get_connection_mock:
        results = repository.search(query_text)

    assert results == []
    get_connection_mock.assert_not_called()


def test_search_builds_or_query() -> None:
    result = HierarchicalKeywordSearchRepository._build_search_query(
        "drinking water lead"
    )

    assert result == "drinking OR water OR lead"


@pytest.mark.parametrize("query_text", [None, 123, True])
def test_search_rejects_invalid_query_types(
    repository: HierarchicalKeywordSearchRepository,
    query_text: object,
) -> None:
    with pytest.raises(TypeError):
        repository.search(query_text)  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [0, -1, 101, 1.5, True])
def test_search_rejects_invalid_limits(
    repository: HierarchicalKeywordSearchRepository,
    limit: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        repository.search(
            "drinking water",
            limit=limit,  # type: ignore[arg-type]
        )


def test_search_rejects_invalid_filters(
    repository: HierarchicalKeywordSearchRepository,
) -> None:
    with pytest.raises(TypeError):
        repository.search(
            "drinking water",
            filters=object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("tenant_id", ["", "   ", None])
def test_repository_rejects_invalid_tenant_ids(tenant_id: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        HierarchicalKeywordSearchRepository(
            tenant_id=tenant_id,  # type: ignore[arg-type]
        )
