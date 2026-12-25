from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.retrieval.keyword_repository import (
    KeywordSearchRepository,
)
from hamilton_assistant.retrieval.models import RankedChunk, RetrievalFilters


@pytest.fixture
def database_row() -> tuple:
    return (
        1,
        10,
        0,
        "Information about garbage collection.",
        "https://www.hamilton.ca/home-neighbourhood/garbage-recycling",
        "Garbage and Recycling",
        "waste_recycling",
        {"category": "waste_recycling"},
        0.75,
    )


@pytest.fixture
def mock_database() -> tuple[MagicMock, MagicMock]:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    return connection_context, connection


def test_keyword_search_returns_ranked_chunks(database_row: tuple) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = [database_row]

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ) as mock_connection:
        repository = KeywordSearchRepository()
        results = repository.search("garbage collection")

    assert len(results) == 1
    assert isinstance(results[0], RankedChunk)
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.75)
    assert results[0].chunk.chunk_id == 1
    assert results[0].chunk.source_url.startswith("https://www.hamilton.ca")
    assert results[0].chunk.category == "waste_recycling"

    mock_connection.assert_called_once_with("hamilton-city")


def test_keyword_search_returns_empty_list_when_no_matches() -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        results = KeywordSearchRepository().search("unmatched search phrase")

    assert results == []


def test_keyword_search_uses_runtime_connection() -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ) as mock_connection:
        repository = KeywordSearchRepository(tenant_id="hamilton-city")
        repository.search("garbage collection")

    mock_connection.assert_called_once_with("hamilton-city")


def test_keyword_search_weights_heading_title_and_content(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, connection = mock_database

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        KeywordSearchRepository().search("green bin accepted items")

    query, parameters = connection.execute.call_args.args

    assert "heading_path" in query
    assert "jsonb_array_elements_text" in query
    assert "setweight" in query
    assert "'A'" in query
    assert "'B'" in query
    assert "'C'" in query
    assert "documents.title" in query
    assert "chunks.content" in query
    assert "ts_rank_cd" in query

    assert parameters[0] == "green OR bin OR accepted OR items"
    assert parameters[5] == 10


def test_keyword_search_applies_category_filter(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, connection = mock_database

    filters = RetrievalFilters(categories=("waste_recycling",))

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        KeywordSearchRepository().search("garbage", filters=filters)

    query, parameters = connection.execute.call_args.args

    assert "cardinality(%s::text[])" in query
    assert parameters[1] == ["waste_recycling"]
    assert parameters[2] == ["waste_recycling"]


def test_keyword_search_applies_source_url_filter(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, connection = mock_database

    source_url = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"
    filters = RetrievalFilters(source_urls=(source_url,))

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        KeywordSearchRepository().search("garbage", filters=filters)

    query, parameters = connection.execute.call_args.args

    assert "documents.source_url = ANY(%s::text[])" in query
    assert parameters[3] == [source_url]
    assert parameters[4] == [source_url]


def test_keyword_search_applies_combined_filters(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, connection = mock_database

    source_url = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"
    filters = RetrievalFilters(
        categories=("waste_recycling",),
        source_urls=(source_url,),
    )

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        KeywordSearchRepository().search("garbage", filters=filters)

    _, parameters = connection.execute.call_args.args

    assert parameters[1] == ["waste_recycling"]
    assert parameters[2] == ["waste_recycling"]
    assert parameters[3] == [source_url]
    assert parameters[4] == [source_url]


def test_keyword_search_without_filters_uses_empty_filter_arrays(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, connection = mock_database

    with patch(
        "hamilton_assistant.retrieval.keyword_repository.get_connection",
        return_value=connection_context,
    ):
        KeywordSearchRepository().search("garbage")

    _, parameters = connection.execute.call_args.args

    assert parameters[1] == []
    assert parameters[2] == []
    assert parameters[3] == []
    assert parameters[4] == []


def test_keyword_search_rejects_invalid_filters(
    mock_database: tuple[MagicMock, MagicMock],
) -> None:
    connection_context, _ = mock_database

    with (
        patch(
            "hamilton_assistant.retrieval.keyword_repository.get_connection",
            return_value=connection_context,
        ),
        pytest.raises(TypeError, match="RetrievalFilters"),
    ):
        KeywordSearchRepository().search(
            "garbage",
            filters="invalid",  # type: ignore[arg-type]
        )


def test_keyword_search_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query"):
        KeywordSearchRepository().search(" ")


def test_keyword_search_rejects_non_string_query() -> None:
    with pytest.raises(ValueError, match="query"):
        KeywordSearchRepository().search(None)  # type: ignore[arg-type]


def test_keyword_search_rejects_invalid_limit() -> None:
    with pytest.raises(ValueError, match="Limit"):
        KeywordSearchRepository().search("garbage", limit=0)


def test_keyword_search_rejects_limit_above_maximum() -> None:
    with pytest.raises(ValueError, match="Limit"):
        KeywordSearchRepository().search("garbage", limit=101)


def test_keyword_search_rejects_non_integer_limit() -> None:
    with pytest.raises(TypeError, match="integer"):
        KeywordSearchRepository().search("garbage", limit=1.5)  # type: ignore[arg-type]


def test_keyword_search_rejects_empty_tenant_id() -> None:
    with pytest.raises(ValueError, match="Tenant ID"):
        KeywordSearchRepository(tenant_id=" ")
