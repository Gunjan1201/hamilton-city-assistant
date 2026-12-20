from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.retrieval.keyword_repository import (
    KeywordSearchRepository,
)
from hamilton_assistant.retrieval.models import RankedChunk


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
