from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.retrieval.models import RankedChunk, RetrievalFilters
from hamilton_assistant.retrieval.semantic_repository import (
    SemanticSearchRepository,
)


@pytest.fixture
def query_vector() -> list[float]:
    return [0.1] * 1536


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
        0.15,
    )


def test_semantic_search_returns_ranked_chunks(
    query_vector: list[float],
    database_row: tuple,
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = [database_row]

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ) as mock_connection:
        repository = SemanticSearchRepository()
        results = repository.search(
            query_vector,
            model="text-embedding-3-small",
        )

    assert len(results) == 1
    assert isinstance(results[0], RankedChunk)
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.15)
    assert results[0].chunk.chunk_id == 1
    assert results[0].chunk.source_url.startswith("https://www.hamilton.ca")

    mock_connection.assert_called_once_with("hamilton-city")


def test_semantic_search_uses_runtime_connection(
    query_vector: list[float],
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ) as mock_connection:
        repository = SemanticSearchRepository(tenant_id="hamilton-city")
        repository.search(query_vector, model="text-embedding-3-small")

    mock_connection.assert_called_once_with("hamilton-city")


def test_semantic_search_applies_category_filter(
    query_vector: list[float],
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    filters = RetrievalFilters(categories=("waste_recycling",))

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ):
        repository = SemanticSearchRepository()
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            filters=filters,
        )

    parameters = connection.execute.call_args.args[1]

    assert parameters[2] == ["waste_recycling"]
    assert parameters[3] == ["waste_recycling"]
    assert "ANY(%s::text[])" in connection.execute.call_args.args[0]


def test_semantic_search_applies_source_url_filter(
    query_vector: list[float],
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    source_url = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"
    filters = RetrievalFilters(source_urls=(source_url,))

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ):
        repository = SemanticSearchRepository()
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            filters=filters,
        )

    parameters = connection.execute.call_args.args[1]

    assert parameters[4] == [source_url]
    assert parameters[5] == [source_url]


def test_semantic_search_applies_combined_filters(
    query_vector: list[float],
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    filters = RetrievalFilters(
        categories=("waste_recycling", "water_wastewater"),
        source_urls=("https://www.hamilton.ca/water",),
    )

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ):
        repository = SemanticSearchRepository()
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            filters=filters,
        )

    parameters = connection.execute.call_args.args[1]

    assert parameters[2] == ["waste_recycling", "water_wastewater"]
    assert parameters[4] == ["https://www.hamilton.ca/water"]


def test_semantic_search_without_filters_uses_empty_filter_arrays(
    query_vector: list[float],
) -> None:
    connection_context = MagicMock()
    connection = connection_context.__enter__.return_value
    connection.execute.return_value.fetchall.return_value = []

    with patch(
        "hamilton_assistant.retrieval.semantic_repository.get_connection",
        return_value=connection_context,
    ):
        repository = SemanticSearchRepository()
        repository.search(
            query_vector,
            model="text-embedding-3-small",
        )

    parameters = connection.execute.call_args.args[1]

    assert parameters[2] == []
    assert parameters[4] == []


def test_semantic_search_rejects_invalid_filters(
    query_vector: list[float],
) -> None:
    repository = SemanticSearchRepository()

    with pytest.raises(TypeError, match="RetrievalFilters"):
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            filters="waste_recycling",  # type: ignore[arg-type]
        )


def test_semantic_search_rejects_wrong_vector_dimensions() -> None:
    repository = SemanticSearchRepository()

    with pytest.raises(ValueError, match="1536"):
        repository.search(
            [0.1] * 100,
            model="text-embedding-3-small",
        )


def test_semantic_search_rejects_non_numeric_vector_values() -> None:
    repository = SemanticSearchRepository()

    vector = [0.1] * 1536
    vector[0] = True

    with pytest.raises(TypeError, match="numeric"):
        repository.search(vector, model="text-embedding-3-small")


def test_semantic_search_rejects_non_finite_vector_values() -> None:
    repository = SemanticSearchRepository()

    vector = [0.1] * 1536
    vector[0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        repository.search(vector, model="text-embedding-3-small")


def test_semantic_search_rejects_empty_model(
    query_vector: list[float],
) -> None:
    repository = SemanticSearchRepository()

    with pytest.raises(ValueError, match="model"):
        repository.search(query_vector, model=" ")


def test_semantic_search_rejects_invalid_limit(
    query_vector: list[float],
) -> None:
    repository = SemanticSearchRepository()

    with pytest.raises(ValueError, match="Limit"):
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            limit=0,
        )


def test_semantic_search_rejects_limit_above_maximum(
    query_vector: list[float],
) -> None:
    repository = SemanticSearchRepository()

    with pytest.raises(ValueError, match="Limit"):
        repository.search(
            query_vector,
            model="text-embedding-3-small",
            limit=101,
        )


def test_semantic_search_rejects_empty_tenant_id() -> None:
    with pytest.raises(ValueError, match="Tenant ID"):
        SemanticSearchRepository(tenant_id=" ")
