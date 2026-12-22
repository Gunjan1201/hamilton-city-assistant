from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.retrieval.hierarchical_models import (
    RetrievedParentSection,
)
from hamilton_assistant.retrieval.hierarchical_parent_repository import (
    HierarchicalParentRepository,
)


@pytest.fixture
def repository() -> HierarchicalParentRepository:
    return HierarchicalParentRepository()


@pytest.fixture
def parent_row() -> tuple:
    return (
        101,
        1,
        0,
        "Waste collection",
        2,
        ["Waste services", "Waste collection"],
        "Garbage collection information.",
        {"section_type": "heading"},
        "https://www.hamilton.ca/waste",
        "Waste services",
        "waste",
    )


def test_get_by_child_ids_returns_parent_sections(
    repository: HierarchicalParentRepository,
    parent_row: tuple,
) -> None:
    connection = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = [parent_row]
    connection.cursor.return_value.__enter__.return_value = cursor

    with patch(
        "hamilton_assistant.retrieval.hierarchical_parent_repository.get_connection",
    ) as get_connection:
        get_connection.return_value.__enter__.return_value = connection

        results = repository.get_by_child_ids([10])

    assert 101 in results
    assert isinstance(results[101], RetrievedParentSection)
    assert results[101].heading == "Waste collection"
    assert results[101].source_document_id == 1
    assert results[101].content == "Garbage collection information."
    cursor.execute.assert_called_once()
    assert cursor.execute.call_args.args[1] == ([10],)


def test_get_by_child_ids_returns_empty_dict_for_empty_input(
    repository: HierarchicalParentRepository,
) -> None:
    with patch(
        "hamilton_assistant.retrieval.hierarchical_parent_repository.get_connection",
    ) as get_connection:
        assert repository.get_by_child_ids([]) == {}

    get_connection.assert_not_called()


def test_get_by_child_ids_returns_multiple_sections(
    repository: HierarchicalParentRepository,
    parent_row: tuple,
) -> None:
    second_row = (
        102,
        2,
        1,
        "Recycling",
        2,
        ["Waste services", "Recycling"],
        "Recycling information.",
        {},
        "https://www.hamilton.ca/recycling",
        "Waste services",
        "waste",
    )

    connection = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = [parent_row, second_row]
    connection.cursor.return_value.__enter__.return_value = cursor

    with patch(
        "hamilton_assistant.retrieval.hierarchical_parent_repository.get_connection",
    ) as get_connection:
        get_connection.return_value.__enter__.return_value = connection

        results = repository.get_by_child_ids([10, 11])

    assert set(results) == {101, 102}
    assert results[102].heading == "Recycling"


@pytest.mark.parametrize("child_ids", [None, "10", 10])
def test_rejects_invalid_child_id_collection(
    repository: HierarchicalParentRepository,
    child_ids: object,
) -> None:
    with pytest.raises(TypeError):
        repository.get_by_child_ids(child_ids)


@pytest.mark.parametrize("child_id", [True, 1.5, "10", None])
def test_rejects_invalid_child_id_types(
    repository: HierarchicalParentRepository,
    child_id: object,
) -> None:
    with pytest.raises(TypeError):
        repository.get_by_child_ids([child_id])


@pytest.mark.parametrize("child_id", [0, -1])
def test_rejects_non_positive_child_ids(
    repository: HierarchicalParentRepository,
    child_id: int,
) -> None:
    with pytest.raises(ValueError):
        repository.get_by_child_ids([child_id])


def test_rejects_duplicate_child_ids(
    repository: HierarchicalParentRepository,
) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        repository.get_by_child_ids([10, 10])


def test_rejects_invalid_tenant_id() -> None:
    with pytest.raises(ValueError):
        HierarchicalParentRepository(tenant_id="   ")

    with pytest.raises(TypeError):
        HierarchicalParentRepository(tenant_id=123)
