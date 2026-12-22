import pytest

from hamilton_assistant.retrieval.hierarchical_expander import (
    HierarchicalResultExpander,
)
from hamilton_assistant.retrieval.hierarchical_models import (
    HybridRankedChild,
    RetrievedChild,
    RetrievedParentSection,
)


def make_child(
    child_id: int,
    parent_id: int,
    source_document_id: int = 1,
) -> RetrievedChild:
    return RetrievedChild(
        child_chunk_id=child_id,
        parent_section_id=parent_id,
        source_document_id=source_document_id,
        child_index=child_id,
        content=f"Matching child {child_id}",
        source_url="https://example.com/waste",
        title="Waste services",
        category="waste",
        metadata={},
    )


def make_parent(
    parent_id: int,
    source_document_id: int = 1,
) -> RetrievedParentSection:
    return RetrievedParentSection(
        parent_section_id=parent_id,
        source_document_id=source_document_id,
        section_index=parent_id,
        heading=f"Section {parent_id}",
        heading_level=2,
        heading_path=["Waste services", f"Section {parent_id}"],
        content=f"Full parent section {parent_id}",
        source_url="https://example.com/waste",
        title="Waste services",
        category="waste",
        metadata={},
    )


def make_fused_child(
    child_id: int,
    parent_id: int,
    rank: int,
    score: float,
    source_document_id: int = 1,
) -> HybridRankedChild:
    return HybridRankedChild(
        child=make_child(child_id, parent_id, source_document_id),
        rank=rank,
        score=score,
        semantic_rank=rank,
        keyword_rank=None,
        semantic_score=0.1,
        keyword_score=None,
    )


@pytest.fixture
def expander() -> HierarchicalResultExpander:
    return HierarchicalResultExpander()


def test_expands_child_into_parent_section(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [make_fused_child(10, 101, 1, 0.03)]
    parents = {101: make_parent(101)}

    results = expander.expand(fused, parents)

    assert len(results) == 1
    assert results[0].parent.parent_section_id == 101
    assert results[0].parent.content == "Full parent section 101"
    assert results[0].matching_child.child_chunk_id == 10
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(0.03)


def test_deduplicates_multiple_children_from_same_parent(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 101, 1, 0.04),
        make_fused_child(11, 101, 2, 0.03),
        make_fused_child(12, 102, 3, 0.02),
    ]
    parents = {
        101: make_parent(101),
        102: make_parent(102),
    }

    results = expander.expand(fused, parents)

    assert len(results) == 2
    assert [result.parent.parent_section_id for result in results] == [
        101,
        102,
    ]
    assert results[0].matching_child.child_chunk_id == 10
    assert results[1].matching_child.child_chunk_id == 12


def test_preserves_first_matching_child_details(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 101, 1, 0.04),
        make_fused_child(11, 101, 2, 0.03),
    ]
    parents = {101: make_parent(101)}

    result = expander.expand(fused, parents)[0]

    assert result.semantic_rank == 1
    assert result.keyword_rank is None
    assert result.semantic_score == 0.1
    assert result.keyword_score is None


def test_skips_children_with_missing_parents(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 999, 1, 0.04),
        make_fused_child(11, 101, 2, 0.03),
    ]
    parents = {101: make_parent(101)}

    results = expander.expand(fused, parents)

    assert len(results) == 1
    assert results[0].parent.parent_section_id == 101
    assert results[0].rank == 1


def test_assigns_sequential_ranks_after_deduplication(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 101, 1, 0.04),
        make_fused_child(11, 101, 2, 0.03),
        make_fused_child(12, 102, 3, 0.02),
    ]
    parents = {
        101: make_parent(101),
        102: make_parent(102),
    }

    results = expander.expand(fused, parents)

    assert [result.rank for result in results] == [1, 2]


def test_respects_unique_parent_limit(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 101, 1, 0.04),
        make_fused_child(11, 101, 2, 0.03),
        make_fused_child(12, 102, 3, 0.02),
        make_fused_child(13, 103, 4, 0.01),
    ]
    parents = {
        101: make_parent(101),
        102: make_parent(102),
        103: make_parent(103),
    }

    results = expander.expand(fused, parents, limit=2)

    assert len(results) == 2
    assert [result.parent.parent_section_id for result in results] == [
        101,
        102,
    ]


def test_empty_inputs_return_empty_results(
    expander: HierarchicalResultExpander,
) -> None:
    assert expander.expand([], {}) == []


def test_rejects_invalid_fused_results_type(
    expander: HierarchicalResultExpander,
) -> None:
    with pytest.raises(TypeError):
        expander.expand(None, {})


def test_rejects_invalid_parent_mapping_type(
    expander: HierarchicalResultExpander,
) -> None:
    with pytest.raises(TypeError):
        expander.expand([], None)


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_invalid_limits(
    expander: HierarchicalResultExpander,
    limit: int,
) -> None:
    with pytest.raises(ValueError):
        expander.expand([], {}, limit=limit)


def test_rejects_invalid_limit_type(
    expander: HierarchicalResultExpander,
) -> None:
    with pytest.raises(TypeError):
        expander.expand([], {}, limit=True)


def test_rejects_duplicate_child_ids(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [
        make_fused_child(10, 101, 1, 0.04),
        make_fused_child(10, 102, 2, 0.03),
    ]
    parents = {
        101: make_parent(101),
        102: make_parent(102),
    }

    with pytest.raises(ValueError, match="Duplicate child ID"):
        expander.expand(fused, parents)


def test_rejects_child_and_parent_document_mismatch(
    expander: HierarchicalResultExpander,
) -> None:
    fused = [make_fused_child(10, 101, 1, 0.04)]
    parents = {101: make_parent(101, source_document_id=2)}

    with pytest.raises(ValueError, match="same source document"):
        expander.expand(fused, parents)


def test_rejects_parent_mapping_key_mismatch(
    expander: HierarchicalResultExpander,
) -> None:
    with pytest.raises(ValueError, match="must match"):
        expander.expand([], {999: make_parent(101)})
