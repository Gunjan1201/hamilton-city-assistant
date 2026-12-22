import pytest

from hamilton_assistant.retrieval.hierarchical_models import (
    HierarchicalSearchResult,
    HybridRankedChild,
    RankedChild,
    RetrievedChild,
    RetrievedParentSection,
)


@pytest.fixture
def child() -> RetrievedChild:
    return RetrievedChild(
        child_chunk_id=101,
        parent_section_id=10,
        source_document_id=1,
        child_index=0,
        content="The City tests drinking water for lead.",
        source_url="https://www.hamilton.ca/water",
        title="Lead in Your Drinking Water",
        category="water_wastewater",
        metadata={"category": "water_wastewater"},
    )


@pytest.fixture
def parent() -> RetrievedParentSection:
    return RetrievedParentSection(
        parent_section_id=10,
        source_document_id=1,
        section_index=0,
        heading="Testing drinking water for lead",
        heading_level=2,
        heading_path=(
            "Lead in Your Drinking Water",
            "Testing drinking water for lead",
        ),
        content=(
            "Testing drinking water for lead. "
            "The City provides information about testing."
        ),
        source_url="https://www.hamilton.ca/water",
        title="Lead in Your Drinking Water",
        category="water_wastewater",
    )


def test_retrieved_child_stores_child_metadata(
    child: RetrievedChild,
) -> None:
    assert child.child_chunk_id == 101
    assert child.parent_section_id == 10
    assert child.source_document_id == 1
    assert child.category == "water_wastewater"


def test_ranked_child_stores_retrieval_rank(
    child: RetrievedChild,
) -> None:
    result = RankedChild(child=child, rank=1, score=0.15)

    assert result.child == child
    assert result.rank == 1
    assert result.score == pytest.approx(0.15)


def test_hybrid_ranked_child_stores_both_search_rankings(
    child: RetrievedChild,
) -> None:
    result = HybridRankedChild(
        child=child,
        rank=1,
        score=0.032,
        semantic_rank=2,
        keyword_rank=1,
        semantic_score=0.15,
        keyword_score=0.75,
    )

    assert result.semantic_rank == 2
    assert result.keyword_rank == 1
    assert result.semantic_score == pytest.approx(0.15)
    assert result.keyword_score == pytest.approx(0.75)


def test_retrieved_parent_preserves_heading_hierarchy(
    parent: RetrievedParentSection,
) -> None:
    assert parent.heading == "Testing drinking water for lead"
    assert parent.heading_path == (
        "Lead in Your Drinking Water",
        "Testing drinking water for lead",
    )
    assert "The City provides information" in parent.content


def test_hierarchical_search_result_combines_parent_and_child(
    parent: RetrievedParentSection,
    child: RetrievedChild,
) -> None:
    result = HierarchicalSearchResult(
        parent=parent,
        matching_child=child,
        rank=1,
        score=0.03,
        semantic_rank=1,
        keyword_rank=2,
    )

    assert result.parent == parent
    assert result.matching_child == child
    assert result.rank == 1


def test_hierarchical_search_result_rejects_mismatched_parent(
    parent: RetrievedParentSection,
    child: RetrievedChild,
) -> None:
    mismatched_child = RetrievedChild(
        child_chunk_id=102,
        parent_section_id=99,
        source_document_id=1,
        child_index=0,
        content="Different section.",
        source_url=child.source_url,
        title=child.title,
        category=child.category,
    )

    with pytest.raises(ValueError, match="belong together"):
        HierarchicalSearchResult(
            parent=parent,
            matching_child=mismatched_child,
            rank=1,
            score=0.03,
        )


def test_retrieved_child_rejects_invalid_id() -> None:
    with pytest.raises(ValueError, match="positive"):
        RetrievedChild(
            child_chunk_id=0,
            parent_section_id=10,
            source_document_id=1,
            child_index=0,
            content="Test content.",
            source_url="https://www.hamilton.ca",
            title="Test",
            category="test",
        )


def test_ranked_child_rejects_invalid_rank(
    child: RetrievedChild,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        RankedChild(child=child, rank=0, score=0.1)


def test_retrieved_parent_rejects_invalid_heading_level(
    parent: RetrievedParentSection,
) -> None:
    with pytest.raises(ValueError, match="heading_level"):
        RetrievedParentSection(
            **{
                **{
                    field: getattr(parent, field)
                    for field in parent.__dataclass_fields__
                },
                "heading_level": 7,
            }
        )


def test_hierarchical_search_result_rejects_negative_score(
    parent: RetrievedParentSection,
    child: RetrievedChild,
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        HierarchicalSearchResult(
            parent=parent,
            matching_child=child,
            rank=1,
            score=-0.1,
        )
