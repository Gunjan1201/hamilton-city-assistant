import pytest

from hamilton_assistant.retrieval.hierarchical_hybrid_ranker import (
    HierarchicalReciprocalRankFusion,
)
from hamilton_assistant.retrieval.hierarchical_models import (
    RankedChild,
    RetrievedChild,
)


def make_ranked_child(
    child_id: int,
    rank: int,
    score: float,
) -> RankedChild:
    child = RetrievedChild(
        child_chunk_id=child_id,
        parent_section_id=child_id + 100,
        source_document_id=1,
        child_index=0,
        content=f"Child content {child_id}",
        source_url=f"https://example.com/{child_id}",
        title="Test document",
        category="waste",
        metadata={},
    )

    return RankedChild(child=child, rank=rank, score=score)


def test_fuses_semantic_and_keyword_results() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    semantic = [
        make_ranked_child(1, 1, 0.1),
        make_ranked_child(2, 2, 0.2),
    ]
    keyword = [
        make_ranked_child(2, 1, 0.8),
        make_ranked_child(3, 2, 0.6),
    ]

    results = ranker.fuse(semantic, keyword)

    assert [result.child.child_chunk_id for result in results] == [2, 1, 3]
    assert results[0].semantic_rank == 2
    assert results[0].keyword_rank == 1
    assert results[1].semantic_rank == 1
    assert results[1].keyword_rank is None
    assert results[2].semantic_rank is None
    assert results[2].keyword_rank == 2


def test_rrf_score_uses_reciprocal_rank_formula() -> None:
    ranker = HierarchicalReciprocalRankFusion(k=60)

    results = ranker.fuse(
        [make_ranked_child(1, 1, 0.1)],
        [make_ranked_child(1, 2, 0.8)],
    )

    expected = (1 / 61) + (1 / 62)

    assert results[0].score == pytest.approx(expected)


def test_preserves_original_retrieval_scores() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    results = ranker.fuse(
        [make_ranked_child(1, 1, 0.15)],
        [make_ranked_child(1, 1, 0.75)],
    )

    assert results[0].semantic_score == 0.15
    assert results[0].keyword_score == 0.75


def test_assigns_new_ranks_after_fusion() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    results = ranker.fuse(
        [
            make_ranked_child(1, 1, 0.1),
            make_ranked_child(2, 2, 0.2),
        ],
        [
            make_ranked_child(2, 1, 0.8),
            make_ranked_child(1, 2, 0.6),
        ],
    )

    assert [result.rank for result in results] == [1, 2]


def test_respects_result_limit() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    results = ranker.fuse(
        [
            make_ranked_child(1, 1, 0.1),
            make_ranked_child(2, 2, 0.2),
            make_ranked_child(3, 3, 0.3),
        ],
        [],
        limit=2,
    )

    assert len(results) == 2


def test_empty_inputs_return_empty_results() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    assert ranker.fuse([], []) == []


def test_rejects_duplicate_semantic_child_ids() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    semantic = [
        make_ranked_child(1, 1, 0.1),
        make_ranked_child(1, 2, 0.2),
    ]

    with pytest.raises(ValueError, match="Duplicate child ID"):
        ranker.fuse(semantic, [])


def test_rejects_duplicate_keyword_child_ids() -> None:
    ranker = HierarchicalReciprocalRankFusion()

    keyword = [
        make_ranked_child(1, 1, 0.1),
        make_ranked_child(1, 2, 0.2),
    ]

    with pytest.raises(ValueError, match="Duplicate child ID"):
        ranker.fuse([], keyword)


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_invalid_limits(limit: int) -> None:
    ranker = HierarchicalReciprocalRankFusion()

    with pytest.raises(ValueError):
        ranker.fuse([], [], limit=limit)


@pytest.mark.parametrize("limit", [True, 1.5, "5"])
def test_rejects_invalid_limit_types(limit: object) -> None:
    ranker = HierarchicalReciprocalRankFusion()

    with pytest.raises(TypeError):
        ranker.fuse([], [], limit=limit)


def test_rejects_invalid_k() -> None:
    with pytest.raises(ValueError):
        HierarchicalReciprocalRankFusion(k=0)


def test_rejects_invalid_k_type() -> None:
    with pytest.raises(TypeError):
        HierarchicalReciprocalRankFusion(k=True)
