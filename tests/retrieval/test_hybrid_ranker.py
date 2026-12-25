import pytest

from hamilton_assistant.retrieval.hybrid_ranker import ReciprocalRankFusion
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievedChunk,
)


@pytest.fixture
def chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=1,
            source_document_id=10,
            chunk_index=0,
            content="Garbage collection information.",
            source_url="https://www.hamilton.ca/waste",
            title="Garbage Collection",
            category="waste_recycling",
        ),
        RetrievedChunk(
            chunk_id=2,
            source_document_id=20,
            chunk_index=0,
            content="Recycling information.",
            source_url="https://www.hamilton.ca/recycling",
            title="Recycling",
            category="waste_recycling",
        ),
        RetrievedChunk(
            chunk_id=3,
            source_document_id=30,
            chunk_index=0,
            content="Waste disposal information.",
            source_url="https://www.hamilton.ca/disposal",
            title="Waste Disposal",
            category="waste_recycling",
        ),
    ]


def test_fuse_combines_semantic_and_keyword_results(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [
        RankedChunk(chunks[0], rank=1, score=0.10),
        RankedChunk(chunks[1], rank=2, score=0.20),
    ]
    keyword = [
        RankedChunk(chunks[1], rank=1, score=0.80),
        RankedChunk(chunks[2], rank=2, score=0.60),
    ]

    results = ReciprocalRankFusion().fuse(semantic, keyword)

    assert len(results) == 3
    assert all(isinstance(item, HybridRankedChunk) for item in results)

    # Chunk 2 appears in both retrieval lists and should rank first.
    assert results[0].chunk.chunk_id == 2
    assert results[0].semantic_rank == 2
    assert results[0].keyword_rank == 1

    assert results[1].chunk.chunk_id == 1
    assert results[1].semantic_rank == 1
    assert results[1].keyword_rank is None

    assert results[2].chunk.chunk_id == 3
    assert results[2].semantic_rank is None
    assert results[2].keyword_rank == 2


def test_fuse_calculates_rrf_score(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [RankedChunk(chunks[0], rank=2, score=0.15)]
    keyword = [RankedChunk(chunks[0], rank=3, score=0.75)]

    results = ReciprocalRankFusion(k=60).fuse(semantic, keyword)

    expected_score = (1 / 62) + (1 / 63)

    assert results[0].score == pytest.approx(expected_score)


def test_fuse_preserves_original_retrieval_scores(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [RankedChunk(chunks[0], rank=1, score=0.12)]
    keyword = [RankedChunk(chunks[0], rank=2, score=0.85)]

    result = ReciprocalRankFusion().fuse(semantic, keyword)[0]

    assert result.semantic_score == pytest.approx(0.12)
    assert result.keyword_score == pytest.approx(0.85)


def test_fuse_supports_semantic_results_only(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [RankedChunk(chunks[0], rank=1, score=0.10)]

    results = ReciprocalRankFusion().fuse(semantic, [])

    assert len(results) == 1
    assert results[0].semantic_rank == 1
    assert results[0].keyword_rank is None


def test_fuse_supports_keyword_results_only(
    chunks: list[RetrievedChunk],
) -> None:
    keyword = [RankedChunk(chunks[0], rank=1, score=0.75)]

    results = ReciprocalRankFusion().fuse([], keyword)

    assert len(results) == 1
    assert results[0].semantic_rank is None
    assert results[0].keyword_rank == 1


def test_fuse_returns_empty_when_both_result_lists_are_empty() -> None:
    results = ReciprocalRankFusion().fuse([], [])

    assert results == []


def test_fuse_respects_result_limit(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [
        RankedChunk(chunk, rank=index, score=0.1)
        for index, chunk in enumerate(chunks, start=1)
    ]

    results = ReciprocalRankFusion().fuse(semantic, [], limit=2)

    assert len(results) == 2


def test_fuse_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="positive"):
        ReciprocalRankFusion(k=0)


def test_fuse_rejects_non_integer_k() -> None:
    with pytest.raises(TypeError, match="integer"):
        ReciprocalRankFusion(k=1.5)  # type: ignore[arg-type]


def test_fuse_rejects_duplicate_chunk_ids(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [
        RankedChunk(chunks[0], rank=1, score=0.10),
        RankedChunk(chunks[0], rank=2, score=0.20),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        ReciprocalRankFusion().fuse(semantic, [])


def test_fuse_rejects_invalid_limit(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [RankedChunk(chunks[0], rank=1, score=0.10)]

    with pytest.raises(ValueError, match="Limit"):
        ReciprocalRankFusion().fuse(semantic, [], limit=0)


def test_fuse_rejects_non_integer_limit(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [RankedChunk(chunks[0], rank=1, score=0.10)]

    with pytest.raises(TypeError, match="integer"):
        ReciprocalRankFusion().fuse(
            semantic,
            [],
            limit=1.5,  # type: ignore[arg-type]
        )


def test_fuse_uses_chunk_id_for_tie_breaking(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [
        RankedChunk(chunks[1], rank=1, score=0.10),
        RankedChunk(chunks[0], rank=1, score=0.10),
    ]

    results = ReciprocalRankFusion().fuse(semantic, [])

    assert [item.chunk.chunk_id for item in results] == [1, 2]


def test_fuse_rankings_combines_independent_query_rankings(
    chunks: list[RetrievedChunk],
) -> None:
    semantic_primary = [
        RankedChunk(chunks[0], rank=1, score=0.10),
        RankedChunk(chunks[1], rank=2, score=0.20),
    ]
    semantic_alternative = [
        RankedChunk(chunks[2], rank=1, score=0.30),
        RankedChunk(chunks[1], rank=2, score=0.40),
    ]
    keyword_primary = [
        RankedChunk(chunks[2], rank=1, score=0.80),
    ]
    keyword_alternative = [
        RankedChunk(chunks[0], rank=1, score=0.90),
    ]

    results = ReciprocalRankFusion().fuse_rankings(
        semantic_rankings=[semantic_primary, semantic_alternative],
        keyword_rankings=[keyword_primary, keyword_alternative],
    )

    scores = {item.chunk.chunk_id: item.score for item in results}

    assert scores[1] == pytest.approx((1 / 61) + (1 / 61))
    assert scores[2] == pytest.approx((1 / 62) + (1 / 62))
    assert scores[3] == pytest.approx((1 / 61) + (1 / 61))

    assert results[0].chunk.chunk_id == 1
    assert results[1].chunk.chunk_id == 3
    assert results[2].chunk.chunk_id == 2


def test_fuse_rankings_preserves_primary_query_metadata(
    chunks: list[RetrievedChunk],
) -> None:
    primary = [
        RankedChunk(chunks[0], rank=2, score=0.15),
    ]
    alternative = [
        RankedChunk(chunks[0], rank=1, score=0.95),
    ]

    result = ReciprocalRankFusion().fuse_rankings(
        semantic_rankings=[primary, alternative],
        keyword_rankings=[[]],
    )[0]

    assert result.semantic_rank == 2
    assert result.semantic_score == pytest.approx(0.15)


def test_fuse_rankings_supports_empty_query_rankings(
    chunks: list[RetrievedChunk],
) -> None:
    semantic = [
        RankedChunk(chunks[0], rank=1, score=0.10),
    ]

    results = ReciprocalRankFusion().fuse_rankings(
        semantic_rankings=[semantic, []],
        keyword_rankings=[[], []],
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == chunks[0].chunk_id


def test_fuse_rankings_rejects_duplicate_chunk_ids_within_one_ranking(
    chunks: list[RetrievedChunk],
) -> None:
    duplicate_results = [
        RankedChunk(chunks[0], rank=1, score=0.10),
        RankedChunk(chunks[0], rank=2, score=0.20),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        ReciprocalRankFusion().fuse_rankings(
            semantic_rankings=[duplicate_results],
            keyword_rankings=[],
        )
