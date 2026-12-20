import pytest

from hamilton_assistant.retrieval.models import RankedChunk, RetrievedChunk


@pytest.fixture
def retrieved_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        source_document_id=10,
        chunk_index=0,
        content="Information about garbage collection.",
        source_url="https://www.hamilton.ca/home-neighbourhood/garbage-recycling",
        title="Garbage and Recycling",
        category="waste_recycling",
        metadata={"source": "City of Hamilton"},
    )


def test_retrieved_chunk_stores_document_information(
    retrieved_chunk: RetrievedChunk,
) -> None:
    assert retrieved_chunk.chunk_id == 1
    assert retrieved_chunk.source_document_id == 10
    assert retrieved_chunk.chunk_index == 0
    assert retrieved_chunk.category == "waste_recycling"
    assert retrieved_chunk.metadata["source"] == "City of Hamilton"


def test_retrieved_chunk_rejects_invalid_chunk_id() -> None:
    with pytest.raises(ValueError, match="chunk_id"):
        RetrievedChunk(
            chunk_id=0,
            source_document_id=10,
            chunk_index=0,
            content="Some content",
            source_url="https://www.hamilton.ca",
            title="City information",
            category="general",
        )


def test_retrieved_chunk_rejects_empty_content() -> None:
    with pytest.raises(ValueError, match="content"):
        RetrievedChunk(
            chunk_id=1,
            source_document_id=10,
            chunk_index=0,
            content="   ",
            source_url="https://www.hamilton.ca",
            title="City information",
            category="general",
        )


def test_ranked_chunk_stores_ranking_information(
    retrieved_chunk: RetrievedChunk,
) -> None:
    result = RankedChunk(
        chunk=retrieved_chunk,
        rank=1,
        score=0.85,
    )

    assert result.chunk == retrieved_chunk
    assert result.rank == 1
    assert result.score == 0.85


def test_ranked_chunk_rejects_invalid_rank(
    retrieved_chunk: RetrievedChunk,
) -> None:
    with pytest.raises(ValueError, match="rank"):
        RankedChunk(
            chunk=retrieved_chunk,
            rank=0,
            score=0.85,
        )


def test_ranked_chunk_rejects_negative_score(
    retrieved_chunk: RetrievedChunk,
) -> None:
    with pytest.raises(ValueError, match="score"):
        RankedChunk(
            chunk=retrieved_chunk,
            rank=1,
            score=-0.1,
        )
