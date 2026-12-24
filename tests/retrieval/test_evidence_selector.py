
from hamilton_assistant.retrieval.evidence_selector import EvidenceSelector
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievedChunk,
)


def make_candidate(
    chunk_id: int,
    content: str,
    rank: int,
) -> HybridRankedChunk:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        source_document_id=chunk_id,
        chunk_index=0,
        content=content,
        source_url=f"https://www.hamilton.ca/page-{chunk_id}",
        title=f"Page {chunk_id}",
        category="waste",
    )

    return HybridRankedChunk(
        chunk=chunk,
        rank=rank,
        score=1 / (60 + rank),
    )


def test_selects_no_more_than_requested_limit():
    selector = EvidenceSelector(limit=5, token_budget=2500)

    candidates = [
        make_candidate(i, f"Hamilton waste collection topic {i}", i)
        for i in range(1, 9)
    ]

    result = selector.select(
        query="Hamilton waste collection",
        candidates=candidates,
        limit=2,
    )

    assert len(result.results) == 2


def test_respects_token_budget_without_truncating_chunks():
    selector = EvidenceSelector(limit=5, token_budget=8)

    candidates = [
        make_candidate(1, "Hamilton garbage collection schedule details", 1),
        make_candidate(2, "Hamilton recycling collection information", 2),
    ]

    result = selector.select(
        query="Hamilton garbage and recycling collection",
        candidates=candidates,
    )

    assert result.estimated_tokens <= 8
    assert all(
        candidate.chunk.content
        in {
            "Hamilton garbage collection schedule details",
            "Hamilton recycling collection information",
        }
        for candidate in result.results
    )
    assert result.token_budget_skips >= 0


def test_removes_near_duplicate_chunks():
    selector = EvidenceSelector(limit=5, token_budget=2500)

    first = (
        "Hamilton garbage collection happens on the scheduled collection day "
        "and residents should place materials at the curb."
    )
    duplicate = (
        "Hamilton garbage collection happens on the scheduled collection day "
        "and residents should place materials at the curb."
    )

    candidates = [
        make_candidate(1, first, 1),
        make_candidate(2, duplicate, 2),
        make_candidate(
            3,
            "Hamilton recycling accepts paper cardboard and approved containers.",
            3,
        ),
    ]

    result = selector.select(
        query="Hamilton garbage and recycling collection",
        candidates=candidates,
    )

    selected_ids = [item.chunk.chunk_id for item in result.results]

    assert 1 in selected_ids
    assert 2 not in selected_ids
    assert 3 in selected_ids
    assert result.duplicate_count == 1


def test_assigns_final_selection_ranks():
    selector = EvidenceSelector(limit=5, token_budget=2500)

    candidates = [
        make_candidate(1, "Garbage collection schedule for Hamilton homes", 1),
        make_candidate(2, "Recycling materials accepted in Hamilton", 2),
    ]

    result = selector.select(
        query="Hamilton garbage and recycling",
        candidates=candidates,
    )

    assert [
        item.final_selection_rank for item in result.results
    ] == [1, 2]


def test_prioritizes_uncovered_topics_in_multi_part_questions():
    selector = EvidenceSelector(limit=5, token_budget=2500)

    candidates = [
        make_candidate(
            1,
            "Sofa pickup information for residents.",
            1,
        ),
        make_candidate(
            2,
            "Sofa collection booking and eligibility details.",
            2,
        ),
        make_candidate(
            3,
            "Sofa removal and pickup instructions.",
            3,
        ),
        make_candidate(
            4,
            "Microwave disposal information and recycling centre guidance.",
            4,
        ),
        make_candidate(
            5,
            "Leftover paint disposal and drop-off information.",
            5,
        ),
    ]

    result = selector.select(
        query=(
            "How do I arrange sofa pickup, dispose of a microwave, "
            "and get rid of leftover paint?"
        ),
        candidates=candidates,
        limit=3,
    )

    selected_ids = [item.chunk.chunk_id for item in result.results]

    assert len(selected_ids) == 3
    assert 1 in selected_ids
    assert 4 in selected_ids
    assert 5 in selected_ids

    assert {
        "sofa",
        "microwave",
        "paint",
    }.issubset(set(result.covered_query_terms))


def test_returns_empty_selection_for_empty_candidates():
    selector = EvidenceSelector()

    result = selector.select(
        query="Hamilton garbage collection",
        candidates=[],
    )

    assert result.results == []
    assert result.estimated_tokens == 0
