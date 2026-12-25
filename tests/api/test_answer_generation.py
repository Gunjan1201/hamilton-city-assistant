from hamilton_assistant.api.answer_generation import (
    format_retrieved_evidence,
    get_included_sources,
    select_cited_sources,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievedChunk,
)

from hamilton_assistant.api.answer_generation import (
    format_retrieved_evidence,
    get_included_sources,
    get_included_sources_for_chunks,
    select_cited_sources,
)


def create_result(
    chunk_id: int,
    title: str,
    url: str,
    content: str,
) -> HybridRankedChunk:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        source_document_id=chunk_id,
        chunk_index=0,
        content=content,
        source_url=url,
        title=title,
        category="waste_recycling",
    )

    return HybridRankedChunk(
        chunk=chunk,
        rank=1,
        score=0.1,
    )


def test_format_retrieved_evidence_includes_source_information():
    results = [
        create_result(
            1,
            "Garbage Collection",
            "https://www.hamilton.ca/garbage",
            "Garbage collection schedules are available online.",
        )
    ]

    evidence, sources = format_retrieved_evidence(results)

    assert len(evidence) == 1
    assert "[S1]" in evidence[0]
    assert "Garbage Collection" in evidence[0]
    assert "https://www.hamilton.ca/garbage" in evidence[0]
    assert "Garbage collection schedules are available online." in evidence[0]

    assert sources[evidence[0]] == {
        "title": "Garbage Collection",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }


def test_chunks_from_same_source_share_source_label():
    url = "https://www.hamilton.ca/garbage"

    results = [
        create_result(1, "Garbage Collection", url, "First chunk."),
        create_result(2, "Garbage Collection", url, "Second chunk."),
    ]

    evidence, sources = format_retrieved_evidence(results)

    assert len(evidence) == 2
    assert all("[S1]" in item for item in evidence)
    assert len(sources) == 2
    assert all(source["url"] == url for source in sources.values())


def test_different_sources_receive_different_labels():
    results = [
        create_result(
            1,
            "Garbage Collection",
            "https://www.hamilton.ca/garbage",
            "Garbage information.",
        ),
        create_result(
            2,
            "Recycling",
            "https://www.hamilton.ca/recycling",
            "Recycling information.",
        ),
    ]

    evidence, _ = format_retrieved_evidence(results)

    assert "[S1]" in evidence[0]
    assert "[S2]" in evidence[1]


def test_get_included_sources_returns_only_used_sources():
    results = [
        create_result(
            1,
            "Garbage Collection",
            "https://www.hamilton.ca/garbage",
            "Garbage information.",
        ),
        create_result(
            2,
            "Recycling",
            "https://www.hamilton.ca/recycling",
            "Recycling information.",
        ),
    ]

    evidence, sources = format_retrieved_evidence(results)

    citations = get_included_sources(
        [evidence[1]],
        sources,
    )

    assert citations == [
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        }
    ]


def test_get_included_sources_deduplicates_same_source():
    url = "https://www.hamilton.ca/garbage"

    results = [
        create_result(1, "Garbage Collection", url, "First chunk."),
        create_result(2, "Garbage Collection", url, "Second chunk."),
    ]

    evidence, sources = format_retrieved_evidence(results)

    citations = get_included_sources(evidence, sources)

    assert len(citations) == 1
    assert citations[0]["label"] == "S1"
    assert citations[0]["url"] == url


def test_empty_results_return_empty_evidence_and_sources():
    evidence, sources = format_retrieved_evidence([])

    assert evidence == []
    assert sources == {}

    assert get_included_sources(evidence, sources) == []


def test_select_cited_sources_returns_only_sources_in_final_section():
    sources = [
        {
            "label": "S1",
            "title": "Garbage",
            "url": "https://www.hamilton.ca/garbage",
            "category": "waste_recycling",
        },
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        },
    ]

    answer = (
        "Garbage information [S1]. "
        "Recycling information [S2].\n\n"
        "Sources:\n"
        "[S2]\n"
    )

    selected = select_cited_sources(answer, sources)

    assert selected == [sources[1]]


def test_select_cited_sources_preserves_sources_section_order():
    sources = [
        {
            "label": "S1",
            "title": "Garbage",
            "url": "https://www.hamilton.ca/garbage",
            "category": "waste_recycling",
        },
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        },
    ]

    answer = "Answer.\n\nSources:\n[S2]\n[S1]"

    selected = select_cited_sources(answer, sources)

    assert selected == [sources[1], sources[0]]


def test_select_cited_sources_removes_duplicate_labels():
    source = {
        "label": "S1",
        "title": "Garbage",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }

    answer = "Answer.\n\nSources:\n[S1]\n[S1]"

    selected = select_cited_sources(answer, [source])

    assert selected == [source]


def test_select_cited_sources_ignores_unknown_labels():
    source = {
        "label": "S1",
        "title": "Garbage",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }

    answer = "Answer.\n\nSources:\n[S1]\n[S99]"

    selected = select_cited_sources(answer, [source])

    assert selected == [source]


def test_select_cited_sources_ignores_inline_labels():
    source = {
        "label": "S1",
        "title": "Garbage",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }

    answer = "Garbage information [S1]."

    selected = select_cited_sources(answer, [source])

    assert selected == []


def test_select_cited_sources_rejects_non_final_sources_section():
    source = {
        "label": "S1",
        "title": "Garbage",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }

    answer = (
        "Answer.\n\n"
        "Sources:\n"
        "[S1]\n\n"
        "Additional text after sources."
    )

    selected = select_cited_sources(answer, [source])

    assert selected == []


def test_select_cited_sources_returns_empty_without_sources_section():
    source = {
        "label": "S1",
        "title": "Garbage",
        "url": "https://www.hamilton.ca/garbage",
        "category": "waste_recycling",
    }

    assert select_cited_sources(
        "I cannot verify this information.",
        [source],
    ) == []

def test_format_retrieved_evidence_with_ids_preserves_chunk_identity():
    from hamilton_assistant.api.answer_generation import (
        format_retrieved_evidence_with_ids,
    )

    first = create_result(
        chunk_id=101,
        content="Repeated content",
        title="City source",
        url="https://www.hamilton.ca/source",
    )
    second = create_result(
        chunk_id=102,
        content="Repeated content",
        title="City source",
        url="https://www.hamilton.ca/source",
    )

    evidence, evidence_sources, chunk_ids = format_retrieved_evidence_with_ids(
        [first, second]
    )

    assert len(evidence) == 2
    assert chunk_ids == [101, 102]
    assert evidence[0] == evidence[1]
    assert evidence_sources[evidence[0]]["url"] == first.chunk.source_url


def test_get_included_sources_for_chunks_uses_structured_evidence():
    results = [
        create_result(
            1,
            "Garbage Collection",
            "https://www.hamilton.ca/garbage",
            "Garbage information.",
        ),
        create_result(
            2,
            "Recycling",
            "https://www.hamilton.ca/recycling",
            "Recycling information.",
        ),
    ]

    source_labels = {
        "https://www.hamilton.ca/garbage": "S1",
        "https://www.hamilton.ca/recycling": "S2",
    }

    citations = get_included_sources_for_chunks(
        [results[1]],
        source_labels,
    )

    assert citations == [
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        }
    ]


def test_get_included_sources_for_chunks_deduplicates_same_source():
    url = "https://www.hamilton.ca/garbage"

    results = [
        create_result(1, "Garbage Collection", url, "First chunk."),
        create_result(2, "Garbage Collection", url, "Second chunk."),
    ]

    citations = get_included_sources_for_chunks(
        results,
        {url: "S1"},
    )

    assert citations == [
        {
            "label": "S1",
            "title": "Garbage Collection",
            "url": url,
            "category": "waste_recycling",
        }
    ]


def test_get_included_sources_for_chunks_returns_empty_for_no_chunks():
    citations = get_included_sources_for_chunks([], {})

    assert citations == []
