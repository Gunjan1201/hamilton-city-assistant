import itertools

import pytest

from hamilton_assistant.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingError,
    chunk_blocks,
    chunk_text,
)
from hamilton_assistant.ingestion.extractor import ContentBlock


def make_block(
    block_type,
    content,
    *,
    heading_path=("Waste Collection",),
    metadata=None,
):
    return ContentBlock(
        block_type=block_type,
        content=content,
        heading_path=heading_path,
        metadata=metadata or {},
    )


# ---------------------------------------------------------
# Plain-text chunking tests
# ---------------------------------------------------------


def test_short_document_produces_one_chunk():
    content = "Garbage collection takes place every week."

    chunks = chunk_text(content)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].content == content
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len(content)


def test_empty_document_produces_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_long_document_is_split_within_maximum_size():
    content = "This is a sentence about waste collection. " * 100

    chunks = chunk_text(content, max_chars=300, overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 300 for chunk in chunks)


def test_chunk_indexes_are_sequential():
    content = "A sentence about garbage collection. " * 50

    chunks = chunk_text(content, max_chars=250, overlap=30)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunks_include_overlapping_content():
    content = "The City collects garbage every week. " * 30

    chunks = chunk_text(content, max_chars=250, overlap=40)

    assert len(chunks) > 1

    for previous, current in itertools.pairwise(chunks):
        assert previous.end_char > current.start_char


def test_chunk_offsets_are_ordered():
    content = "Collection information and recycling guidance. " * 30

    chunks = chunk_text(content, max_chars=250, overlap=30)

    assert chunks[0].start_char == 0

    for previous, current in itertools.pairwise(chunks):
        assert current.start_char > previous.start_char
        assert current.end_char > current.start_char
        assert previous.end_char >= current.start_char


def test_paragraph_boundary_is_preferred():
    first = "A" * 100
    second = "B" * 100
    third = "C" * 100
    content = f"{first}\n\n{second}\n\n{third}"

    chunks = chunk_text(content, max_chars=220, overlap=20)

    assert len(chunks) >= 2
    assert chunks[0].content.startswith(first)


def test_sentence_boundary_is_preferred():
    first = "Garbage collection happens every week. "
    second = "Recycling must be sorted correctly. "
    third = "Yard waste follows a separate schedule."

    content = first + second + third

    chunks = chunk_text(content, max_chars=75, overlap=10)

    assert len(chunks) > 1
    assert chunks[0].content.endswith(".")


def test_custom_chunk_settings_are_respected():
    content = "City waste collection information. " * 20

    chunks = chunk_text(content, max_chars=200, overlap=25)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 200 for chunk in chunks)


@pytest.mark.parametrize(
    ("max_chars", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunk_settings_raise_error(max_chars, overlap):
    with pytest.raises(ChunkingError):
        chunk_text(
            "Some document content.",
            max_chars=max_chars,
            overlap=overlap,
        )


def test_non_string_content_raises_error():
    with pytest.raises(ChunkingError):
        chunk_text(None)


def test_default_settings_are_reasonable():
    assert DEFAULT_CHUNK_SIZE == 1200
    assert DEFAULT_CHUNK_OVERLAP == 150


# ---------------------------------------------------------
# Structured chunking tests
# ---------------------------------------------------------


def test_empty_structured_blocks_produce_no_chunks():
    assert chunk_blocks([]) == []


def test_rejects_invalid_structured_blocks():
    with pytest.raises(ChunkingError):
        chunk_blocks("invalid")


def test_rejects_non_content_blocks():
    with pytest.raises(ChunkingError):
        chunk_blocks(["invalid"])


def test_preserves_heading_context():
    blocks = [
        make_block(
            "paragraph",
            "Garbage is collected weekly.",
            heading_path=("Waste Collection", "Garbage"),
        )
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 1
    assert "Waste Collection > Garbage" in chunks[0].content
    assert chunks[0].metadata["heading_path"] == [
        "Waste Collection",
        "Garbage",
    ]


def test_groups_small_blocks_under_same_heading():
    blocks = [
        make_block("paragraph", "Garbage is collected weekly."),
        make_block("paragraph", "Recycling is collected every other week."),
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 1
    assert "Garbage is collected weekly." in chunks[0].content
    assert "Recycling is collected every other week." in chunks[0].content


def test_separate_heading_sections_are_not_combined():
    blocks = [
        make_block("paragraph", "Garbage information."),
        make_block(
            "paragraph",
            "Recycling information.",
            heading_path=("Waste Collection", "Recycling"),
        ),
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 2
    assert "Garbage information." in chunks[0].content
    assert "Recycling information." in chunks[1].content


def test_accordion_question_and_answer_stay_together():
    blocks = [
        make_block(
            "accordion_title",
            "How can I pay my bill?",
            metadata={"accordion_id": "accordion-1"},
        ),
        make_block(
            "paragraph",
            "You can pay online or at a bank.",
            metadata={"accordion_id": "accordion-1"},
        ),
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 1
    assert "Question: How can I pay my bill?" in chunks[0].content
    assert "You can pay online or at a bank." in chunks[0].content
    assert chunks[0].metadata["accordion_ids"] == ["accordion-1"]


def test_separate_accordion_items_never_share_a_chunk():
    blocks = [
        make_block(
            "accordion_title",
            "Question one?",
            metadata={"accordion_id": "accordion-1"},
        ),
        make_block(
            "paragraph",
            "Answer one.",
            metadata={"accordion_id": "accordion-1"},
        ),
        make_block(
            "accordion_title",
            "Question two?",
            metadata={"accordion_id": "accordion-2"},
        ),
        make_block(
            "paragraph",
            "Answer two.",
            metadata={"accordion_id": "accordion-2"},
        ),
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 2

    assert "Question one?" in chunks[0].content
    assert "Answer one." in chunks[0].content
    assert "Question two?" not in chunks[0].content

    assert "Question two?" in chunks[1].content
    assert "Answer two." in chunks[1].content
    assert "Question one?" not in chunks[1].content


def test_table_remains_atomic():
    blocks = [
        make_block(
            "table",
            "Service: Water; Rate: $2.00",
        )
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 1
    assert "Service: Water; Rate: $2.00" in chunks[0].content


def test_listing_records_are_grouped_under_their_heading():
    blocks = [
        make_block(
            "record",
            "Polling location 101: Candidate A - 100",
            heading_path=("Election Results", "Ward 1"),
        ),
        make_block(
            "record",
            "Polling location 102: Candidate A - 90",
            heading_path=("Election Results", "Ward 1"),
        ),
    ]

    chunks = chunk_blocks(blocks)

    assert len(chunks) == 1
    assert "Election Results > Ward 1" in chunks[0].content
    assert "Polling location 101" in chunks[0].content
    assert "Polling location 102" in chunks[0].content


def test_heading_prefix_counts_toward_maximum_chunk_size():
    heading_path = ("A very long heading " * 4,)
    blocks = [
        make_block(
            "paragraph",
            "Some useful City information.",
            heading_path=heading_path,
        )
    ]

    chunks = chunk_blocks(blocks, max_chars=100)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 for chunk in chunks)

    for chunk in chunks:
        assert "A very long heading" in chunk.content

    heading_prefix = " > ".join(heading_path) + "\n\n"

    content_parts = [chunk.content.removeprefix(heading_prefix) for chunk in chunks]

    combined = " ".join(content_parts)

    assert "Some useful City information." in combined


def test_oversized_heading_context_raises_error():
    blocks = [
        make_block(
            "paragraph",
            "Some content.",
            heading_path=("A" * 100,),
        )
    ]

    with pytest.raises(ChunkingError):
        chunk_blocks(blocks, max_chars=50)


def test_oversized_table_is_split_without_losing_content():
    content = " ".join(f"Rate description number {index}." for index in range(30))

    blocks = [make_block("table", content)]

    chunks = chunk_blocks(
        blocks,
        max_chars=150,
        overlap=20,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 150 for chunk in chunks)

    combined = " ".join(chunk.content for chunk in chunks)

    for index in range(30):
        assert f"Rate description number {index}." in combined


def test_oversized_accordion_retains_question_context():
    answer = " ".join(f"Answer detail number {index}." for index in range(30))

    blocks = [
        make_block(
            "accordion_title",
            "What are the payment options?",
            metadata={"accordion_id": "accordion-1"},
        ),
        make_block(
            "paragraph",
            answer,
            metadata={"accordion_id": "accordion-1"},
        ),
    ]

    chunks = chunk_blocks(
        blocks,
        max_chars=180,
        overlap=20,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 180 for chunk in chunks)

    for chunk in chunks:
        assert "What are the payment options?" in chunk.content

    combined = " ".join(chunk.content for chunk in chunks)

    for index in range(30):
        assert f"Answer detail number {index}." in combined


def test_structured_chunk_indexes_are_sequential():
    blocks = [
        make_block(
            "paragraph",
            f"Information section number {index}.",
            heading_path=("Waste Collection", f"Section {index}"),
        )
        for index in range(5)
    ]

    chunks = chunk_blocks(blocks)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_structured_chunks_respect_maximum_size():
    blocks = [
        make_block(
            "paragraph",
            "Waste collection information. " * 10,
            heading_path=("Waste Collection", f"Section {index}"),
        )
        for index in range(5)
    ]

    chunks = chunk_blocks(
        blocks,
        max_chars=250,
        overlap=30,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 250 for chunk in chunks)
