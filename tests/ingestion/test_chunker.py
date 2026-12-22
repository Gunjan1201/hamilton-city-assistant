import itertools

import pytest

from hamilton_assistant.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingError,
    chunk_text,
)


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


def test_heading_context_is_preserved_across_long_chunks():
    content = (
        "# Waste Collection\n\n"
        "## Garbage\n\n"
        + ("Garbage collection schedules and requirements. " * 30)
    )

    chunks = chunk_text(content, max_chars=160, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 160 for chunk in chunks)

    for chunk in chunks:
        assert "# Waste Collection" in chunk.content
        assert "## Garbage" in chunk.content


def test_heading_sections_are_kept_separate():
    content = (
        "# Waste Collection\n\n"
        "## Garbage\n\n"
        "Garbage collection happens weekly.\n\n"
        "## Recycling\n\n"
        "Recycling collection happens every two weeks."
    )

    chunks = chunk_text(content, max_chars=200, overlap=20)

    garbage_chunks = [
        chunk for chunk in chunks
        if "Garbage collection happens weekly." in chunk.content
    ]
    recycling_chunks = [
        chunk for chunk in chunks
        if "Recycling collection happens every two weeks." in chunk.content
    ]

    assert len(garbage_chunks) == 1
    assert len(recycling_chunks) == 1

    assert "## Garbage" in garbage_chunks[0].content
    assert "## Recycling" not in garbage_chunks[0].content

    assert "## Recycling" in recycling_chunks[0].content
    assert "## Garbage" not in recycling_chunks[0].content


def test_heading_aware_chunk_offsets_reference_original_document():
    content = (
        "# City Services\n\n"
        "## Water\n\n"
        "Water rates depend on household usage."
    )

    chunks = chunk_text(content)

    assert len(chunks) == 1

    chunk = chunks[0]
    expected_start = content.index("Water rates")
    expected_end = expected_start + len(
        "Water rates depend on household usage."
    )

    assert chunk.start_char == expected_start
    assert chunk.end_char == expected_end
    assert content[chunk.start_char:chunk.end_char] == (
        "Water rates depend on household usage."
    )
