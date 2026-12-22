import itertools

import pytest

from hamilton_assistant.ingestion.hierarchical_chunker import (
    DEFAULT_CHILD_CHUNK_OVERLAP,
    DEFAULT_CHILD_CHUNK_SIZE,
    chunk_parent_section,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    HierarchicalChunkingError,
    ParentSection,
)


def make_section(content: str) -> ParentSection:
    return ParentSection(
        section_index=0,
        heading="Waste Collection",
        heading_level=2,
        heading_path=("Waste Collection", "Garbage Collection"),
        content=content,
        start_char=0,
        end_char=len(content),
    )


def test_uses_expected_default_settings():
    assert DEFAULT_CHILD_CHUNK_SIZE == 500
    assert DEFAULT_CHILD_CHUNK_OVERLAP == 75


def test_returns_one_child_for_short_section():
    section = make_section("Garbage is collected weekly.")

    chunks = chunk_parent_section(section)

    assert len(chunks) == 1
    assert chunks[0].child_index == 0
    assert chunks[0].content == "Garbage is collected weekly."
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len(section.content)


def test_splits_long_section_into_multiple_children():
    content = "This is a sentence about waste collection. " * 30
    section = make_section(content)

    chunks = chunk_parent_section(
        section,
        max_chars=200,
        overlap=30,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 200 for chunk in chunks)


def test_child_indexes_are_sequential():
    section = make_section("This is a sentence about waste collection. " * 30)

    chunks = chunk_parent_section(
        section,
        max_chars=200,
        overlap=30,
    )

    assert [chunk.child_index for chunk in chunks] == list(range(len(chunks)))


def test_child_offsets_are_relative_to_parent_content():
    content = "  " + ("Waste collection information. " * 30) + "  "
    section = make_section(content)

    chunks = chunk_parent_section(
        section,
        max_chars=200,
        overlap=30,
    )

    assert chunks[0].start_char == 2

    for chunk in chunks:
        assert 0 <= chunk.start_char < chunk.end_char
        assert chunk.end_char <= len(content)
        assert content[chunk.start_char : chunk.end_char].strip() == (chunk.content)


def test_child_chunks_overlap():
    section = make_section("Waste collection information. " * 30)

    chunks = chunk_parent_section(
        section,
        max_chars=200,
        overlap=40,
    )

    assert len(chunks) > 1

    for previous, current in itertools.pairwise(chunks):
        assert current.start_char < previous.end_char


def test_returns_empty_list_for_empty_section():
    section = make_section("   ")

    assert chunk_parent_section(section) == []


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
def test_rejects_invalid_chunk_settings(max_chars, overlap):
    section = make_section("Waste collection information.")

    with pytest.raises(HierarchicalChunkingError):
        chunk_parent_section(
            section,
            max_chars=max_chars,
            overlap=overlap,
        )


def test_rejects_invalid_section_type():
    with pytest.raises(HierarchicalChunkingError):
        chunk_parent_section("not a parent section")
