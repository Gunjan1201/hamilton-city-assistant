from hamilton_assistant.ingestion.hierarchical_models import (
    ChildChunk,
    HierarchicalDocument,
    ParentSection,
)


def test_parent_section_stores_heading_hierarchy():
    section = ParentSection(
        section_index=0,
        heading="Bulk Items",
        heading_level=2,
        heading_path=("Waste Collection", "Bulk Items"),
        content="Bulk item collection information.",
        start_char=0,
        end_char=34,
    )

    assert section.heading == "Bulk Items"
    assert section.heading_level == 2
    assert section.heading_path == ("Waste Collection", "Bulk Items")


def test_child_chunk_stores_content_and_offsets():
    chunk = ChildChunk(
        child_index=0,
        content="Place items at the curb.",
        start_char=0,
        end_char=24,
    )

    assert chunk.content == "Place items at the curb."
    assert chunk.start_char == 0
    assert chunk.end_char == 24


def test_hierarchical_document_stores_parent_sections():
    section = ParentSection(
        section_index=0,
        heading="Waste Collection",
        heading_level=1,
        heading_path=("Waste Collection",),
        content="Collection information.",
        start_char=0,
        end_char=24,
    )

    document = HierarchicalDocument(
        title="Waste Collection",
        sections=(section,),
    )

    assert document.title == "Waste Collection"
    assert len(document.sections) == 1
    assert document.sections[0] == section
