from hamilton_assistant.ingestion.chunker import (
    ChunkingError,
    chunk_text,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    ChildChunk,
    HierarchicalChunkingError,
    ParentSection,
)

DEFAULT_CHILD_CHUNK_SIZE = 500
DEFAULT_CHILD_CHUNK_OVERLAP = 75


def chunk_parent_section(
    section: ParentSection,
    *,
    max_chars: int = DEFAULT_CHILD_CHUNK_SIZE,
    overlap: int = DEFAULT_CHILD_CHUNK_OVERLAP,
) -> list[ChildChunk]:
    """
    Split one parent section into smaller overlapping child chunks.

    Child offsets are relative to the original parent section content.
    Heading hierarchy remains available through the parent section.
    """

    if not isinstance(section, ParentSection):
        raise HierarchicalChunkingError("Section must be a ParentSection instance.")

    content = section.content

    if not content or not content.strip():
        return []

    # The existing chunker strips surrounding whitespace.
    # Account for leading whitespace so offsets remain relative
    # to the original parent section content.
    leading_whitespace = len(content) - len(content.lstrip())

    try:
        chunks = chunk_text(
            content,
            max_chars=max_chars,
            overlap=overlap,
        )
    except ChunkingError as exc:
        raise HierarchicalChunkingError(str(exc)) from exc

    return [
        ChildChunk(
            child_index=chunk.chunk_index,
            content=chunk.content,
            start_char=chunk.start_char + leading_whitespace,
            end_char=chunk.end_char + leading_whitespace,
        )
        for chunk in chunks
    ]
