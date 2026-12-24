import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hamilton_assistant.ingestion.extractor import ContentBlock

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150


class ChunkingError(ValueError):
    """Raised when document content or chunking settings are invalid."""


@dataclass(frozen=True)
class DocumentChunk:
    """A section of a source document with its character positions."""

    chunk_index: int
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_settings(max_chars: int, overlap: int) -> None:
    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise ChunkingError("Maximum chunk size must be an integer.")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise ChunkingError("Chunk overlap must be an integer.")

    if max_chars <= 0:
        raise ChunkingError("Maximum chunk size must be greater than zero.")

    if overlap < 0:
        raise ChunkingError("Chunk overlap cannot be negative.")

    if overlap >= max_chars:
        raise ChunkingError(
            "Chunk overlap must be smaller than the maximum chunk size."
        )


def _effective_overlap(max_chars: int, overlap: int | None) -> int:
    """Choose a valid default overlap for the requested chunk size."""
    if overlap is None:
        return min(DEFAULT_CHUNK_OVERLAP, max(0, max_chars // 5))

    _validate_settings(max_chars, overlap)
    return overlap


def _find_chunk_end(text: str, start: int, max_chars: int) -> int:
    """Choose a readable boundary without exceeding the maximum size."""
    limit = min(start + max_chars, len(text))

    if limit == len(text):
        return limit

    minimum_boundary = start + int(max_chars * 0.5)
    window = text[start:limit]

    paragraph_matches = list(re.finditer(r"\n\s*\n", window))
    paragraph_ends = [
        start + match.end()
        for match in paragraph_matches
        if start + match.end() >= minimum_boundary
    ]

    if paragraph_ends:
        return paragraph_ends[-1]

    sentence_matches = list(re.finditer(r'[.!?]["\')\]]*\s+', window))
    sentence_ends = [
        start + match.end()
        for match in sentence_matches
        if start + match.end() >= minimum_boundary
    ]

    if sentence_ends:
        return sentence_ends[-1]

    whitespace_positions = [
        start + match.end()
        for match in re.finditer(r"\s+", window)
        if start + match.end() >= minimum_boundary
    ]

    if whitespace_positions:
        return whitespace_positions[-1]

    return limit


def _find_next_start(text: str, end: int, overlap: int) -> int:
    """Start the next chunk near the requested overlap at a word boundary."""
    target = max(0, end - overlap)

    while target < end and not text[target].isspace():
        target += 1

    while target < end and text[target].isspace():
        target += 1

    return target


def _split_text(
    text: str,
    *,
    max_chars: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    """Split text and return content with offsets relative to the input."""
    results = []
    start = 0

    while start < len(text):
        end = _find_chunk_end(text, start, max_chars)

        if end <= start:
            raise ChunkingError("Chunking failed to make forward progress.")

        chunk_content = text[start:end].strip()

        if chunk_content:
            results.append((chunk_content, start, end))

        if end >= len(text):
            break

        next_start = _find_next_start(text, end, overlap)

        if next_start <= start:
            raise ChunkingError("Chunking failed to advance to the next section.")

        start = next_start

    return results


def chunk_text(
    content: str,
    *,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split plain text into overlapping, readable chunks."""
    if not isinstance(content, str):
        raise ChunkingError("Document content must be a string.")

    _validate_settings(max_chars, overlap)

    text = content.strip()

    if not text:
        return []

    return [
        DocumentChunk(
            chunk_index=index,
            content=chunk_content,
            start_char=start,
            end_char=end,
        )
        for index, (chunk_content, start, end) in enumerate(
            _split_text(
                text,
                max_chars=max_chars,
                overlap=overlap,
            )
        )
    ]


def _render_block(block: ContentBlock) -> str:
    """Render a structured block as readable text."""
    if block.block_type == "heading":
        level = block.metadata.get("level", 2)
        return f"{'#' * level} {block.content}"

    if block.block_type == "accordion_title":
        return f"Question: {block.content}"

    return block.content


def _heading_prefix(heading_path: tuple[str, ...]) -> str:
    if not heading_path:
        return ""

    return " > ".join(heading_path) + "\n\n"


def _make_structured_chunk(
    *,
    index: int,
    blocks: list[ContentBlock],
    start_char: int,
    end_char: int,
    content: str,
    heading_path: tuple[str, ...],
) -> DocumentChunk:
    return DocumentChunk(
        chunk_index=index,
        content=content,
        start_char=start_char,
        end_char=end_char,
        metadata={
            "heading_path": list(heading_path),
            "block_types": list(dict.fromkeys(block.block_type for block in blocks)),
            "block_count": len(blocks),
            "accordion_ids": list(
                dict.fromkeys(
                    str(block.metadata["accordion_id"])
                    for block in blocks
                    if block.metadata.get("accordion_id")
                )
            ),
        },
    )


def _split_logical_group(
    *,
    group: list[ContentBlock],
    group_text: str,
    heading_path: tuple[str, ...],
    start_char: int,
    max_chars: int,
    overlap: int,
    first_chunk_index: int,
) -> list[DocumentChunk]:
    """Split an oversized logical block while retaining heading context."""
    prefix = _heading_prefix(heading_path)
    available_size = max_chars - len(prefix)

    if available_size <= 0:
        raise ChunkingError("Heading context is larger than the maximum chunk size.")

    effective_overlap = min(overlap, max(0, available_size // 5))

    results = _split_text(
        group_text,
        max_chars=available_size,
        overlap=effective_overlap,
    )

    return [
        _make_structured_chunk(
            index=first_chunk_index + index,
            blocks=group,
            start_char=start_char + local_start,
            end_char=start_char + local_end,
            content=prefix + part,
            heading_path=heading_path,
        )
        for index, (part, local_start, local_end) in enumerate(results)
    ]


def _chunk_accordion(
    *,
    group: list[ContentBlock],
    heading_path: tuple[str, ...],
    start_char: int,
    max_chars: int,
    overlap: int,
    first_chunk_index: int,
) -> list[DocumentChunk]:
    """
    Keep one accordion question and its answer together.

    If the answer is oversized, repeat the question in every resulting chunk.
    """
    prefix = _heading_prefix(heading_path)

    title_blocks = [block for block in group if block.block_type == "accordion_title"]
    answer_blocks = [block for block in group if block.block_type != "accordion_title"]

    question_text = "\n\n".join(
        _render_block(block) for block in title_blocks if block.content.strip()
    )

    answer_text = "\n\n".join(
        _render_block(block) for block in answer_blocks if block.content.strip()
    )

    if not question_text:
        question_text = ""

    if not answer_text:
        content = prefix + question_text

        if len(content) > max_chars:
            raise ChunkingError("Accordion question exceeds the maximum chunk size.")

        return [
            _make_structured_chunk(
                index=first_chunk_index,
                blocks=group,
                start_char=start_char,
                end_char=start_char + len(question_text),
                content=content,
                heading_path=heading_path,
            )
        ]

    separator = "\n\n" if question_text else ""
    question_prefix = prefix + question_text + separator
    available_size = max_chars - len(question_prefix)

    if available_size <= 0:
        raise ChunkingError(
            "Accordion question and heading context exceed the maximum chunk size."
        )

    if len(question_prefix) + len(answer_text) <= max_chars:
        content = question_prefix + answer_text

        return [
            _make_structured_chunk(
                index=first_chunk_index,
                blocks=group,
                start_char=start_char,
                end_char=start_char + len(question_text) + len(answer_text),
                content=content,
                heading_path=heading_path,
            )
        ]

    effective_overlap = min(overlap, max(0, available_size // 5))

    answer_chunks = _split_text(
        answer_text,
        max_chars=available_size,
        overlap=effective_overlap,
    )

    return [
        _make_structured_chunk(
            index=first_chunk_index + index,
            blocks=group,
            start_char=start_char + len(question_text) + local_start,
            end_char=start_char + len(question_text) + local_end,
            content=question_prefix + answer_part,
            heading_path=heading_path,
        )
        for index, (answer_part, local_start, local_end) in enumerate(answer_chunks)
    ]


def chunk_blocks(
    blocks: Sequence[ContentBlock],
    *,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int | None = None,
) -> list[DocumentChunk]:
    """
    Chunk structured webpage blocks while preserving logical relationships.

    - Heading context is repeated in each chunk.
    - Accordion questions and their answers stay together.
    - Separate accordion items never share a chunk.
    - Tables and listing records remain logical units unless oversized.
    - Heading prefixes count toward the maximum chunk size.
    """
    effective_overlap = _effective_overlap(max_chars, overlap)

    if not isinstance(blocks, (list, tuple)):
        raise ChunkingError("Structured blocks must be a list or tuple.")

    if not all(isinstance(block, ContentBlock) for block in blocks):
        raise ChunkingError("Every structured block must be a ContentBlock.")

    chunks: list[DocumentChunk] = []
    pending_blocks: list[ContentBlock] = []
    pending_parts: list[str] = []
    pending_size = 0
    pending_start = 0
    source_position = 0
    current_heading_path: tuple[str, ...] = ()

    def flush() -> None:
        nonlocal pending_blocks
        nonlocal pending_parts
        nonlocal pending_size
        nonlocal pending_start

        if not pending_parts:
            return

        body = "\n\n".join(pending_parts)
        prefix = _heading_prefix(current_heading_path)
        content = prefix + body

        if len(content) > max_chars:
            raise ChunkingError("Structured chunk exceeded the maximum character size.")

        chunks.append(
            _make_structured_chunk(
                index=len(chunks),
                blocks=pending_blocks,
                start_char=pending_start,
                end_char=pending_start + len(body),
                content=content,
                heading_path=current_heading_path,
            )
        )

        pending_blocks = []
        pending_parts = []
        pending_size = 0

    def add_regular_group(
        group: list[ContentBlock],
        group_text: str,
        heading_path: tuple[str, ...],
        group_start: int,
    ) -> None:
        nonlocal pending_blocks
        nonlocal pending_parts
        nonlocal pending_size
        nonlocal pending_start

        prefix = _heading_prefix(heading_path)

        if len(prefix) + len(group_text) > max_chars:
            flush()

            split_chunks = _split_logical_group(
                group=group,
                group_text=group_text,
                heading_path=heading_path,
                start_char=group_start,
                max_chars=max_chars,
                overlap=effective_overlap,
                first_chunk_index=len(chunks),
            )

            chunks.extend(split_chunks)
            return

        proposed_body_size = pending_size + len(group_text)

        if pending_blocks:
            proposed_body_size += 2

        if pending_blocks and len(prefix) + proposed_body_size > max_chars:
            flush()

        if not pending_blocks:
            pending_start = group_start

        pending_blocks.extend(group)
        pending_parts.append(group_text)
        pending_size += len(group_text)

        if len(pending_parts) > 1:
            pending_size += 2

    index = 0

    while index < len(blocks):
        block = blocks[index]

        if block.block_type == "heading":
            flush()
            current_heading_path = block.heading_path
            source_position += len(block.content) + 2
            index += 1
            continue

        accordion_id = block.metadata.get("accordion_id")

        if accordion_id:
            # Accordion items are independent logical units.
            # Flush before and after each item so they cannot mix.
            flush()

            group = [block]
            next_index = index + 1

            while next_index < len(blocks):
                candidate = blocks[next_index]

                if candidate.metadata.get("accordion_id") != accordion_id:
                    break

                group.append(candidate)
                next_index += 1

            if block.heading_path:
                current_heading_path = block.heading_path

            group_text = "\n\n".join(
                _render_block(item) for item in group if item.content.strip()
            )

            if group_text:
                accordion_chunks = _chunk_accordion(
                    group=group,
                    heading_path=current_heading_path,
                    start_char=source_position,
                    max_chars=max_chars,
                    overlap=effective_overlap,
                    first_chunk_index=len(chunks),
                )

                chunks.extend(accordion_chunks)
                source_position += len(group_text) + 2

            index = next_index
            continue

        index += 1

        if pending_blocks and block.heading_path != current_heading_path:
            flush()

        if block.heading_path:
            current_heading_path = block.heading_path

        group_text = _render_block(block)

        if not group_text.strip():
            continue

        group_start = source_position

        add_regular_group(
            [block],
            group_text,
            current_heading_path,
            group_start,
        )

        source_position += len(group_text) + 2

    flush()

    return chunks
