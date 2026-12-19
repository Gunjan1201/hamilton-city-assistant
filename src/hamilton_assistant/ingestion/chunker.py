
import re
from dataclasses import dataclass


DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150


class ChunkingError(ValueError):
    """Raised when document content or chunking settings are invalid."""


@dataclass(frozen=True)
class DocumentChunk:
    """A section of a source document with its original character positions."""

    chunk_index: int
    content: str
    start_char: int
    end_char: int


def _find_chunk_end(
    text: str,
    start: int,
    max_chars: int,
) -> int:
    """Choose a readable boundary without exceeding the maximum size."""

    limit = min(start + max_chars, len(text))

    if limit == len(text):
        return limit

    minimum_boundary = start + int(max_chars * 0.5)
    window = text[start:limit]

    # Prefer paragraph boundaries.
    paragraph_matches = list(re.finditer(r"\n\s*\n", window))
    paragraph_ends = [
        start + match.end()
        for match in paragraph_matches
        if start + match.end() >= minimum_boundary
    ]

    if paragraph_ends:
        return paragraph_ends[-1]

    # Otherwise prefer sentence boundaries.
    sentence_matches = list(
        re.finditer(r'[.!?]["\')\]]*\s+', window)
    )
    sentence_ends = [
        start + match.end()
        for match in sentence_matches
        if start + match.end() >= minimum_boundary
    ]

    if sentence_ends:
        return sentence_ends[-1]

    # Fall back to a word boundary.
    whitespace_positions = [
        start + match.end()
        for match in re.finditer(r"\s+", window)
        if start + match.end() >= minimum_boundary
    ]

    if whitespace_positions:
        return whitespace_positions[-1]

    # A single unusually long word may require a hard split.
    return limit


def _find_next_start(
    text: str,
    end: int,
    overlap: int,
) -> int:
    """Start the next chunk near the requested overlap at a word boundary."""

    target = max(0, end - overlap)

    while target < end and not text[target].isspace():
        target += 1

    while target < end and text[target].isspace():
        target += 1

    return target


def chunk_text(
    content: str,
    *,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Split document text into overlapping, readable chunks.

    Character offsets refer to the stripped source text. Chunk content is
    trimmed, while the offsets identify the source span used to create it.
    """

    if not isinstance(content, str):
        raise ChunkingError("Document content must be a string.")

    text = content.strip()

    if not text:
        return []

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

    chunks = []
    start = 0

    while start < len(text):
        end = _find_chunk_end(text, start, max_chars)

        if end <= start:
            raise ChunkingError("Chunking failed to make forward progress.")

        chunk_content = text[start:end].strip()

        if chunk_content:
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    content=chunk_content,
                    start_char=start,
                    end_char=end,
                )
            )

        if end >= len(text):
            break

        next_start = _find_next_start(text, end, overlap)

        if next_start <= start:
            raise ChunkingError("Chunking failed to advance to the next section.")

        start = next_start

    return chunks
