
import re
from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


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


def _chunk_plain_text(
    text: str,
    *,
    max_chars: int,
    overlap: int,
) -> list[DocumentChunk]:
    """Chunk plain text without interpreting heading markers."""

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


def _split_sections(text: str) -> list[tuple[str, str, int]]:
    """
    Split heading-aware content into sections.

    Each tuple contains heading context, section body, and the body's
    starting character offset in the original stripped document.
    """

    sections = []
    heading_stack: list[tuple[int, str]] = []
    body_lines: list[str] = []
    body_start: int | None = None
    position = 0

    def flush_section() -> None:
        nonlocal body_lines, body_start

        if not body_lines or body_start is None:
            body_lines = []
            body_start = None
            return

        raw_body = "".join(body_lines)
        leading_whitespace = len(raw_body) - len(raw_body.lstrip())
        body = raw_body.strip()

        if body:
            heading_context = "\n".join(
                f"{'#' * level} {heading}"
                for level, heading in heading_stack
            )

            sections.append(
                (
                    heading_context,
                    body,
                    body_start + leading_whitespace,
                )
            )

        body_lines = []
        body_start = None

    for line in text.splitlines(keepends=True):
        line_content = line.rstrip("\r\n")
        match = HEADING_PATTERN.match(line_content)

        if match:
            flush_section()

            level = len(match.group(1))
            heading = match.group(2).strip()

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            heading_stack.append((level, heading))
        else:
            if body_start is None:
                if line.strip():
                    body_start = position
                    body_lines.append(line)
            else:
                body_lines.append(line)

        position += len(line)

    flush_section()

    return sections


def _chunk_heading_sections(
    text: str,
    *,
    max_chars: int,
    overlap: int,
) -> list[DocumentChunk]:
    """Chunk sections while repeating heading context when needed."""

    sections = _split_sections(text)
    chunks: list[DocumentChunk] = []

    for heading_context, body, section_start in sections:
        prefix = f"{heading_context}\n\n" if heading_context else ""

        # Reserve space for heading context so chunks remain within
        # the configured maximum size.
        context_limit = max_chars // 3

        if len(prefix) > context_limit:
            lines = heading_context.splitlines()
            latest_heading = lines[-1] if lines else ""
            latest_heading = latest_heading[:max(0, context_limit - 1)]

            prefix = f"{latest_heading}\n\n" if latest_heading else ""

        body_limit = max_chars - len(prefix)

        if body_limit <= 0:
            prefix = ""
            body_limit = max_chars

        effective_overlap = min(overlap, body_limit - 1)

        body_chunks = _chunk_plain_text(
            body,
            max_chars=body_limit,
            overlap=effective_overlap,
        )

        for body_chunk in body_chunks:
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    content=f"{prefix}{body_chunk.content}".strip(),
                    start_char=section_start + body_chunk.start_char,
                    end_char=section_start + body_chunk.end_char,
                )
            )

    return chunks


def chunk_text(
    content: str,
    *,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Split document text into overlapping, readable chunks.

    Heading-aware documents retain section context in each chunk.
    Character offsets refer to the original stripped document body;
    repeated heading context is not included in those offsets.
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

    if not re.search(r"(?m)^#{1,6}\s+.+$", text):
        return _chunk_plain_text(
            text,
            max_chars=max_chars,
            overlap=overlap,
        )

    return _chunk_heading_sections(
        text,
        max_chars=max_chars,
        overlap=overlap,
    )
