import hashlib
import re

HEADING_PATTERN = re.compile(r"^#{1,6}\s+")


def normalize_content(content: str) -> str:
    """
    Normalize extracted webpage text while preserving Markdown headings.

    - Normalize line endings.
    - Collapse spaces and tabs.
    - Convert ordinary single line breaks into spaces.
    - Preserve Markdown heading boundaries.
    - Preserve paragraph boundaries.
    - Remove excessive blank lines.
    """
    if not isinstance(content, str):
        raise TypeError("Content must be a string.")

    content = content.replace("\r\n", "\n").replace("\r", "\n")

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in content.split("\n")
    ]

    normalized_lines: list[str] = []

    for line in lines:
        if not line:
            if normalized_lines and normalized_lines[-1] != "":
                normalized_lines.append("")
            continue

        if HEADING_PATTERN.match(line):
            if normalized_lines and normalized_lines[-1] != "":
                normalized_lines.append("")

            normalized_lines.append(line)
            normalized_lines.append("")
            continue

        if normalized_lines and normalized_lines[-1] == "":
            normalized_lines.append(line)
        elif normalized_lines:
            normalized_lines[-1] = (
                f"{normalized_lines[-1]} {line}"
            )
        else:
            normalized_lines.append(line)

    normalized = "\n".join(normalized_lines)

    return normalized.strip()


def calculate_content_hash(content: str) -> str:
    """Return the SHA-256 hash of normalized UTF-8 content."""
    normalized = normalize_content(content)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
