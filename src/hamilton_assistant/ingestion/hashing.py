
import hashlib
import re


def normalize_content(content: str) -> str:
    """
    Normalize extracted webpage text for consistent comparison.

    - Normalize line endings.
    - Collapse spaces, tabs, and single line breaks into spaces.
    - Preserve paragraph boundaries.
    - Remove excessive blank lines.
    """
    if not isinstance(content, str):
        raise TypeError("Content must be a string.")

    content = content.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize each line.
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in content.split("\n")
    ]

    # Preserve paragraph boundaries (two or more line breaks).
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{2,}", "\n\n", normalized)

    # Convert single line breaks into spaces.
    normalized = re.sub(r"(?<!\n)\n(?!\n)", " ", normalized)

    # Collapse repeated spaces created by line-break replacement.
    normalized = re.sub(r" {2,}", " ", normalized)

    return normalized.strip()


def calculate_content_hash(content: str) -> str:
    """Return the SHA-256 hash of normalized UTF-8 content."""
    normalized = normalize_content(content)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
