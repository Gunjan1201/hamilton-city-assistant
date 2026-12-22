
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "footer",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "aside",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[aria-hidden='true']",
    "[hidden]",
    ".alert-message",
    ".block-hami-alerts-block",
    ".block-sidebar-menu",
    ".menu--container",
    ".breadcrumb",
    "#block-main-navigation",
    "#block-breadcrumbs",
]

CONTENT_SELECTORS = ["main", "article", "[role='main']"]

HEADING_TAGS = {f"h{i}" for i in range(1, 7)}

CONTENT_BLOCK_TAGS = {
    "address",
    "blockquote",
    "dd",
    "dt",
    "li",
    "p",
    "pre",
    "tr",
}


class ExtractionError(ValueError):
    """Raised when useful webpage content cannot be extracted."""


@dataclass(frozen=True)
class ExtractedPage:
    title: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


def _normalize_block(value: str) -> str:
    """Collapse all whitespace inside one content block."""
    return re.sub(r"\s+", " ", value).strip()


def _extract_structured_text(element: Tag | BeautifulSoup) -> str:
    """Extract content blocks while preserving heading hierarchy."""

    tags = HEADING_TAGS | CONTENT_BLOCK_TAGS
    blocks = element.find_all(list(tags))

    if not blocks:
        return _normalize_block(element.get_text(" ", strip=True))

    heading_stack: list[tuple[int, str]] = []
    rendered_heading_path: tuple[str, ...] = ()
    lines: list[str] = []

    for block in blocks:
        # Avoid extracting nested blocks twice. The parent block's text
        # already includes its nested content.
        if any(
            isinstance(parent, Tag) and parent.name in tags
            for parent in block.parents
        ):
            continue

        if block.name in HEADING_TAGS:
            heading_text = _normalize_block(block.get_text(" ", strip=True))

            if not heading_text:
                continue

            level = int(block.name[1])

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            heading_stack.append((level, heading_text))
            continue

        text = _normalize_block(block.get_text(" ", strip=True))

        if not text:
            continue

        heading_path = tuple(value for _, value in heading_stack)

        if heading_path and heading_path != rendered_heading_path:
            if lines:
                lines.append("")

            for level, heading in heading_stack:
                lines.append(f"{'#' * level} {heading}")

            lines.append("")
            rendered_heading_path = heading_path

        lines.append(text)

    if not lines:
        return _normalize_block(element.get_text(" ", strip=True))

    return "\n".join(lines).strip()


def _first_text(soup: BeautifulSoup | Tag, selector: str) -> str:
    """Return normalized text from the first matching element."""
    element = soup.select_one(selector)

    if element is None:
        return ""

    return _normalize_block(element.get_text(" ", strip=True))


def extract_page(html: str) -> ExtractedPage:
    """Extract readable page content and basic metadata from HTML."""

    if not isinstance(html, str) or not html.strip():
        raise ExtractionError("HTML content must not be empty.")

    soup = BeautifulSoup(html, "html.parser")

    for element in soup.select(", ".join(REMOVE_SELECTORS)):
        element.decompose()

    content_element: Tag | BeautifulSoup = soup

    for selector in CONTENT_SELECTORS:
        candidate = soup.select_one(selector)

        if candidate is not None:
            content_element = candidate
            break

    title = (
        _first_text(content_element, "h1")
        or _first_text(soup, "h1")
        or _first_text(soup, "title")
    )

    description_element = soup.select_one("meta[name='description']")
    description = ""

    if description_element is not None:
        description = description_element.get("content", "").strip()

    content = _extract_structured_text(content_element)

    if not content:
        raise ExtractionError("No meaningful page content could be extracted.")

    if not title:
        title = "Untitled City webpage"

    metadata = {}

    if description:
        metadata["description"] = description

    return ExtractedPage(
        title=title,
        content=content,
        metadata=metadata,
    )
