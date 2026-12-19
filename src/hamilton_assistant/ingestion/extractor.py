
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

REMOVE_SELECTORS = [
    # Non-content elements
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

    # Semantic interface elements
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[aria-hidden='true']",
    "[hidden]",

    # Hamilton.ca / Drupal interface elements
    ".alert-message",
    ".block-hami-alerts-block",
    ".block-sidebar-menu",
    ".menu--container",
    ".breadcrumb",
    "#block-main-navigation",
    "#block-breadcrumbs",
]

CONTENT_SELECTORS = [
    "main",
    "article",
    "[role='main']",
]

BLOCK_ELEMENTS = {
    "address",
    "blockquote",
    "dd",
    "div",
    "dt",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "p",
    "pre",
    "section",
    "td",
    "th",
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
    """Extract text while preserving meaningful HTML block boundaries."""
    blocks = element.find_all(BLOCK_ELEMENTS)

    if not blocks:
        return _normalize_block(element.get_text(" ", strip=True))

    # Only extract leaf blocks to avoid duplicating nested content.
    leaf_blocks = [
        block
        for block in blocks
        if not block.find(BLOCK_ELEMENTS)
    ]

    # If a page has only nested containers, use the outermost
    # available content blocks instead.
    if not leaf_blocks:
        leaf_blocks = [
            block
            for block in blocks
            if not any(parent in blocks for parent in block.parents)
        ]

    lines = []

    for block in leaf_blocks:
        text = _normalize_block(block.get_text(" ", strip=True))

        if text:
            lines.append(text)

    if not lines:
        return _normalize_block(element.get_text(" ", strip=True))

    return "\n".join(lines)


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

    # Remove interface elements before extracting page content.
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

    description_element = soup.select_one(
        "meta[name='description']"
    )

    description = ""

    if description_element is not None:
        description = description_element.get("content", "").strip()

    content = _extract_structured_text(content_element)

    if not content:
        raise ExtractionError(
            "No meaningful page content could be extracted."
        )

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
