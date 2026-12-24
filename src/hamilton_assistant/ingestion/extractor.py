from dataclasses import dataclass, field
from typing import Any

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
    "input",
    "select",
    "textarea",
    "aside",
    "button:not(.accordion-item--toggle)",
    '[role="navigation"]',
    '[role="banner"]',
    '[role="contentinfo"]',
    '[aria-hidden="true"]',
    ".hidden",
    ".visually-hidden",
    ".sidebar",
    ".menu",
    ".breadcrumb",
    ".breadcrumbs",
    ".block-hami-alerts-block",
    ".links-with-title",
    "#main-navigation",
    "#breadcrumb",
]

CONTENT_SELECTORS = [
    "main",
    "article",
    '[role="main"]',
]

BLOCK_ELEMENTS = {
    "address",
    "blockquote",
    "dd",
    "dt",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "pre",
}

LIST_ELEMENTS = {"ul", "ol"}

ACCORDION_SELECTOR = ".accordion-item"

RECORD_SELECTOR = ".block-content--type-text-listing-item"


class ExtractionError(ValueError):
    """Raised when usable webpage content cannot be extracted."""


@dataclass(frozen=True)
class ContentBlock:
    """A logical content unit extracted from a webpage."""

    block_type: str
    content: str
    heading_path: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractedPage:
    """Structured content extracted from a City webpage."""

    title: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)
    blocks: tuple[ContentBlock, ...] = ()


def _normalize_text(value: str) -> str:
    """Normalize whitespace without destroying meaningful content."""
    return " ".join(value.split())


def _extract_links(element: Tag) -> list[dict[str, str]]:
    """Extract links associated with a content block."""
    links = []

    for anchor in element.find_all("a", href=True):
        label = _normalize_text(anchor.get_text(" ", strip=True))
        href = anchor.get("href", "")

        if label and href:
            links.append(
                {
                    "text": label,
                    "href": str(href),
                }
            )

    return links


def _first_text(soup: BeautifulSoup, selector: str) -> str:
    element = soup.select_one(selector)

    if element is None:
        return ""

    return _normalize_text(element.get_text(" ", strip=True))


def _remove_unwanted_content(soup: BeautifulSoup) -> None:
    """Remove navigation and interface elements while retaining accordions."""
    for selector in REMOVE_SELECTORS:
        for element in soup.select(selector):
            element.decompose()


def _select_content_root(soup: BeautifulSoup) -> Tag:
    for selector in CONTENT_SELECTORS:
        element = soup.select_one(selector)

        if isinstance(element, Tag):
            return element

    if isinstance(soup.body, Tag):
        return soup.body

    if isinstance(soup.html, Tag):
        return soup.html

    raise ExtractionError("No usable HTML content container was found.")


def _table_to_text(table: Tag) -> str:
    """Convert a table into readable rows with column labels."""
    rows = []

    header_cells = []

    header_row = table.find("tr")

    if header_row:
        header_cells = [
            _normalize_text(cell.get_text(" ", strip=True))
            for cell in header_row.find_all(["th", "td"], recursive=False)
        ]

    for row in table.find_all("tr"):
        cells = [
            _normalize_text(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"], recursive=False)
        ]

        if not any(cells):
            continue

        if header_cells and cells == header_cells:
            continue

        if header_cells and len(header_cells) == len(cells):
            row_text = "; ".join(
                f"{header}: {value}"
                for header, value in zip(header_cells, cells)
                if value
            )
        else:
            row_text = " | ".join(value for value in cells if value)

        if row_text:
            rows.append(row_text)

    return "\n".join(rows)


def _extract_list_items(
    element: Tag,
    *,
    depth: int = 0,
) -> list[str]:
    """Extract list items while preserving nested list relationships."""
    results = []

    for child in element.find_all("li", recursive=False):
        text_parts = []

        for node in child.children:
            if isinstance(node, Tag) and node.name in LIST_ELEMENTS:
                continue

            if isinstance(node, Tag):
                text = _normalize_text(node.get_text(" ", strip=True))
            else:
                text = _normalize_text(str(node))

            if text:
                text_parts.append(text)

        item_text = " ".join(text_parts)

        if item_text:
            prefix = "  " * depth + "- "
            results.append(prefix + item_text)

        for nested in child.find_all(LIST_ELEMENTS, recursive=False):
            results.extend(_extract_list_items(nested, depth=depth + 1))

    return results


def _append_block(
    blocks: list[ContentBlock],
    *,
    block_type: str,
    content: str,
    heading_path: tuple[str, ...],
    metadata: dict[str, Any] | None = None,
) -> None:
    content = content.strip()

    if not content:
        return

    blocks.append(
        ContentBlock(
            block_type=block_type,
            content=content,
            heading_path=heading_path,
            metadata=metadata or {},
        )
    )


def _extract_record(
    element: Tag,
    heading_path: tuple[str, ...],
) -> ContentBlock | None:
    """Keep a structured listing record together."""
    content_root = element.select_one(".block-content__content")

    if content_root is None:
        content_root = element

    heading = content_root.find(["h2", "h3", "h4", "h5", "h6"])

    title = _normalize_text(heading.get_text(" ", strip=True)) if heading else ""

    parts = []

    if title:
        parts.append(title)

    for child in content_root.find_all(["p", "ul", "ol", "table"], recursive=True):
        if child.find_parent(["ul", "ol"]) and child.name in {"ul", "ol"}:
            continue

        if child.name in {"ul", "ol"}:
            parts.extend(_extract_list_items(child))
        elif child.name == "table":
            table_text = _table_to_text(child)

            if table_text:
                parts.append(table_text)
        else:
            text = _normalize_text(child.get_text(" ", strip=True))

            if text and text not in parts:
                parts.append(text)

    content = "\n".join(parts)

    if not content:
        return None

    return ContentBlock(
        block_type="record",
        content=content,
        heading_path=heading_path,
        metadata={
            "record_title": title,
        },
    )


def _extract_blocks(root: Tag) -> tuple[ContentBlock, ...]:
    """Walk the page in document order and preserve logical structures."""
    blocks: list[ContentBlock] = []
    heading_path: list[str] = []
    accordion_index = 0

    def walk(element: Tag) -> None:
        nonlocal accordion_index

        for child in element.children:
            if not isinstance(child, Tag):
                continue

            name = child.name

            if child.select_one(RECORD_SELECTOR) is not None:
                walk(child)
                continue

            if RECORD_SELECTOR.replace(".", "") in child.get("class", []):
                record = _extract_record(child, tuple(heading_path))

                if record:
                    blocks.append(record)

                continue

            if name in {"script", "style", "noscript"}:
                continue

            if child.select_one(ACCORDION_SELECTOR) is not None:
                walk(child)
                continue

            if "accordion-item" in child.get("class", []):
                accordion_index += 1
                accordion_id = f"accordion-{accordion_index}"

                toggle = child.select_one(".accordion-item--toggle")
                accordion_title = (
                    _normalize_text(toggle.get_text(" ", strip=True)) if toggle else ""
                )

                if accordion_title:
                    _append_block(
                        blocks,
                        block_type="accordion_title",
                        content=accordion_title,
                        heading_path=tuple(heading_path),
                        metadata={"accordion_id": accordion_id},
                    )

                for content_child in child.children:
                    if not isinstance(content_child, Tag):
                        continue

                    if toggle and content_child is toggle:
                        continue

                    previous_count = len(blocks)
                    walk(content_child)

                    for index in range(previous_count, len(blocks)):
                        metadata = dict(blocks[index].metadata)
                        metadata["accordion_id"] = accordion_id

                        blocks[index] = ContentBlock(
                            block_type=blocks[index].block_type,
                            content=blocks[index].content,
                            heading_path=blocks[index].heading_path,
                            metadata=metadata,
                        )

                continue

            if name in {f"h{i}" for i in range(1, 7)}:
                level = int(name[1])
                heading = _normalize_text(child.get_text(" ", strip=True))

                if heading:
                    heading_path[:] = heading_path[: level - 1]
                    heading_path.append(heading)

                    _append_block(
                        blocks,
                        block_type="heading",
                        content=heading,
                        heading_path=tuple(heading_path),
                        metadata={"level": level},
                    )

                continue

            if name == "table":
                table_text = _table_to_text(child)

                _append_block(
                    blocks,
                    block_type="table",
                    content=table_text,
                    heading_path=tuple(heading_path),
                    metadata={
                        "links": _extract_links(child),
                    },
                )

                continue

            if name in LIST_ELEMENTS:
                list_text = "\n".join(_extract_list_items(child))

                _append_block(
                    blocks,
                    block_type="list",
                    content=list_text,
                    heading_path=tuple(heading_path),
                    metadata={
                        "ordered": name == "ol",
                        "links": _extract_links(child),
                    },
                )

                continue

            if name in BLOCK_ELEMENTS:
                text = _normalize_text(child.get_text(" ", strip=True))

                if text:
                    _append_block(
                        blocks,
                        block_type="paragraph",
                        content=text,
                        heading_path=tuple(heading_path),
                        metadata={
                            "links": _extract_links(child),
                        },
                    )

                continue

            walk(child)

    walk(root)

    return tuple(blocks)


def extract_page(html: str) -> ExtractedPage:
    """Extract structured content from a City of Hamilton webpage."""
    if not isinstance(html, str):
        raise ExtractionError("HTML content must be a string.")

    if not html.strip():
        raise ExtractionError("HTML content is empty.")

    soup = BeautifulSoup(html, "html.parser")

    title = (
        _first_text(soup, "h1") or _first_text(soup, "title") or "Untitled City webpage"
    )

    description = ""

    description_element = soup.find(
        "meta",
        attrs={"name": "description"},
    )

    if description_element:
        description = _normalize_text(str(description_element.get("content", "")))

    _remove_unwanted_content(soup)

    root = _select_content_root(soup)
    blocks = _extract_blocks(root)

    if not blocks:
        raise ExtractionError("No usable page content was extracted.")

    content_parts = []

    for block in blocks:
        if block.block_type == "heading":
            level = block.metadata.get("level", 2)
            content_parts.append(f"{'#' * level} {block.content}")
        elif block.block_type == "list":
            content_parts.append(block.content)
        else:
            content_parts.append(block.content)

    content = "\n\n".join(part for part in content_parts if part.strip())

    if not content.strip():
        raise ExtractionError("No usable page content was extracted.")

    return ExtractedPage(
        title=title,
        content=content,
        metadata={
            "description": description,
        },
        blocks=blocks,
    )
