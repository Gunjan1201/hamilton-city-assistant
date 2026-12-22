from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from hamilton_assistant.ingestion.hierarchical_models import (
    HierarchicalDocument,
    HierarchicalExtractionError,
    ParentSection,
)


@dataclass(frozen=True, slots=True)
class _ContentBlock:
    text: str


REMOVE_SELECTORS = (
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    ".breadcrumb",
    ".breadcrumbs",
    ".menu",
    ".navigation",
    ".sidebar",
    ".block-sidebar-menu",
    ".share",
    ".social-media",
    ".cookie-banner",
    ".cookie-consent",
    ".related-links",
    ".image-cta",
    "iframe",
    ".block-hami-alerts-block",
)


def _normalize_text(value: str) -> str:
    """Normalize whitespace while preserving readable text."""
    return re.sub(r"\s+", " ", value).strip()


def _extract_title(soup: BeautifulSoup, root: Tag) -> str:
    """Find the best available document title."""
    h1 = root.find("h1")
    if h1:
        title = _normalize_text(h1.get_text(" ", strip=True))
        if title:
            return title

    if soup.title:
        title = _normalize_text(soup.title.get_text(" ", strip=True))
        if title:
            return title

    return "Untitled document"


def _select_content_root(soup: BeautifulSoup) -> Tag:
    """Select the main content container."""
    for selector in ("main", "article", '[role="main"]'):
        root = soup.select_one(selector)
        if isinstance(root, Tag):
            return root

    if soup.body:
        return soup.body

    if isinstance(soup, Tag):
        return soup

    raise HierarchicalExtractionError("HTML document has no usable content root")


def _remove_interface_elements(root: Tag) -> None:
    """Remove page chrome without removing accordion headings."""
    for selector in REMOVE_SELECTORS:
        for element in root.select(selector):
            element.decompose()


def _render_list(element: Tag) -> str:
    """Render list items, including nested lists, without losing their text."""
    lines: list[str] = []
    ordered = element.name == "ol"

    for index, item in enumerate(element.find_all("li", recursive=False), start=1):
        direct_text: list[str] = []

        for child in item.children:
            if isinstance(child, Tag) and child.name in {"ul", "ol"}:
                continue

            if isinstance(child, Tag):
                text = _normalize_text(child.get_text(" ", strip=True))
            else:
                text = _normalize_text(str(child))

            if text:
                direct_text.append(text)

        item_text = _normalize_text(" ".join(direct_text))
        if item_text:
            prefix = f"{index}." if ordered else "-"
            lines.append(f"{prefix} {item_text}")

        for nested in item.find_all(["ul", "ol"], recursive=False):
            nested_text = _render_list(nested)
            if nested_text:
                lines.extend(f"  {line}" for line in nested_text.splitlines())

    return "\n".join(lines)


def _render_table(table: Tag) -> str:
    """Render table rows while retaining all cell values and headers."""
    rows: list[tuple[list[str], bool]] = []

    for row in table.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        values = [_normalize_text(cell.get_text(" ", strip=True)) for cell in cells]

        if any(values):
            is_header = bool(cells) and all(cell.name == "th" for cell in cells)
            rows.append((values, is_header))

    if not rows:
        return ""

    header: list[str] | None = next(
        (values for values, is_header in rows if is_header),
        None,
    )

    output: list[str] = []

    for values, is_header in rows:
        if is_header and values == header:
            continue

        if header and len(header) == len(values):
            output.append(
                " | ".join(
                    f"{header[index]}: {value}" for index, value in enumerate(values)
                )
            )
        else:
            output.append(
                " | ".join(
                    f"Column {index + 1}: {value}" for index, value in enumerate(values)
                )
            )

    return "\n".join(output)


def _render_accordion_item(item: Tag) -> str:
    """Keep an accordion title attached to its explanatory content."""
    toggle = item.select_one(".accordion-item--toggle")
    title = _normalize_text(toggle.get_text(" ", strip=True)) if toggle else ""

    content = item.select_one(".accordion-item--content")
    if content is None:
        content = item

    body = _render_container(content, skip_accordion=True)

    if title and body:
        return f"{title}\n{body}"
    if title:
        return title

    return body


def _render_element(element: Tag) -> str:
    """Render a content element into readable text."""
    if element.name == "button":
        return ""

    if element.name in {"ul", "ol"}:
        return _render_list(element)

    if element.name == "table":
        return _render_table(element)

    if element.name in {"p", "blockquote", "address", "pre"}:
        return _normalize_text(element.get_text(" ", strip=True))

    return ""


def _extract_quick_links(
    container: Tag,
) -> list[tuple[str | None, int | None, str]]:
    """
    Extract quick-link cards as independent parent sections.

    The introductory summary remains under the page title. Each card title
    becomes a heading, and its description and internal link stay together.
    """
    result: list[tuple[str | None, int | None, str]] = []

    summary = container.select_one(".summary")
    if summary:
        summary_text = _normalize_text(summary.get_text(" ", strip=True))
        if summary_text:
            result.append((None, None, summary_text))

    for wrapper in container.select(".quicklink-wrapper"):
        link = wrapper.select_one("a.quicklink")
        title_tag = wrapper.select_one(".quicklink__title")
        summary_tag = wrapper.select_one(".quicklink--summary")

        title = (
            _normalize_text(title_tag.get_text(" ", strip=True)) if title_tag else ""
        )
        description = (
            _normalize_text(summary_tag.get_text(" ", strip=True))
            if summary_tag
            else ""
        )

        if not title and not description:
            continue

        if title:
            result.append((title, 2, ""))

        content_parts: list[str] = []

        if description:
            content_parts.append(description)

        href = _normalize_text(str(link.get("href", ""))) if link else ""
        if href:
            content_parts.append(f"Official page: {href}")

        if content_parts:
            result.append((None, None, "\n".join(content_parts)))

    return result


def _render_container(
    container: Tag,
    *,
    skip_accordion: bool = False,
) -> str:
    """Render content in document order, avoiding duplicate nested content."""
    blocks: list[str] = []

    def visit(node: Tag) -> None:
        for child in node.children:
            if not isinstance(child, Tag):
                continue

            classes = child.get("class", [])
            is_accordion_item = "accordion-item" in classes

            if is_accordion_item and not skip_accordion:
                rendered = _render_accordion_item(child)
                if rendered:
                    blocks.append(rendered)
                continue

            if child.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                continue

            rendered = _render_element(child)
            if rendered:
                blocks.append(rendered)
                continue

            if child.name == "button":
                continue

            visit(child)

    visit(container)
    return "\n\n".join(block for block in blocks if block).strip()


def _extract_blocks(root: Tag) -> list[tuple[str | None, int | None, str]]:
    """Collect headings and content blocks in their original order."""
    result: list[tuple[str | None, int | None, str]] = []

    def visit(node: Tag) -> None:
        for child in node.children:
            if not isinstance(child, Tag):
                continue

            classes = child.get("class", [])

            if "accordion-item" in classes:
                rendered = _render_accordion_item(child)
                if rendered:
                    result.append((None, None, rendered))
                continue

            # Drupal quick-link components contain meaningful card titles
            # and descriptions but do not necessarily use article headings.
            if "quick-links" in classes and child.select_one(".quicklink-wrapper"):
                result.extend(_extract_quick_links(child))
                continue

            if child.name in {"h2", "h3", "h4", "h5", "h6"}:
                heading = _normalize_text(child.get_text(" ", strip=True))
                if heading:
                    result.append((heading, int(child.name[1]), ""))
                continue

            if child.name == "h1":
                continue

            rendered = _render_element(child)
            if rendered:
                result.append((None, None, rendered))
                continue

            if child.name == "button":
                continue

            visit(child)

    visit(root)
    return result


def _build_sections(
    blocks: list[tuple[str | None, int | None, str]],
    title: str,
) -> tuple[ParentSection, ...]:
    """Build heading-based parent sections and normalized document offsets."""
    sections: list[dict[str, object]] = []
    heading_stack: list[tuple[int, str]] = []

    current_heading = title
    current_level = 1
    current_path = (title,)
    current_content: list[str] = []

    def flush() -> None:
        nonlocal current_content

        content = "\n\n".join(block for block in current_content if block).strip()

        if content:
            sections.append(
                {
                    "heading": current_heading,
                    "heading_level": current_level,
                    "heading_path": current_path,
                    "content": content,
                }
            )

        current_content = []

    for heading, level, content in blocks:
        if heading is not None and level is not None:
            flush()

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            heading_stack.append((level, heading))
            current_heading = heading
            current_level = level
            current_path = (title, *(name for _, name in heading_stack))
            continue

        if content:
            current_content.append(content)

    flush()

    # Pages without H2-H6 headings still get a usable parent section.
    if not sections:
        fallback_content = "\n\n".join(
            content for _, _, content in blocks if content
        ).strip()

        if fallback_content:
            sections.append(
                {
                    "heading": title,
                    "heading_level": 1,
                    "heading_path": (title,),
                    "content": fallback_content,
                }
            )

    result: list[ParentSection] = []
    cursor = 0

    for index, section in enumerate(sections):
        content = str(section["content"])
        start = cursor
        end = start + len(content)

        result.append(
            ParentSection(
                section_index=index,
                heading=str(section["heading"]),
                heading_level=int(section["heading_level"]),
                heading_path=tuple(section["heading_path"]),
                content=content,
                start_char=start,
                end_char=end,
            )
        )

        cursor = end + 2

    return tuple(result)


def extract_hierarchical_page(html: str) -> HierarchicalDocument:
    """Extract a page into heading-based parent sections."""
    if not html or not html.strip():
        raise HierarchicalExtractionError("HTML document is empty")

    soup = BeautifulSoup(html, "html.parser")
    root = _select_content_root(soup)
    title = _extract_title(soup, root)

    _remove_interface_elements(root)

    description_tag = soup.find("meta", attrs={"name": "description"})
    description = (
        _normalize_text(str(description_tag.get("content", "")))
        if description_tag
        else ""
    )

    blocks = _extract_blocks(root)
    sections = _build_sections(blocks, title)

    if not sections:
        raise HierarchicalExtractionError(
            f"No readable content found for document: {title}"
        )

    metadata = {}
    if description:
        metadata["description"] = description

    return HierarchicalDocument(
        title=title,
        sections=sections,
        metadata=metadata,
    )


def extract_hierarchical_file(path: str | Path) -> HierarchicalDocument:
    """Read and extract a local HTML file."""
    file_path = Path(path)

    try:
        html = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HierarchicalExtractionError(
            f"Unable to read HTML file: {file_path}"
        ) from exc

    return extract_hierarchical_page(html)
