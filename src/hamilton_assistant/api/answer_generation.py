import re
from collections.abc import Sequence

from hamilton_assistant.retrieval.models import HybridRankedChunk

NO_EVIDENCE_RESPONSE = (
    "I couldn't find relevant information in the official City of Hamilton "
    "sources available to me, so I can't verify the answer. Please check "
    "the official City of Hamilton website for the latest information."
)

SOURCE_LABEL_PATTERN = re.compile(r"\[(S\d+)\]")

SOURCES_SECTION_PATTERN = re.compile(
    r"(?:^|\r?\n)Sources:[ \t]*\r?\n"
    r"((?:[ \t]*\[S\d+\][ \t]*(?:\r?\n|$))*)"
    r"[ \t\r\n]*\Z"
)

def format_retrieved_evidence(
    results: Sequence[HybridRankedChunk],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Format retrieved chunks and map each evidence item to its source."""

    evidence, evidence_sources, _ = format_retrieved_evidence_with_ids(results)

    return evidence, evidence_sources


def format_retrieved_evidence_with_ids(
    results: Sequence[HybridRankedChunk],
) -> tuple[list[str], dict[str, dict[str, str]], list[int]]:
    """Format retrieved chunks while preserving their original chunk IDs."""

    evidence: list[str] = []
    evidence_sources: dict[str, dict[str, str]] = {}
    chunk_ids: list[int] = []

    source_labels: dict[str, str] = {}
    source_metadata: dict[str, dict[str, str]] = {}

    for result in results:
        chunk = result.chunk
        source_url = chunk.source_url

        if source_url not in source_labels:
            label = f"S{len(source_labels) + 1}"
            source_labels[source_url] = label
            source_metadata[label] = {
                "title": chunk.title,
                "url": source_url,
                "category": chunk.category,
            }

        label = source_labels[source_url]

        formatted = (
            f"[{label}]\n"
            f"Title: {chunk.title}\n"
            f"Category: {chunk.category}\n"
            f"Official URL: {source_url}\n"
            f"Content:\n{chunk.content}"
        )

        evidence.append(formatted)
        evidence_sources[formatted] = source_metadata[label]
        chunk_ids.append(chunk.chunk_id)

    return evidence, evidence_sources, chunk_ids


def get_included_sources(
    included_evidence: Sequence[str],
    evidence_sources: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    """Return unique citations for evidence retained by the context budget."""

    citations: list[dict[str, str]] = []
    included_urls: set[str] = set()

    for evidence_item in included_evidence:
        source = evidence_sources.get(evidence_item)

        if source is None:
            continue

        url = source["url"]

        if url in included_urls:
            continue

        included_urls.add(url)

        label = next(
            (
                item.split("\n", 1)[0].strip("[]")
                for item in included_evidence
                if evidence_sources.get(item, {}).get("url") == url
            ),
            "",
        )

        citations.append(
            {
                "label": label,
                "title": source["title"],
                "url": url,
                "category": source["category"],
            }
        )

    return citations


def get_included_sources_for_chunks(
    included_chunks: Sequence[HybridRankedChunk],
    source_labels: dict[str, str],
) -> list[dict[str, str]]:
    """Return unique citations for structured evidence retained by the budget."""

    citations: list[dict[str, str]] = []
    included_urls: set[str] = set()

    for result in included_chunks:
        chunk = result.chunk
        url = chunk.source_url

        if url in included_urls:
            continue

        included_urls.add(url)

        citations.append(
            {
                "label": source_labels[url],
                "title": chunk.title,
                "url": url,
                "category": chunk.category,
            }
        )

    return citations



def select_cited_sources(
    answer: str,
    available_sources: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """Return available sources listed in the final Sources section."""

    match = SOURCES_SECTION_PATTERN.search(answer)

    if match is None:
        return []

    sources_by_label = {
        source["label"]: source
        for source in available_sources
    }

    selected: list[dict[str, str]] = []
    seen_labels: set[str] = set()

    for label_match in SOURCE_LABEL_PATTERN.finditer(match.group(1)):
        label = label_match.group(1)

        if label in seen_labels:
            continue

        source = sources_by_label.get(label)

        if source is None:
            continue

        seen_labels.add(label)
        selected.append(source)

    return selected