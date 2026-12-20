from collections.abc import Sequence

from hamilton_assistant.retrieval.models import HybridRankedChunk

NO_EVIDENCE_RESPONSE = (
    "I couldn't find relevant information in the official City of Hamilton "
    "sources available to me, so I can't verify the answer. Please check "
    "the official City of Hamilton website for the latest information."
)


def format_retrieved_evidence(
    results: Sequence[HybridRankedChunk],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Format retrieved chunks and map each evidence item to its source."""

    evidence: list[str] = []
    evidence_sources: dict[str, dict[str, str]] = {}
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

    return evidence, evidence_sources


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
