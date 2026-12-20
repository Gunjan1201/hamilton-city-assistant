
import statistics
import time
from collections import defaultdict
from pathlib import Path

from hamilton_assistant.backends.langchain.document_loader import (
    CityDocumentLoader,
)
from hamilton_assistant.backends.langchain.document_splitter import (
    LangChainDocumentSplitter,
)
from hamilton_assistant.ingestion.chunker import chunk_text


CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


def calculate_statistics(
    chunks: list[dict],
    source_count: int,
) -> dict:
    """Calculate comparable statistics for a chunking strategy."""

    sizes = [len(chunk["content"]) for chunk in chunks]

    chunks_by_source = defaultdict(list)

    for chunk in chunks:
        chunks_by_source[chunk["source_id"]].append(chunk)

    overlaps = []

    for source_chunks in chunks_by_source.values():
        source_chunks.sort(key=lambda item: item["start"])

        for previous, current in zip(
            source_chunks,
            source_chunks[1:],
        ):
            actual_overlap = max(
                0,
                previous["end"] - current["start"],
            )
            overlaps.append(actual_overlap)

    return {
        "source_count": source_count,
        "chunk_count": len(chunks),
        "average_chunks_per_source": (
            len(chunks) / source_count if source_count else 0
        ),
        "minimum_chunk_size": min(sizes, default=0),
        "average_chunk_size": (
            statistics.mean(sizes) if sizes else 0
        ),
        "median_chunk_size": (
            statistics.median(sizes) if sizes else 0
        ),
        "maximum_chunk_size": max(sizes, default=0),
        "average_actual_overlap": (
            statistics.mean(overlaps) if overlaps else 0
        ),
        "maximum_actual_overlap": max(overlaps, default=0),
    }


def run_custom_chunker(documents) -> tuple[list[dict], float]:
    """Run the existing production chunker without modifying it."""

    results = []

    started = time.perf_counter()

    for document in documents:
        source_id = document.metadata["source_id"]

        chunks = chunk_text(
            document.page_content,
            max_chars=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

        for chunk in chunks:
            results.append(
                {
                    "source_id": source_id,
                    "content": chunk.content,
                    "start": chunk.start_char,
                    "end": chunk.end_char,
                }
            )

    elapsed = time.perf_counter() - started

    return results, elapsed


def run_langchain_splitter(documents) -> tuple[list[dict], float]:
    """Run the LangChain implementation on the same documents."""

    splitter = LangChainDocumentSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    started = time.perf_counter()

    chunks = splitter.split_documents(documents)

    elapsed = time.perf_counter() - started

    results = []

    for chunk in chunks:
        start = chunk.metadata["start_index"]

        results.append(
            {
                "source_id": chunk.metadata["source_id"],
                "content": chunk.page_content,
                "start": start,
                "end": start + len(chunk.page_content),
            }
        )

    return results, elapsed


def print_comparison(
    custom_stats: dict,
    langchain_stats: dict,
    custom_time: float,
    langchain_time: float,
) -> None:
    """Print a side-by-side comparison."""

    metrics = [
        ("Source documents", "source_count", ".0f"),
        ("Total chunks", "chunk_count", ".0f"),
        (
            "Chunks per source",
            "average_chunks_per_source",
            ".2f",
        ),
        ("Minimum chunk size", "minimum_chunk_size", ".0f"),
        ("Average chunk size", "average_chunk_size", ".2f"),
        ("Median chunk size", "median_chunk_size", ".2f"),
        ("Maximum chunk size", "maximum_chunk_size", ".0f"),
        (
            "Average actual overlap",
            "average_actual_overlap",
            ".2f",
        ),
        (
            "Maximum actual overlap",
            "maximum_actual_overlap",
            ".0f",
        ),
    ]

    print("\n" + "=" * 78)
    print("HAMILTON CITY ASSISTANT: CHUNKING COMPARISON")
    print("=" * 78)

    print(
        f"{'Metric':<30}"
        f"{'Custom chunker':>22}"
        f"{'LangChain':>22}"
    )

    print("-" * 78)

    for label, key, number_format in metrics:
        custom_value = format(
            custom_stats[key],
            number_format,
        )
        langchain_value = format(
            langchain_stats[key],
            number_format,
        )

        print(
            f"{label:<30}"
            f"{custom_value:>22}"
            f"{langchain_value:>22}"
        )

    print("-" * 78)

    print(
        f"{'Processing time (seconds)':<30}"
        f"{custom_time:>22.4f}"
        f"{langchain_time:>22.4f}"
    )

    print("=" * 78)

    print(f"\nConfigured chunk size: {CHUNK_SIZE}")
    print(f"Configured overlap:    {CHUNK_OVERLAP}")

    print("\nComparison completed.")


def main() -> None:
    """Load the local corpus and compare both chunkers."""

    print("Loading local City of Hamilton documents...")

    documents = CityDocumentLoader().load()

    if not documents:
        raise RuntimeError("No source documents were loaded.")

    print(f"Loaded {len(documents)} source documents.")

    print("\nRunning existing custom chunker...")

    custom_chunks, custom_time = run_custom_chunker(
        documents
    )

    print(f"Generated {len(custom_chunks)} custom chunks.")

    print("\nRunning LangChain splitter...")

    langchain_chunks, langchain_time = run_langchain_splitter(
        documents
    )

    print(f"Generated {len(langchain_chunks)} LangChain chunks.")

    custom_stats = calculate_statistics(
        custom_chunks,
        len(documents),
    )

    langchain_stats = calculate_statistics(
        langchain_chunks,
        len(documents),
    )

    print_comparison(
        custom_stats,
        langchain_stats,
        custom_time,
        langchain_time,
    )


if __name__ == "__main__":
    main()
