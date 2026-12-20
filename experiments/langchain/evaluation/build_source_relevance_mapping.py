
import json
from pathlib import Path
from typing import Any

from hamilton_assistant.db.connection import get_connection


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EVALUATION_CASES_PATH = (
    PROJECT_ROOT
    / "config"
    / "evaluation"
    / "retrieval_evaluation_cases.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "langchain"
    / "evaluation"
    / "source_relevance_mapping.json"
)

TENANT_ID = "hamilton-city"


class RelevanceMappingError(RuntimeError):
    """Raised when existing evaluation relevance data cannot be mapped."""


def load_evaluation_cases() -> list[dict[str, Any]]:
    """Load and validate the existing retrieval evaluation dataset."""

    with EVALUATION_CASES_PATH.open(encoding="utf-8-sig") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise RelevanceMappingError(
            "Evaluation dataset must contain a non-empty list."
        )

    seen_case_ids: set[str] = set()

    for case in cases:
        if not isinstance(case, dict):
            raise RelevanceMappingError("Every evaluation case must be an object.")

        case_id = case.get("id")
        query = case.get("query")
        chunk_ids = case.get("relevant_chunk_ids")

        if not isinstance(case_id, str) or not case_id.strip():
            raise RelevanceMappingError("Every case must have a valid ID.")

        if case_id in seen_case_ids:
            raise RelevanceMappingError(
                f"Duplicate evaluation case ID: {case_id}"
            )

        seen_case_ids.add(case_id)

        if not isinstance(query, str) or not query.strip():
            raise RelevanceMappingError(
                f"Case {case_id} has an invalid query."
            )

        if not isinstance(chunk_ids, list) or not chunk_ids:
            raise RelevanceMappingError(
                f"Case {case_id} must contain relevant chunk IDs."
            )

        if any(
            not isinstance(chunk_id, int)
            or isinstance(chunk_id, bool)
            or chunk_id <= 0
            for chunk_id in chunk_ids
        ):
            raise RelevanceMappingError(
                f"Case {case_id} contains invalid chunk IDs."
            )

        if len(chunk_ids) != len(set(chunk_ids)):
            raise RelevanceMappingError(
                f"Case {case_id} contains duplicate chunk IDs."
            )

    return cases


def load_chunk_sources(
    chunk_ids: set[int],
) -> dict[int, dict[str, str]]:
    """Read original chunk-to-source mappings from the custom database."""

    query = """
        SELECT
            chunks.id,
            documents.source_url,
            documents.title
        FROM document_chunks AS chunks
        JOIN source_documents AS documents
            ON documents.id = chunks.source_document_id
        WHERE chunks.id = ANY(%s)
          AND documents.is_active = TRUE
    """

    with get_connection(TENANT_ID) as connection:
        rows = connection.execute(
            query,
            (list(sorted(chunk_ids)),),
        ).fetchall()

    mappings: dict[int, dict[str, str]] = {}

    for row in rows:
        chunk_id, source_url, title = row

        mappings[chunk_id] = {
            "source_url": source_url,
            "title": title,
        }

    return mappings


def build_mapping(
    cases: list[dict[str, Any]],
    chunk_sources: dict[int, dict[str, str]],
) -> dict[str, Any]:
    """Build shared source-level relevance judgments for both retrievers."""

    mapped_cases = []

    for case in cases:
        relevant_chunk_ids = case["relevant_chunk_ids"]

        missing_ids = [
            chunk_id
            for chunk_id in relevant_chunk_ids
            if chunk_id not in chunk_sources
        ]

        if missing_ids:
            raise RelevanceMappingError(
                f"Case {case['id']} has unmapped or inactive chunk IDs: "
                f"{missing_ids}"
            )

        relevant_sources: dict[str, str] = {}

        for chunk_id in relevant_chunk_ids:
            source = chunk_sources[chunk_id]
            relevant_sources[source["source_url"]] = source["title"]

        mapped_cases.append(
            {
                "id": case["id"],
                "query": case["query"],
                "relevant_chunk_ids": relevant_chunk_ids,
                "relevant_sources": [
                    {
                        "source_url": source_url,
                        "title": title,
                    }
                    for source_url, title in sorted(relevant_sources.items())
                ],
                "relevant_source_urls": sorted(relevant_sources),
            }
        )

    return {
        "description": (
            "Source-level relevance mapping derived from the existing "
            "custom retrieval evaluation dataset. Original chunk IDs are "
            "preserved for traceability."
        ),
        "tenant_id": TENANT_ID,
        "source_identity": "source_url",
        "evaluation_case_count": len(mapped_cases),
        "original_relevant_chunk_count": sum(
            len(case["relevant_chunk_ids"]) for case in mapped_cases
        ),
        "unique_relevant_source_count": len(
            {
                source_url
                for case in mapped_cases
                for source_url in case["relevant_source_urls"]
            }
        ),
        "cases": mapped_cases,
    }


def main() -> None:
    print("Loading existing retrieval evaluation cases...")
    cases = load_evaluation_cases()

    chunk_ids = {
        chunk_id
        for case in cases
        for chunk_id in case["relevant_chunk_ids"]
    }

    print(f"Evaluation cases: {len(cases)}")
    print(f"Unique relevant chunk IDs: {len(chunk_ids)}")

    print("\nReading original chunk-to-source mappings...")
    chunk_sources = load_chunk_sources(chunk_ids)

    print(f"Mapped chunk IDs: {len(chunk_sources)}")

    if len(chunk_sources) != len(chunk_ids):
        missing_ids = sorted(chunk_ids - set(chunk_sources))
        raise RelevanceMappingError(
            f"Some relevant chunks were not found: {missing_ids}"
        )

    result = build_mapping(cases, chunk_sources)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print("\nSource relevance mapping created.")
    print(f"Evaluation cases: {result['evaluation_case_count']}")
    print(
        "Original relevant chunk references: "
        f"{result['original_relevant_chunk_count']}"
    )
    print(
        "Unique relevant source documents: "
        f"{result['unique_relevant_source_count']}"
    )
    print(f"Output: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
