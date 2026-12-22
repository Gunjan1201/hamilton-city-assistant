
import argparse
import json
import os
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.api.answer_generation import (
    format_retrieved_evidence,
    get_included_sources,
)
from hamilton_assistant.config import get_model_config
from hamilton_assistant.context import ContextBudget
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIEmbeddingProvider,
)
from hamilton_assistant.pricing import calculate_cost
from hamilton_assistant.retrieval.hierarchical_models import (
    HierarchicalSearchResult,
)
from hamilton_assistant.retrieval.hierarchical_retrieval_service import (
    HierarchicalRetrievalService,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievedChunk,
)
from hamilton_assistant.retrieval.retrieval_service import RetrievalService

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "config"
    / "evaluation"
    / "retrieval_evaluation_cases.json"
)

BASELINE_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "evaluation"
    / "source_retrieval_baseline_20261221T222751Z.json"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

LOCAL_DATABASE_PORT = 5433
LOCAL_DATABASE_NAME = "hamilton_assistant"

TARGET_CASE_IDS = {
    "water_billing_transition",
    "recreation_assistance",
    "social_housing_waitlist",
    "building_permit_requirements",
}

RETRIEVAL_LIMIT = 5
CANDIDATE_LIMIT = 20


def get_local_database_url() -> str:
    """Only permit connections to the isolated local Docker database."""

    database_url = os.getenv("LOCAL_TEST_DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "LOCAL_TEST_DATABASE_URL is required. "
            "Set it to localhost:5433/hamilton_assistant."
        )

    parsed = urlsplit(database_url)

    if (
        parsed.hostname not in {"localhost", "127.0.0.1"}
        or parsed.port != LOCAL_DATABASE_PORT
        or parsed.path.lstrip("/") != LOCAL_DATABASE_NAME
    ):
        raise RuntimeError(
            "Refusing database connection. Expected "
            "localhost:5433/hamilton_assistant."
        )

    return database_url


def local_connection(tenant_id: str = "hamilton-city"):
    """Open a connection to the validated local database."""

    del tenant_id

    return psycopg.connect(
        get_local_database_url(),
        sslmode="disable",
    )


def configure_local_repositories() -> None:
    """Force all five retrieval repositories to use the local database."""

    from importlib import import_module

    flat_keyword = import_module(
        "hamilton_assistant.retrieval.keyword_repository"
    )
    flat_semantic = import_module(
        "hamilton_assistant.retrieval.semantic_repository"
    )
    hierarchical_keyword = import_module(
        "hamilton_assistant.retrieval.hierarchical_keyword_repository"
    )
    hierarchical_parent = import_module(
        "hamilton_assistant.retrieval.hierarchical_parent_repository"
    )
    hierarchical_semantic = import_module(
        "hamilton_assistant.retrieval.hierarchical_semantic_repository"
    )

    flat_semantic.get_connection = local_connection
    flat_keyword.get_connection = local_connection

    hierarchical_semantic.get_connection = local_connection
    hierarchical_keyword.get_connection = local_connection
    hierarchical_parent.get_connection = local_connection

def load_target_cases() -> list[dict]:
    """Load only the four previously identified regression cases."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))

    cases = [
        case
        for case in dataset
        if case["id"] in TARGET_CASE_IDS
    ]

    found_ids = {case["id"] for case in cases}
    missing_ids = TARGET_CASE_IDS - found_ids

    if missing_ids:
        raise RuntimeError(
            f"Missing benchmark cases: {sorted(missing_ids)}"
        )

    return sorted(cases, key=lambda case: case["id"])


def validate_local_source_mapping(cases: list[dict]) -> dict:
    """Verify relevant source documents exist in the local database."""

    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(f"Baseline not found: {BASELINE_PATH}")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    original_sources = {}

    for result in baseline.get("results", []):
        for source in result.get("ranked_sources", []):
            original_sources[source["source_document_id"]] = {
                "title": source["title"],
                "source_url": source["source_url"],
            }

    relevant_ids = {
        source_id
        for case in cases
        for source_id in case["relevant_source_document_ids"]
    }

    missing_ids = relevant_ids - original_sources.keys()

    if missing_ids:
        raise RuntimeError(
            "Baseline does not contain source details for IDs: "
            f"{sorted(missing_ids)}"
        )

    required_urls = sorted(
        {
            original_sources[source_id]["source_url"]
            for source_id in relevant_ids
        }
    )

    with local_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id, source_url
            FROM source_documents
            WHERE is_active = TRUE
              AND source_url = ANY(%s)
            """,
            (required_urls,),
        )
        rows = cursor.fetchall()

    local_by_url = {}

    for local_id, source_url in rows:
        local_by_url.setdefault(source_url, []).append(local_id)

    mapping = {}

    for original_id in sorted(relevant_ids):
        source = original_sources[original_id]
        matching_ids = local_by_url.get(source["source_url"], [])

        if len(matching_ids) != 1:
            raise RuntimeError(
                "Expected exactly one active local document for "
                f"baseline ID {original_id}, URL {source['source_url']}; "
                f"found {len(matching_ids)}."
            )

        mapping[original_id] = {
            "original_source_document_id": original_id,
            "local_source_document_id": matching_ids[0],
            **source,
        }

    return mapping


def adapt_hierarchical_results(
    results: list[HierarchicalSearchResult],
) -> list[HybridRankedChunk]:
    """Adapt parent sections to the existing flat evidence interface."""

    adapted = []

    for result in results:
        parent = result.parent

        chunk = RetrievedChunk(
            chunk_id=parent.parent_section_id,
            source_document_id=parent.source_document_id,
            chunk_index=parent.section_index,
            content=parent.content,
            source_url=parent.source_url,
            title=parent.title,
            category=parent.category,
            metadata=parent.metadata,
        )

        adapted.append(
            HybridRankedChunk(
                chunk=chunk,
                rank=result.rank,
                score=result.score,
                semantic_rank=None,
                keyword_rank=None,
                semantic_score=None,
                keyword_score=None,
            )
        )

    return adapted


def serialize(value):
    """Convert dataclasses and nested values to JSON-compatible data."""

    if is_dataclass(value):
        return asdict(value)

    if isinstance(value, dict):
        return {str(key): serialize(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [serialize(item) for item in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def find_included_evidence(assembly) -> list[str]:
    """Return the evidence strings retained by the context assembler."""

    return assembly.included_retrieved

def flatten_message_content(messages: list[dict]) -> str:
    """Extract message text for a rough token estimate."""

    parts = []

    for message in messages:
        content = message.get("content", "")

        if isinstance(content, str):
            parts.append(content)
        else:
            parts.append(json.dumps(content, ensure_ascii=False))

    return "\n".join(parts)


def prepare_method(
    query: str,
    retrieved_results: list[HybridRankedChunk],
) -> dict:
    """Run the existing evidence and context assembly pipeline."""

    evidence, evidence_sources = format_retrieved_evidence(
        retrieved_results
    )

    pipeline = ContextPipeline(
        environment="development",
        city_name="Hamilton",
        budget=ContextBudget(
            max_context_tokens=4000,
            reserved_output_tokens=500,
        ),
    )

    context_result = pipeline.prepare(
        question=query,
        history=[],
        retrieved_chunks=evidence,
    )

    assembly = context_result.assembly

    included_evidence = find_included_evidence(assembly)

    citations = get_included_sources(
        included_evidence,
        evidence_sources,
    )

    messages = assembly.messages
    message_text = flatten_message_content(messages)

    return {
        "retrieved_evidence_count": len(evidence),
        "included_evidence_count": len(included_evidence),
        "included_evidence": included_evidence,
        "dropped_evidence_count": len(evidence) - len(included_evidence),
        "citations_available": citations,
        "messages": serialize(messages),
        "estimated_input_tokens": len(message_text.split()),
        "context_assembly": serialize(assembly),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a flat versus parent-child answer comparison "
            "using the local development database."
        )
    )

    parser.add_argument(
        "--confirm-live-embeddings",
        action="store_true",
        help="Confirm that four live query-embedding requests are allowed.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path.",
    )

    args = parser.parse_args()

    if not args.confirm_live_embeddings:
        parser.error(
            "Pass --confirm-live-embeddings to authorize the four "
            "query-embedding API requests."
        )

    load_dotenv()

    database_url = get_local_database_url()
    del database_url

    configure_local_repositories()

    cases = load_target_cases()
    source_mapping = validate_local_source_mapping(cases)

    provider_name = os.getenv("HAMILTON_MODEL_PROVIDER", "openai")
    model_config = get_model_config(provider_name)

    if model_config.provider == "local":
        raise RuntimeError(
            "The configured answer model is local. "
            "Set HAMILTON_MODEL_PROVIDER=openai for this cost estimate."
        )

    client = OpenAI()

    embedding_provider = OpenAIEmbeddingProvider(
        client=client,
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
    )

    flat_service = RetrievalService(
        embedding_provider=embedding_provider,
        tenant_id="hamilton-city",
        candidate_limit=CANDIDATE_LIMIT,
    )

    hierarchical_service = HierarchicalRetrievalService(
        embedding_provider=embedding_provider,
        tenant_id="hamilton-city",
        candidate_limit=CANDIDATE_LIMIT,
    )

    output_cases = []
    total_embedding_tokens = 0
    total_input_tokens = 0

    print("\nPreparing answer comparison...")
    print(f"Cases: {len(cases)}")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Answer model configured: {model_config.model}")
    print(f"Retrieval limit: {RETRIEVAL_LIMIT}")
    print("Database: validated local Docker database")

    for index, case in enumerate(cases, start=1):
        query = case["query"]

        print(
            f"\n[{index}/{len(cases)}] "
            f"{case['id']}: generating shared query embedding..."
        )

        embeddings = embedding_provider.embed([query])

        if len(embeddings) != 1:
            raise RuntimeError(
                f"Expected one embedding for {case['id']}."
            )

        embedding = embeddings[0]
        total_embedding_tokens += embedding.token_count

        print("  Retrieving flat evidence...")
        flat_results = flat_service.retrieve_with_embedding(
            query_text=query,
            embedding=embedding,
            limit=RETRIEVAL_LIMIT,
        )

        print("  Retrieving parent-child evidence...")
        hierarchical_raw = (
            hierarchical_service.retrieve_with_embedding(
                query_text=query,
                embedding=embedding,
                limit=RETRIEVAL_LIMIT,
            )
        )

        hierarchical_results = adapt_hierarchical_results(
            hierarchical_raw
        )

        print("  Assembling identical context pipeline...")

        flat_prepared = prepare_method(query, flat_results)
        hierarchical_prepared = prepare_method(
            query,
            hierarchical_results,
        )

        total_input_tokens += (
            flat_prepared["estimated_input_tokens"]
            + hierarchical_prepared["estimated_input_tokens"]
        )

        output_cases.append(
            {
                "id": case["id"],
                "query": query,
                "relevant_source_document_ids": (
                    case["relevant_source_document_ids"]
                ),
                "relevant_local_sources": [
                    source_mapping[source_id]
                    for source_id in case[
                        "relevant_source_document_ids"
                    ]
                ],
                "embedding": {
                    "model": embedding.model,
                    "dimensions": embedding.dimensions,
                    "token_count": embedding.token_count,
                },
                "flat": flat_prepared,
                "hierarchical": hierarchical_prepared,
            }
        )

        print(
            "  Flat: "
            f"{flat_prepared['retrieved_evidence_count']} retrieved, "
            f"{flat_prepared['included_evidence_count']} included"
        )

        print(
            "  Hierarchical: "
            f"{hierarchical_prepared['retrieved_evidence_count']} retrieved, "
            f"{hierarchical_prepared['included_evidence_count']} included"
        )

    estimated_output_tokens = (
        len(cases) * 2 * model_config.max_output_tokens
    )

    estimated_generation_cost = calculate_cost(
        model_config.model,
        total_input_tokens,
        estimated_output_tokens,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    output_path = args.output or (
        OUTPUT_DIR
        / f"answer_comparison_preparation_{timestamp}.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "preparation_only",
        "generation_performed": False,
        "database": "localhost:5433/hamilton_assistant",
        "case_count": len(output_cases),
        "retrieval_limit": RETRIEVAL_LIMIT,
        "candidate_limit": CANDIDATE_LIMIT,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "answer_model": model_config.model,
        "answer_model_max_output_tokens": model_config.max_output_tokens,
        "cost_estimate_note": (
            "Uses the project's configured pricing table and whitespace "
            "token estimates. These are planning estimates, not verified "
            "provider billing estimates."
        ),
        "estimated_usage": {
            "embedding_tokens": total_embedding_tokens,
            "generation_input_tokens": total_input_tokens,
            "generation_output_tokens_max": estimated_output_tokens,
            "generation_cost_usd": estimated_generation_cost,
        },
        "cases": output_cases,
    }

    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n===== PREPARATION COMPLETE =====")
    print(f"Cases prepared: {len(output_cases)}")
    print(f"Embedding tokens: {total_embedding_tokens}")
    print(f"Estimated generation input tokens: {total_input_tokens}")
    print(f"Maximum output tokens: {estimated_output_tokens}")

    if estimated_generation_cost is None:
        print("Estimated generation cost: pricing unavailable")
    else:
        print(
            "Estimated generation cost (project pricing): "
            f"${estimated_generation_cost:.6f} USD"
        )

    print("\nNo answer-generation requests were made.")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
