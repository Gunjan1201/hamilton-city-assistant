import hashlib
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.embeddings import DEFAULT_EMBEDDING_MODEL
from hamilton_assistant.retrieval.keyword_repository import KeywordSearchRepository
from hamilton_assistant.retrieval.models import RetrievalFilters
from hamilton_assistant.retrieval.semantic_repository import (
    SemanticSearchRepository,
)


@pytest.fixture
def synthetic_retrieval_data():
    """Create isolated synthetic knowledge-base data in the local test database."""

    tenant_id = f"integration-retrieval-{uuid4().hex}"
    source_url = f"https://integration-test.invalid/{uuid4().hex}"
    category = "integration_test"

    content = (
        "Hamilton integration testing synthetic document. "
        "Recycling collection schedules and garbage pickup information."
    )

    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    # Deterministic vector: no external embedding API call is required.
    vector = [1.0] + [0.0] * 1535
    vector_value = "[" + ",".join(str(value) for value in vector) + "]"

    with get_admin_connection() as connection:
        document_id = connection.execute(
            """
            INSERT INTO source_documents (
                source_url,
                title,
                content,
                content_hash,
                source_metadata
            )
            VALUES (%s, %s, %s, %s, %s::jsonb)
            RETURNING id
            """,
            (
                source_url,
                "Synthetic Integration Test Document",
                content,
                content_hash,
                '{"category": "integration_test"}',
            ),
        ).fetchone()[0]

        chunk_id = connection.execute(
            """
            INSERT INTO document_chunks (
                source_document_id,
                chunk_index,
                content,
                start_char,
                end_char,
                metadata,
                content_hash
            )
            VALUES (%s, 0, %s, 0, %s, %s::jsonb, %s)
            RETURNING id
            """,
            (
                document_id,
                content,
                len(content),
                '{"category": "integration_test"}',
                content_hash,
            ),
        ).fetchone()[0]

        connection.execute(
            """
            INSERT INTO document_chunk_embeddings (
                chunk_id,
                embedding_model,
                embedding,
                dimensions,
                token_count
            )
            VALUES (%s, %s, %s::vector, 1536, 0)
            """,
            (chunk_id, DEFAULT_EMBEDDING_MODEL, vector_value),
        )

    try:
        yield {
            "tenant_id": tenant_id,
            "source_url": source_url,
            "category": category,
            "content": content,
            "chunk_id": chunk_id,
            "vector": vector,
        }
    finally:
        # Deleting the document cascades to its chunk and embedding.
        with get_admin_connection() as connection:
            connection.execute(
                "DELETE FROM source_documents WHERE id = %s",
                (document_id,),
            )


@pytest.mark.integration
def test_metadata_filters_against_synthetic_database_data(
    synthetic_retrieval_data,
):
    """Verify semantic and keyword metadata filters using synthetic data."""

    data = synthetic_retrieval_data

    semantic_repository = SemanticSearchRepository(
        tenant_id=data["tenant_id"],
    )
    keyword_repository = KeywordSearchRepository(
        tenant_id=data["tenant_id"],
    )

    # 1. Unfiltered semantic search.
    unfiltered_semantic = semantic_repository.search(
        query_vector=data["vector"],
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
    )

    assert any(
        result.chunk.chunk_id == data["chunk_id"]
        for result in unfiltered_semantic
    )

    # 2. Category-filtered semantic search.
    category_filters = RetrievalFilters(
        categories=(data["category"],),
    )

    category_semantic = semantic_repository.search(
        query_vector=data["vector"],
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=category_filters,
    )

    assert category_semantic
    assert all(
        result.chunk.category == data["category"]
        for result in category_semantic
    )

    # 3. Exact source URL filter.
    source_filters = RetrievalFilters(
        source_urls=(data["source_url"],),
    )

    source_semantic = semantic_repository.search(
        query_vector=data["vector"],
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=source_filters,
    )

    assert source_semantic
    assert all(
        result.chunk.source_url == data["source_url"]
        for result in source_semantic
    )

    # 4. Combined category and source URL filters.
    combined_filters = RetrievalFilters(
        categories=(data["category"],),
        source_urls=(data["source_url"],),
    )

    combined_semantic = semantic_repository.search(
        query_vector=data["vector"],
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=combined_filters,
    )

    assert combined_semantic
    assert all(
        result.chunk.category == data["category"]
        and result.chunk.source_url == data["source_url"]
        for result in combined_semantic
    )

    # 5. Keyword search applies the same metadata constraints.
    keyword_results = keyword_repository.search(
        query_text=data["content"],
        limit=20,
        filters=combined_filters,
    )

    assert keyword_results
    assert all(
        result.chunk.category == data["category"]
        and result.chunk.source_url == data["source_url"]
        for result in keyword_results
    )

    # 6. Explicit empty filters preserve unfiltered behavior.
    empty_filter_results = semantic_repository.search(
        query_vector=data["vector"],
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=RetrievalFilters(),
    )

    assert [
        result.chunk.chunk_id for result in empty_filter_results
    ] == [
        result.chunk.chunk_id for result in unfiltered_semantic
    ]