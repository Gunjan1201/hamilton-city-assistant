import pytest

from hamilton_assistant.embeddings import DEFAULT_EMBEDDING_MODEL
from hamilton_assistant.ingestion.embedding_repository import EmbeddingRepository
from hamilton_assistant.retrieval.keyword_repository import KeywordSearchRepository
from hamilton_assistant.retrieval.models import RetrievalFilters
from hamilton_assistant.retrieval.semantic_repository import (
    SemanticSearchRepository,
)


@pytest.mark.integration
def test_metadata_filters_against_existing_database():
    """Verify metadata filters against existing City document data."""

    embedding_repository = EmbeddingRepository()
    semantic_repository = SemanticSearchRepository()
    keyword_repository = KeywordSearchRepository()

    # Find an existing active chunk with a stored OpenAI embedding.
    with semantic_repository_connection() as connection:
        row = connection.execute(
            """
            SELECT
                chunks.id,
                chunks.content,
                documents.source_url,
                COALESCE(
                    NULLIF(chunks.metadata->>'category', ''),
                    NULLIF(documents.source_metadata->>'category', ''),
                    'uncategorized'
                ) AS category
            FROM document_chunks AS chunks
            JOIN source_documents AS documents
                ON documents.id = chunks.source_document_id
            JOIN document_chunk_embeddings AS embeddings
                ON embeddings.chunk_id = chunks.id
            WHERE documents.is_active = TRUE
              AND embeddings.embedding_model = %s
              AND COALESCE(
                    NULLIF(chunks.metadata->>'category', ''),
                    NULLIF(documents.source_metadata->>'category', ''),
                    'uncategorized'
                  ) <> 'uncategorized'
            ORDER BY chunks.id
            LIMIT 1
            """,
            (DEFAULT_EMBEDDING_MODEL,),
        ).fetchone()

    assert row is not None, "No active embedded City document chunk was found."

    chunk_id, content, source_url, category = row

    stored_embedding = embedding_repository.get_embedding(
        chunk_id,
        DEFAULT_EMBEDDING_MODEL,
    )

    assert stored_embedding is not None
    assert len(stored_embedding.vector) == 1536

    # 1. Unfiltered semantic search.
    unfiltered_semantic = semantic_repository.search(
        query_vector=stored_embedding.vector,
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
    )

    assert unfiltered_semantic

    # 2. Category-filtered semantic search.
    category_filters = RetrievalFilters(categories=(category,))

    category_semantic = semantic_repository.search(
        query_vector=stored_embedding.vector,
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=category_filters,
    )

    assert category_semantic
    assert all(result.chunk.category == category for result in category_semantic)

    # 3. Exact source URL filter.
    source_filters = RetrievalFilters(source_urls=(source_url,))

    source_semantic = semantic_repository.search(
        query_vector=stored_embedding.vector,
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=source_filters,
    )

    assert source_semantic
    assert all(result.chunk.source_url == source_url for result in source_semantic)

    # 4. Combined category and source URL filters.
    combined_filters = RetrievalFilters(
        categories=(category,),
        source_urls=(source_url,),
    )

    combined_semantic = semantic_repository.search(
        query_vector=stored_embedding.vector,
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=combined_filters,
    )

    assert combined_semantic
    assert all(
        result.chunk.category == category and result.chunk.source_url == source_url
        for result in combined_semantic
    )

    # 5. Keyword search applies the same metadata constraints.
    keyword_results = keyword_repository.search(
        query_text=content,
        limit=20,
        filters=combined_filters,
    )

    assert keyword_results
    assert all(
        result.chunk.category == category and result.chunk.source_url == source_url
        for result in keyword_results
    )

    # 6. Explicit empty filters preserve unfiltered behavior.
    empty_filter_results = semantic_repository.search(
        query_vector=stored_embedding.vector,
        model=DEFAULT_EMBEDDING_MODEL,
        limit=20,
        filters=RetrievalFilters(),
    )

    assert [result.chunk.chunk_id for result in empty_filter_results] == [
        result.chunk.chunk_id for result in unfiltered_semantic
    ]


from contextlib import contextmanager

from hamilton_assistant.db.connection import get_admin_connection


@contextmanager
def semantic_repository_connection():
    """Provide a database connection for read-only test setup."""

    connection = get_admin_connection()

    try:
        yield connection
    finally:
        connection.close()
