import math
from typing import Any

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.models import (
    RankedChunk,
    RetrievalFilters,
    RetrievedChunk,
)


class SemanticSearchRepository:
    """Search document chunks using PostgreSQL vector similarity."""

    DEFAULT_TENANT_ID = "hamilton-city"
    VECTOR_DIMENSIONS = 1536
    MAX_LIMIT = 100

    def __init__(self, tenant_id: str = DEFAULT_TENANT_ID) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        self.tenant_id = tenant_id

    def search(
        self,
        query_vector: list[float],
        model: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RankedChunk]:
        """Find semantically similar active chunks with optional metadata filters.

        The score is cosine distance. Lower scores indicate greater similarity.
        """

        self._validate_query_vector(query_vector)
        self._validate_model(model)
        self._validate_limit(limit)
        self._validate_filters(filters)

        vector_value = "[" + ",".join(str(value) for value in query_vector) + "]"

        categories = list(filters.categories) if filters else []
        source_urls = list(filters.source_urls) if filters else []

        query = """
            SELECT
                chunks.id,
                chunks.source_document_id,
                chunks.chunk_index,
                chunks.content,
                documents.source_url,
                documents.title,
                COALESCE(
                    NULLIF(chunks.metadata->>'category', ''),
                    NULLIF(documents.source_metadata->>'category', ''),
                    'uncategorized'
                ) AS category,
                chunks.metadata,
                embeddings.embedding <=> %s::vector AS cosine_distance
            FROM document_chunk_embeddings AS embeddings
            JOIN document_chunks AS chunks
                ON chunks.id = embeddings.chunk_id
            JOIN source_documents AS documents
                ON documents.id = chunks.source_document_id
            WHERE embeddings.embedding_model = %s
              AND documents.is_active = TRUE
              AND (
                  cardinality(%s::text[]) = 0
                  OR COALESCE(
                      NULLIF(chunks.metadata->>'category', ''),
                      NULLIF(documents.source_metadata->>'category', ''),
                      'uncategorized'
                  ) = ANY(%s::text[])
              )
              AND (
                  cardinality(%s::text[]) = 0
                  OR documents.source_url = ANY(%s::text[])
              )
            ORDER BY embeddings.embedding <=> %s::vector
            LIMIT %s
        """

        parameters = (
            vector_value,
            model,
            categories,
            categories,
            source_urls,
            source_urls,
            vector_value,
            limit,
        )

        with get_connection(self.tenant_id) as connection:
            rows = connection.execute(query, parameters).fetchall()

        results: list[RankedChunk] = []

        for rank, row in enumerate(rows, start=1):
            metadata: dict[str, Any] = dict(row[7] or {})

            chunk = RetrievedChunk(
                chunk_id=row[0],
                source_document_id=row[1],
                chunk_index=row[2],
                content=row[3],
                source_url=row[4],
                title=row[5],
                category=row[6],
                metadata=metadata,
            )

            results.append(
                RankedChunk(
                    chunk=chunk,
                    rank=rank,
                    score=float(row[8]),
                )
            )

        return results

    @staticmethod
    def _validate_filters(filters: RetrievalFilters | None) -> None:
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise TypeError("filters must be a RetrievalFilters instance or None.")

    @classmethod
    def _validate_query_vector(cls, query_vector: list[float]) -> None:
        if not isinstance(query_vector, list):
            raise TypeError("Query vector must be a list.")

        if len(query_vector) != cls.VECTOR_DIMENSIONS:
            raise ValueError(
                f"Query vector must contain exactly {cls.VECTOR_DIMENSIONS} values."
            )

        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Every query vector value must be numeric.")

            if not math.isfinite(value):
                raise ValueError("Query vector values must be finite.")

    @staticmethod
    def _validate_model(model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")

        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"Limit must be between 1 and {cls.MAX_LIMIT}.")
