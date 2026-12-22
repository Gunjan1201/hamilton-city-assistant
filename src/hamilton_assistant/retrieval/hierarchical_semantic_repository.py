from __future__ import annotations

import math

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.hierarchical_models import (
    RankedChild,
    RetrievedChild,
)
from hamilton_assistant.retrieval.models import RetrievalFilters


class HierarchicalSemanticSearchRepository:
    """Search hierarchical child chunks using vector similarity."""

    VECTOR_DIMENSIONS = 1536
    MAX_LIMIT = 100

    def __init__(self, tenant_id: str = "hamilton-city") -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")

        self.tenant_id = tenant_id.strip()

    def search(
        self,
        query_vector: list[float],
        model: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RankedChild]:
        """Return child chunks ranked by cosine distance."""

        self._validate_query_vector(query_vector)
        self._validate_model(model)
        self._validate_limit(limit)
        self._validate_filters(filters)

        vector_value = "[" + ",".join(str(value) for value in query_vector) + "]"

        categories = list(filters.categories) if filters else []
        source_urls = list(filters.source_urls) if filters else []

        query = """
            SELECT
                child.id,
                parent.id,
                child.source_document_id,
                child.child_index,
                child.content,
                documents.source_url,
                documents.title,
                COALESCE(
                    child.metadata->>'category',
                    documents.source_metadata->>'category',
                    'uncategorized'
                ) AS category,
                child.metadata,
                embeddings.embedding <=> %s::vector AS distance
            FROM document_child_embeddings AS embeddings
            JOIN document_child_chunks AS child
                ON child.id = embeddings.child_chunk_id
            JOIN document_parent_sections AS parent
                ON parent.id = child.parent_section_id
                AND parent.source_document_id = child.source_document_id
            JOIN source_documents AS documents
                ON documents.id = child.source_document_id
            WHERE embeddings.embedding_model = %s
                AND documents.is_active = TRUE
                AND (
                    cardinality(%s::text[]) = 0
                    OR COALESCE(
                        child.metadata->>'category',
                        documents.source_metadata->>'category',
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

        params = (
            vector_value,
            model,
            categories,
            categories,
            source_urls,
            source_urls,
            vector_value,
            limit,
        )

        with (
            get_connection(self.tenant_id) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(query, params)
            rows = cursor.fetchall()

        results: list[RankedChild] = []

        for rank, row in enumerate(rows, start=1):
            (
                child_chunk_id,
                parent_section_id,
                source_document_id,
                child_index,
                content,
                source_url,
                title,
                category,
                metadata,
                distance,
            ) = row

            child = RetrievedChild(
                child_chunk_id=child_chunk_id,
                parent_section_id=parent_section_id,
                source_document_id=source_document_id,
                child_index=child_index,
                content=content,
                source_url=source_url,
                title=title,
                category=category,
                metadata=metadata or {},
            )

            results.append(
                RankedChild(
                    child=child,
                    rank=rank,
                    score=float(distance),
                )
            )

        return results

    @classmethod
    def _validate_query_vector(cls, query_vector: list[float]) -> None:
        if not isinstance(query_vector, list):
            raise TypeError("query_vector must be a list")

        if len(query_vector) != cls.VECTOR_DIMENSIONS:
            raise ValueError(
                f"query_vector must contain exactly {cls.VECTOR_DIMENSIONS} values"
            )

        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("query_vector values must be numeric")

            if not math.isfinite(value):
                raise ValueError("query_vector values must be finite")

    @staticmethod
    def _validate_model(model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")

        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"limit must be between 1 and {cls.MAX_LIMIT}")

    @staticmethod
    def _validate_filters(filters: RetrievalFilters | None) -> None:
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise ValueError("filters must be a RetrievalFilters instance or None")
