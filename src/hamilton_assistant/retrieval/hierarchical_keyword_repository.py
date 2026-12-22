from __future__ import annotations

import re

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.hierarchical_models import (
    RankedChild,
    RetrievedChild,
)
from hamilton_assistant.retrieval.models import RetrievalFilters


class HierarchicalKeywordSearchRepository:
    """Search hierarchical child chunks using PostgreSQL full-text search."""

    MAX_LIMIT = 100

    def __init__(self, tenant_id: str = "hamilton-city") -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise TypeError("tenant_id must be a non-empty string")

        self.tenant_id = tenant_id.strip()

    def search(
        self,
        query_text: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RankedChild]:
        """Return child chunks ranked by full-text relevance."""

        if not isinstance(query_text, str):
            raise TypeError("query_text must be a string")

        if not query_text.strip():
            return []

        self._validate_limit(limit)
        self._validate_filters(filters)

        search_query = self._build_search_query(query_text)

        if not search_query:
            return []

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
                ts_rank_cd(
                    to_tsvector('english', child.content),
                    websearch_to_tsquery('english', %s)
                ) AS relevance
            FROM document_child_chunks AS child
            JOIN document_parent_sections AS parent
                ON parent.id = child.parent_section_id
                AND parent.source_document_id = child.source_document_id
            JOIN source_documents AS documents
                ON documents.id = child.source_document_id
            WHERE documents.is_active = TRUE
                AND to_tsvector('english', child.content)
                    @@ websearch_to_tsquery('english', %s)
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
            ORDER BY relevance DESC, child.id ASC
            LIMIT %s
        """

        params = (
            search_query,
            search_query,
            categories,
            categories,
            source_urls,
            source_urls,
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
                relevance,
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
                    score=float(relevance),
                )
            )

        return results

    @staticmethod
    def _build_search_query(query_text: str) -> str:
        terms = re.findall(r"[A-Za-z0-9]+", query_text)
        return " OR ".join(terms)

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")

        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"limit must be between 1 and {cls.MAX_LIMIT}")

    @staticmethod
    def _validate_filters(filters: RetrievalFilters | None) -> None:
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise TypeError("filters must be a RetrievalFilters instance or None")
