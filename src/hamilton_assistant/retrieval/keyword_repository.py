import re

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.models import (
    RankedChunk,
    RetrievalFilters,
    RetrievedChunk,
)


class KeywordSearchRepository:
    """Search active City document chunks using PostgreSQL full-text search."""

    DEFAULT_TENANT_ID = "hamilton-city"
    MAX_LIMIT = 100

    def __init__(self, tenant_id: str = DEFAULT_TENANT_ID) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        self.tenant_id = tenant_id

    def search(
        self,
        query_text: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RankedChunk]:
        """Find matching chunks with optional metadata filters.

        Uses OR between query terms so relevant chunks do not need
        to contain every meaningful word in the user's question.
        PostgreSQL handles English stemming and stop-word removal.

        Metadata filters are applied before ranking and limiting.
        """

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)

        search_query = self._build_search_query(query_text)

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
                ts_rank_cd(
                    to_tsvector('english', chunks.content),
                    websearch_to_tsquery('english', %s)
                ) AS keyword_score
            FROM document_chunks AS chunks
            JOIN source_documents AS documents
                ON documents.id = chunks.source_document_id
            WHERE documents.is_active = TRUE
              AND to_tsvector('english', chunks.content)
                  @@ websearch_to_tsquery('english', %s)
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
            ORDER BY keyword_score DESC, chunks.id ASC
            LIMIT %s
        """

        parameters = (
            search_query,
            search_query,
            categories,
            categories,
            source_urls,
            source_urls,
            limit,
        )

        with get_connection(self.tenant_id) as connection:
            rows = connection.execute(query, parameters).fetchall()

        results: list[RankedChunk] = []

        for rank, row in enumerate(rows, start=1):
            chunk = RetrievedChunk(
                chunk_id=row[0],
                source_document_id=row[1],
                chunk_index=row[2],
                content=row[3],
                source_url=row[4],
                title=row[5],
                category=row[6],
                metadata=dict(row[7] or {}),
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
    def _build_search_query(query_text: str) -> str:
        """Build an OR-based query from meaningful alphanumeric terms."""

        terms = re.findall(r"[A-Za-z0-9]+", query_text)

        if not terms:
            return query_text

        return " OR ".join(terms)

    @staticmethod
    def _validate_query(query_text: str) -> None:
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("Search query cannot be empty.")

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")

        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"Limit must be between 1 and {cls.MAX_LIMIT}.")

    @staticmethod
    def _validate_filters(filters: RetrievalFilters | None) -> None:
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise TypeError("filters must be a RetrievalFilters instance or None.")
