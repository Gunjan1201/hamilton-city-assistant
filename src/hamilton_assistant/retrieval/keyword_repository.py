import re

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.models import (
    RankedChunk,
    RetrievalFilters,
    RetrievedChunk,
)


class KeywordSearchRepository:
    """Search active City document chunks using weighted full-text search."""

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
        """Find matching chunks using weighted headings, titles and content.

        Heading paths receive the strongest weight, followed by document
        titles and then chunk content. OR-based query terms preserve the
        existing behavior of allowing partial term matches.

        Metadata filters are applied before ranking and limiting.
        """

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)

        search_query = self._build_search_query(query_text)

        categories = list(filters.categories) if filters else []
        source_urls = list(filters.source_urls) if filters else []

        query = """
            WITH query_terms AS (
                SELECT websearch_to_tsquery('english', %s) AS query
            ),
            searchable_chunks AS (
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
                    (
                        setweight(
                            to_tsvector(
                                'english',
                                CASE
                                    WHEN jsonb_typeof(
                                        chunks.metadata->'heading_path'
                                    ) = 'array'
                                    THEN (
                                        SELECT string_agg(
                                            heading.value,
                                            ' '
                                        )
                                        FROM jsonb_array_elements_text(
                                            chunks.metadata->'heading_path'
                                        ) AS heading(value)
                                    )
                                    ELSE COALESCE(
                                        chunks.metadata->>'heading_path',
                                        ''
                                    )
                                END
                            ),
                            'A'
                        )
                        ||
                        setweight(
                            to_tsvector(
                                'english',
                                COALESCE(documents.title, '')
                            ),
                            'B'
                        )
                        ||
                        setweight(
                            to_tsvector('english', chunks.content),
                            'C'
                        )
                    ) AS search_vector
                FROM document_chunks AS chunks
                JOIN source_documents AS documents
                    ON documents.id = chunks.source_document_id
                WHERE documents.is_active = TRUE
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
            )
            SELECT
                searchable_chunks.id,
                searchable_chunks.source_document_id,
                searchable_chunks.chunk_index,
                searchable_chunks.content,
                searchable_chunks.source_url,
                searchable_chunks.title,
                searchable_chunks.category,
                searchable_chunks.metadata,
                ts_rank_cd(
                    searchable_chunks.search_vector,
                    query_terms.query
                ) AS keyword_score
            FROM searchable_chunks
            CROSS JOIN query_terms
            WHERE searchable_chunks.search_vector @@ query_terms.query
            ORDER BY keyword_score DESC, searchable_chunks.id ASC
            LIMIT %s
        """

        parameters = (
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
