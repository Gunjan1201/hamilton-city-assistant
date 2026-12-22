from __future__ import annotations

from hamilton_assistant.embeddings import EmbeddingProvider, EmbeddingResult
from hamilton_assistant.retrieval.hierarchical_expander import (
    HierarchicalResultExpander,
)
from hamilton_assistant.retrieval.hierarchical_hybrid_ranker import (
    HierarchicalReciprocalRankFusion,
)
from hamilton_assistant.retrieval.hierarchical_keyword_repository import (
    HierarchicalKeywordSearchRepository,
)
from hamilton_assistant.retrieval.hierarchical_models import (
    HierarchicalSearchResult,
)
from hamilton_assistant.retrieval.hierarchical_parent_repository import (
    HierarchicalParentRepository,
)
from hamilton_assistant.retrieval.hierarchical_semantic_repository import (
    HierarchicalSemanticSearchRepository,
)
from hamilton_assistant.retrieval.models import RetrievalFilters


class HierarchicalRetrievalService:
    """Retrieve relevant parent sections using child-level hybrid search."""

    MAX_LIMIT = 100

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        tenant_id: str = "hamilton-city",
        candidate_limit: int = 20,
        semantic_repository: HierarchicalSemanticSearchRepository | None = None,
        keyword_repository: HierarchicalKeywordSearchRepository | None = None,
        parent_repository: HierarchicalParentRepository | None = None,
        ranker: HierarchicalReciprocalRankFusion | None = None,
        expander: HierarchicalResultExpander | None = None,
    ) -> None:
        if not callable(getattr(embedding_provider, "embed", None)):
            raise TypeError("embedding_provider must provide an embed method")
        if not isinstance(tenant_id, str):
            raise TypeError("tenant_id must be a string")
        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty")
        if isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int):
            raise TypeError("candidate_limit must be an integer")
        if not 1 <= candidate_limit <= self.MAX_LIMIT:
            raise ValueError(f"candidate_limit must be between 1 and {self.MAX_LIMIT}")

        self.embedding_provider = embedding_provider
        self.tenant_id = tenant_id
        self.candidate_limit = candidate_limit

        self.semantic_repository = (
            semantic_repository
            or HierarchicalSemanticSearchRepository(tenant_id=tenant_id)
        )
        self.keyword_repository = (
            keyword_repository
            or HierarchicalKeywordSearchRepository(tenant_id=tenant_id)
        )
        self.parent_repository = parent_repository or HierarchicalParentRepository(
            tenant_id=tenant_id
        )
        self.ranker = ranker or HierarchicalReciprocalRankFusion()
        self.expander = expander or HierarchicalResultExpander()

    def retrieve(
        self,
        query_text: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[HierarchicalSearchResult]:
        """Embed a query and retrieve its matching parent sections."""
        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)

        embeddings = self.embedding_provider.embed([query_text])

        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise ValueError("Embedding provider must return exactly one embedding")

        return self.retrieve_with_embedding(
            query_text=query_text,
            embedding=embeddings[0],
            limit=limit,
            filters=filters,
        )

    def retrieve_with_embedding(
        self,
        query_text: str,
        embedding: EmbeddingResult,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[HierarchicalSearchResult]:
        """Retrieve parent sections using an already-generated embedding."""
        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)

        if not isinstance(embedding, EmbeddingResult):
            raise TypeError("embedding must be an EmbeddingResult")

        semantic_results = self.semantic_repository.search(
            query_vector=embedding.vector,
            model=embedding.model,
            limit=self.candidate_limit,
            filters=filters,
        )

        keyword_results = self.keyword_repository.search(
            query_text=query_text,
            limit=self.candidate_limit,
            filters=filters,
        )

        # Keep enough fused child candidates to compensate for multiple
        # matching children belonging to the same parent section.
        fused_children = self.ranker.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            limit=self.candidate_limit,
        )

        if not fused_children:
            return []

        child_ids = [result.child.child_chunk_id for result in fused_children]

        parents_by_id = self.parent_repository.get_by_child_ids(child_ids)

        return self.expander.expand(
            fused_children=fused_children,
            parents_by_id=parents_by_id,
            limit=limit,
        )

    @staticmethod
    def _validate_query(query_text: str) -> None:
        if not isinstance(query_text, str):
            raise TypeError("query_text must be a string")
        if not query_text.strip():
            raise ValueError("query_text cannot be empty")

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"limit must be between 1 and {cls.MAX_LIMIT}")

    @staticmethod
    def _validate_filters(filters: RetrievalFilters | None) -> None:
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise TypeError("filters must be a RetrievalFilters instance")
