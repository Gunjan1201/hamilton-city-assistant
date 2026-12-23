
from time import perf_counter

from hamilton_assistant.embeddings import EmbeddingProvider, EmbeddingResult
from hamilton_assistant.retrieval.hybrid_ranker import ReciprocalRankFusion
from hamilton_assistant.retrieval.keyword_repository import KeywordSearchRepository
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievalFilters,
    RetrievalOutcome,
)
from hamilton_assistant.retrieval.semantic_repository import SemanticSearchRepository


class RetrievalService:
    """Coordinate semantic and keyword retrieval, then fuse their rankings."""

    DEFAULT_TENANT_ID = "hamilton-city"
    DEFAULT_CANDIDATE_LIMIT = 20
    MAX_LIMIT = 100

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        tenant_id: str = DEFAULT_TENANT_ID,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
        semantic_repository: SemanticSearchRepository | None = None,
        keyword_repository: KeywordSearchRepository | None = None,
        ranker: ReciprocalRankFusion | None = None,
    ) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        if not isinstance(candidate_limit, int) or isinstance(candidate_limit, bool):
            raise TypeError("Candidate limit must be an integer.")

        if not 1 <= candidate_limit <= self.MAX_LIMIT:
            raise ValueError(f"Candidate limit must be between 1 and {self.MAX_LIMIT}.")

        if not callable(getattr(embedding_provider, "embed", None)):
            raise TypeError("Embedding provider must implement embed().")

        self.tenant_id = tenant_id
        self.embedding_provider = embedding_provider
        self.candidate_limit = candidate_limit

        self.semantic_repository = (
            semantic_repository
            if semantic_repository is not None
            else SemanticSearchRepository(tenant_id=tenant_id)
        )
        self.keyword_repository = (
            keyword_repository
            if keyword_repository is not None
            else KeywordSearchRepository(tenant_id=tenant_id)
        )
        self.ranker = ranker if ranker is not None else ReciprocalRankFusion()

    def retrieve(
        self,
        query_text: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[HybridRankedChunk]:
        """Embed a query and retrieve relevant City chunks."""

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)

        embedding_results = self.embedding_provider.embed([query_text])
        self._validate_embedding_results(embedding_results)

        return self.retrieve_with_embedding(
            query_text=query_text,
            embedding=embedding_results[0],
            limit=limit,
            filters=filters,
        )

    def retrieve_with_embedding(
        self,
        query_text: str,
        embedding: EmbeddingResult,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[HybridRankedChunk]:
        """Retrieve using an existing embedding without another API call."""

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)
        self._validate_embedding(embedding)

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

        return self.ranker.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            limit=limit,
        )

    def retrieve_detailed(
        self,
        query_text: str,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalOutcome:
        """Retrieve chunks and return detailed stage-by-stage results."""

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)

        started_at = perf_counter()

        embedding_results = self.embedding_provider.embed([query_text])
        self._validate_embedding_results(embedding_results)

        return self._retrieve_with_embedding_detailed(
            query_text=query_text,
            embedding=embedding_results[0],
            limit=limit,
            filters=filters,
            started_at=started_at,
        )

    def retrieve_with_embedding_detailed(
        self,
        query_text: str,
        embedding: EmbeddingResult,
        limit: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalOutcome:
        """Retrieve with a supplied embedding and return detailed results."""

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)
        self._validate_embedding(embedding)

        started_at = perf_counter()

        return self._retrieve_with_embedding_detailed(
            query_text=query_text,
            embedding=embedding,
            limit=limit,
            filters=filters,
            started_at=started_at,
        )

    def _retrieve_with_embedding_detailed(
        self,
        query_text: str,
        embedding: EmbeddingResult,
        limit: int,
        filters: RetrievalFilters | None,
        started_at: float,
    ) -> RetrievalOutcome:
        """Execute both retrieval strategies and capture their results."""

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

        fused_results = self.ranker.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            limit=limit,
        )

        latency_ms = round((perf_counter() - started_at) * 1000)

        return RetrievalOutcome(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            fused_results=fused_results,
            embedding_model=embedding.model,
            candidate_limit=self.candidate_limit,
            final_limit=limit,
            filters=filters,
            latency_ms=latency_ms,
        )

    def _validate_final_limit(self, limit: int) -> None:
        if limit > self.candidate_limit:
            raise ValueError("Final result limit cannot exceed the candidate limit.")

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

    @staticmethod
    def _validate_embedding_results(
        embedding_results: list[EmbeddingResult],
    ) -> None:
        if not isinstance(embedding_results, list):
            raise TypeError("Embedding provider must return a list.")

        if len(embedding_results) != 1:
            raise ValueError(
                "Embedding provider must return exactly one query embedding."
            )

        RetrievalService._validate_embedding(embedding_results[0])

    @staticmethod
    def _validate_embedding(embedding: EmbeddingResult) -> None:
        if not isinstance(embedding, EmbeddingResult):
            raise TypeError("Embedding provider must return an EmbeddingResult.")
