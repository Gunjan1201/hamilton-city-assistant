
import logging
from dataclasses import replace
from time import perf_counter

from hamilton_assistant.embeddings import EmbeddingProvider, EmbeddingResult
from hamilton_assistant.retrieval.evidence_selector import EvidenceSelector
from hamilton_assistant.retrieval.hybrid_ranker import ReciprocalRankFusion
from hamilton_assistant.retrieval.keyword_repository import KeywordSearchRepository
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievalFilters,
    RetrievalOutcome,
)
from hamilton_assistant.retrieval.semantic_repository import SemanticSearchRepository
from hamilton_assistant.retrieval.voyage_reranker import VoyageReranker

logger = logging.getLogger(__name__)


class RetrievalService:
    """Coordinate hybrid retrieval, reranking, and evidence selection."""

    DEFAULT_TENANT_ID = "hamilton-city"

    DEFAULT_CANDIDATE_LIMIT = 20
    DEFAULT_SEMANTIC_CANDIDATE_LIMIT = 30
    DEFAULT_KEYWORD_CANDIDATE_LIMIT = 30

    DEFAULT_FINAL_LIMIT = 5
    DEFAULT_EVIDENCE_TOKEN_BUDGET = 2500

    MAX_LIMIT = 100

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        tenant_id: str = DEFAULT_TENANT_ID,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
        semantic_candidate_limit: int = DEFAULT_SEMANTIC_CANDIDATE_LIMIT,
        keyword_candidate_limit: int = DEFAULT_KEYWORD_CANDIDATE_LIMIT,
        evidence_token_budget: int = DEFAULT_EVIDENCE_TOKEN_BUDGET,
        semantic_repository: SemanticSearchRepository | None = None,
        keyword_repository: KeywordSearchRepository | None = None,
        ranker: ReciprocalRankFusion | None = None,
        reranker: VoyageReranker | None = None,
        evidence_selector: EvidenceSelector | None = None,
    ) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        self._validate_positive_limit(candidate_limit, "Candidate limit")
        self._validate_positive_limit(
            semantic_candidate_limit, "Semantic candidate limit"
        )
        self._validate_positive_limit(
            keyword_candidate_limit, "Keyword candidate limit"
        )
        self._validate_positive_token_budget(evidence_token_budget)

        if not callable(getattr(embedding_provider, "embed", None)):
            raise TypeError("Embedding provider must implement embed().")

        self.tenant_id = tenant_id
        self.embedding_provider = embedding_provider

        # Backward-compatible name: this is the post-fusion candidate limit.
        self.candidate_limit = candidate_limit
        self.semantic_candidate_limit = semantic_candidate_limit
        self.keyword_candidate_limit = keyword_candidate_limit
        self.evidence_token_budget = evidence_token_budget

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
        self.reranker = reranker
        self.evidence_selector = (
            evidence_selector
            if evidence_selector is not None
            else EvidenceSelector(
                limit=candidate_limit,
                token_budget=evidence_token_budget,
            )
        )

    @staticmethod
    def _validate_positive_token_budget(value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Evidence token budget must be an integer.")

        if value <= 0:
            raise ValueError("Evidence token budget must be positive.")

    def retrieve(
        self,
        query_text: str,
        limit: int = DEFAULT_FINAL_LIMIT,
        filters: RetrievalFilters | None = None,
    ) -> list[HybridRankedChunk]:
        """Retrieve chunks, applying reranking when configured."""

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)

        embedding_results = self.embedding_provider.embed([query_text])
        self._validate_embedding_results(embedding_results)

        outcome = self.retrieve_with_embedding_detailed(
            query_text=query_text,
            embedding=embedding_results[0],
            limit=limit,
            filters=filters,
        )
        return outcome.selected_results

    def retrieve_with_embedding(
        self,
        query_text: str,
        embedding: EmbeddingResult,
        limit: int = DEFAULT_FINAL_LIMIT,
        filters: RetrievalFilters | None = None,
    ) -> list[HybridRankedChunk]:
        """Retrieve using an existing embedding."""

        return self.retrieve_with_embedding_detailed(
            query_text=query_text,
            embedding=embedding,
            limit=limit,
            filters=filters,
        ).selected_results

    def retrieve_detailed(
        self,
        query_text: str,
        limit: int = DEFAULT_FINAL_LIMIT,
        filters: RetrievalFilters | None = None,
    ) -> RetrievalOutcome:
        """Retrieve and return detailed stage-by-stage results."""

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
        limit: int = DEFAULT_FINAL_LIMIT,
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
        """Execute hybrid retrieval, reranking, and evidence selection."""

        semantic_results = self.semantic_repository.search(
            query_vector=embedding.vector,
            model=embedding.model,
            limit=self.semantic_candidate_limit,
            filters=filters,
        )

        keyword_results = self.keyword_repository.search(
            query_text=query_text,
            limit=self.keyword_candidate_limit,
            filters=filters,
        )

        fused_results = self.ranker.fuse(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            limit=self.candidate_limit,
        )

        reranking_model = None
        reranking_status = "disabled"
        reranking_latency_ms = 0
        reranking_tokens = 0
        reranking_scores: list[dict] = []

        ranked_candidates = fused_results

        if self.reranker is not None and fused_results:
            reranking_model = self.reranker.MODEL
            rerank_started_at = perf_counter()

            try:
                # Rerank the entire fused pool, not just the final five.
                response = self.reranker.rerank(
                    query=query_text,
                    documents=[
                        result.chunk.content for result in fused_results
                    ],
                    top_k=len(fused_results),
                )

                reranking_latency_ms = round(
                    (perf_counter() - rerank_started_at) * 1000
                )
                reranking_tokens = response.total_tokens

                reranked_items = sorted(
                    response.results,
                    key=lambda item: (
                        -item.relevance_score,
                        fused_results[item.index].rank
                        if 0 <= item.index < len(fused_results)
                        else float("inf"),
                    ),
                )

                reranked: list[HybridRankedChunk] = []
                seen_indices: set[int] = set()

                for new_rank, item in enumerate(reranked_items, start=1):
                    if not 0 <= item.index < len(fused_results):
                        raise ValueError(
                            "Reranker returned an invalid candidate index."
                        )

                    if item.index in seen_indices:
                        raise ValueError(
                            "Reranker returned a duplicate candidate index."
                        )

                    seen_indices.add(item.index)
                    original = fused_results[item.index]

                    reranked_chunk = replace(
                        original,
                        rank=new_rank,
                        cross_encoder_score=item.relevance_score,
                    )
                    reranked.append(reranked_chunk)

                    reranking_scores.append(
                        {
                            "chunk_id": original.chunk.chunk_id,
                            "rank": new_rank,
                            "relevance_score": item.relevance_score,
                            "cross_encoder_score": item.relevance_score,
                        }
                    )

                if len(seen_indices) != len(fused_results):
                    raise ValueError(
                        "Reranker returned an incomplete candidate set."
                    )

                if not reranked:
                    raise ValueError("Reranker returned no results.")

                ranked_candidates = reranked
                reranking_status = "success"

            except Exception:
                reranking_latency_ms = round(
                    (perf_counter() - rerank_started_at) * 1000
                )
                ranked_candidates = fused_results
                reranking_status = "fallback"
                reranking_scores = []

                logger.exception(
                    "Voyage reranking failed. Falling back to RRF results."
                )

        selection = self.evidence_selector.select(
            query=query_text,
            candidates=ranked_candidates,
            limit=limit,
        )

        selected_results = selection.results
        selection_ranks = {
            result.chunk.chunk_id: result.final_selection_rank
            for result in selected_results
        }

        # Record final selection rank alongside each Voyage score.
        for score_record in reranking_scores:
            score_record["final_selection_rank"] = selection_ranks.get(
                score_record["chunk_id"]
            )

        latency_ms = round((perf_counter() - started_at) * 1000)

        evidence_selection = {
            "limit": limit,
            "estimated_tokens": selection.estimated_tokens,
            "token_budget": self.evidence_token_budget,
            "query_terms": list(selection.query_terms),
            "covered_query_terms": list(selection.covered_query_terms),
            "duplicate_count": selection.duplicate_count,
            "token_budget_skips": selection.token_budget_skips,
            "limit_skips": selection.limit_skips,
            "selected_chunk_ids": [
                result.chunk.chunk_id for result in selected_results
            ],
        }

        return RetrievalOutcome(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            fused_results=fused_results,
            embedding_model=embedding.model,
            candidate_limit=self.candidate_limit,
            final_limit=limit,
            filters=filters,
            latency_ms=latency_ms,
            selected_results=selected_results,
            reranking_model=reranking_model,
            reranking_status=reranking_status,
            reranking_latency_ms=reranking_latency_ms,
            reranking_tokens=reranking_tokens,
            reranking_scores=reranking_scores,
            semantic_candidate_limit=self.semantic_candidate_limit,
            keyword_candidate_limit=self.keyword_candidate_limit,
            evidence_token_budget=self.evidence_token_budget,
            evidence_tokens_used=selection.estimated_tokens,
            evidence_selection=evidence_selection,
        )

    def _validate_final_limit(self, limit: int) -> None:
        if limit > self.candidate_limit:
            raise ValueError("Final result limit cannot exceed the candidate limit.")

        if limit > self.evidence_selector.limit:
            raise ValueError(
                "Final result limit cannot exceed the evidence selector limit."
            )

    @classmethod
    def _validate_positive_limit(cls, value: int, label: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{label} must be an integer.")

        if not 1 <= value <= cls.MAX_LIMIT:
            raise ValueError(
                f"{label} must be between 1 and {cls.MAX_LIMIT}."
            )

    @staticmethod
    def _validate_query(query_text: str) -> None:
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("Search query cannot be empty.")

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        cls._validate_positive_limit(limit, "Limit")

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
