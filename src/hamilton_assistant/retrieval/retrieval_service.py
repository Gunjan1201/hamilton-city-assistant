import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter

from hamilton_assistant.embeddings import EmbeddingProvider, EmbeddingResult
from hamilton_assistant.retrieval.hybrid_ranker import ReciprocalRankFusion
from hamilton_assistant.retrieval.keyword_repository import KeywordSearchRepository
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievalFilters,
    RetrievalOutcome,
)
from hamilton_assistant.retrieval.semantic_repository import SemanticSearchRepository
from hamilton_assistant.retrieval.voyage_reranker import VoyageReranker

logger = logging.getLogger(__name__)


class RetrievalService:
    """Coordinate hybrid retrieval and optional reranking."""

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

        # Retained for telemetry compatibility. It is not enforced during
        # direct top-k selection; ContextPipeline enforces its own budget.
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
        """Retrieve chunks using the original single-query interface."""

        outcome = self.retrieve_detailed(
            query_text=query_text,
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
        *,
        alternative_queries: Sequence[str] | None = None,
        rerank_query: str | None = None,
    ) -> RetrievalOutcome:
        """Retrieve using a primary query and optional alternative queries.

        All distinct queries are embedded in one batch. Each query receives
        independent semantic and keyword retrieval. The rankings are fused
        together before one optional Voyage reranking pass.
        """

        self._validate_query(query_text)
        self._validate_limit(limit)
        self._validate_filters(filters)
        self._validate_final_limit(limit)

        if rerank_query is not None:
            self._validate_query(rerank_query)

        queries = self._normalize_queries(
            query_text,
            alternative_queries,
        )

        effective_rerank_query = rerank_query or query_text
        started_at = perf_counter()

        embedding_results = self.embedding_provider.embed(queries)
        self._validate_embedding_results(
            embedding_results,
            expected_count=len(queries),
        )

        return self._retrieve_with_embeddings_detailed(
            queries=queries,
            embeddings=embedding_results,
            rerank_query=effective_rerank_query,
            limit=limit,
            filters=filters,
            started_at=started_at,
        )

    @staticmethod
    def _build_reranker_document(result: HybridRankedChunk) -> str:
        """Add document metadata and heading context to reranker input."""

        chunk = result.chunk
        metadata = chunk.metadata or {}

        heading_path = metadata.get("heading_path", [])

        if isinstance(heading_path, (list, tuple)):
            heading = " > ".join(
                str(part).strip()
                for part in heading_path
                if part is not None and str(part).strip()
            )
        elif isinstance(heading_path, str):
            heading = heading_path.strip()
        else:
            heading = ""

        sections = []

        if chunk.title:
            sections.append(f"Document: {chunk.title}")

        if chunk.category:
            sections.append(f"Category: {chunk.category}")

        if heading:
            sections.append(f"Section: {heading}")

        sections.append("")
        sections.append(chunk.content)

        return "\n".join(sections)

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

        return self._retrieve_with_embeddings_detailed(
            queries=[query_text],
            embeddings=[embedding],
            rerank_query=query_text,
            limit=limit,
            filters=filters,
            started_at=started_at,
        )

    @staticmethod
    def _normalize_queries(
        primary_query: str,
        alternative_queries: Sequence[str] | None,
    ) -> list[str]:
        """Return distinct, non-empty queries while preserving their order."""

        if alternative_queries is None:
            return [primary_query.strip()]

        if isinstance(alternative_queries, (str, bytes)):
            raise TypeError("Alternative queries must be a sequence of strings.")

        if not isinstance(alternative_queries, Sequence):
            raise TypeError("Alternative queries must be a sequence of strings.")

        queries: list[str] = []
        seen: set[str] = set()

        for query in [primary_query, *alternative_queries]:
            if not isinstance(query, str):
                raise TypeError("Every alternative query must be a string.")

            normalized = query.strip()

            if not normalized:
                continue

            comparison_key = normalized.casefold()

            if comparison_key in seen:
                continue

            seen.add(comparison_key)
            queries.append(normalized)

        if not queries:
            raise ValueError("At least one non-empty retrieval query is required.")

        return queries

    def _retrieve_with_embeddings_detailed(
        self,
        queries: list[str],
        embeddings: list[EmbeddingResult],
        rerank_query: str,
        limit: int,
        filters: RetrievalFilters | None,
        started_at: float,
    ) -> RetrievalOutcome:
        """Run independent retrieval, multi-query fusion and reranking."""

        semantic_rankings: list[list[RankedChunk]] = []
        keyword_rankings: list[list[RankedChunk]] = []
        query_retrievals: list[dict] = []

        for query_index, (query, embedding) in enumerate(
            zip(queries, embeddings, strict=True)
        ):
            semantic_results = self.semantic_repository.search(
                query_vector=embedding.vector,
                model=embedding.model,
                limit=self.semantic_candidate_limit,
                filters=filters,
            )

            keyword_results = self.keyword_repository.search(
                query_text=query,
                limit=self.keyword_candidate_limit,
                filters=filters,
            )

            semantic_rankings.append(semantic_results)
            keyword_rankings.append(keyword_results)

            query_retrievals.append(
                {
                    "query_index": query_index,
                    "query_type": ("primary" if query_index == 0 else "alternative"),
                    "semantic_count": len(semantic_results),
                    "keyword_count": len(keyword_results),
                    "semantic_results": [
                        {
                            "chunk_id": result.chunk.chunk_id,
                            "rank": result.rank,
                            "score": result.score,
                        }
                        for result in semantic_results
                    ],
                    "keyword_results": [
                        {
                            "chunk_id": result.chunk.chunk_id,
                            "rank": result.rank,
                            "score": result.score,
                        }
                        for result in keyword_results
                    ],
                }
            )

        # Preserve the primary query's individual result lists for existing
        # retrieval-stage persistence and benchmark compatibility.
        primary_semantic_results = semantic_rankings[0]
        primary_keyword_results = keyword_rankings[0]

        if len(queries) == 1:
            fused_results = self.ranker.fuse(
                semantic_results=primary_semantic_results,
                keyword_results=primary_keyword_results,
                limit=self.candidate_limit,
            )
        else:
            fused_results = self.ranker.fuse_rankings(
                semantic_rankings=semantic_rankings,
                keyword_rankings=keyword_rankings,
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
                # Rerank the entire fused pool once, using the original
                # resident question rather than a rewritten alternative.
                response = self.reranker.rerank(
                    query=rerank_query,
                    documents=[
                        self._build_reranker_document(result)
                        for result in fused_results
                    ],
                    top_k=len(fused_results),
                )

                reranking_latency_ms = round(
                    (perf_counter() - rerank_started_at) * 1000
                )
                reranking_tokens = response.total_tokens

                # Validate all reranker scores before sorting.
                for item in response.results:
                    score = item.relevance_score

                    if isinstance(score, bool) or not isinstance(score, (int, float)):
                        raise TypeError("Reranker relevance scores must be numeric.")

                    if not math.isfinite(score):
                        raise ValueError("Reranker relevance scores must be finite.")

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
                    raise ValueError("Reranker returned an incomplete candidate set.")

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

        # Direct top-k selection. ContextPipeline applies the context budget.
        selected_results = [
            replace(result, final_selection_rank=selection_rank)
            for selection_rank, result in enumerate(
                ranked_candidates[:limit],
                start=1,
            )
        ]

        selection_ranks = {
            result.chunk.chunk_id: result.final_selection_rank
            for result in selected_results
        }

        for score_record in reranking_scores:
            score_record["final_selection_rank"] = selection_ranks.get(
                score_record["chunk_id"]
            )

        estimated_tokens = sum(
            len(result.chunk.content.split()) for result in selected_results
        )

        latency_ms = round((perf_counter() - started_at) * 1000)

        evidence_selection = {
            "method": "ranked_top_k",
            "ranking_stage": ("voyage" if reranking_status == "success" else "rrf"),
            "limit": limit,
            "estimated_tokens": estimated_tokens,
            "token_budget": self.evidence_token_budget,
            "token_budget_enforced": False,
            "selected_count": len(selected_results),
            "selected_chunk_ids": [
                result.chunk.chunk_id for result in selected_results
            ],
        }

        return RetrievalOutcome(
            semantic_results=primary_semantic_results,
            keyword_results=primary_keyword_results,
            fused_results=fused_results,
            embedding_model=embeddings[0].model,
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
            evidence_tokens_used=estimated_tokens,
            evidence_selection=evidence_selection,
            query_retrievals=query_retrievals,
        )

    def _validate_final_limit(self, limit: int) -> None:
        if limit > self.candidate_limit:
            raise ValueError("Final result limit cannot exceed the candidate limit.")

    @classmethod
    def _validate_positive_limit(cls, value: int, label: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{label} must be an integer.")

        if not 1 <= value <= cls.MAX_LIMIT:
            raise ValueError(f"{label} must be between 1 and {cls.MAX_LIMIT}.")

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
        expected_count: int = 1,
    ) -> None:
        if not isinstance(embedding_results, list):
            raise TypeError("Embedding provider must return a list.")

        if len(embedding_results) != expected_count:
            if expected_count == 1:
                raise ValueError(
                    "Embedding provider must return exactly one query embedding."
                )

            raise ValueError(
                "Embedding provider must return exactly one embedding "
                "for each distinct query."
            )

        for embedding in embedding_results:
            RetrievalService._validate_embedding(embedding)

        if embedding_results:
            expected_model = embedding_results[0].model
            expected_dimensions = len(embedding_results[0].vector)

            for embedding in embedding_results[1:]:
                if embedding.model != expected_model:
                    raise ValueError("All query embeddings must use the same model.")

                if len(embedding.vector) != expected_dimensions:
                    raise ValueError(
                        "All query embeddings must have the same dimensions."
                    )

    @staticmethod
    def _validate_embedding(embedding: EmbeddingResult) -> None:
        if not isinstance(embedding, EmbeddingResult):
            raise TypeError("Embedding provider must return an EmbeddingResult.")
