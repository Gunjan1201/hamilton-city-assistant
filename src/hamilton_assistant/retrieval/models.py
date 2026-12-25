import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Optional metadata filters applied during document retrieval."""

    categories: tuple[str, ...] = ()
    source_urls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, values in (
            ("categories", self.categories),
            ("source_urls", self.source_urls),
        ):
            if not isinstance(values, tuple):
                raise TypeError(f"{name} must be a tuple of strings.")

            if any(not isinstance(value, str) for value in values):
                raise TypeError(f"Every {name} entry must be a string.")

            if any(not value.strip() for value in values):
                raise ValueError(f"{name} cannot contain empty values.")

            if len(values) != len(set(values)):
                raise ValueError(f"{name} cannot contain duplicates.")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A document chunk returned by a retrieval method."""

    chunk_id: int
    source_document_id: int
    chunk_index: int
    content: str
    source_url: str
    title: str
    category: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chunk_id <= 0:
            raise ValueError("chunk_id must be positive.")
        if self.source_document_id <= 0:
            raise ValueError("Source document ID must be positive.")
        if self.chunk_index < 0:
            raise ValueError("Chunk index cannot be negative.")
        if not self.content.strip():
            raise ValueError("Chunk content cannot be empty.")
        if not self.source_url.strip():
            raise ValueError("Source URL cannot be empty.")
        if not self.title.strip():
            raise ValueError("Document title cannot be empty.")
        if not self.category.strip():
            raise ValueError("Category cannot be empty.")


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """A chunk ranked by an individual retrieval method."""

    chunk: RetrievedChunk
    rank: int
    score: float

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("rank must be positive.")
        if not math.isfinite(self.score) or self.score < 0:
            raise ValueError("score must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class HybridRankedChunk:
    """A chunk ranked using fused semantic and keyword retrieval results."""

    chunk: RetrievedChunk
    rank: int
    score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    semantic_score: float | None = None
    keyword_score: float | None = None
    cross_encoder_score: float | None = None
    final_selection_rank: int | None = None

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("Hybrid rank must be positive.")

        if not math.isfinite(self.score) or self.score < 0:
            raise ValueError("Hybrid score must be finite and non-negative.")

        for name, value in (
            ("Semantic rank", self.semantic_rank),
            ("Keyword rank", self.keyword_rank),
            ("Final selection rank", self.final_selection_rank),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive.")

        for name, value in (
            ("Semantic score", self.semantic_score),
            ("Keyword score", self.keyword_score),
            ("Cross-encoder score", self.cross_encoder_score),
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    """Detailed record of each retrieval and reranking stage."""

    semantic_results: list[RankedChunk]
    keyword_results: list[RankedChunk]
    fused_results: list[HybridRankedChunk]
    embedding_model: str
    candidate_limit: int
    final_limit: int
    filters: RetrievalFilters | None
    latency_ms: int

    # Exact ordered evidence passed to answer generation.
    selected_results: list[HybridRankedChunk] = field(default_factory=list)

    # Voyage telemetry. These scores are separate from RRF scores.
    reranking_model: str | None = None
    reranking_status: str = "disabled"
    reranking_latency_ms: int = 0
    reranking_tokens: int = 0
    reranking_scores: list[dict[str, Any]] = field(default_factory=list)

    # Retrieval-stage limits.
    semantic_candidate_limit: int = 30
    keyword_candidate_limit: int = 30

    # Evidence-selection telemetry.
    evidence_token_budget: int = 2500
    evidence_tokens_used: int = 0
    evidence_selection: dict[str, Any] = field(default_factory=dict)
    # Per-query retrieval diagnostics. Query text is intentionally excluded.
    query_retrievals: list[dict[str, Any]] = field(default_factory=list)
