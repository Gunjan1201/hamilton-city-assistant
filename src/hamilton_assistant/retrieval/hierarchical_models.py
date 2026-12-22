import math
from dataclasses import dataclass, field
from typing import Any

from hamilton_assistant.retrieval.models import RetrievalFilters


@dataclass(frozen=True, slots=True)
class RetrievedChild:
    """A child chunk matched by hierarchical retrieval."""

    child_chunk_id: int
    parent_section_id: int
    source_document_id: int
    child_index: int
    content: str
    source_url: str
    title: str
    category: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("child_chunk_id", self.child_chunk_id),
            ("parent_section_id", self.parent_section_id),
            ("source_document_id", self.source_document_id),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if not isinstance(self.child_index, int) or isinstance(self.child_index, bool):
            raise TypeError("child_index must be an integer.")

        if self.child_index < 0:
            raise ValueError("child_index cannot be negative.")

        for name, value in (
            ("content", self.content),
            ("source_url", self.source_url),
            ("title", self.title),
            ("category", self.category),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be empty.")


@dataclass(frozen=True, slots=True)
class RankedChild:
    """A child chunk ranked by an individual retrieval method."""

    child: RetrievedChild
    rank: int
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.rank, int) or isinstance(self.rank, bool):
            raise TypeError("rank must be an integer.")

        if self.rank <= 0:
            raise ValueError("rank must be positive.")

        if not math.isfinite(self.score) or self.score < 0:
            raise ValueError("score must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class HybridRankedChild:
    """A child chunk ranked using fused semantic and keyword retrieval."""

    child: RetrievedChild
    rank: int
    score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    semantic_score: float | None = None
    keyword_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rank, int) or isinstance(self.rank, bool):
            raise TypeError("rank must be an integer.")

        if self.rank <= 0:
            raise ValueError("rank must be positive.")

        if not math.isfinite(self.score) or self.score < 0:
            raise ValueError("score must be finite and non-negative.")

        for name, value in (
            ("semantic_rank", self.semantic_rank),
            ("keyword_rank", self.keyword_rank),
        ):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        for name, value in (
            ("semantic_score", self.semantic_score),
            ("keyword_score", self.keyword_score),
        ):
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class RetrievedParentSection:
    """A parent section expanded from a matching child chunk."""

    parent_section_id: int
    source_document_id: int
    section_index: int
    heading: str
    heading_level: int
    heading_path: tuple[str, ...]
    content: str
    source_url: str
    title: str
    category: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("parent_section_id", self.parent_section_id),
            ("source_document_id", self.source_document_id),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if self.section_index < 0:
            raise ValueError("section_index cannot be negative.")

        if not 1 <= self.heading_level <= 6:
            raise ValueError("heading_level must be between 1 and 6.")

        if not self.heading.strip():
            raise ValueError("heading cannot be empty.")

        if not self.content.strip():
            raise ValueError("Parent section content cannot be empty.")

        if not self.heading_path:
            raise ValueError("heading_path cannot be empty.")

        if not self.source_url.strip() or not self.title.strip():
            raise ValueError("Source URL and title cannot be empty.")

        if not self.category.strip():
            raise ValueError("Category cannot be empty.")


@dataclass(frozen=True, slots=True)
class HierarchicalSearchResult:
    """A parent section with its best matching child and fused ranking."""

    parent: RetrievedParentSection
    matching_child: RetrievedChild
    rank: int
    score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    semantic_score: float | None = None
    keyword_score: float | None = None

    def __post_init__(self) -> None:
        if self.parent.parent_section_id != self.matching_child.parent_section_id:
            raise ValueError("Parent and matching child must belong together.")

        if self.parent.source_document_id != self.matching_child.source_document_id:
            raise ValueError("Parent and matching child must share a source document.")

        if self.rank <= 0:
            raise ValueError("rank must be positive.")

        if not math.isfinite(self.score) or self.score < 0:
            raise ValueError("score must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class HierarchicalRetrievalFilters:
    """Optional filters for hierarchical retrieval."""

    retrieval: RetrievalFilters = field(default_factory=RetrievalFilters)
