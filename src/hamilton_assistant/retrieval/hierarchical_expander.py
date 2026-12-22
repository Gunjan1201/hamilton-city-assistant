from __future__ import annotations

from hamilton_assistant.retrieval.hierarchical_models import (
    HierarchicalSearchResult,
    HybridRankedChild,
    RetrievedParentSection,
)


class HierarchicalResultExpander:
    """Expand ranked child matches into unique parent-section results."""

    def expand(
        self,
        fused_children: list[HybridRankedChild],
        parents_by_id: dict[int, RetrievedParentSection],
        limit: int = 10,
    ) -> list[HierarchicalSearchResult]:
        if not isinstance(fused_children, list):
            raise TypeError("fused_children must be a list")
        if not isinstance(parents_by_id, dict):
            raise TypeError("parents_by_id must be a dictionary")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        for parent_id, parent in parents_by_id.items():
            if isinstance(parent_id, bool) or not isinstance(parent_id, int):
                raise TypeError("Parent dictionary keys must be integers")
            if not isinstance(parent, RetrievedParentSection):
                raise TypeError(
                    "Parent dictionary values must be RetrievedParentSection objects"
                )
            if parent_id != parent.parent_section_id:
                raise ValueError("Parent dictionary key must match parent_section_id")

        seen_child_ids: set[int] = set()
        seen_parent_ids: set[int] = set()
        results: list[HierarchicalSearchResult] = []

        for fused_child in fused_children:
            if not isinstance(fused_child, HybridRankedChild):
                raise TypeError("fused_children must contain HybridRankedChild objects")

            child = fused_child.child

            if child.child_chunk_id in seen_child_ids:
                raise ValueError(
                    f"Duplicate child ID {child.child_chunk_id} in fused results"
                )
            seen_child_ids.add(child.child_chunk_id)

            parent = parents_by_id.get(child.parent_section_id)

            # A missing parent can occur when its source document is inactive.
            if parent is None:
                continue

            if parent.source_document_id != child.source_document_id:
                raise ValueError(
                    "Child and parent must belong to the same source document"
                )

            if parent.parent_section_id in seen_parent_ids:
                continue

            seen_parent_ids.add(parent.parent_section_id)

            results.append(
                HierarchicalSearchResult(
                    parent=parent,
                    matching_child=child,
                    rank=len(results) + 1,
                    score=fused_child.score,
                    semantic_rank=fused_child.semantic_rank,
                    keyword_rank=fused_child.keyword_rank,
                    semantic_score=fused_child.semantic_score,
                    keyword_score=fused_child.keyword_score,
                )
            )

            if len(results) >= limit:
                break

        return results
