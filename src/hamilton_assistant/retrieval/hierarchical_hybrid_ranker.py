from __future__ import annotations

import math

from hamilton_assistant.retrieval.hierarchical_models import (
    HybridRankedChild,
    RankedChild,
)


class HierarchicalReciprocalRankFusion:
    """Combine semantic and keyword child results using RRF."""

    def __init__(self, k: int = 60) -> None:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        self.k = k

    def fuse(
        self,
        semantic_results: list[RankedChild],
        keyword_results: list[RankedChild],
        limit: int = 10,
    ) -> list[HybridRankedChild]:
        """Fuse ranked child results before parent-section expansion."""
        if not isinstance(semantic_results, list):
            raise TypeError("semantic_results must be a list")
        if not isinstance(keyword_results, list):
            raise TypeError("keyword_results must be a list")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        combined: dict[int, dict[str, object]] = {}

        for result_type, results in (
            ("semantic", semantic_results),
            ("keyword", keyword_results),
        ):
            seen_ids: set[int] = set()

            for result in results:
                if not isinstance(result, RankedChild):
                    raise TypeError("results must contain RankedChild objects")

                child_id = result.child.child_chunk_id

                if child_id in seen_ids:
                    raise ValueError(
                        f"Duplicate child ID {child_id} in {result_type} results"
                    )
                seen_ids.add(child_id)

                entry = combined.setdefault(
                    child_id,
                    {
                        "child": result.child,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "semantic_score": None,
                        "keyword_score": None,
                        "rrf_score": 0.0,
                    },
                )

                if entry["child"] != result.child:
                    raise ValueError(f"Inconsistent child data for child ID {child_id}")

                entry[f"{result_type}_rank"] = result.rank
                entry[f"{result_type}_score"] = result.score
                entry["rrf_score"] = float(entry["rrf_score"]) + 1 / (
                    self.k + result.rank
                )

        ranked_entries = sorted(
            combined.items(),
            key=lambda item: (-float(item[1]["rrf_score"]), item[0]),
        )

        fused_results: list[HybridRankedChild] = []

        for rank, (_, entry) in enumerate(ranked_entries[:limit], start=1):
            score = float(entry["rrf_score"])

            if not math.isfinite(score):
                raise ValueError("Fused score must be finite")

            fused_results.append(
                HybridRankedChild(
                    child=entry["child"],
                    rank=rank,
                    score=score,
                    semantic_rank=entry["semantic_rank"],
                    keyword_rank=entry["keyword_rank"],
                    semantic_score=entry["semantic_score"],
                    keyword_score=entry["keyword_score"],
                )
            )

        return fused_results
