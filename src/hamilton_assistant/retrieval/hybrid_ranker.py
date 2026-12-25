from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
)


class ReciprocalRankFusion:
    """Combine ranked retrieval results using Reciprocal Rank Fusion."""

    DEFAULT_K = 60
    MAX_LIMIT = 100

    def __init__(self, k: int = DEFAULT_K) -> None:
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError("RRF constant k must be an integer.")

        if k <= 0:
            raise ValueError("RRF constant k must be positive.")

        self.k = k

    def fuse(
        self,
        semantic_results: list[RankedChunk],
        keyword_results: list[RankedChunk],
        limit: int = 10,
    ) -> list[HybridRankedChunk]:
        """Preserve the existing single-query fusion interface."""

        return self.fuse_rankings(
            semantic_rankings=[semantic_results],
            keyword_rankings=[keyword_results],
            limit=limit,
        )

    def fuse_rankings(
        self,
        semantic_rankings: list[list[RankedChunk]],
        keyword_rankings: list[list[RankedChunk]],
        limit: int = 10,
    ) -> list[HybridRankedChunk]:
        """Fuse independent semantic and keyword rankings.

        Each ranking contributes independently:
            RRF(d) = sum(1 / (k + rank))

        The first semantic and keyword rankings populate the legacy
        semantic_rank, keyword_rank, semantic_score and keyword_score
        fields. All rankings contribute to the combined RRF score.
        """

        self._validate_rankings(semantic_rankings, "semantic")
        self._validate_rankings(keyword_rankings, "keyword")
        self._validate_limit(limit)

        fused: dict[int, dict] = {}

        for query_rankings, method in (
            (semantic_rankings, "semantic"),
            (keyword_rankings, "keyword"),
        ):
            for query_index, results in enumerate(query_rankings):
                for result in results:
                    chunk_id = result.chunk.chunk_id

                    if chunk_id not in fused:
                        fused[chunk_id] = {
                            "chunk": result.chunk,
                            "score": 0.0,
                            "semantic_rank": None,
                            "keyword_rank": None,
                            "semantic_score": None,
                            "keyword_score": None,
                        }

                    entry = fused[chunk_id]
                    entry["score"] += 1.0 / (self.k + result.rank)

                    # Preserve legacy metadata from the primary query.
                    if query_index == 0:
                        entry[f"{method}_rank"] = result.rank
                        entry[f"{method}_score"] = result.score

        ordered = sorted(
            fused.values(),
            key=lambda entry: (
                -entry["score"],
                entry["chunk"].chunk_id,
            ),
        )

        return [
            HybridRankedChunk(
                chunk=entry["chunk"],
                rank=rank,
                score=entry["score"],
                semantic_rank=entry["semantic_rank"],
                keyword_rank=entry["keyword_rank"],
                semantic_score=entry["semantic_score"],
                keyword_score=entry["keyword_score"],
            )
            for rank, entry in enumerate(ordered[:limit], start=1)
        ]

    @classmethod
    def _validate_rankings(
        cls,
        rankings: list[list[RankedChunk]],
        method: str,
    ) -> None:
        if not isinstance(rankings, list):
            raise TypeError(f"{method} rankings must be a list.")

        for results in rankings:
            cls._validate_results(results, method)

    @staticmethod
    def _validate_results(
        results: list[RankedChunk],
        method: str,
    ) -> None:
        if not isinstance(results, list):
            raise TypeError(f"{method} results must be a list.")

        seen_chunk_ids: set[int] = set()

        for result in results:
            if not isinstance(result, RankedChunk):
                raise TypeError(f"Every {method} result must be a RankedChunk.")

            chunk_id = result.chunk.chunk_id

            if chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk ID {chunk_id} in {method} results.")

            seen_chunk_ids.add(chunk_id)

    @classmethod
    def _validate_limit(cls, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")

        if not 1 <= limit <= cls.MAX_LIMIT:
            raise ValueError(f"Limit must be between 1 and {cls.MAX_LIMIT}.")
