
from collections.abc import Sequence
from dataclasses import dataclass
from math import log2

from hamilton_assistant.retrieval.models import HybridRankedChunk, RankedChunk

RankedResult = RankedChunk | HybridRankedChunk


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Evaluation metrics for a single retrieval query."""

    hit_rate: float
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    relevant_count: int
    retrieved_relevant_count: int

    def __post_init__(self) -> None:
        for name, value in (
            ("hit_rate", self.hit_rate),
            ("precision_at_k", self.precision_at_k),
            ("recall_at_k", self.recall_at_k),
            ("reciprocal_rank", self.reciprocal_rank),
            ("ndcg_at_k", self.ndcg_at_k),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")

        if self.relevant_count <= 0:
            raise ValueError("relevant_count must be positive.")

        if not 0 <= self.retrieved_relevant_count <= self.relevant_count:
            raise ValueError(
                "retrieved_relevant_count must be between zero and relevant_count."
            )


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationSummary:
    """Average retrieval metrics across multiple queries."""

    query_count: int
    hit_rate: float
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    ndcg_at_k: float

    def __post_init__(self) -> None:
        if self.query_count <= 0:
            raise ValueError("query_count must be positive.")

        for name, value in (
            ("hit_rate", self.hit_rate),
            ("precision_at_k", self.precision_at_k),
            ("recall_at_k", self.recall_at_k),
            ("mean_reciprocal_rank", self.mean_reciprocal_rank),
            ("ndcg_at_k", self.ndcg_at_k),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")


class RetrievalEvaluator:
    """Evaluate retrieval results against known relevant chunk IDs."""

    @staticmethod
    def evaluate_query(
        results: Sequence[RankedResult],
        relevant_chunk_ids: set[int],
        k: int = 5,
    ) -> RetrievalMetrics:
        if not isinstance(relevant_chunk_ids, set) or not relevant_chunk_ids:
            raise ValueError("relevant_chunk_ids must be a non-empty set.")

        if any(
            not isinstance(chunk_id, int) or isinstance(chunk_id, bool) or chunk_id <= 0
            for chunk_id in relevant_chunk_ids
        ):
            raise ValueError("Relevant chunk IDs must be positive integers.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if isinstance(results, (str, bytes)):
            raise TypeError("results must be a sequence of ranked chunks.")

        result_list = list(results)

        if any(
            not isinstance(item, (RankedChunk, HybridRankedChunk))
            for item in result_list
        ):
            raise ValueError("Every result must be a RankedChunk or HybridRankedChunk.")

        ranks = [item.rank for item in result_list]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Result ranks must be unique.")

        chunk_ids = [item.chunk.chunk_id for item in result_list]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Result chunk IDs must be unique.")

        top_results = sorted(result_list, key=lambda item: item.rank)[:k]

        retrieved_ids = {item.chunk.chunk_id for item in top_results}
        matched_ids = retrieved_ids.intersection(relevant_chunk_ids)
        retrieved_relevant_count = len(matched_ids)

        first_relevant_rank = next(
            (
                item.rank
                for item in top_results
                if item.chunk.chunk_id in relevant_chunk_ids
            ),
            None,
        )

        dcg = sum(
            1.0 / log2(position + 1)
            for position, item in enumerate(top_results, start=1)
            if item.chunk.chunk_id in relevant_chunk_ids
        )

        ideal_relevant_count = min(len(relevant_chunk_ids), k)
        ideal_dcg = sum(
            1.0 / log2(position + 1)
            for position in range(1, ideal_relevant_count + 1)
        )

        ndcg_at_k = dcg / ideal_dcg if ideal_dcg > 0 else 0.0

        return RetrievalMetrics(
            hit_rate=float(retrieved_relevant_count > 0),
            precision_at_k=retrieved_relevant_count / k,
            recall_at_k=retrieved_relevant_count / len(relevant_chunk_ids),
            reciprocal_rank=(
                1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
            ),
            ndcg_at_k=ndcg_at_k,
            relevant_count=len(relevant_chunk_ids),
            retrieved_relevant_count=retrieved_relevant_count,
        )

    @staticmethod
    def summarize(
        evaluations: Sequence[RetrievalMetrics],
    ) -> RetrievalEvaluationSummary:
        if not evaluations:
            raise ValueError("At least one evaluation is required.")

        if any(not isinstance(item, RetrievalMetrics) for item in evaluations):
            raise ValueError("Every item must be RetrievalMetrics.")

        count = len(evaluations)

        return RetrievalEvaluationSummary(
            query_count=count,
            hit_rate=sum(item.hit_rate for item in evaluations) / count,
            precision_at_k=sum(item.precision_at_k for item in evaluations) / count,
            recall_at_k=sum(item.recall_at_k for item in evaluations) / count,
            mean_reciprocal_rank=(
                sum(item.reciprocal_rank for item in evaluations) / count
            ),
            ndcg_at_k=sum(item.ndcg_at_k for item in evaluations) / count,
        )
