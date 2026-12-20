
from collections.abc import Sequence

from hamilton_assistant.retrieval.evaluation import (
    RetrievalEvaluationSummary,
    RetrievalEvaluator,
    RetrievalMetrics,
)


class SourceRetrievalEvaluator:
    """Evaluate retrieval results using source document IDs."""

    @staticmethod
    def evaluate_query(
        retrieved_source_ids: Sequence[str],
        relevant_source_ids: set[str],
        k: int = 5,
    ) -> RetrievalMetrics:
        if not isinstance(relevant_source_ids, set) or not relevant_source_ids:
            raise ValueError("relevant_source_ids must be a non-empty set.")

        if any(
            not isinstance(source_id, str) or not source_id.strip()
            for source_id in relevant_source_ids
        ):
            raise ValueError("Relevant source IDs must be non-empty strings.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        if isinstance(retrieved_source_ids, (str, bytes)):
            raise TypeError("retrieved_source_ids must be a sequence of source IDs.")

        retrieved = list(retrieved_source_ids)

        if any(
            not isinstance(source_id, str) or not source_id.strip()
            for source_id in retrieved
        ):
            raise ValueError("Retrieved source IDs must be non-empty strings.")

        # Preserve ranking order and keep only the first occurrence
        # of each source. Multiple chunks from one source count once.
        unique_sources = list(dict.fromkeys(retrieved))
        top_sources = unique_sources[:k]

        matched_sources = set(top_sources).intersection(relevant_source_ids)
        retrieved_relevant_count = len(matched_sources)

        first_relevant_rank = next(
            (
                rank
                for rank, source_id in enumerate(top_sources, start=1)
                if source_id in relevant_source_ids
            ),
            None,
        )

        return RetrievalMetrics(
            hit_rate=float(retrieved_relevant_count > 0),
            precision_at_k=retrieved_relevant_count / k,
            recall_at_k=retrieved_relevant_count / len(relevant_source_ids),
            reciprocal_rank=(
                1.0 / first_relevant_rank
                if first_relevant_rank is not None
                else 0.0
            ),
            relevant_count=len(relevant_source_ids),
            retrieved_relevant_count=retrieved_relevant_count,
        )

    @staticmethod
    def summarize(
        evaluations: Sequence[RetrievalMetrics],
    ) -> RetrievalEvaluationSummary:
        return RetrievalEvaluator.summarize(evaluations)
