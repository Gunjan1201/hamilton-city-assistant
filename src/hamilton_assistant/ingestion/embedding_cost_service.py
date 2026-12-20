from hamilton_assistant.ingestion.embedding_cost import (
    EmbeddingCostEstimate,
    EmbeddingCostEstimator,
)
from hamilton_assistant.ingestion.embedding_repository import (
    EmbeddingRepository,
)


class EmbeddingCostService:
    """Estimate embedding costs for chunks stored in PostgreSQL."""

    def __init__(
        self,
        estimator: EmbeddingCostEstimator | None = None,
        repository: EmbeddingRepository | None = None,
        batch_size: int = 100,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("Batch size must be an integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.estimator = (
            estimator if estimator is not None else EmbeddingCostEstimator()
        )
        self.repository = (
            repository if repository is not None else EmbeddingRepository()
        )
        self.batch_size = batch_size

    def estimate_missing_embeddings(
        self,
        max_chunks: int | None = None,
    ) -> EmbeddingCostEstimate:
        """Estimate the cost of embedding chunks missing the selected model."""

        if max_chunks is not None:
            if not isinstance(max_chunks, int) or isinstance(max_chunks, bool):
                raise TypeError("Maximum chunks must be an integer or None.")

            if max_chunks <= 0:
                raise ValueError("Maximum chunks must be greater than zero.")

        chunks: list[str] = []
        remaining = max_chunks
        after_chunk_id = 0

        while True:
            current_limit = self.batch_size

            if remaining is not None:
                current_limit = min(current_limit, remaining)

            missing_chunks = self.repository.get_missing_chunks(
                model=self.estimator.model,
                limit=current_limit,
                after_chunk_id=after_chunk_id,
            )

            if not missing_chunks:
                break

            # Never process more than the requested batch or max_chunks.
            batch = missing_chunks[:current_limit]

            chunks.extend(content for _, content in batch)

            # Advance the cursor so the next query starts after this batch.
            after_chunk_id = batch[-1][0]

            if remaining is not None:
                remaining -= len(batch)

                if remaining <= 0:
                    break

            if len(batch) < current_limit:
                break

        return self.estimator.estimate(chunks)
