
from dataclasses import dataclass

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
)
from hamilton_assistant.ingestion.embedding_repository import (
    EmbeddingRepository,
)


@dataclass(frozen=True)
class EmbeddingPipelineResult:
    """Summary of an embedding generation run."""

    model: str
    dry_run: bool
    chunks_found: int
    chunks_processed: int
    batches_processed: int
    total_tokens: int


class EmbeddingPipeline:
    """Generate and persist embeddings for document chunks."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        repository: EmbeddingRepository | None = None,
        batch_size: int = 100,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("Batch size must be an integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.provider = provider
        self.repository = (
            repository if repository is not None else EmbeddingRepository()
        )
        self.batch_size = batch_size

    def run(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        max_chunks: int | None = None,
        dry_run: bool = False,
    ) -> EmbeddingPipelineResult:
        """Generate embeddings for chunks missing the selected model."""

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if max_chunks is not None:
            if not isinstance(max_chunks, int) or isinstance(max_chunks, bool):
                raise TypeError("Maximum chunks must be an integer or None.")

            if max_chunks <= 0:
                raise ValueError("Maximum chunks must be greater than zero.")

        if not isinstance(dry_run, bool):
            raise TypeError("Dry run must be a boolean.")

        if dry_run:
            missing_count = self.repository.count_missing_chunks(model)

            chunks_found = (
                min(missing_count, max_chunks)
                if max_chunks is not None
                else missing_count
            )

            return EmbeddingPipelineResult(
                model=model,
                dry_run=True,
                chunks_found=chunks_found,
                chunks_processed=0,
                batches_processed=0,
                total_tokens=0,
            )

        chunks_found = 0
        chunks_processed = 0
        batches_processed = 0
        total_tokens = 0

        remaining = max_chunks

        while True:
            current_limit = self.batch_size

            if remaining is not None:
                current_limit = min(current_limit, remaining)

            missing_chunks = self.repository.get_missing_chunks(
                model=model,
                limit=current_limit,
            )

            if not missing_chunks:
                break

            chunks_found += len(missing_chunks)

            chunk_ids = [chunk_id for chunk_id, _ in missing_chunks]
            texts = [content for _, content in missing_chunks]

            embeddings = self.provider.embed(texts)

            if len(embeddings) != len(chunk_ids):
                raise ValueError(
                    "Embedding provider returned an unexpected result count."
                )

            for embedding in embeddings:
                if embedding.model != model:
                    raise ValueError(
                        "Embedding provider returned an unexpected model."
                    )

                if embedding.dimensions != 1536:
                    raise ValueError(
                        "Embedding provider must return 1536-dimensional vectors."
                    )

            saved_count = self.repository.save_embeddings(
                chunk_ids,
                embeddings,
            )

            if saved_count != len(chunk_ids):
                raise RuntimeError(
                    "Not all generated embeddings were saved."
                )

            chunks_processed += saved_count
            batches_processed += 1

            total_tokens += sum(
                embedding.token_count for embedding in embeddings
            )

            if remaining is not None:
                remaining -= saved_count

                if remaining <= 0:
                    break

            if len(missing_chunks) < current_limit:
                break

        return EmbeddingPipelineResult(
            model=model,
            dry_run=False,
            chunks_found=chunks_found,
            chunks_processed=chunks_processed,
            batches_processed=batches_processed,
            total_tokens=total_tokens,
        )
