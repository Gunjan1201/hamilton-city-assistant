
from collections.abc import Sequence

from langchain_openai import OpenAIEmbeddings

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingResult,
)
from hamilton_assistant.ingestion.embedding_cost import (
    EmbeddingCostEstimator,
)


class LangChainEmbeddingProvider:
    """Generate embeddings using LangChain's OpenAI integration.

    Token counts are estimated locally using tiktoken. They are not
    provider-reported usage figures.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        batch_size: int = 100,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("API key cannot be empty.")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if not isinstance(dimensions, int) or isinstance(dimensions, bool):
            raise TypeError("Embedding dimensions must be an integer.")

        if dimensions < 1:
            raise ValueError("Embedding dimensions must be positive.")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("Batch size must be an integer.")

        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")

        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

        # Reuse the project's existing tokenizer and pricing configuration.
        self.cost_estimator = EmbeddingCostEstimator(model=model)

        self.embeddings = OpenAIEmbeddings(
            model=model,
            dimensions=dimensions,
            api_key=api_key,
            max_retries=0,
        )

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[EmbeddingResult]:
        """Generate embeddings and return application-compatible results.

        Each result contains a locally estimated token count rather than
        actual API-reported token usage.
        """

        if not texts:
            return []

        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every input must be a string.")

            if not text.strip():
                raise ValueError("Cannot embed empty text.")

        results: list[EmbeddingResult] = []

        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])

            vectors = self.embeddings.embed_documents(batch)

            if len(vectors) != len(batch):
                raise ValueError(
                    "Embedding response count does not match input count."
                )

            for text, vector in zip(batch, vectors, strict=True):
                if len(vector) != self.dimensions:
                    raise ValueError(
                        "Embedding vector dimensions do not match configuration."
                    )

                results.append(
                    EmbeddingResult(
                        model=self.model,
                        vector=list(vector),
                        dimensions=self.dimensions,
                        token_count=self.cost_estimator.count_tokens(text),
                    )
                )

        return results
