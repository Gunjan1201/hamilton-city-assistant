
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from openai import (
    APIConnectionError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from hamilton_assistant.retry import (
    NonRetryableError,
    RetryableError,
    call_with_retry,
)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSIONS = 1536


@dataclass(frozen=True)
class EmbeddingResult:
    """An embedding vector and its associated usage information."""

    model: str
    vector: list[float]
    dimensions: int
    token_count: int

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if self.dimensions < 1:
            raise ValueError("Embedding dimensions must be positive.")

        if len(self.vector) != self.dimensions:
            raise ValueError(
                "Vector length must match the declared dimensions."
            )

        if self.token_count < 0:
            raise ValueError("Token count cannot be negative.")


class EmbeddingProvider(Protocol):
    """Common interface for text embedding providers."""

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[EmbeddingResult]:
        ...


class SimulatedEmbeddingProvider:
    """Produces deterministic embeddings without external API calls."""

    def __init__(
        self,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    ) -> None:
        if dimensions < 1:
            raise ValueError("Embedding dimensions must be positive.")

        self.model = "simulated-embedding-model"
        self.dimensions = dimensions

    def _embed_text(self, text: str) -> list[float]:
        vector: list[float] = []

        for index in range(self.dimensions):
            digest = sha256(
                f"{index}:{text}".encode()
            ).digest()

            integer = int.from_bytes(digest[:4], byteorder="big")

            value = (integer / (2**32 - 1)) * 2 - 1

            vector.append(value)

        return vector

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[EmbeddingResult]:
        if not texts:
            return []

        results = []

        for text in texts:
            if not text.strip():
                raise ValueError("Cannot embed empty text.")

            vector = self._embed_text(text)

            results.append(
                EmbeddingResult(
                    model=self.model,
                    vector=vector,
                    dimensions=self.dimensions,
                    token_count=len(text.split()),
                )
            )

        return results


class OpenAIEmbeddingProvider:
    """Generates embeddings through the OpenAI Embeddings API."""

    def __init__(
        self,
        client: OpenAI,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        max_attempts: int = 3,
    ) -> None:
        if not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if dimensions < 1:
            raise ValueError("Embedding dimensions must be positive.")

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        self.client = client.with_options(max_retries=0)
        self.model = model
        self.dimensions = dimensions
        self.max_attempts = max_attempts

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[EmbeddingResult]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty text.")

        def operation():
            try:
                return self.client.embeddings.create(
                    model=self.model,
                    input=list(texts),
                    dimensions=self.dimensions,
                    encoding_format="float",
                )

            except (
                RateLimitError,
                APITimeoutError,
                APIConnectionError,
            ) as error:
                raise RetryableError(str(error)) from error

            except Exception as error:
                raise NonRetryableError(str(error)) from error

        response = call_with_retry(
            operation,
            max_attempts=self.max_attempts,
        )

        if len(response.data) != len(texts):
            raise ValueError(
                "Embedding response count does not match input count."
            )

        results = []

        for item in response.data:
            vector = list(item.embedding)

            results.append(
                EmbeddingResult(
                    model=self.model,
                    vector=vector,
                    dimensions=len(vector),
                    token_count=0,
                )
            )

        total_tokens = response.usage.total_tokens

        if total_tokens is None:
            total_tokens = 0

        if results and total_tokens:
            base_tokens = total_tokens // len(results)
            remainder = total_tokens % len(results)

            results = [
                EmbeddingResult(
                    model=result.model,
                    vector=result.vector,
                    dimensions=result.dimensions,
                    token_count=base_tokens + (index < remainder),
                )
                for index, result in enumerate(results)
            ]

        return results
