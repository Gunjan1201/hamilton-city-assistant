
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Any


VOYAGE_RERANK_MODEL = "rerank-3"


@dataclass(frozen=True, slots=True)
class RerankResult:
    """One document's position and relevance score from Voyage."""

    index: int
    relevance_score: float


@dataclass(frozen=True, slots=True)
class RerankResponse:
    """Reranking results and provider usage information."""

    results: list[RerankResult]
    total_tokens: int
    latency_ms: int
    model: str = VOYAGE_RERANK_MODEL


class VoyageReranker:
    """Rerank retrieved chunks using Voyage rerank-3."""

    MODEL = VOYAGE_RERANK_MODEL

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            import voyageai

            client = voyageai.Client()

        if not callable(getattr(client, "rerank", None)):
            raise TypeError("Voyage client must implement rerank().")

        self.client = client

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> RerankResponse:
        """Return documents ordered by Voyage relevance."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Reranking query cannot be empty.")

        if not isinstance(documents, list) or not documents:
            raise ValueError("Reranking requires at least one document.")

        if any(
            not isinstance(document, str) or not document.strip()
            for document in documents
        ):
            raise ValueError(
                "Every reranking document must be non-empty."
            )

        if top_k is not None:
            if not isinstance(top_k, int) or isinstance(top_k, bool):
                raise TypeError("top_k must be an integer or None.")

            if not 1 <= top_k <= len(documents):
                raise ValueError(
                    "top_k must be between 1 and document count."
                )

        started_at = perf_counter()

        response = self.client.rerank(
            query=query,
            documents=documents,
            model=self.MODEL,
            top_k=top_k,
            truncation=True,
        )

        latency_ms = round((perf_counter() - started_at) * 1000)

        if response is None:
            raise ValueError("Voyage returned an empty response.")

        raw_results = getattr(response, "results", None)

        if not isinstance(raw_results, (list, tuple)) or not raw_results:
            raise ValueError("Voyage returned no reranking results.")

        results: list[RerankResult] = []

        for result in raw_results:
            index = getattr(result, "index", None)
            score = getattr(result, "relevance_score", None)

            if (
                not isinstance(index, int)
                or isinstance(index, bool)
            ):
                raise ValueError(
                    "Voyage returned an invalid document index."
                )

            if index < 0 or index >= len(documents):
                raise ValueError(
                    "Voyage returned an invalid document index."
                )

            try:
                relevance_score = float(score)
            except (TypeError, ValueError):
                raise ValueError(
                    "Voyage returned an invalid relevance score."
                ) from None

            if not isfinite(relevance_score):
                raise ValueError(
                    "Voyage returned an invalid relevance score."
                )

            results.append(
                RerankResult(
                    index=index,
                    relevance_score=relevance_score,
                )
            )

        indexes = [result.index for result in results]

        if len(indexes) != len(set(indexes)):
            raise ValueError(
                "Voyage returned duplicate document indexes."
            )

        if top_k is not None and len(results) > top_k:
            raise ValueError(
                "Voyage returned more results than requested."
            )

        total_tokens = getattr(response, "total_tokens", None)

        if (
            not isinstance(total_tokens, int)
            or isinstance(total_tokens, bool)
            or total_tokens < 0
        ):
            raise ValueError("Voyage returned invalid token usage.")

        return RerankResponse(
            results=results,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            model=self.MODEL,
        )
