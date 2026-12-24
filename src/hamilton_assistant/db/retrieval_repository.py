from uuid import UUID

from psycopg.types.json import Jsonb

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.models import RetrievalOutcome


class RetrievalRepository:
    """Persists one compact telemetry record per retrieval run."""

    @staticmethod
    def _parse_uuid(value: str, label: str) -> UUID:
        try:
            return UUID(str(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Invalid {label} ID.") from None

    @staticmethod
    def _filters_payload(outcome: RetrievalOutcome) -> dict:
        filters = outcome.filters

        payload = (
            {
                "categories": list(filters.categories),
                "source_urls": list(filters.source_urls),
            }
            if filters is not None
            else {}
        )

        payload["reranking"] = {
            "model": getattr(outcome, "reranking_model", None),
            "status": getattr(outcome, "reranking_status", "disabled"),
            "latency_ms": getattr(outcome, "reranking_latency_ms", 0),
            "total_tokens": getattr(outcome, "reranking_tokens", 0),
        }

        return payload

    def record_retrieval_run(
        self,
        interaction_id: str,
        outcome: RetrievalOutcome,
        tenant_id: str = "hamilton-city",
    ) -> str:
        """Persist one retrieval run with ordered semantic and keyword IDs."""

        parsed_interaction_id = self._parse_uuid(
            interaction_id, "interaction"
        )

        semantic_chunk_ids = [
            int(result.chunk.chunk_id)
            for result in outcome.semantic_results
        ]

        keyword_chunk_ids = [
            int(result.chunk.chunk_id)
            for result in outcome.keyword_results
        ]

        with get_connection(tenant_id) as connection:
            run_row = connection.execute(
                """
                INSERT INTO retrieval_runs (
                    tenant_id,
                    interaction_id,
                    retrieval_method,
                    embedding_model,
                    candidate_limit,
                    final_limit,
                    semantic_chunk_ids,
                    keyword_chunk_ids,
                    latency_ms,
                    filters
                )
                VALUES (
                    %s, %s, 'hybrid', %s, %s, %s,
                    %s, %s, %s, %s
                )
                RETURNING id
                """,
                (
                    tenant_id,
                    parsed_interaction_id,
                    outcome.embedding_model,
                    outcome.candidate_limit,
                    outcome.final_limit,
                    semantic_chunk_ids,
                    keyword_chunk_ids,
                    outcome.latency_ms,
                    Jsonb(self._filters_payload(outcome)),
                ),
            ).fetchone()

        return str(run_row[0])
