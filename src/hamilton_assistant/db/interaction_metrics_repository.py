from decimal import Decimal
from typing import Any

from hamilton_assistant.db.connection import get_connection


class InteractionMetricsRepository:
    """Persists one telemetry snapshot for each completed interaction."""

    def record_metrics(
        self,
        *,
        interaction_id: str,
        metrics: dict[str, Any],
        tenant_id: str = "hamilton-city",
    ) -> bool:
        """Insert the terminal metrics snapshot once per interaction."""

        cost_fields = (
            "answer_cost_usd",
            "preprocessing_cost_usd",
            "voyage_cost_usd",
            "total_cost_usd",
        )

        values = dict(metrics)

        for field in cost_fields:
            value = values.get(field)
            if value is not None and not isinstance(value, Decimal):
                values[field] = Decimal(str(value))

        columns = (
            "answer_total_tokens",
            "answer_cost_usd",
            "answer_latency_ms",
            "preprocessing_total_tokens",
            "preprocessing_cost_usd",
            "preprocessing_latency_ms",
            "voyage_total_tokens",
            "voyage_cost_usd",
            "voyage_latency_ms",
            "total_tokens",
            "total_cost_usd",
            "total_latency_ms",
        )

        missing = [field for field in columns if field not in values]
        if missing:
            raise ValueError(
                "Missing interaction metrics fields: " + ", ".join(missing)
            )

        parameters = [values[field] for field in columns]

        with get_connection(tenant_id) as connection:
            cursor = connection.execute(
                """
                INSERT INTO interaction_metrics (
                    tenant_id,
                    interaction_id,
                    answer_total_tokens,
                    answer_cost_usd,
                    answer_latency_ms,
                    preprocessing_total_tokens,
                    preprocessing_cost_usd,
                    preprocessing_latency_ms,
                    voyage_total_tokens,
                    voyage_cost_usd,
                    voyage_latency_ms,
                    total_tokens,
                    total_cost_usd,
                    total_latency_ms
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (tenant_id, interaction_id) DO NOTHING
                """,
                (tenant_id, interaction_id, *parameters),
            )

        return cursor.rowcount == 1
