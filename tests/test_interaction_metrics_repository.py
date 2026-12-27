from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from hamilton_assistant.db.interaction_metrics_repository import (
    InteractionMetricsRepository,
)

INTERACTION_ID = "12345678-1234-5678-1234-567812345678"

METRICS = {
    "answer_total_tokens": 150,
    "answer_cost_usd": 0.0015,
    "answer_latency_ms": 850,
    "preprocessing_total_tokens": 80,
    "preprocessing_cost_usd": 0.0002,
    "preprocessing_latency_ms": 300,
    "voyage_total_tokens": 100,
    "voyage_cost_usd": None,
    "voyage_latency_ms": 120,
    "total_tokens": 330,
    "total_cost_usd": 0.0017,
    "total_latency_ms": 1270,
}


def create_connection(rowcount=1):
    connection = MagicMock()
    cursor = MagicMock()
    cursor.rowcount = rowcount
    connection.execute.return_value = cursor

    context = MagicMock()
    context.__enter__.return_value = connection
    context.__exit__.return_value = False

    return context, connection


def test_record_metrics_inserts_one_interaction_snapshot():
    repository = InteractionMetricsRepository()
    context, connection = create_connection()

    with patch(
        "hamilton_assistant.db.interaction_metrics_repository.get_connection",
        return_value=context,
    ) as get_connection:
        result = repository.record_metrics(
            interaction_id=INTERACTION_ID,
            metrics=METRICS,
            tenant_id="hamilton-city",
        )

    assert result is True
    get_connection.assert_called_once_with("hamilton-city")
    connection.execute.assert_called_once()

    sql, parameters = connection.execute.call_args.args

    assert "INSERT INTO interaction_metrics" in sql
    assert "ON CONFLICT (tenant_id, interaction_id) DO NOTHING" in sql
    assert "UPDATE interaction_metrics" not in sql

    assert parameters[:2] == ("hamilton-city", INTERACTION_ID)
    assert parameters[2:] == (
        150,
        Decimal("0.0015"),
        850,
        80,
        Decimal("0.0002"),
        300,
        100,
        None,
        120,
        330,
        Decimal("0.0017"),
        1270,
    )


def test_record_metrics_returns_false_when_snapshot_already_exists():
    repository = InteractionMetricsRepository()
    context, _ = create_connection(rowcount=0)

    with patch(
        "hamilton_assistant.db.interaction_metrics_repository.get_connection",
        return_value=context,
    ):
        result = repository.record_metrics(
            interaction_id=INTERACTION_ID,
            metrics=METRICS,
        )

    assert result is False


def test_record_metrics_rejects_missing_fields_before_database_access():
    repository = InteractionMetricsRepository()
    incomplete_metrics = dict(METRICS)
    del incomplete_metrics["answer_total_tokens"]

    with (
        patch(
            "hamilton_assistant.db.interaction_metrics_repository.get_connection"
        ) as get_connection,
        pytest.raises(ValueError, match="answer_total_tokens"),
    ):
        repository.record_metrics(
            interaction_id=INTERACTION_ID,
            metrics=incomplete_metrics,
        )

    get_connection.assert_not_called()


def test_record_metrics_preserves_null_cost_values():
    repository = InteractionMetricsRepository()
    context, connection = create_connection()

    metrics = {
        **METRICS,
        "answer_cost_usd": None,
        "preprocessing_cost_usd": None,
        "total_cost_usd": 0,
    }

    with patch(
        "hamilton_assistant.db.interaction_metrics_repository.get_connection",
        return_value=context,
    ):
        repository.record_metrics(
            interaction_id=INTERACTION_ID,
            metrics=metrics,
        )

    parameters = connection.execute.call_args.args[1]

    assert parameters[3] is None
    assert parameters[6] is None
    assert parameters[12] == Decimal(0)
