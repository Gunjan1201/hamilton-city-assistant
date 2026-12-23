from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from uuid import uuid4
from psycopg.errors import ForeignKeyViolation

import pytest

from hamilton_assistant.db.connection import get_admin_connection, get_connection
from hamilton_assistant.db.conversation_repository import ConversationRepository
from hamilton_assistant.db.interaction_repository import InteractionRepository
from hamilton_assistant.db.quota_repository import (
    QuotaExceededError,
    QuotaRepository,
)

pytestmark = pytest.mark.integration

@pytest.fixture
def quota_identity():
    """Provide isolated tenant and user identifiers for each test."""

    tenant_id = f"quota-test-{uuid4()}"
    user_id = f"user-{uuid4()}"
    usage_date = date.today()

    identity = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "usage_date": usage_date,
        "conversation_id": None,
    }
    yield identity

    # Delete dependent records before their referenced records.
    with get_admin_connection() as connection:
        connection.execute(
            "DELETE FROM model_usage_records WHERE tenant_id = %s",
            (tenant_id,),
        )
        if identity["conversation_id"] is not None:
            connection.execute(
                """
                DELETE FROM conversations
                WHERE tenant_id = %s AND id = %s
                """,
                (tenant_id, identity["conversation_id"]),
            )
        connection.execute(
            "DELETE FROM token_reservations WHERE tenant_id = %s",
            (tenant_id,),
        )
        connection.execute(
            "DELETE FROM daily_token_usage WHERE tenant_id = %s",
            (tenant_id,),
        )


@pytest.fixture
def repository():
    return QuotaRepository()


def reserve(repository, identity, tokens, limit=100):
    return repository.reserve_tokens(
        user_id=identity["user_id"],
        estimated_tokens=tokens,
        daily_limit_tokens=limit,
        tenant_id=identity["tenant_id"],
        usage_date=identity["usage_date"],
    )


def test_reserve_tokens_creates_daily_usage_and_reservation(
    repository,
    quota_identity,
):
    result = reserve(repository, quota_identity, tokens=30)

    assert result["status"] == "reserved"
    assert result["reserved_tokens"] == 30
    assert result["remaining_tokens"] == 70
    assert result["idempotent"] is False

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["daily_limit_tokens"] == 100
    assert usage["used_tokens"] == 0
    assert usage["reserved_tokens"] == 30
    assert usage["remaining_tokens"] == 70


def test_reservation_is_rejected_when_daily_quota_is_exceeded(
    repository,
    quota_identity,
):
    reserve(repository, quota_identity, tokens=80)

    with pytest.raises(QuotaExceededError):
        reserve(repository, quota_identity, tokens=30)

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    # The rejected reservation must not change the existing reservation.
    assert usage["reserved_tokens"] == 80
    assert usage["used_tokens"] == 0


def test_daily_limit_can_increase_and_preserves_existing_usage(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=20, limit=100)

    repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=12,
        output_tokens=8,
        model="test-model",
        estimated_cost_usd=Decimal("0.00050000"),
        tenant_id=quota_identity["tenant_id"],
    )

    # Increasing the limit must preserve previously recorded usage.
    result = reserve(repository, quota_identity, tokens=10, limit=200)

    assert result["status"] == "reserved"
    assert result["reserved_tokens"] == 10
    assert result["remaining_tokens"] == 170

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["daily_limit_tokens"] == 200
    assert usage["used_tokens"] == 20
    assert usage["reserved_tokens"] == 10
    assert usage["remaining_tokens"] == 170


def test_daily_limit_cannot_decrease_during_the_usage_day(
    repository,
    quota_identity,
):
    reserve(repository, quota_identity, tokens=20, limit=100)

    with pytest.raises(
        ValueError,
        match="Daily token limit cannot be decreased",
    ):
        reserve(repository, quota_identity, tokens=10, limit=90)

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["daily_limit_tokens"] == 100
    assert usage["reserved_tokens"] == 20
    assert usage["used_tokens"] == 0
    assert usage["remaining_tokens"] == 80


def test_settlement_replaces_reserved_tokens_with_actual_usage(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=50)

    result = repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=20,
        output_tokens=15,
        model="test-model",
        estimated_cost_usd=Decimal("0.00050000"),
        tenant_id=quota_identity["tenant_id"],
        status="success",
    )

    assert result["status"] == "settled"
    assert result["actual_tokens"] == 35
    assert result["idempotent"] is False

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["reserved_tokens"] == 0
    assert usage["used_tokens"] == 35
    assert usage["remaining_tokens"] == 65

    with get_connection(quota_identity["tenant_id"]) as connection:
        record = connection.execute(
            """
            SELECT
                user_id,
                model,
                input_tokens,
                output_tokens,
                total_tokens,
                estimated_cost_usd,
                interaction_id,
                latency_ms,
                status
            FROM model_usage_records
            WHERE tenant_id = %s
              AND request_id = %s
            """,
            (
                quota_identity["tenant_id"],
                reservation["request_id"],
            ),
        ).fetchone()

    assert record == (
        quota_identity["user_id"],
        "test-model",
        20,
        15,
        35,
        Decimal("0.00050000"),
        None,
        None,
        "success",
    )


def test_duplicate_settlement_does_not_charge_twice(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=50)

    first = repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=20,
        output_tokens=15,
        model="test-model",
        estimated_cost_usd=0.001,
        tenant_id=quota_identity["tenant_id"],
    )

    second = repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=20,
        output_tokens=15,
        model="test-model",
        estimated_cost_usd=0.001,
        tenant_id=quota_identity["tenant_id"],
    )

    assert first["idempotent"] is False
    assert second["idempotent"] is True

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["used_tokens"] == 35
    assert usage["reserved_tokens"] == 0

    with get_connection(quota_identity["tenant_id"]) as connection:
        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM model_usage_records
            WHERE tenant_id = %s
              AND request_id = %s
            """,
            (
                quota_identity["tenant_id"],
                reservation["request_id"],
            ),
        ).fetchone()[0]

    assert count == 1


def test_release_returns_reserved_tokens_to_available_quota(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=40)

    result = repository.release_tokens(
        request_id=reservation["request_id"],
        tenant_id=quota_identity["tenant_id"],
    )

    assert result["status"] == "released"
    assert result["released_tokens"] == 40

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["reserved_tokens"] == 0
    assert usage["used_tokens"] == 0
    assert usage["remaining_tokens"] == 100


def test_duplicate_release_does_not_release_twice(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=40)

    first = repository.release_tokens(
        reservation["request_id"],
        tenant_id=quota_identity["tenant_id"],
    )

    second = repository.release_tokens(
        reservation["request_id"],
        tenant_id=quota_identity["tenant_id"],
    )

    assert first["idempotent"] is False
    assert second["idempotent"] is True

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["reserved_tokens"] == 0


def test_settled_reservation_cannot_be_released(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=40)

    repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=20,
        output_tokens=10,
        model="test-model",
        estimated_cost_usd=0.001,
        tenant_id=quota_identity["tenant_id"],
    )

    with pytest.raises(ValueError, match="Only active reservations"):
        repository.release_tokens(
            reservation["request_id"],
            tenant_id=quota_identity["tenant_id"],
        )


def test_tenant_cannot_read_another_tenants_usage(
    repository,
    quota_identity,
):
    reserve(repository, quota_identity, tokens=30)

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=f"other-tenant-{uuid4()}",
        usage_date=quota_identity["usage_date"],
    )

    assert usage is None


def test_concurrent_reservations_cannot_exceed_daily_quota(
    repository,
    quota_identity,
):
    def attempt_reservation():
        try:
            reserve(
                repository,
                quota_identity,
                tokens=7,
                limit=10,
            )
            return "reserved"
        except QuotaExceededError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: attempt_reservation(),
                range(2),
            )
        )

    assert results.count("reserved") == 1
    assert results.count("rejected") == 1

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["reserved_tokens"] == 7
    assert usage["used_tokens"] == 0


def test_concurrent_duplicate_request_id_is_idempotent(
    repository,
    quota_identity,
):
    request_id = str(uuid4())

    def attempt_reservation():
        return repository.reserve_tokens(
            user_id=quota_identity["user_id"],
            estimated_tokens=30,
            daily_limit_tokens=100,
            tenant_id=quota_identity["tenant_id"],
            request_id=request_id,
            usage_date=quota_identity["usage_date"],
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: attempt_reservation(),
                range(2),
            )
        )

    assert all(result["status"] == "reserved" for result in results)
    assert sorted(result["idempotent"] for result in results) == [
        False,
        True,
    ]

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage["reserved_tokens"] == 30


def test_failed_first_reservation_rolls_back_daily_usage(
    repository,
    quota_identity,
):
    with pytest.raises(QuotaExceededError):
        reserve(
            repository,
            quota_identity,
            tokens=150,
            limit=100,
        )

    usage = repository.get_daily_usage(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
        usage_date=quota_identity["usage_date"],
    )

    assert usage is None



def test_settlement_records_interaction_and_latency(
    repository,
    quota_identity,
):
    conversation_id = ConversationRepository().create_conversation(
        user_id=quota_identity["user_id"],
        tenant_id=quota_identity["tenant_id"],
    )
    quota_identity["conversation_id"] = conversation_id

    interaction_id = InteractionRepository().create_interaction(
        conversation_id=conversation_id,
        tenant_id=quota_identity["tenant_id"],
    )

    reservation = reserve(repository, quota_identity, tokens=50)

    result = repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=20,
        output_tokens=15,
        model="test-model",
        estimated_cost_usd=Decimal("0.00050000"),
        tenant_id=quota_identity["tenant_id"],
        conversation_id=conversation_id,
        interaction_id=interaction_id,
        latency_ms=123,
    )

    assert result["status"] == "settled"

    with get_connection(quota_identity["tenant_id"]) as connection:
        record = connection.execute(
            """
            SELECT conversation_id, interaction_id, latency_ms
            FROM model_usage_records
            WHERE tenant_id = %s AND request_id = %s
            """,
            (quota_identity["tenant_id"], reservation["request_id"]),
        ).fetchone()

    assert str(record[0]) == conversation_id
    assert str(record[1]) == interaction_id
    assert float(record[2]) == pytest.approx(123.0)


def test_settlement_rejects_invalid_interaction_uuid(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=30)

    with pytest.raises(ValueError):
        repository.settle_tokens(
            request_id=reservation["request_id"],
            input_tokens=10,
            output_tokens=5,
            model="test-model",
            estimated_cost_usd=Decimal("0.00010000"),
            tenant_id=quota_identity["tenant_id"],
            interaction_id="not-a-valid-uuid",
        )


def test_settlement_rejects_negative_latency(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=30)

    with pytest.raises(ValueError, match="Latency"):
        repository.settle_tokens(
            request_id=reservation["request_id"],
            input_tokens=10,
            output_tokens=5,
            model="test-model",
            estimated_cost_usd=Decimal("0.00010000"),
            tenant_id=quota_identity["tenant_id"],
            latency_ms=-1,
        )


def test_settlement_supports_missing_interaction_id(
    repository,
    quota_identity,
):
    reservation = reserve(repository, quota_identity, tokens=30)

    result = repository.settle_tokens(
        request_id=reservation["request_id"],
        input_tokens=10,
        output_tokens=5,
        model="test-model",
        estimated_cost_usd=Decimal("0.00010000"),
        tenant_id=quota_identity["tenant_id"],
    )

    assert result["status"] == "settled"

    with get_connection(quota_identity["tenant_id"]) as connection:
        record = connection.execute(
            """
            SELECT conversation_id, interaction_id
            FROM model_usage_records
            WHERE tenant_id = %s AND request_id = %s
            """,
            (quota_identity["tenant_id"], reservation["request_id"]),
        ).fetchone()

    assert record == (None, None)


def test_settlement_rejects_interaction_from_another_tenant(
    repository,
    quota_identity,
):
    other_tenant_id = f"quota-other-{uuid4()}"

    other_conversation_id = ConversationRepository().create_conversation(
        user_id="other-tenant-test-user",
        tenant_id=other_tenant_id,
    )

    try:
        other_interaction_id = InteractionRepository().create_interaction(
            conversation_id=other_conversation_id,
            tenant_id=other_tenant_id,
        )

        reservation = reserve(repository, quota_identity, tokens=30)

        with pytest.raises(ForeignKeyViolation):
            repository.settle_tokens(
                request_id=reservation["request_id"],
                input_tokens=10,
                output_tokens=5,
                model="test-model",
                estimated_cost_usd=Decimal("0.00010000"),
                tenant_id=quota_identity["tenant_id"],
                interaction_id=other_interaction_id,
            )
    finally:
        with get_admin_connection() as connection:
            connection.execute(
                """
                DELETE FROM conversations
                WHERE tenant_id = %s AND id = %s
                """,
                (other_tenant_id, other_conversation_id),
            )

