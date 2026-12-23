from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from hamilton_assistant.db.connection import get_connection


class QuotaExceededError(Exception):
    """Raised when a user has insufficient daily token quota."""


class QuotaRepository:
    """Manages daily token reservations and model usage in PostgreSQL."""

    def reserve_tokens(
        self,
        user_id: str,
        estimated_tokens: int,
        daily_limit_tokens: int,
        tenant_id: str = "hamilton-city",
        request_id: str | None = None,
        usage_date: date | None = None,
    ) -> dict:
        """Atomically reserve tokens against a user's daily quota."""

        if not user_id or not user_id.strip():
            raise ValueError("User ID cannot be empty.")

        if estimated_tokens <= 0:
            raise ValueError("Estimated tokens must be greater than zero.")

        if daily_limit_tokens <= 0:
            raise ValueError("Daily token limit must be greater than zero.")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        try:
            parsed_request_id = UUID(request_id) if request_id else uuid4()
        except ValueError:
            raise ValueError("Invalid request ID.") from None

        reservation_date = usage_date or datetime.now(UTC).date()

        with get_connection(tenant_id) as connection:
            # Serialize concurrent attempts using the same request ID.
            connection.execute(
                """
                SELECT pg_advisory_xact_lock(
                    hashtextextended(%s, 0)
                )
                """,
                (f"{tenant_id}:{parsed_request_id}",),
            )

            existing = connection.execute(
                """
                SELECT user_id, usage_date, reserved_tokens, status
                FROM token_reservations
                WHERE tenant_id = %s
                  AND request_id = %s
                FOR UPDATE
                """,
                (tenant_id, parsed_request_id),
            ).fetchone()

            if existing is not None:
                if (
                    existing[0] == user_id
                    and existing[1] == reservation_date
                    and existing[2] == estimated_tokens
                    and existing[3] == "reserved"
                ):
                    return {
                        "request_id": str(parsed_request_id),
                        "status": "reserved",
                        "reserved_tokens": existing[2],
                        "idempotent": True,
                    }

                raise ValueError(
                    "Request ID has already been used for another reservation."
                )

            connection.execute(
                """
                INSERT INTO daily_token_usage (
                    tenant_id,
                    user_id,
                    usage_date,
                    daily_limit_tokens
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (tenant_id, user_id, usage_date)
                DO NOTHING
                """,
                (
                    tenant_id,
                    user_id,
                    reservation_date,
                    daily_limit_tokens,
                ),
            )

            usage = connection.execute(
                """
                SELECT daily_limit_tokens, used_tokens, reserved_tokens
                FROM daily_token_usage
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                FOR UPDATE
                """,
                (tenant_id, user_id, reservation_date),
            ).fetchone()

            stored_limit, used_tokens, reserved_tokens = usage

            # Allow increases while preserving existing usage and reservations.
            if daily_limit_tokens < stored_limit:
                raise ValueError(
                    "Daily token limit cannot be decreased during an active usage day."
                )

            if daily_limit_tokens > stored_limit:
                connection.execute(
                    """
                    UPDATE daily_token_usage
                    SET daily_limit_tokens = %s,
                        updated_at = NOW()
                    WHERE tenant_id = %s
                      AND user_id = %s
                      AND usage_date = %s
                    """,
                    (
                        daily_limit_tokens,
                        tenant_id,
                        user_id,
                        reservation_date,
                    ),
                )

                stored_limit = daily_limit_tokens

            if used_tokens + reserved_tokens + estimated_tokens > stored_limit:
                raise QuotaExceededError("Daily token quota exceeded.")

            connection.execute(
                """
                UPDATE daily_token_usage
                SET reserved_tokens = reserved_tokens + %s,
                    updated_at = NOW()
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                """,
                (
                    estimated_tokens,
                    tenant_id,
                    user_id,
                    reservation_date,
                ),
            )

            connection.execute(
                """
                INSERT INTO token_reservations (
                    tenant_id,
                    request_id,
                    user_id,
                    usage_date,
                    reserved_tokens
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    tenant_id,
                    parsed_request_id,
                    user_id,
                    reservation_date,
                    estimated_tokens,
                ),
            )

            return {
                "request_id": str(parsed_request_id),
                "status": "reserved",
                "reserved_tokens": estimated_tokens,
                "used_tokens": used_tokens,
                "previously_reserved_tokens": reserved_tokens,
                "remaining_tokens": (
                    stored_limit - used_tokens - reserved_tokens - estimated_tokens
                ),
                "idempotent": False,
            }

    def settle_tokens(
        self,
        request_id: str,
        input_tokens: int,
        output_tokens: int,
        model: str,
        estimated_cost_usd: Decimal | float | None,
        tenant_id: str = "hamilton-city",
        conversation_id: str | None = None,
        status: str = "success",
        interaction_id: str | None = None,
        latency_ms: float | None = None,
    ) -> dict:
        """Replace a reservation with actual usage and record model cost."""

        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")

        if not model or not model.strip():
            raise ValueError("Model cannot be empty.")

        if status not in {"success", "error", "interrupted"}:
            raise ValueError("Invalid usage status.")

        if latency_ms is not None:
            if isinstance(latency_ms, bool) or not isinstance(
                latency_ms, (int, float)
            ):
                raise ValueError("Latency must be a nonnegative number.")

            if latency_ms < 0:
                raise ValueError("Latency cannot be negative.")

        if estimated_cost_usd is not None:
            estimated_cost_usd = Decimal(str(estimated_cost_usd))

            if estimated_cost_usd < 0:
                raise ValueError("Estimated cost cannot be negative.")

        try:
            parsed_request_id = UUID(request_id)
            parsed_conversation_id = UUID(conversation_id) if conversation_id else None
            parsed_interaction_id = UUID(interaction_id) if interaction_id else None
        except ValueError:
            raise ValueError("Invalid request or conversation ID.") from None

        actual_tokens = input_tokens + output_tokens

        with get_connection(tenant_id) as connection:
            reservation = connection.execute(
                """
                SELECT user_id, usage_date, reserved_tokens, status
                FROM token_reservations
                WHERE tenant_id = %s
                  AND request_id = %s
                FOR UPDATE
                """,
                (tenant_id, parsed_request_id),
            ).fetchone()

            if reservation is None:
                raise ValueError("Token reservation was not found.")

            user_id, reservation_date, reserved_tokens, reservation_status = reservation

            if reservation_status == "settled":
                existing = connection.execute(
                    """
                    SELECT actual_tokens
                    FROM token_reservations
                    WHERE tenant_id = %s
                      AND request_id = %s
                    """,
                    (tenant_id, parsed_request_id),
                ).fetchone()

                return {
                    "request_id": request_id,
                    "status": "settled",
                    "actual_tokens": existing[0],
                    "idempotent": True,
                }

            if reservation_status != "reserved":
                raise ValueError("Reservation is no longer active.")

            connection.execute(
                """
                SELECT 1
                FROM daily_token_usage
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                FOR UPDATE
                """,
                (tenant_id, user_id, reservation_date),
            )

            connection.execute(
                """
                UPDATE daily_token_usage
                SET reserved_tokens = reserved_tokens - %s,
                    used_tokens = used_tokens + %s,
                    updated_at = NOW()
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                """,
                (
                    reserved_tokens,
                    actual_tokens,
                    tenant_id,
                    user_id,
                    reservation_date,
                ),
            )

            connection.execute(
                """
                UPDATE token_reservations
                SET actual_tokens = %s,
                    status = 'settled',
                    completed_at = NOW()
                WHERE tenant_id = %s
                  AND request_id = %s
                """,
                (
                    actual_tokens,
                    tenant_id,
                    parsed_request_id,
                ),
            )

            connection.execute(
                """
                INSERT INTO model_usage_records (
                    tenant_id,
                    request_id,
                    user_id,
                    conversation_id,
                    interaction_id,
                    model,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    latency_ms,
                    status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    tenant_id,
                    parsed_request_id,
                    user_id,
                    parsed_conversation_id,
                    parsed_interaction_id,
                    model,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    latency_ms,
                    status,
                ),
            )

        return {
            "request_id": request_id,
            "status": "settled",
            "actual_tokens": actual_tokens,
            "idempotent": False,
        }

    def release_tokens(
        self,
        request_id: str,
        tenant_id: str = "hamilton-city",
    ) -> dict:
        """Release an active reservation without recording model usage."""

        try:
            parsed_request_id = UUID(request_id)
        except ValueError:
            raise ValueError("Invalid request ID.") from None

        with get_connection(tenant_id) as connection:
            reservation = connection.execute(
                """
                SELECT user_id, usage_date, reserved_tokens, status
                FROM token_reservations
                WHERE tenant_id = %s
                  AND request_id = %s
                FOR UPDATE
                """,
                (tenant_id, parsed_request_id),
            ).fetchone()

            if reservation is None:
                raise ValueError("Token reservation was not found.")

            user_id, reservation_date, reserved_tokens, status = reservation

            if status == "released":
                return {
                    "request_id": request_id,
                    "status": "released",
                    "idempotent": True,
                }

            if status != "reserved":
                raise ValueError("Only active reservations can be released.")

            connection.execute(
                """
                UPDATE daily_token_usage
                SET reserved_tokens = reserved_tokens - %s,
                    updated_at = NOW()
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                """,
                (
                    reserved_tokens,
                    tenant_id,
                    user_id,
                    reservation_date,
                ),
            )

            connection.execute(
                """
                UPDATE token_reservations
                SET status = 'released',
                    completed_at = NOW()
                WHERE tenant_id = %s
                  AND request_id = %s
                """,
                (tenant_id, parsed_request_id),
            )

        return {
            "request_id": request_id,
            "status": "released",
            "released_tokens": reserved_tokens,
            "idempotent": False,
        }

    def get_daily_usage(
        self,
        user_id: str,
        tenant_id: str = "hamilton-city",
        usage_date: date | None = None,
    ) -> dict | None:
        """Retrieve a user's daily token usage and remaining quota."""

        if not user_id or not user_id.strip():
            raise ValueError("User ID cannot be empty.")

        selected_date = usage_date or datetime.now(UTC).date()

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                SELECT
                    daily_limit_tokens,
                    used_tokens,
                    reserved_tokens,
                    updated_at
                FROM daily_token_usage
                WHERE tenant_id = %s
                  AND user_id = %s
                  AND usage_date = %s
                """,
                (tenant_id, user_id, selected_date),
            ).fetchone()

        if row is None:
            return None

        daily_limit, used, reserved, updated_at = row

        return {
            "user_id": user_id,
            "usage_date": selected_date,
            "daily_limit_tokens": daily_limit,
            "used_tokens": used,
            "reserved_tokens": reserved,
            "remaining_tokens": max(0, daily_limit - used - reserved),
            "updated_at": updated_at,
        }
