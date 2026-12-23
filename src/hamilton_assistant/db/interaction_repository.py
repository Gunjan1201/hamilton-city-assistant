from typing import ClassVar
from uuid import UUID, uuid4

from hamilton_assistant.db.connection import get_connection


class InteractionRepository:
    """Creates and tracks individual resident-assistant interactions."""

    TERMINAL_STATUSES: ClassVar[set[str]] = {"completed", "failed", "interrupted"}

    @staticmethod
    def _parse_uuid(value: str, label: str) -> UUID:
        try:
            return UUID(str(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Invalid {label} ID.") from None

    def create_interaction(
        self,
        conversation_id: str,
        tenant_id: str = "hamilton-city",
    ) -> str:
        """Create a pending interaction with a sequential conversation number."""

        parsed_conversation_id = self._parse_uuid(
            conversation_id, "conversation"
        )

        with get_connection(tenant_id) as connection:
            conversation = connection.execute(
                """
                SELECT id
                FROM conversations
                WHERE tenant_id = %s
                  AND id = %s
                FOR UPDATE
                """,
                (tenant_id, parsed_conversation_id),
            ).fetchone()

            if conversation is None:
                raise ValueError("Conversation does not exist for this tenant.")

            row = connection.execute(
                """
                SELECT COALESCE(MAX(interaction_number), 0) + 1
                FROM interactions
                WHERE tenant_id = %s
                  AND conversation_id = %s
                """,
                (tenant_id, parsed_conversation_id),
            ).fetchone()

            interaction_number = row[0]
            interaction_id = uuid4()

            connection.execute(
                """
                INSERT INTO interactions (
                    id,
                    tenant_id,
                    conversation_id,
                    interaction_number,
                    status
                )
                VALUES (%s, %s, %s, %s, 'pending')
                """,
                (
                    interaction_id,
                    tenant_id,
                    parsed_conversation_id,
                    interaction_number,
                ),
            )

        return str(interaction_id)

    def mark_streaming(
        self,
        interaction_id: str,
        tenant_id: str = "hamilton-city",
    ) -> bool:
        """Move a pending interaction into streaming state."""

        parsed_id = self._parse_uuid(interaction_id, "interaction")

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                UPDATE interactions
                SET status = 'streaming'
                WHERE tenant_id = %s
                  AND id = %s
                  AND status = 'pending'
                RETURNING id
                """,
                (tenant_id, parsed_id),
            ).fetchone()

        return row is not None

    def finalize_interaction(
        self,
        interaction_id: str,
        status: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tenant_id: str = "hamilton-city",
    ) -> bool:
        """Finalize an interaction and update conversation token totals once."""

        parsed_id = self._parse_uuid(interaction_id, "interaction")

        if status not in self.TERMINAL_STATUSES:
            raise ValueError(
                "Final status must be completed, failed, or interrupted."
            )

        if (
            isinstance(input_tokens, bool)
            or isinstance(output_tokens, bool)
            or not isinstance(input_tokens, int)
            or not isinstance(output_tokens, int)
            or input_tokens < 0
            or output_tokens < 0
        ):
            raise ValueError("Token counts must be non-negative integers.")

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                UPDATE interactions
                SET status = %s,
                    input_tokens = %s,
                    output_tokens = %s,
                    completed_at = NOW()
                WHERE tenant_id = %s
                  AND id = %s
                  AND status IN ('pending', 'streaming')
                RETURNING conversation_id
                """,
                (
                    status,
                    input_tokens,
                    output_tokens,
                    tenant_id,
                    parsed_id,
                ),
            ).fetchone()

            if row is None:
                return False

            conversation_id = row[0]

            updated = connection.execute(
                """
                UPDATE conversations
                SET total_input_tokens = total_input_tokens + %s,
                    total_output_tokens = total_output_tokens + %s
                WHERE tenant_id = %s
                  AND id = %s
                """,
                (
                    input_tokens,
                    output_tokens,
                    tenant_id,
                    conversation_id,
                ),
            )

            if updated.rowcount != 1:
                raise RuntimeError(
                    "Conversation token totals could not be updated."
                )

        return True

    def get_interaction(
        self,
        interaction_id: str,
        tenant_id: str = "hamilton-city",
    ) -> dict | None:
        """Retrieve an interaction within the specified tenant."""

        parsed_id = self._parse_uuid(interaction_id, "interaction")

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                SELECT
                    id,
                    conversation_id,
                    interaction_number,
                    status,
                    input_tokens,
                    output_tokens,
                    total_tokens,
                    created_at,
                    completed_at
                FROM interactions
                WHERE tenant_id = %s
                  AND id = %s
                """,
                (tenant_id, parsed_id),
            ).fetchone()

        if row is None:
            return None

        return {
            "id": str(row[0]),
            "conversation_id": str(row[1]),
            "interaction_number": row[2],
            "status": row[3],
            "input_tokens": row[4],
            "output_tokens": row[5],
            "total_tokens": row[6],
            "created_at": row[7],
            "completed_at": row[8],
        }



