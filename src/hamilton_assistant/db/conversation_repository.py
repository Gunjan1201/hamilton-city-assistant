from uuid import UUID, uuid4

from hamilton_assistant.db.connection import get_connection


class ConversationRepository:
    """Persists and retrieves conversations and their messages."""

    def create_conversation(
        self,
        user_id: str = "anonymous",
        tenant_id: str = "hamilton-city",
    ) -> str:
        """Create a conversation and return its UUID."""

        conversation_id = uuid4()

        with get_connection(tenant_id) as connection:
            connection.execute(
                """
                INSERT INTO conversations (
                    id,
                    tenant_id,
                    user_id
                )
                VALUES (%s, %s, %s)
                """,
                (conversation_id, tenant_id, user_id),
            )

        return str(conversation_id)

    def conversation_exists(
        self,
        conversation_id: str,
        tenant_id: str = "hamilton-city",
    ) -> bool:
        """Check whether a conversation exists for the tenant."""

        try:
            parsed_id = UUID(conversation_id)
        except ValueError:
            raise ValueError("Invalid conversation ID.") from None

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM conversations
                WHERE tenant_id = %s
                  AND id = %s
                """,
                (tenant_id, parsed_id),
            ).fetchone()

        return row is not None

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        complete: bool = True,
        tenant_id: str = "hamilton-city",
    ) -> int:
        """Save one message and return its database ID."""

        if role not in {"user", "assistant"}:
            raise ValueError("Role must be 'user' or 'assistant'.")

        if not content:
            raise ValueError("Message content cannot be empty.")

        try:
            parsed_id = UUID(conversation_id)
        except ValueError:
            raise ValueError("Invalid conversation ID.") from None

        with get_connection(tenant_id) as connection:
            row = connection.execute(
                """
                INSERT INTO messages (
                    tenant_id,
                    conversation_id,
                    role,
                    content,
                    complete
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    tenant_id,
                    parsed_id,
                    role,
                    content,
                    complete,
                ),
            ).fetchone()

        return row[0]

    def save_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        tenant_id: str = "hamilton-city",
    ) -> tuple[int, int]:
        """Save a complete user-assistant turn in one transaction."""

        if not user_message or not assistant_message:
            raise ValueError("Both messages must contain content.")

        try:
            parsed_id = UUID(conversation_id)
        except ValueError:
            raise ValueError("Invalid conversation ID.") from None

        with get_connection(tenant_id) as connection:
            rows = connection.execute(
                """
                INSERT INTO messages (
                    tenant_id,
                    conversation_id,
                    role,
                    content,
                    complete
                )
                VALUES
                    (%s, %s, 'user', %s, TRUE),
                    (%s, %s, 'assistant', %s, TRUE)
                RETURNING id
                """,
                (
                    tenant_id,
                    parsed_id,
                    user_message,
                    tenant_id,
                    parsed_id,
                    assistant_message,
                ),
            ).fetchall()

        return rows[0][0], rows[1][0]

    def save_streamed_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        tenant_id: str = "hamilton-city",
    ) -> tuple[int, int]:
        """Save a user message and an incomplete assistant response."""

        if not user_message:
            raise ValueError("User message cannot be empty.")

        try:
            parsed_id = UUID(conversation_id)
        except ValueError:
            raise ValueError("Invalid conversation ID.") from None

        with get_connection(tenant_id) as connection:
            rows = connection.execute(
                """
                INSERT INTO messages (
                    tenant_id,
                    conversation_id,
                    role,
                    content,
                    complete
                )
                VALUES
                    (%s, %s, 'user', %s, TRUE),
                    (%s, %s, 'assistant', %s, FALSE)
                RETURNING id
                """,
                (
                    tenant_id,
                    parsed_id,
                    user_message,
                    tenant_id,
                    parsed_id,
                    assistant_message,
                ),
            ).fetchall()

        return rows[0][0], rows[1][0]

    def get_history(
        self,
        conversation_id: str,
        tenant_id: str = "hamilton-city",
    ) -> list[dict]:
        """Retrieve complete conversation history in chronological order."""

        try:
            parsed_id = UUID(conversation_id)
        except ValueError:
            raise ValueError("Invalid conversation ID.") from None

        with get_connection(tenant_id) as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    role,
                    content,
                    complete,
                    created_at
                FROM messages
                WHERE tenant_id = %s
                  AND conversation_id = %s
                  AND complete = TRUE
                ORDER BY id
                """,
                (tenant_id, parsed_id),
            ).fetchall()

        return [
            {
                "id": row[0],
                "role": row[1],
                "content": row[2],
                "complete": row[3],
                "created_at": row[4],
            }
            for row in rows
        ]
