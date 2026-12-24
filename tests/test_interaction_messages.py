from uuid import uuid4

import pytest
from psycopg.errors import ForeignKeyViolation

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.db.conversation_repository import ConversationRepository
from hamilton_assistant.db.interaction_repository import InteractionRepository

pytestmark = pytest.mark.integration


@pytest.fixture
def context():
    tenant_id = f"message-test-{uuid4()}"
    user_id = f"message-user-{uuid4()}"

    conversations = ConversationRepository()
    interactions = InteractionRepository()

    conversation_id = conversations.create_conversation(
        user_id=user_id,
        tenant_id=tenant_id,
    )
    interaction_id = interactions.create_interaction(
        conversation_id,
        tenant_id,
    )

    yield {
        "tenant_id": tenant_id,
        "conversation_id": conversation_id,
        "interaction_id": interaction_id,
        "conversations": conversations,
    }

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE tenant_id = %s AND id = %s
            """,
            (tenant_id, conversation_id),
        )


def test_save_turn_links_both_messages_to_interaction(context):
    c = context

    user_id, assistant_id = c["conversations"].save_turn(
        c["conversation_id"],
        "When is garbage collection?",
        "Check the collection schedule.",
        tenant_id=c["tenant_id"],
        interaction_id=c["interaction_id"],
    )

    with get_admin_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, interaction_id, role
            FROM messages
            WHERE tenant_id = %s AND conversation_id = %s
            ORDER BY id
            """,
            (c["tenant_id"], c["conversation_id"]),
        ).fetchall()

    assert rows == [
        (user_id, __import__("uuid").UUID(c["interaction_id"]), "user"),
        (assistant_id, __import__("uuid").UUID(c["interaction_id"]), "assistant"),
    ]


def test_save_message_supports_interaction_id(context):
    c = context

    message_id = c["conversations"].save_message(
        c["conversation_id"],
        "user",
        "My question",
        tenant_id=c["tenant_id"],
        interaction_id=c["interaction_id"],
    )

    with get_admin_connection() as connection:
        row = connection.execute(
            """
            SELECT interaction_id
            FROM messages
            WHERE tenant_id = %s AND id = %s
            """,
            (c["tenant_id"], message_id),
        ).fetchone()

    assert str(row[0]) == c["interaction_id"]


def test_save_streamed_turn_links_both_messages(context):
    c = context

    user_id, assistant_id = c["conversations"].save_streamed_turn(
        c["conversation_id"],
        "My question",
        "Partial answer",
        tenant_id=c["tenant_id"],
        interaction_id=c["interaction_id"],
    )

    history = c["conversations"].get_history(
        c["conversation_id"],
        tenant_id=c["tenant_id"],
    )

    assert len(history) == 1
    assert history[0]["id"] == user_id

    with get_admin_connection() as connection:
        row = connection.execute(
            """
            SELECT interaction_id, complete
            FROM messages
            WHERE tenant_id = %s AND id = %s
            """,
            (c["tenant_id"], assistant_id),
        ).fetchone()

    assert str(row[0]) == c["interaction_id"]
    assert row[1] is False


def test_database_rejects_interaction_from_another_conversation(context):
    c = context
    other_conversation = c["conversations"].create_conversation(
        user_id=f"other-user-{uuid4()}",
        tenant_id=c["tenant_id"],
    )

    try:
        with pytest.raises(ForeignKeyViolation):
            c["conversations"].save_message(
                other_conversation,
                "user",
                "Invalid association",
                tenant_id=c["tenant_id"],
                interaction_id=c["interaction_id"],
            )
    finally:
        with get_admin_connection() as connection:
            connection.execute(
                """
                DELETE FROM conversations
                WHERE tenant_id = %s AND id = %s
                """,
                (c["tenant_id"], other_conversation),
            )


def test_invalid_interaction_uuid_is_rejected(context):
    c = context

    with pytest.raises(ValueError, match="Invalid interaction ID"):
        c["conversations"].save_message(
            c["conversation_id"],
            "user",
            "Test",
            tenant_id=c["tenant_id"],
            interaction_id="not-a-uuid",
        )
