
import uuid

import psycopg
import pytest

from hamilton_assistant.db.connection import (
    build_database_conninfo,
    get_admin_connection,
    get_connection,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def tenant_identity():
    return {
        "tenant_a": f"tenant-a-{uuid.uuid4()}",
        "tenant_b": f"tenant-b-{uuid.uuid4()}",
        "user_id": f"test-user-{uuid.uuid4()}",
    }


@pytest.fixture
def tenant_a_conversation(tenant_identity):
    """Create a conversation and message belonging to tenant A."""

    tenant_a = tenant_identity["tenant_a"]
    conversation_id = uuid.uuid4()

    with get_connection(tenant_a) as connection:
        connection.execute(
            """
            INSERT INTO conversations (id, tenant_id, user_id)
            VALUES (%s, %s, %s)
            """,
            (
                conversation_id,
                tenant_a,
                tenant_identity["user_id"],
            ),
        )

        connection.execute(
            """
            INSERT INTO messages (tenant_id, conversation_id, role, content)
            VALUES (%s, %s, %s, %s)
            """,
            (
                tenant_a,
                conversation_id,
                "user",
                "Tenant A private message",
            ),
        )

    yield conversation_id

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = %s
              AND tenant_id = %s
            """,
            (conversation_id, tenant_a),
        )


def test_tenant_cannot_read_another_tenants_conversation(
    tenant_a_conversation,
    tenant_identity,
):
    """Tenant B must not see tenant A's conversation or messages."""

    with get_connection(tenant_identity["tenant_b"]) as connection:
        conversation = connection.execute(
            "SELECT id FROM conversations WHERE id = %s",
            (tenant_a_conversation,),
        ).fetchone()

        messages = connection.execute(
            "SELECT content FROM messages WHERE conversation_id = %s",
            (tenant_a_conversation,),
        ).fetchall()

    assert conversation is None
    assert messages == []


def test_tenant_cannot_insert_conversation_for_another_tenant(
    tenant_identity,
):
    """RLS must reject a row assigned to a different tenant."""

    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege),
        get_connection(tenant_identity["tenant_b"]) as connection,
    ):
        connection.execute(
            """
            INSERT INTO conversations (id, tenant_id, user_id)
            VALUES (%s, %s, %s)
            """,
            (
                uuid.uuid4(),
                tenant_identity["tenant_a"],
                tenant_identity["user_id"],
            ),
        )


def test_tenant_cannot_insert_message_for_another_tenant(
    tenant_a_conversation,
    tenant_identity,
):
    """RLS must reject a message assigned to another tenant."""

    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege),
        get_connection(tenant_identity["tenant_b"]) as connection,
    ):
        connection.execute(
            """
            INSERT INTO messages (tenant_id, conversation_id, role, content)
            VALUES (%s, %s, %s, %s)
            """,
            (
                tenant_identity["tenant_a"],
                tenant_a_conversation,
                "user",
                "Unauthorized message",
            ),
        )


def test_missing_tenant_context_cannot_read_data():
    """An unscoped runtime connection must not see tenant data."""

    with psycopg.connect(build_database_conninfo()) as connection:
        conversation_count = connection.execute(
            "SELECT COUNT(*) FROM conversations"
        ).fetchone()[0]

        message_count = connection.execute(
            "SELECT COUNT(*) FROM messages"
        ).fetchone()[0]

    assert conversation_count == 0
    assert message_count == 0
