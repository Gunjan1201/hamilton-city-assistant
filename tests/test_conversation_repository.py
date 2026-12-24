from uuid import UUID, uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def repository():
    return ConversationRepository()


@pytest.fixture
def identity():
    return {
        "tenant_id": f"repository-test-{uuid4()}",
        "user_id": f"repository-user-{uuid4()}",
    }


@pytest.fixture
def conversation(repository, identity):
    conversation_id = repository.create_conversation(
        user_id=identity["user_id"],
        tenant_id=identity["tenant_id"],
    )

    yield conversation_id

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = %s
              AND tenant_id = %s
            """,
            (UUID(conversation_id), identity["tenant_id"]),
        )


def test_create_conversation_returns_uuid(repository, identity):
    conversation_id = repository.create_conversation(
        user_id=identity["user_id"],
        tenant_id=identity["tenant_id"],
    )

    try:
        assert UUID(conversation_id)
    finally:
        with get_admin_connection() as connection:
            connection.execute(
                """
                DELETE FROM conversations
                WHERE id = %s
                  AND tenant_id = %s
                """,
                (UUID(conversation_id), identity["tenant_id"]),
            )


def test_save_message(repository, conversation, identity):
    message_id = repository.save_message(
        conversation_id=conversation,
        role="user",
        content="When is garbage collection?",
        tenant_id=identity["tenant_id"],
    )

    assert isinstance(message_id, int)
    assert message_id > 0


def test_save_turn_persists_both_messages(repository, conversation, identity):
    user_id, assistant_id = repository.save_turn(
        conversation_id=conversation,
        user_message="When is garbage collection?",
        assistant_message="Please check the official collection schedule.",
        tenant_id=identity["tenant_id"],
    )

    assert user_id > 0
    assert assistant_id > user_id

    history = repository.get_history(
        conversation,
        tenant_id=identity["tenant_id"],
    )

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_history_is_returned_in_chronological_order(
    repository,
    conversation,
    identity,
):
    repository.save_message(
        conversation,
        "user",
        "First question",
        tenant_id=identity["tenant_id"],
    )

    repository.save_message(
        conversation,
        "assistant",
        "First answer",
        tenant_id=identity["tenant_id"],
    )

    repository.save_message(
        conversation,
        "user",
        "Second question",
        tenant_id=identity["tenant_id"],
    )

    history = repository.get_history(
        conversation,
        tenant_id=identity["tenant_id"],
    )

    assert [message["content"] for message in history] == [
        "First question",
        "First answer",
        "Second question",
    ]


def test_incomplete_messages_are_excluded_from_history(
    repository,
    conversation,
    identity,
):
    repository.save_message(
        conversation,
        "user",
        "Test question",
        tenant_id=identity["tenant_id"],
    )

    repository.save_message(
        conversation,
        "assistant",
        "Partial response",
        complete=False,
        tenant_id=identity["tenant_id"],
    )

    history = repository.get_history(
        conversation,
        tenant_id=identity["tenant_id"],
    )

    assert len(history) == 1
    assert history[0]["content"] == "Test question"


def test_invalid_role_is_rejected(repository, conversation, identity):
    with pytest.raises(ValueError, match="Role"):
        repository.save_message(
            conversation,
            "system",
            "This should not be saved",
            tenant_id=identity["tenant_id"],
        )


def test_invalid_conversation_id_is_rejected(repository):
    with pytest.raises(ValueError, match="Invalid conversation ID"):
        repository.get_history("not-a-uuid")


def test_empty_turn_is_rejected(repository, conversation, identity):
    with pytest.raises(ValueError, match="Both messages"):
        repository.save_turn(
            conversation,
            "A question",
            "",
            tenant_id=identity["tenant_id"],
        )
