from uuid import UUID

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)


@pytest.fixture
def repository():
    return ConversationRepository()


@pytest.fixture
def conversation(repository):
    conversation_id = repository.create_conversation(
        user_id="repository-test-user",
        tenant_id="repository-test-tenant",
    )

    yield conversation_id

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = %s
              AND tenant_id = %s
            """,
            (UUID(conversation_id), "repository-test-tenant"),
        )


def test_create_conversation_returns_uuid(repository):
    conversation_id = repository.create_conversation(
        user_id="test-user",
        tenant_id="test-tenant",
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
                (UUID(conversation_id), "test-tenant"),
            )


def test_save_message(repository, conversation):
    message_id = repository.save_message(
        conversation_id=conversation,
        role="user",
        content="When is garbage collection?",
        tenant_id="repository-test-tenant",
    )

    assert isinstance(message_id, int)
    assert message_id > 0


def test_save_turn_persists_both_messages(repository, conversation):
    user_id, assistant_id = repository.save_turn(
        conversation_id=conversation,
        user_message="When is garbage collection?",
        assistant_message="Please check the official collection schedule.",
        tenant_id="repository-test-tenant",
    )

    assert user_id > 0
    assert assistant_id > user_id

    history = repository.get_history(
        conversation,
        tenant_id="repository-test-tenant",
    )

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_history_is_returned_in_chronological_order(
    repository,
    conversation,
):
    repository.save_message(
        conversation,
        "user",
        "First question",
        tenant_id="repository-test-tenant",
    )

    repository.save_message(
        conversation,
        "assistant",
        "First answer",
        tenant_id="repository-test-tenant",
    )

    repository.save_message(
        conversation,
        "user",
        "Second question",
        tenant_id="repository-test-tenant",
    )

    history = repository.get_history(
        conversation,
        tenant_id="repository-test-tenant",
    )

    assert [message["content"] for message in history] == [
        "First question",
        "First answer",
        "Second question",
    ]


def test_incomplete_messages_are_excluded_from_history(
    repository,
    conversation,
):
    repository.save_message(
        conversation,
        "user",
        "Test question",
        tenant_id="repository-test-tenant",
    )

    repository.save_message(
        conversation,
        "assistant",
        "Partial response",
        complete=False,
        tenant_id="repository-test-tenant",
    )

    history = repository.get_history(
        conversation,
        tenant_id="repository-test-tenant",
    )

    assert len(history) == 1
    assert history[0]["content"] == "Test question"


def test_invalid_role_is_rejected(repository, conversation):
    with pytest.raises(ValueError, match="Role"):
        repository.save_message(
            conversation,
            "system",
            "This should not be saved",
            tenant_id="repository-test-tenant",
        )


def test_invalid_conversation_id_is_rejected(repository):
    with pytest.raises(ValueError, match="Invalid conversation ID"):
        repository.get_history("not-a-uuid")


def test_empty_turn_is_rejected(repository, conversation):
    with pytest.raises(ValueError, match="Both messages"):
        repository.save_turn(
            conversation,
            "A question",
            "",
            tenant_id="repository-test-tenant",
        )
