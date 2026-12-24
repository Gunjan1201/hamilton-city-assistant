from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)
from hamilton_assistant.db.interaction_repository import (
    InteractionRepository,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def identity():
    return {
        "tenant_id": f"interaction-test-{uuid4()}",
        "user_id": f"interaction-user-{uuid4()}",
    }


@pytest.fixture
def repositories():
    return ConversationRepository(), InteractionRepository()


@pytest.fixture
def interaction_context(identity, repositories):
    conversations, interactions = repositories
    tenant_id = identity["tenant_id"]

    conversation_id = conversations.create_conversation(
        user_id=identity["user_id"],
        tenant_id=tenant_id,
    )

    yield {
        "tenant_id": tenant_id,
        "conversation_id": conversation_id,
        "repository": interactions,
    }

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE tenant_id = %s
              AND id = %s
            """,
            (tenant_id, conversation_id),
        )


def test_create_interaction_starts_pending(interaction_context):
    context = interaction_context
    repository = context["repository"]

    interaction_id = repository.create_interaction(
        context["conversation_id"],
        tenant_id=context["tenant_id"],
    )

    result = repository.get_interaction(
        interaction_id,
        tenant_id=context["tenant_id"],
    )

    assert result is not None
    assert result["status"] == "pending"
    assert result["interaction_number"] == 1
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0


def test_interaction_numbers_increase_per_conversation(
    interaction_context,
):
    context = interaction_context
    repository = context["repository"]

    first = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )
    second = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert (
        repository.get_interaction(first, context["tenant_id"])["interaction_number"]
        == 1
    )

    assert (
        repository.get_interaction(second, context["tenant_id"])["interaction_number"]
        == 2
    )


def test_mark_streaming(interaction_context):
    context = interaction_context
    repository = context["repository"]

    interaction_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert repository.mark_streaming(interaction_id, context["tenant_id"]) is True

    assert (
        repository.get_interaction(interaction_id, context["tenant_id"])["status"]
        == "streaming"
    )

    assert repository.mark_streaming(interaction_id, context["tenant_id"]) is False


@pytest.mark.parametrize(
    "status",
    ["completed", "failed", "interrupted"],
)
def test_finalize_interaction_updates_tokens_once(
    interaction_context,
    status,
):
    context = interaction_context
    repository = context["repository"]

    interaction_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert (
        repository.finalize_interaction(
            interaction_id,
            status=status,
            input_tokens=120,
            output_tokens=30,
            tenant_id=context["tenant_id"],
        )
        is True
    )

    assert (
        repository.finalize_interaction(
            interaction_id,
            status=status,
            input_tokens=120,
            output_tokens=30,
            tenant_id=context["tenant_id"],
        )
        is False
    )

    result = repository.get_interaction(interaction_id, context["tenant_id"])

    assert result["status"] == status
    assert result["input_tokens"] == 120
    assert result["output_tokens"] == 30
    assert result["total_tokens"] == 150
    assert result["completed_at"] is not None

    with get_admin_connection() as connection:
        totals = connection.execute(
            """
            SELECT total_input_tokens, total_output_tokens, total_tokens
            FROM conversations
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], context["conversation_id"]),
        ).fetchone()

    assert totals == (120, 30, 150)


def test_invalid_conversation_id_is_rejected(repositories):
    _, repository = repositories

    with pytest.raises(ValueError, match="Invalid conversation ID"):
        repository.create_interaction("not-a-uuid")


def test_missing_conversation_is_rejected(interaction_context):
    context = interaction_context

    with pytest.raises(ValueError, match="Conversation does not exist"):
        context["repository"].create_interaction(
            str(uuid4()),
            tenant_id=context["tenant_id"],
        )


def test_invalid_final_status_is_rejected(interaction_context):
    context = interaction_context

    interaction_id = context["repository"].create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    with pytest.raises(ValueError, match="Final status"):
        context["repository"].finalize_interaction(
            interaction_id,
            status="streaming",
            tenant_id=context["tenant_id"],
        )


def test_negative_tokens_are_rejected(interaction_context):
    context = interaction_context

    interaction_id = context["repository"].create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    with pytest.raises(ValueError, match="non-negative"):
        context["repository"].finalize_interaction(
            interaction_id,
            status="completed",
            input_tokens=-1,
            tenant_id=context["tenant_id"],
        )


def test_other_tenant_cannot_read_interaction(interaction_context):
    context = interaction_context

    interaction_id = context["repository"].create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert (
        context["repository"].get_interaction(
            interaction_id,
            tenant_id=f"other-tenant-{uuid4()}",
        )
        is None
    )


def test_streaming_interaction_completes_with_token_totals(
    interaction_context,
):
    context = interaction_context
    repository = context["repository"]

    interaction_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    pending = repository.get_interaction(interaction_id, context["tenant_id"])
    assert pending["status"] == "pending"
    assert pending["completed_at"] is None

    assert repository.mark_streaming(interaction_id, context["tenant_id"]) is True

    streaming = repository.get_interaction(interaction_id, context["tenant_id"])
    assert streaming["status"] == "streaming"
    assert streaming["completed_at"] is None

    assert (
        repository.finalize_interaction(
            interaction_id,
            status="completed",
            input_tokens=250,
            output_tokens=75,
            tenant_id=context["tenant_id"],
        )
        is True
    )

    completed = repository.get_interaction(interaction_id, context["tenant_id"])
    assert completed["status"] == "completed"
    assert completed["input_tokens"] == 250
    assert completed["output_tokens"] == 75
    assert completed["total_tokens"] == 325
    assert completed["completed_at"] is not None


def test_conversation_token_totals_accumulate_across_interactions(
    interaction_context,
):
    context = interaction_context
    repository = context["repository"]

    first_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )
    second_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert (
        repository.finalize_interaction(
            first_id,
            status="completed",
            input_tokens=100,
            output_tokens=40,
            tenant_id=context["tenant_id"],
        )
        is True
    )

    assert (
        repository.finalize_interaction(
            second_id,
            status="interrupted",
            input_tokens=60,
            output_tokens=20,
            tenant_id=context["tenant_id"],
        )
        is True
    )

    with get_admin_connection() as connection:
        totals = connection.execute(
            """
            SELECT total_input_tokens, total_output_tokens, total_tokens
            FROM conversations
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], context["conversation_id"]),
        ).fetchone()

    assert totals == (160, 60, 220)


def test_terminal_interaction_cannot_return_to_streaming(
    interaction_context,
):
    context = interaction_context
    repository = context["repository"]

    interaction_id = repository.create_interaction(
        context["conversation_id"], context["tenant_id"]
    )

    assert (
        repository.finalize_interaction(
            interaction_id,
            status="completed",
            input_tokens=10,
            output_tokens=5,
            tenant_id=context["tenant_id"],
        )
        is True
    )

    assert repository.mark_streaming(interaction_id, context["tenant_id"]) is False

    result = repository.get_interaction(interaction_id, context["tenant_id"])
    assert result["status"] == "completed"
    assert result["total_tokens"] == 15
