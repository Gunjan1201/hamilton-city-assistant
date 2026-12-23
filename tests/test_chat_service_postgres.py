from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.db.connection import get_admin_connection, get_connection
from hamilton_assistant.db.conversation_repository import ConversationRepository
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievedChunk,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def repository():
    return ConversationRepository()


@pytest.fixture
def identity():
    return {
        "tenant_id": f"chat-test-{uuid4()}",
        "user_id": f"chat-user-{uuid4()}",
    }


@pytest.fixture
def provider():
    class FakeProvider:
        def generate(self, messages):
            return "This is a test response."

        def stream(self, messages):
            yield "This is "
            yield "a streamed response."

    return FakeProvider()


@pytest.fixture
def conversation_id(repository, identity):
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
            (conversation_id, identity["tenant_id"]),
        )


def create_service(repository, provider, identity):
    return ChatService(
        repository=repository,
        provider=provider,
        context_pipeline=ContextPipeline(environment="development"),
        user_id=identity["user_id"],
        tenant_id=identity["tenant_id"],
    )


def test_chat_service_saves_user_and_assistant_messages(
    repository,
    provider,
    identity,
    conversation_id,
):
    repository.save_turn(
        conversation_id=conversation_id,
        user_message="When is garbage collection?",
        assistant_message="Please check the official collection schedule.",
        tenant_id=identity["tenant_id"],
    )

    create_service(repository, provider, identity)

    history = repository.get_history(
        conversation_id,
        tenant_id=identity["tenant_id"],
    )

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_chat_service_uses_existing_conversation(
    repository,
    provider,
    identity,
    conversation_id,
):
    create_service(repository, provider, identity)

    history_before = repository.get_history(
        conversation_id,
        tenant_id=identity["tenant_id"],
    )

    assert history_before == []

    create_service(repository, provider, identity)

    history_after = repository.get_history(
        conversation_id,
        tenant_id=identity["tenant_id"],
    )

    assert history_after == []


def test_interrupted_stream_does_not_save_incomplete_assistant_message(
    repository,
    provider,
    identity,
    conversation_id,
):
    class InterruptedProvider:
        def stream(
            self,
            messages,
            *,
            context_trace_id=None,
            usage_callback=None,
        ):
            yield "Partial response"
            raise RuntimeError("Simulated stream interruption")

    chunk = RetrievedChunk(
        chunk_id=1,
        source_document_id=1,
        chunk_index=0,
        content="Garbage collection schedules are available online.",
        source_url="https://www.hamilton.ca/garbage",
        title="Garbage Collection",
        category="waste_recycling",
    )

    retrieval_service = MagicMock()
    retrieval_service.retrieve.return_value = [
        HybridRankedChunk(
            chunk=chunk,
            rank=1,
            score=0.1,
        )
    ]

    service = ChatService(
        repository=repository,
        provider=InterruptedProvider(),
        context_pipeline=ContextPipeline(environment="development"),
        retrieval_service=retrieval_service,
        user_id=identity["user_id"],
        tenant_id=identity["tenant_id"],
    )

    _, stream = service.stream_reply(
        "When is garbage collection?",
        conversation_id=conversation_id,
    )

    with pytest.raises(RuntimeError, match="Simulated stream interruption"):
        list(stream)

    history = repository.get_history(
        conversation_id,
        tenant_id=identity["tenant_id"],
    )

    assert all(message["complete"] for message in history)
    assert not any(
        message["role"] == "assistant"
        and message["content"] == "Partial response"
        for message in history
    )

    with get_connection(identity["tenant_id"]) as connection:
        result = connection.execute(
            """
            SELECT COUNT(*)
            FROM conversations
            WHERE id = %s
              AND tenant_id = %s
            """,
            (conversation_id, identity["tenant_id"]),
        ).fetchone()

    assert result[0] == 1
