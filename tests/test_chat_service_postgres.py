import pytest

from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.db.connection import (
    get_admin_connection,
    get_connection,
)
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)


class FakeProvider:
    """Predictable provider for PostgreSQL integration tests."""

    def __init__(self, chunks=None, fail_after_chunks=False):
        self.messages = None
        self.chunks = chunks or ["PostgreSQL response."]
        self.fail_after_chunks = fail_after_chunks

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.messages = messages
        response = "PostgreSQL response."

        if usage_callback is not None:
            from hamilton_assistant.providers import ModelUsage

            usage_callback(
                ModelUsage(
                    model="test-model",
                    input_tokens=10,
                    output_tokens=5,
                    estimated_cost_usd=None,
                )
            )

        return response

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.messages = messages

        yield from self.chunks

        if self.fail_after_chunks:
            raise RuntimeError("Simulated stream interruption.")

        if usage_callback is not None:
            from hamilton_assistant.providers import ModelUsage

            usage_callback(
                ModelUsage(
                    model="test-model",
                    input_tokens=10,
                    output_tokens=5,
                    estimated_cost_usd=None,
                )
            )


@pytest.fixture
def repository():
    return ConversationRepository()


@pytest.fixture
def conversation_id(repository):
    """Create a real database conversation and remove it after the test."""

    conversation_id = repository.create_conversation()

    yield conversation_id

    with get_admin_connection() as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = %s
              AND tenant_id = %s
            """,
            (conversation_id, "hamilton-city"),
        )


def create_service(repository, provider):
    return ChatService(
        provider=provider,
        context_pipeline=ContextPipeline(environment="development"),
        repository=repository,
    )


def test_chat_service_persists_and_reloads_conversation_history(
    repository,
    conversation_id,
):
    repository.save_turn(
        conversation_id=conversation_id,
        user_message="I need recycling information.",
        assistant_message="I can help with recycling.",
    )

    provider = FakeProvider()
    service = create_service(repository, provider)

    result = service.reply(
        "What did I ask about?",
        conversation_id=conversation_id,
    )

    assert result["conversation_id"] == conversation_id

    assert provider.messages is not None

    combined_messages = " ".join(
        str(message["content"]) for message in provider.messages
    )

    assert "I need recycling information." in combined_messages
    assert "I can help with recycling." in combined_messages

    history = repository.get_history(conversation_id)

    assert len(history) == 4
    assert history[2]["role"] == "user"
    assert history[2]["content"] == "What did I ask about?"
    assert history[3]["role"] == "assistant"
    assert history[3]["content"] == "PostgreSQL response."


def test_chat_service_persists_completed_stream(
    repository,
    conversation_id,
):
    provider = FakeProvider(chunks=["Hello ", "from ", "Hamilton."])
    service = create_service(repository, provider)

    returned_id, stream = service.stream_reply(
        "Hello",
        conversation_id=conversation_id,
    )

    response = "".join(stream)

    assert returned_id == conversation_id
    assert response == "Hello from Hamilton."

    history = repository.get_history(conversation_id)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hello from Hamilton."
    assert history[1]["complete"] is True


def test_chat_service_persists_interrupted_stream_as_incomplete(
    repository,
    conversation_id,
):
    provider = FakeProvider(
        chunks=["Partial ", "answer."],
        fail_after_chunks=True,
    )
    service = create_service(repository, provider)

    _, stream = service.stream_reply(
        "Hello",
        conversation_id=conversation_id,
    )

    with pytest.raises(RuntimeError, match="Simulated stream interruption"):
        list(stream)

    history = repository.get_history(conversation_id)

    # Incomplete assistant messages are excluded from normal history.
    assert len(history) == 1
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[0]["complete"] is True

    # Confirm the incomplete assistant response using the runtime role.
    with get_connection("hamilton-city") as connection:
        row = connection.execute(
            """
            SELECT role, content, complete
            FROM messages
            WHERE tenant_id = %s
              AND conversation_id = %s
            ORDER BY id DESC
            LIMIT 1
            """,
            ("hamilton-city", conversation_id),
        ).fetchone()

    assert row == ("assistant", "Partial answer.", False)
