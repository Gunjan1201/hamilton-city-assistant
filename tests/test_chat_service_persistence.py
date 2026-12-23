import pytest

from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.providers import ModelUsage

CONVERSATION_ID = "12345678-1234-5678-1234-567812345678"


class FakeRepository:
    """In-memory repository for testing ChatService persistence."""

    def __init__(self):
        self.conversations = {CONVERSATION_ID}
        self.history = {}
        self.saved_turns = []
        self.saved_messages = []
        self.saved_streamed_turns = []
        self.created_conversations = []
        self.checked_conversations = []
        self.loaded_histories = []

    def create_conversation(self, user_id="anonymous", tenant_id="hamilton-city"):
        self.created_conversations.append(
            {"user_id": user_id, "tenant_id": tenant_id}
        )
        self.conversations.add(CONVERSATION_ID)
        return CONVERSATION_ID

    def conversation_exists(
        self,
        conversation_id,
        tenant_id="hamilton-city",
    ):
        self.checked_conversations.append(
            {"conversation_id": conversation_id, "tenant_id": tenant_id}
        )
        return conversation_id in self.conversations

    def get_history(self, conversation_id, tenant_id="hamilton-city"):
        self.loaded_histories.append(
            {"conversation_id": conversation_id, "tenant_id": tenant_id}
        )
        return self.history.get(conversation_id, [])

    def save_turn(self, **kwargs):
        self.saved_turns.append(kwargs)

    def save_message(self, **kwargs):
        self.saved_messages.append(kwargs)

    def save_streamed_turn(self, **kwargs):
        self.saved_streamed_turns.append(kwargs)

class FakeInteractionRepository:
    """In-memory interaction repository for lifecycle tests."""

    def __init__(self):
        self.interactions = {}
        self.finalizations = []

    def create_interaction(self, *, conversation_id, tenant_id):
        interaction_id = str(len(self.interactions) + 1)

        self.interactions[interaction_id] = {
            "conversation_id": conversation_id,
            "tenant_id": tenant_id,
            "status": "pending",
            "input_tokens": 0,
            "output_tokens": 0,
        }

        return interaction_id

    def mark_streaming(self, *, interaction_id, tenant_id):
        interaction = self.interactions[interaction_id]

        if interaction["tenant_id"] != tenant_id:
            return False

        if interaction["status"] != "pending":
            return False

        interaction["status"] = "streaming"
        return True

    def finalize_interaction(
        self,
        *,
        interaction_id,
        status,
        input_tokens,
        output_tokens,
        tenant_id,
    ):
        interaction = self.interactions[interaction_id]

        if interaction["tenant_id"] != tenant_id:
            return False

        if interaction["status"] not in {"pending", "streaming"}:
            return False

        interaction["status"] = status
        interaction["input_tokens"] = input_tokens
        interaction["output_tokens"] = output_tokens

        self.finalizations.append(interaction_id)
        return True


class FakeProvider:
    """Predictable provider that records the context it receives."""

    def __init__(self, chunks=None):
        self.messages = None
        self.chunks = chunks or ["Complete response."]
        self.raise_during_stream = False

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.messages = messages
        response = "Complete response."

        if usage_callback is not None:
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

        if self.raise_during_stream:
            raise RuntimeError("Simulated stream interruption.")

        if usage_callback is not None:
            usage_callback(
                ModelUsage(
                    model="test-model",
                    input_tokens=10,
                    output_tokens=5,
                    estimated_cost_usd=None,
                )
            )



def create_service(
    repository,
    provider=None,
    interaction_repository=None,
):
    provider = provider or FakeProvider()

    service = ChatService(
        provider=provider,
        context_pipeline=ContextPipeline(environment="development"),
        repository=repository,
        interaction_repository=interaction_repository,
    )

    return service, provider


def test_reply_creates_conversation_and_saves_completed_turn():
    repository = FakeRepository()
    service, _ = create_service(repository)

    result = service.reply("When is garbage collection?")

    assert result["conversation_id"] == CONVERSATION_ID
    assert result["answer"] == "Complete response."
    assert result["status"] == "completed"

    assert len(repository.saved_turns) == 1

    saved_turn = repository.saved_turns[0]

    assert saved_turn["conversation_id"] == CONVERSATION_ID
    assert saved_turn["user_message"] == "When is garbage collection?"
    assert saved_turn["assistant_message"] == "Complete response."

    assert repository.created_conversations == [
        {"user_id": "anonymous", "tenant_id": "hamilton-city"}
    ]

    assert saved_turn["tenant_id"] == "hamilton-city"


def test_reply_loads_previous_conversation_history():
    repository = FakeRepository()

    repository.history[CONVERSATION_ID] = [
        {
            "id": 1,
            "role": "user",
            "content": "I need recycling information.",
            "complete": True,
            "created_at": None,
        },
        {
            "id": 2,
            "role": "assistant",
            "content": "I can help with recycling.",
            "complete": True,
            "created_at": None,
        },
    ]

    service, provider = create_service(repository)

    service.reply(
        "What did I ask about?",
        conversation_id=CONVERSATION_ID,
    )

    assert repository.checked_conversations == [
        {
            "conversation_id": CONVERSATION_ID,
            "tenant_id": "hamilton-city",
        }
    ]

    assert repository.loaded_histories == [
        {
            "conversation_id": CONVERSATION_ID,
            "tenant_id": "hamilton-city",
        }
    ]

    assert provider.messages is not None

    combined_messages = " ".join(
        str(message["content"]) for message in provider.messages
    )

    assert "I need recycling information." in combined_messages
    assert "I can help with recycling." in combined_messages


def test_reply_rejects_unknown_conversation():
    repository = FakeRepository()
    service, _ = create_service(repository)

    with pytest.raises(ValueError, match="Conversation was not found"):
        service.reply(
            "Hello",
            conversation_id="87654321-4321-8765-4321-876543218765",
        )

    assert repository.saved_turns == []


def test_stream_reply_saves_completed_turn():
    repository = FakeRepository()

    provider = FakeProvider(chunks=["Hello ", "from ", "Hamilton."])

    service, _ = create_service(repository, provider)

    conversation_id, stream = service.stream_reply("Hello")

    response = "".join(stream)

    assert conversation_id == CONVERSATION_ID
    assert response == "Hello from Hamilton."

    assert len(repository.saved_turns) == 1

    saved_turn = repository.saved_turns[0]

    assert saved_turn["user_message"] == "Hello"
    assert saved_turn["assistant_message"] == "Hello from Hamilton."

    assert repository.saved_streamed_turns == []


def test_stream_reply_saves_partial_response_when_interrupted():
    repository = FakeRepository()

    provider = FakeProvider(chunks=["Partial ", "response."])
    provider.raise_during_stream = True

    service, _ = create_service(repository, provider)

    _, stream = service.stream_reply("Hello")

    with pytest.raises(RuntimeError, match="Simulated stream interruption"):
        list(stream)

    assert repository.saved_turns == []
    assert len(repository.saved_streamed_turns) == 1

    saved_turn = repository.saved_streamed_turns[0]

    assert saved_turn["user_message"] == "Hello"
    assert saved_turn["assistant_message"] == "Partial response."


def test_stream_reply_saves_partial_response_when_closed_early():
    repository = FakeRepository()

    provider = FakeProvider(chunks=["First ", "second ", "third."])

    service, _ = create_service(repository, provider)

    _, stream = service.stream_reply("Hello")

    assert next(stream) == "First "

    stream.close()

    assert repository.saved_turns == []
    assert len(repository.saved_streamed_turns) == 1

    saved_turn = repository.saved_streamed_turns[0]

    assert saved_turn["user_message"] == "Hello"
    assert saved_turn["assistant_message"] == "First "



def test_stream_reply_finalizes_completed_interaction():
    repository = FakeRepository()
    interactions = FakeInteractionRepository()

    service, _ = create_service(
        repository,
        interaction_repository=interactions,
    )

    _, stream = service.stream_reply("Hello")
    response = "".join(stream)

    interaction = interactions.interactions["1"]

    assert response == "Complete response."
    assert interaction["status"] == "completed"
    assert interaction["input_tokens"] == 10
    assert interaction["output_tokens"] == 5
    assert interactions.finalizations == ["1"]


def test_stream_reply_finalizes_interrupted_interaction():
    repository = FakeRepository()
    interactions = FakeInteractionRepository()

    provider = FakeProvider(chunks=["Partial ", "response."])
    provider.raise_during_stream = True

    service, _ = create_service(
        repository,
        provider,
        interactions,
    )

    _, stream = service.stream_reply("Hello")

    with pytest.raises(RuntimeError, match="Simulated stream interruption"):
        list(stream)

    interaction = interactions.interactions["1"]

    assert interaction["status"] == "failed"
    assert interactions.finalizations == ["1"]


def test_stream_reply_finalizes_interaction_when_closed_before_first_token():
    repository = FakeRepository()
    interactions = FakeInteractionRepository()

    service, _ = create_service(
        repository,
        interaction_repository=interactions,
    )

    _, stream = service.stream_reply("Hello")

    stream.close()

    interaction = interactions.interactions["1"]

    assert interaction["status"] == "interrupted"
    assert interactions.finalizations == ["1"]
    assert repository.saved_turns == []
    assert repository.saved_streamed_turns == []


def test_stream_reply_finalizes_interaction_when_closed_after_partial_output():
    repository = FakeRepository()
    interactions = FakeInteractionRepository()

    provider = FakeProvider(chunks=["First ", "second ", "third."])

    service, _ = create_service(
        repository,
        provider,
        interactions,
    )

    _, stream = service.stream_reply("Hello")

    assert next(stream) == "First "
    stream.close()

    interaction = interactions.interactions["1"]

    assert interaction["status"] == "interrupted"
    assert interactions.finalizations == ["1"]
    assert len(repository.saved_streamed_turns) == 1
    assert repository.saved_streamed_turns[0]["assistant_message"] == "First "
