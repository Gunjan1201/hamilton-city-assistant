import pytest
from pydantic import ValidationError

from hamilton_assistant.api.schemas import ChatRequest, ChatResponse


def test_chat_request_accepts_valid_message():
    request = ChatRequest(message="When is garbage collection?")

    assert request.message == "When is garbage collection?"
    assert request.conversation_id is None


def test_chat_request_rejects_empty_message():
    with pytest.raises(ValidationError):
        ChatRequest(message="")


def test_chat_request_rejects_message_over_limit():
    with pytest.raises(ValidationError):
        ChatRequest(message="a" * 4001)


def test_chat_response_has_expected_fields():
    response = ChatResponse(
        conversation_id="abc123",
        answer="Here is the information.",
    )

    assert response.conversation_id == "abc123"
    assert response.answer == "Here is the information."
    assert response.status == "completed"
