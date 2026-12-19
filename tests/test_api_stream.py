from fastapi.testclient import TestClient

from hamilton_assistant.api.app import app, get_chat_service
from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline


class FakeProvider:
    """Provides predictable streaming responses for tests."""

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        return "Complete test response."

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        yield "Hello "
        yield "from "
        yield "Hamilton."


def create_test_service():
    return ChatService(
        provider=FakeProvider(),
        context_pipeline=ContextPipeline(environment="development"),
    )


def test_stream_endpoint_returns_sse_response():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat/stream",
                json={"message": "Hello"},
            )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

        assert "event: start" in response.text
        assert "event: token" in response.text
        assert "event: done" in response.text

        assert "Hello " in response.text
        assert "Hamilton." in response.text

    finally:
        app.dependency_overrides.clear()


def test_stream_endpoint_preserves_conversation_id():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Hello",
                    "conversation_id": "existing-session-123",
                },
            )

        assert response.status_code == 200
        assert "existing-session-123" in response.text

    finally:
        app.dependency_overrides.clear()


def test_stream_endpoint_rejects_empty_message():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat/stream",
                json={"message": ""},
            )

        assert response.status_code == 422

    finally:
        app.dependency_overrides.clear()
