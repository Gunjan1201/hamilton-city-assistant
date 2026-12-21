from fastapi.testclient import TestClient

from hamilton_assistant.api.app import app, get_chat_service
from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline


class FakeProvider:
    """Returns a predictable response without an external API call."""

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        return "This is a test response from the assistant."

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        yield "This is a test response."


def create_test_service():
    return ChatService(
        provider=FakeProvider(),
        context_pipeline=ContextPipeline(environment="development"),
    )


def test_chat_endpoint_returns_assistant_response():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat",
                json={"message": "When is garbage collection?"},
            )

        assert response.status_code == 200

        data = response.json()

        assert data["answer"] == ("This is a test response from the assistant.")
        assert data["status"] == "completed"
        assert data["conversation_id"]

    finally:
        app.dependency_overrides.clear()


def test_chat_endpoint_preserves_conversation_id():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat",
                json={
                    "message": "When is garbage collection?",
                    "conversation_id": "existing-session-123",
                },
            )

        assert response.status_code == 200
        assert response.json()["conversation_id"] == "existing-session-123"

    finally:
        app.dependency_overrides.clear()


def test_chat_endpoint_rejects_empty_message():
    app.dependency_overrides[get_chat_service] = create_test_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/chat",
                json={"message": ""},
            )

        assert response.status_code == 422

    finally:
        app.dependency_overrides.clear()

def test_cors_allows_local_frontend_origin():
    with TestClient(app) as client:
        response = client.options(
            "/api/v1/chat/stream",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )