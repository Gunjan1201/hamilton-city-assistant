from fastapi.testclient import TestClient

from hamilton_assistant.api.app import app

client = TestClient(app)


def test_health_endpoint_returns_healthy_status():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "hamilton-city-assistant",
    }
