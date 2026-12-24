
import pytest

from hamilton_assistant.api import service


class FakeProvider:
    """A provider used to test service configuration."""

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        return "Test response."

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        yield "Test response."


def test_provider_defaults_to_local(monkeypatch):
    monkeypatch.delenv("HAMILTON_MODEL_PROVIDER", raising=False)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    assert service.get_provider_name() == "local"


@pytest.mark.parametrize("provider_name", ["local", "openai", "cheap"])
def test_provider_accepts_supported_values(monkeypatch, provider_name):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", provider_name)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    assert service.get_provider_name() == provider_name


def test_provider_rejects_unsupported_value(monkeypatch):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "unknown")
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    with pytest.raises(ValueError, match="Unsupported HAMILTON_MODEL_PROVIDER"):
        service.get_provider_name()


def test_create_chat_service_uses_configured_provider(monkeypatch):
    captured = {}

    def fake_create_provider(config):
        captured["provider"] = config.provider
        return FakeProvider()

    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("PROMPT_ENVIRONMENT", "production")
    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(service, "create_provider", fake_create_provider)

    chat_service = service.create_chat_service()

    assert isinstance(chat_service, service.ChatService)
    assert captured["provider"] == "openai"
    assert chat_service.context_pipeline.environment == "production"


@pytest.mark.parametrize(
    ("configured_environment", "expected_environment"),
    [
        ("development", "development"),
        ("production", "production"),
        ("PRODUCTION", "production"),
    ],
)
def test_create_chat_service_uses_configured_prompt_environment(
    monkeypatch,
    configured_environment,
    expected_environment,
):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "local")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("PROMPT_ENVIRONMENT", configured_environment)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        service,
        "create_provider",
        lambda config: FakeProvider(),
    )

    chat_service = service.create_chat_service()

    assert chat_service.context_pipeline.environment == expected_environment


def test_create_chat_service_defaults_prompt_environment_to_development(
    monkeypatch,
):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "local")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "false")
    monkeypatch.delenv("PROMPT_ENVIRONMENT", raising=False)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        service,
        "create_provider",
        lambda config: FakeProvider(),
    )

    chat_service = service.create_chat_service()

    assert chat_service.context_pipeline.environment == "development"


def test_create_chat_service_rejects_invalid_prompt_environment(monkeypatch):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "local")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("PROMPT_ENVIRONMENT", "staging")
    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        service,
        "create_provider",
        lambda config: FakeProvider(),
    )

    with pytest.raises(
        ValueError,
        match="PROMPT_ENVIRONMENT must be",
    ):
        service.create_chat_service()
