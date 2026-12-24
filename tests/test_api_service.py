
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

@pytest.mark.parametrize(
    ("configured_value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("false", False),
        ("FALSE", False),
    ],
)
def test_query_preprocessing_flag_accepts_boolean_values(
    monkeypatch,
    configured_value,
    expected,
):
    monkeypatch.setenv(
        "QUERY_PREPROCESSING_ENABLED",
        configured_value,
    )
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    assert service.get_query_preprocessing_enabled() is expected


def test_query_preprocessing_flag_defaults_to_false(monkeypatch):
    monkeypatch.delenv("QUERY_PREPROCESSING_ENABLED", raising=False)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    assert service.get_query_preprocessing_enabled() is False


def test_query_preprocessing_flag_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("QUERY_PREPROCESSING_ENABLED", "yes")
    monkeypatch.setattr(service, "load_dotenv", lambda: None)

    with pytest.raises(
        ValueError,
        match="QUERY_PREPROCESSING_ENABLED must be either true or false",
    ):
        service.get_query_preprocessing_enabled()

def test_create_chat_service_disables_query_preprocessing_by_default(
    monkeypatch,
):
    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "local")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "false")
    monkeypatch.delenv("QUERY_PREPROCESSING_ENABLED", raising=False)
    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        service,
        "create_provider",
        lambda config: FakeProvider(),
    )

    chat_service = service.create_chat_service()

    assert chat_service.query_preprocessor is None

def test_create_chat_service_reuses_openai_client_for_preprocessing(
    monkeypatch,
):
    from types import SimpleNamespace

    import openai
    import hamilton_assistant.embeddings as embeddings

    client = SimpleNamespace(
        responses=SimpleNamespace(parse=lambda **kwargs: None),
    )
    captured = {}

    class FakeEmbeddingProvider:
        def __init__(self, client):
            self.client = client
            captured["embedding_client"] = client

    class FakeRetrievalService:
        def __init__(self, embedding_provider, tenant_id, reranker):
            captured["retrieval_embedding_provider"] = embedding_provider

    def fake_create_provider(config, client=None):
        captured["answer_client"] = client
        return FakeProvider()

    monkeypatch.setenv("HAMILTON_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("HAMILTON_RETRIEVAL_ENABLED", "true")
    monkeypatch.setenv("QUERY_PREPROCESSING_ENABLED", "true")
    monkeypatch.setenv("HAMILTON_RERANKING_ENABLED", "false")
    monkeypatch.setenv("PROMPT_ENVIRONMENT", "production")

    monkeypatch.setattr(service, "load_dotenv", lambda: None)
    monkeypatch.setattr(openai, "OpenAI", lambda: client)
    monkeypatch.setattr(
        embeddings,
        "OpenAIEmbeddingProvider",
        FakeEmbeddingProvider,
    )
    monkeypatch.setattr(
        service,
        "RetrievalService",
        FakeRetrievalService,
    )
    monkeypatch.setattr(
        service,
        "create_provider",
        fake_create_provider,
    )

    chat_service = service.create_chat_service()

    assert isinstance(
        chat_service.query_preprocessor,
        service.QueryPreprocessor,
    )
    assert chat_service.query_preprocessor.client is client
    assert captured["embedding_client"] is client
    assert captured["answer_client"] is client
    assert (
        captured["retrieval_embedding_provider"].client
        is client
    )