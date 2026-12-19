from types import SimpleNamespace

import pytest

from hamilton_assistant import providers
from hamilton_assistant.config import get_model_config
from hamilton_assistant.providers import (
    NonRetryableError,
    OpenAIProvider,
    RetryableError,
    SimulatedLocalProvider,
    create_provider,
)
from hamilton_assistant.trace_store import TraceStore


def test_simulated_local_provider():
    provider = SimulatedLocalProvider()

    messages = [
        {
            "role": "user",
            "content": "When is garbage collected?",
        }
    ]

    result = provider.generate(messages)

    assert "Simulated local response" in result
    assert "When is garbage collected?" in result


class FakeResponse:
    output_text = "Mocked response"


class FakeResponses:
    def create(self, **kwargs):
        assert kwargs["model"] == "test-model"
        assert kwargs["max_output_tokens"] == 100
        assert kwargs["input"][0]["content"] == "Hello"

        return FakeResponse()


class FakeClient:
    def __init__(self):
        self.responses = FakeResponses()
        self.max_retries = None

    def with_options(self, **kwargs):
        self.max_retries = kwargs["max_retries"]
        return self


def test_openai_provider_uses_injected_client():
    client = FakeClient()

    provider = OpenAIProvider(
        client=client,
        model="test-model",
        max_output_tokens=100,
    )

    result = provider.generate(
        [
            {
                "role": "user",
                "content": "Hello",
            }
        ]
    )

    assert result == "Mocked response"
    assert client.max_retries == 0


def test_openai_provider_uses_configured_retry_attempts(monkeypatch):
    client = FakeClient()
    captured = {}

    def fake_call_with_retry(operation, max_attempts):
        captured["max_attempts"] = max_attempts
        return operation()

    monkeypatch.setattr(
        providers,
        "call_with_retry",
        fake_call_with_retry,
    )

    provider = OpenAIProvider(
        client=client,
        model="test-model",
        max_output_tokens=100,
        max_attempts=4,
    )

    provider.generate([{"role": "user", "content": "Hello"}])

    assert captured["max_attempts"] == 4


def test_retryable_provider_error_is_classified(monkeypatch):
    class TemporaryAPIError(Exception):
        pass

    monkeypatch.setattr(
        providers,
        "APIConnectionError",
        TemporaryAPIError,
    )

    class FailingResponses:
        def create(self, **kwargs):
            raise TemporaryAPIError("Temporary connection failure")

    class FailingClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.responses = FailingResponses()

    def execute_once(operation, max_attempts):
        return operation()

    monkeypatch.setattr(
        providers,
        "call_with_retry",
        execute_once,
    )

    provider = OpenAIProvider(
        client=FailingClient(),
        model="test-model",
    )

    with pytest.raises(RetryableError):
        provider.generate([{"role": "user", "content": "Hello"}])


def test_permanent_provider_error_is_not_retried(monkeypatch):
    class PermanentAPIError(Exception):
        pass

    class FailingResponses:
        def create(self, **kwargs):
            raise PermanentAPIError("Invalid request")

    class FailingClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.responses = FailingResponses()

    def execute_once(operation, max_attempts):
        return operation()

    monkeypatch.setattr(
        providers,
        "call_with_retry",
        execute_once,
    )

    provider = OpenAIProvider(
        client=FailingClient(),
        model="test-model",
    )

    with pytest.raises(NonRetryableError):
        provider.generate([{"role": "user", "content": "Hello"}])


def test_simulated_local_provider_streams_chunks():
    provider = SimulatedLocalProvider()

    messages = [
        {
            "role": "user",
            "content": "Hello",
        }
    ]

    chunks = list(provider.stream(messages))
    result = "".join(chunks)

    assert len(chunks) > 1
    assert "Simulated local response" in result
    assert "Hello" in result


def test_openai_provider_streams_text_deltas():
    class FakeStream:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def __iter__(self):
            yield SimpleNamespace(
                type="response.output_text.delta",
                delta="Hello ",
            )
            yield SimpleNamespace(
                type="response.output_text.delta",
                delta="Hamilton!",
            )
            yield SimpleNamespace(
                type="response.completed",
            )

        def get_final_response(self):
            return SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                )
            )

    class FakeStreamingResponses:
        def stream(self, **kwargs):
            assert kwargs["model"] == "test-model"
            assert kwargs["max_output_tokens"] == 100
            assert kwargs["input"][0]["content"] == "Hello"

            return FakeStream()

    class FakeStreamingClient:
        responses = FakeStreamingResponses()

        def with_options(self, **kwargs):
            return self

    provider = OpenAIProvider(
        client=FakeStreamingClient(),
        model="test-model",
        max_output_tokens=100,
    )

    chunks = list(
        provider.stream(
            [
                {
                    "role": "user",
                    "content": "Hello",
                }
            ]
        )
    )

    assert chunks == ["Hello ", "Hamilton!"]
    assert "".join(chunks) == "Hello Hamilton!"


def test_factory_creates_simulated_local_provider():
    config = get_model_config("local")

    provider = create_provider(config)

    assert isinstance(provider, SimulatedLocalProvider)


def test_factory_creates_openai_provider():
    client = FakeClient()
    config = get_model_config("openai")

    provider = create_provider(
        config=config,
        client=client,
    )

    assert isinstance(provider, OpenAIProvider)
    assert provider.model == config.model
    assert provider.max_output_tokens == config.max_output_tokens


def test_factory_creates_cheap_provider():
    client = FakeClient()
    config = get_model_config("cheap")

    provider = create_provider(
        config=config,
        client=client,
    )

    assert isinstance(provider, OpenAIProvider)
    assert provider.model == config.model
    assert provider.max_output_tokens == 250


def test_model_config_profiles():
    openai_config = get_model_config("openai")
    cheap_config = get_model_config("cheap")
    local_config = get_model_config("local")

    assert openai_config.provider == "openai"
    assert cheap_config.provider == "cheap"
    assert local_config.provider == "local"

    assert cheap_config.max_output_tokens == 250
    assert local_config.model == "simulated-local-model"


def test_unsupported_provider_raises_error():
    with pytest.raises(ValueError, match="Unsupported provider"):
        get_model_config("unsupported")


def test_factory_passes_trace_store_to_local_provider(tmp_path):
    config = get_model_config("local")
    trace_store = TraceStore(tmp_path / "traces.db")

    provider = create_provider(
        config=config,
        trace_store=trace_store,
    )

    assert isinstance(provider, SimulatedLocalProvider)
    assert provider.trace_store is trace_store


def test_simulated_provider_reports_usage():
    provider = SimulatedLocalProvider()
    captured = []

    messages = [{"role": "user", "content": "Hello Hamilton"}]

    provider.generate(
        messages,
        usage_callback=captured.append,
    )

    assert len(captured) == 1
    assert captured[0].model == "simulated-local-model"
    assert captured[0].input_tokens == 2
    assert captured[0].output_tokens > 0
    assert captured[0].estimated_cost_usd is None


def test_openai_provider_reports_actual_usage():
    class UsageResponse:
        output_text = "Mocked response"
        usage = SimpleNamespace(
            input_tokens=25,
            output_tokens=12,
        )

    class UsageResponses:
        def create(self, **kwargs):
            return UsageResponse()

    class UsageClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.responses = UsageResponses()

    provider = OpenAIProvider(
        client=UsageClient(),
        model="gpt-6-luna",
    )

    captured = []

    provider.generate(
        [{"role": "user", "content": "Hello"}],
        usage_callback=captured.append,
    )

    assert len(captured) == 1
    assert captured[0].input_tokens == 25
    assert captured[0].output_tokens == 12
    assert captured[0].estimated_cost_usd is not None


def test_openai_provider_does_not_report_usage_when_unavailable():
    provider = OpenAIProvider(
        client=FakeClient(),
        model="test-model",
        max_output_tokens=100,
    )

    captured = []

    provider.generate(
        [{"role": "user", "content": "Hello"}],
        usage_callback=captured.append,
    )

    assert captured == []
