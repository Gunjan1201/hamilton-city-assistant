from types import SimpleNamespace

import pytest

from hamilton_assistant.pricing import MODEL_PRICING, ModelPricing
from hamilton_assistant.providers import (
    OpenAIProvider,
    SimulatedLocalProvider,
)
from hamilton_assistant.retry import NonRetryableError
from hamilton_assistant.trace_store import TraceStore


class FakeResponses:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    def create(self, **kwargs):
        if self.error:
            raise self.error

        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.responses = FakeResponses(response, error)

    def with_options(self, **kwargs):
        return self


def test_successful_request_is_traced(tmp_path):
    database_path = tmp_path / "traces.db"
    store = TraceStore(database_path)

    fake_response = SimpleNamespace(
        output_text="Check the City of Hamilton website.",
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=45,
        ),
    )

    client = FakeClient(response=fake_response)

    provider = OpenAIProvider(
        client=client,
        model="gpt-6-luna",
        trace_store=store,
    )

    result = provider.generate(
        [{"role": "user", "content": "When is garbage collection?"}]
    )

    records = store.get_all()

    assert result == "Check the City of Hamilton website."
    assert len(records) == 1
    assert records[0]["model"] == "gpt-6-luna"
    assert records[0]["input_tokens"] == 120
    assert records[0]["output_tokens"] == 45
    assert records[0]["latency_ms"] >= 0
    assert records[0]["estimated_cost"] is None
    assert records[0]["status"] == "success"


def test_failed_request_is_traced(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    client = FakeClient(
        error=ValueError("Simulated API failure")
    )

    provider = OpenAIProvider(
        client=client,
        model="gpt-6-luna",
        trace_store=store,
    )

    with pytest.raises(NonRetryableError):
        provider.generate(
            [{"role": "user", "content": "Test failure"}]
        )

    records = store.get_all()

    assert len(records) == 1
    assert records[0]["model"] == "gpt-6-luna"
    assert records[0]["status"] == "error"
    assert records[0]["latency_ms"] >= 0


def test_provider_calculates_and_saves_request_cost(tmp_path):
    MODEL_PRICING["test-model"] = ModelPricing(
        input_price_per_million=2.0,
        output_price_per_million=8.0,
    )

    try:
        store = TraceStore(tmp_path / "traces.db")

        fake_response = SimpleNamespace(
            output_text="Test response",
            usage=SimpleNamespace(
                input_tokens=100_000,
                output_tokens=50_000,
            ),
        )

        client = FakeClient(response=fake_response)

        provider = OpenAIProvider(
            client=client,
            model="test-model",
            trace_store=store,
        )

        provider.generate(
            [{"role": "user", "content": "Test question"}]
        )

        records = store.get_all()

        assert len(records) == 1
        assert records[0]["estimated_cost"] == pytest.approx(0.6)

    finally:
        del MODEL_PRICING["test-model"]


class FakeStream:
    def __init__(self, events, response=None, error=None):
        self.events = events
        self.response = response
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        yield from self.events

        if self.error:
            raise self.error

    def get_final_response(self):
        return self.response


class FakeStreamingResponses:
    def __init__(self, events, response=None, error=None):
        self.events = events
        self.response = response
        self.error = error

    def stream(self, **kwargs):
        return FakeStream(
            events=self.events,
            response=self.response,
            error=self.error,
        )


class FakeStreamingClient:
    def __init__(self, events, response=None, error=None):
        self.responses = FakeStreamingResponses(
            events=events,
            response=response,
            error=error,
        )

    def with_options(self, **kwargs):
        return self



def test_successful_stream_is_traced(tmp_path):
    MODEL_PRICING["test-stream-model"] = ModelPricing(
        input_price_per_million=2.0,
        output_price_per_million=8.0,
    )

    try:
        store = TraceStore(tmp_path / "stream.db")

        events = [
            SimpleNamespace(
                type="response.output_text.delta",
                delta="Hello ",
            ),
            SimpleNamespace(
                type="response.output_text.delta",
                delta="Hamilton!",
            ),
            SimpleNamespace(type="response.completed"),
        ]

        response = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=100_000,
                output_tokens=50_000,
            )
        )

        client = FakeStreamingClient(
            events=events,
            response=response,
        )

        provider = OpenAIProvider(
            client=client,
            model="test-stream-model",
            trace_store=store,
        )

        chunks = list(
            provider.stream([
                {"role": "user", "content": "Hello"}
            ])
        )

        records = store.get_all()

        assert chunks == ["Hello ", "Hamilton!"]
        assert len(records) == 1
        assert records[0]["input_tokens"] == 100_000
        assert records[0]["output_tokens"] == 50_000
        assert records[0]["estimated_cost"] == pytest.approx(0.6)
        assert records[0]["latency_ms"] >= 0
        assert records[0]["status"] == "success"

    finally:
        MODEL_PRICING.pop("test-stream-model", None)


def test_failed_stream_is_traced(tmp_path):
    store = TraceStore(tmp_path / "failed-stream.db")

    client = FakeStreamingClient(
        events=[],
        error=RuntimeError("Simulated streaming failure"),
    )

    provider = OpenAIProvider(
        client=client,
        model="test-stream-model",
        trace_store=store,
    )

    with pytest.raises(RuntimeError, match="Simulated streaming failure"):
        list(
            provider.stream([
                {"role": "user", "content": "Test"}
            ])
        )

    records = store.get_all()

    assert len(records) == 1
    assert records[0]["model"] == "test-stream-model"
    assert records[0]["status"] == "error"
    assert records[0]["latency_ms"] >= 0


def test_stream_works_without_trace_store():
    events = [
        SimpleNamespace(
            type="response.output_text.delta",
            delta="Hello",
        ),
        SimpleNamespace(type="response.completed"),
    ]

    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
        )
    )

    client = FakeStreamingClient(
        events=events,
        response=response,
    )

    provider = OpenAIProvider(
        client=client,
        model="test-stream-model",
    )

    chunks = list(
        provider.stream([
            {"role": "user", "content": "Hello"}
        ])
    )

    assert chunks == ["Hello"]


def test_simulated_local_request_is_traced(tmp_path):
    store = TraceStore(tmp_path / "local.db")

    provider = SimulatedLocalProvider(trace_store=store)

    result = provider.generate([
        {"role": "user", "content": "When is garbage collection?"}
    ])

    records = store.get_all()

    assert "Simulated local response" in result
    assert len(records) == 1
    assert records[0]["model"] == "simulated-local-model"
    assert records[0]["input_tokens"] > 0
    assert records[0]["output_tokens"] > 0
    assert records[0]["estimated_cost"] is None
    assert records[0]["status"] == "success"


def test_simulated_local_stream_is_traced(tmp_path):
    store = TraceStore(tmp_path / "local-stream.db")

    provider = SimulatedLocalProvider(trace_store=store)

    chunks = list(provider.stream([
        {"role": "user", "content": "Hello Hamilton"}
    ]))

    records = store.get_all()

    assert len(chunks) > 1
    assert len(records) == 1
    assert records[0]["model"] == "simulated-local-model"
    assert records[0]["input_tokens"] > 0
    assert records[0]["output_tokens"] > 0
    assert records[0]["estimated_cost"] is None
    assert records[0]["status"] == "success"