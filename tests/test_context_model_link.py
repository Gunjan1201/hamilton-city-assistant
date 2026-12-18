
import sqlite3
from types import SimpleNamespace

import pytest

from hamilton_assistant import providers
from hamilton_assistant.providers import (
    NonRetryableError,
    OpenAIProvider,
    SimulatedLocalProvider,
)
from hamilton_assistant.trace_store import TraceStore


def test_simulated_provider_saves_context_trace_id(tmp_path):
    trace_store = TraceStore(tmp_path / "traces.db")
    provider = SimulatedLocalProvider(trace_store=trace_store)

    provider.generate(
        [{"role": "user", "content": "When is garbage collected?"}],
        context_trace_id="context-123",
    )

    traces = trace_store.get_by_context_trace_id("context-123")

    assert len(traces) == 1
    assert traces[0]["context_trace_id"] == "context-123"
    assert traces[0]["status"] == "success"
    assert traces[0]["model"] == "simulated-local-model"


def test_simulated_provider_stream_saves_context_trace_id(tmp_path):
    trace_store = TraceStore(tmp_path / "traces.db")
    provider = SimulatedLocalProvider(trace_store=trace_store)

    chunks = list(
        provider.stream(
            [{"role": "user", "content": "Hello"}],
            context_trace_id="context-stream-123",
        )
    )

    assert chunks

    traces = trace_store.get_by_context_trace_id(
        "context-stream-123"
    )

    assert len(traces) == 1
    assert traces[0]["status"] == "success"


def test_openai_provider_saves_context_trace_id(tmp_path):
    class FakeResponses:
        def create(self, **kwargs):
            return SimpleNamespace(
                output_text="Mocked response",
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                ),
            )

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

        def with_options(self, **kwargs):
            return self

    trace_store = TraceStore(tmp_path / "traces.db")
    provider = OpenAIProvider(
        client=FakeClient(),
        model="test-model",
        trace_store=trace_store,
    )

    result = provider.generate(
        [{"role": "user", "content": "Hello"}],
        context_trace_id="context-openai-123",
    )

    assert result == "Mocked response"

    traces = trace_store.get_by_context_trace_id(
        "context-openai-123"
    )

    assert len(traces) == 1
    assert traces[0]["context_trace_id"] == "context-openai-123"
    assert traces[0]["status"] == "success"
    assert traces[0]["input_tokens"] == 10
    assert traces[0]["output_tokens"] == 5


def test_openai_provider_saves_context_id_for_failed_request(
    tmp_path,
    monkeypatch,
):
    class FailingResponses:
        def create(self, **kwargs):
            raise ValueError("Invalid request")

    class FakeClient:
        def __init__(self):
            self.responses = FailingResponses()

        def with_options(self, **kwargs):
            return self

    def execute_once(operation, max_attempts):
        return operation()

    monkeypatch.setattr(
        providers,
        "call_with_retry",
        execute_once,
    )

    trace_store = TraceStore(tmp_path / "traces.db")
    provider = OpenAIProvider(
        client=FakeClient(),
        model="test-model",
        trace_store=trace_store,
    )

    with pytest.raises(NonRetryableError):
        provider.generate(
            [{"role": "user", "content": "Hello"}],
            context_trace_id="context-failed-123",
        )

    traces = trace_store.get_by_context_trace_id(
        "context-failed-123"
    )

    assert len(traces) == 1
    assert traces[0]["status"] == "error"
    assert traces[0]["context_trace_id"] == "context-failed-123"


def test_model_trace_without_context_id_remains_supported(tmp_path):
    trace_store = TraceStore(tmp_path / "traces.db")
    provider = SimulatedLocalProvider(trace_store=trace_store)

    # Existing calls without context_trace_id must still work.
    provider.generate(
        [{"role": "user", "content": "Hello"}]
    )

    traces = trace_store.get_all()

    assert len(traces) == 1
    assert traces[0]["context_trace_id"] is None


def test_existing_database_is_migrated(tmp_path):
    database_path = tmp_path / "legacy-traces.db"

    # Simulate a database created using the old schema.
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                estimated_cost REAL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

    # Initializing TraceStore should add the missing column.
    trace_store = TraceStore(database_path)
    provider = SimulatedLocalProvider(trace_store=trace_store)

    provider.generate(
        [{"role": "user", "content": "Hello"}],
        context_trace_id="migrated-context-123",
    )

    traces = trace_store.get_by_context_trace_id(
        "migrated-context-123"
    )

    assert len(traces) == 1
    assert traces[0]["context_trace_id"] == "migrated-context-123"
