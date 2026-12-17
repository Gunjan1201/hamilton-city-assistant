
from types import SimpleNamespace

import pytest

from hamilton_assistant.providers import OpenAIProvider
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
