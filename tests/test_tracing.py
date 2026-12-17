
from datetime import timezone

from hamilton_assistant.tracing import ModelTrace
from hamilton_assistant.trace_store import TraceStore


def test_model_trace_create():
    trace = ModelTrace.create(
        model="gpt-6-luna",
        input_tokens=150,
        output_tokens=80,
        latency_ms=450.5,
        estimated_cost=0.002,
    )

    assert trace.model == "gpt-6-luna"
    assert trace.input_tokens == 150
    assert trace.output_tokens == 80
    assert trace.latency_ms == 450.5
    assert trace.estimated_cost == 0.002
    assert trace.status == "success"
    assert trace.created_at.tzinfo == timezone.utc


def test_model_trace_allows_unknown_cost():
    trace = ModelTrace.create(model="simulated-local-model")

    assert trace.estimated_cost is None
    assert trace.input_tokens == 0
    assert trace.output_tokens == 0


def test_model_trace_is_immutable():
    trace = ModelTrace.create(model="gpt-6-luna")

    try:
        trace.model = "another-model"
        assert False, "Expected frozen dataclass to reject modification"
    except AttributeError:
        pass


def test_trace_store_saves_and_retrieves_trace(tmp_path):
    database_path = tmp_path / "traces.db"
    store = TraceStore(database_path)

    trace = ModelTrace.create(
        model="gpt-6-luna",
        input_tokens=150,
        output_tokens=80,
        latency_ms=450.5,
        estimated_cost=0.002,
    )

    store.save(trace)

    records = store.get_all()

    assert len(records) == 1
    assert records[0]["model"] == "gpt-6-luna"
    assert records[0]["input_tokens"] == 150
    assert records[0]["output_tokens"] == 80
    assert records[0]["latency_ms"] == 450.5
    assert records[0]["estimated_cost"] == 0.002
    assert records[0]["status"] == "success"


def test_trace_store_saves_multiple_traces(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    first = ModelTrace.create(model="gpt-6-luna")
    second = ModelTrace.create(model="simulated-local-model")

    store.save(first)
    store.save(second)

    records = store.get_all()

    assert len(records) == 2
    assert records[0]["model"] == "gpt-6-luna"
    assert records[1]["model"] == "simulated-local-model"
