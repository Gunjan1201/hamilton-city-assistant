
from datetime import UTC

from hamilton_assistant.trace_store import TraceStore
from hamilton_assistant.tracing import ModelTrace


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
    assert trace.created_at.tzinfo == UTC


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


def test_get_summary_with_multiple_traces(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    store.save(
        ModelTrace.create(
            model="test-model",
            input_tokens=100,
            output_tokens=50,
            estimated_cost=0.01,
            status="success",
        )
    )

    store.save(
        ModelTrace.create(
            model="test-model",
            input_tokens=200,
            output_tokens=100,
            estimated_cost=0.02,
            status="success",
        )
    )

    store.save(
        ModelTrace.create(
            model="test-model",
            status="error",
        )
    )

    summary = store.get_summary()

    assert summary["total_requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["total_input_tokens"] == 300
    assert summary["total_output_tokens"] == 150
    assert summary["total_estimated_cost"] == 0.03
    assert summary["priced_requests"] == 2
    assert summary["unpriced_requests"] == 1
    assert summary["average_cost_per_1000_priced_requests"] == 15.0


def test_get_summary_with_no_traces(tmp_path):
    store = TraceStore(tmp_path / "empty.db")

    summary = store.get_summary()

    assert summary["total_requests"] == 0
    assert summary["successful_requests"] == 0
    assert summary["failed_requests"] == 0
    assert summary["total_estimated_cost"] == 0.0
    assert summary["priced_requests"] == 0
    assert summary["unpriced_requests"] == 0
    assert summary["average_cost_per_1000_priced_requests"] == 0.0


def test_get_summary_with_only_unpriced_requests(tmp_path):
    store = TraceStore(tmp_path / "unpriced.db")

    store.save(
        ModelTrace.create(
            model="simulated-local-model",
            input_tokens=100,
            output_tokens=50,
        )
    )

    store.save(
        ModelTrace.create(
            model="unknown-model",
            input_tokens=200,
            output_tokens=100,
        )
    )

    summary = store.get_summary()

    assert summary["total_requests"] == 2
    assert summary["priced_requests"] == 0
    assert summary["unpriced_requests"] == 2
    assert summary["total_estimated_cost"] == 0.0
    assert summary["average_cost_per_1000_priced_requests"] == 0.0
