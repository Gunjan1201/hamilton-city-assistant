
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.retrieval.models import HybridRankedChunk, RetrievedChunk
from hamilton_assistant.trace_store import TraceStore
from hamilton_assistant.tracing import ContextTrace, ModelTrace


def make_result(
    content,
    chunk_id=1,
    source_url="https://hamilton.ca/waste-collection",
):
    return HybridRankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=chunk_id,
            chunk_index=0,
            content=content,
            source_url=source_url,
            title="Waste Collection",
            category="waste",
            metadata={"section": "Collection schedule"},
        ),
        rank=1,
        score=0.95,
    )


def test_pipeline_saves_context_trace(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    pipeline = ContextPipeline(
        trace_store=store,
    )

    retrieved = make_result(
        "The City provides waste collection services."
    )

    result = pipeline.prepare(
        question="When is garbage collection?",
        history=[],
        retrieved_chunks=[retrieved],
        existing_summary="Resident is interested in waste collection.",
    )

    assert result.context_trace_id is not None

    saved_trace = store.get_context(result.context_trace_id)

    assert saved_trace is not None
    assert saved_trace["messages"] == result.assembly.messages

    saved_evidence = saved_trace["included_retrieved"]
    assert len(saved_evidence) == 1

    saved_chunk = saved_evidence[0]["chunk"]
    assert saved_chunk["chunk_id"] == 1
    assert saved_chunk["source_document_id"] == 1
    assert saved_chunk["content"] == (
        "The City provides waste collection services."
    )
    assert saved_chunk["source_url"] == (
        "https://hamilton.ca/waste-collection"
    )
    assert saved_chunk["title"] == "Waste Collection"
    assert saved_chunk["category"] == "waste"
    assert saved_chunk["metadata"] == {
        "section": "Collection schedule"
    }

    assert saved_evidence[0]["rank"] == 1
    assert saved_evidence[0]["score"] == 0.95

    assert saved_trace["included_memory_summary"] == (
        "Resident is interested in waste collection."
    )


def test_pipeline_does_not_save_trace_without_store():
    pipeline = ContextPipeline()

    result = pipeline.prepare(
        question="Hello?",
        history=[],
        retrieved_chunks=[],
    )

    assert result.context_trace_id is None


def test_context_trace_preserves_dropped_information(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    pipeline = ContextPipeline(
        trace_store=store,
        max_recent_messages=1,
    )

    history = [
        {"role": "user", "content": "Older question"},
        {"role": "assistant", "content": "Older answer"},
        {"role": "user", "content": "Recent question"},
    ]

    result = pipeline.prepare(
        question="What did we discuss?",
        history=history,
        retrieved_chunks=[],
    )

    saved_trace = store.get_context(result.context_trace_id)

    assert saved_trace is not None
    assert saved_trace["included_history"] == (
        result.assembly.included_history
    )
    assert saved_trace["dropped_history"] == (
        result.assembly.dropped_history
    )


def test_get_context_returns_none_for_unknown_id(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    assert store.get_context("unknown-trace-id") is None


def test_existing_model_trace_storage_still_works(tmp_path):
    store = TraceStore(tmp_path / "traces.db")

    trace = ModelTrace.create(
        model="test-model",
        input_tokens=100,
        output_tokens=50,
        latency_ms=120.5,
        estimated_cost=0.001,
        status="success",
    )

    store.save(trace)

    traces = store.get_all()
    summary = store.get_summary()

    assert len(traces) == 1
    assert traces[0]["model"] == "test-model"
    assert summary["total_requests"] == 1
    assert summary["successful_requests"] == 1


def test_context_trace_can_be_created():
    pipeline = ContextPipeline()

    result = pipeline.prepare(
        question="What services does Hamilton provide?",
        history=[],
        retrieved_chunks=[],
    )

    trace = ContextTrace.create(result.assembly)

    assert trace.trace_id
    assert trace.messages == result.assembly.messages
    assert trace.estimated_input_tokens == (
        result.assembly.estimated_input_tokens
    )
