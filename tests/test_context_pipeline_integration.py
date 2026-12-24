
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.providers import SimulatedLocalProvider
from hamilton_assistant.retrieval.models import HybridRankedChunk, RetrievedChunk
from hamilton_assistant.trace_store import TraceStore


def make_result():
    return HybridRankedChunk(
        chunk=RetrievedChunk(
            chunk_id=1,
            source_document_id=1,
            chunk_index=0,
            content="The City provides waste collection services.",
            source_url="https://www.hamilton.ca/waste-collection",
            title="Waste Collection",
            category="waste",
            metadata={},
        ),
        rank=1,
        score=0.95,
    )


def test_complete_context_to_model_trace_lifecycle(tmp_path):
    # Arrange: create shared trace storage.
    trace_store = TraceStore(tmp_path / "traces.db")

    pipeline = ContextPipeline(
        environment="production",
        trace_store=trace_store,
    )

    provider = SimulatedLocalProvider(
        trace_store=trace_store,
    )

    # Act: assemble the resident's request.
    result = pipeline.prepare(
        question="When is garbage collection?",
        history=[
            {
                "role": "user",
                "content": "I live in Hamilton.",
            },
            {
                "role": "assistant",
                "content": "How can I help?",
            },
        ],
        retrieved_chunks=[make_result()],
    )

    # Send the exact assembled context to the model.
    response = provider.generate(
        result.assembly.messages,
        context_trace_id=result.context_trace_id,
    )

    # Assert: a response was generated.
    assert response

    # Retrieve the saved context.
    saved_context = trace_store.get_context(result.context_trace_id)

    assert saved_context is not None

    # Verify the exact messages sent to the model were saved.
    messages = saved_context["messages"]
    assert messages == result.assembly.messages

    # Verify the system prompt remains first.
    assert messages[0]["role"] == "system"
    assert "official" in messages[0]["content"].lower()

    # Verify conversation history remains separate and ordered.
    assert messages[1] == {
        "role": "user",
        "content": "I live in Hamilton.",
    }
    assert messages[2] == {
        "role": "assistant",
        "content": "How can I help?",
    }

    # Verify City evidence has its own message.
    evidence_message = next(
        message
        for message in messages
        if "Relevant City information:" in message["content"]
    )
    assert "The City provides waste collection services." in (
        evidence_message["content"]
    )

    # Verify the resident's current question is the final message.
    final_user_message = messages[-1]

    assert final_user_message["role"] == "user"
    assert "When is garbage collection?" in final_user_message["content"]
    assert "The City provides waste collection services." not in (
        final_user_message["content"]
    )

    # Retrieve model traces associated with this context.
    model_traces = trace_store.get_by_context_trace_id(
        result.context_trace_id
    )

    assert len(model_traces) == 1

    model_trace = model_traces[0]

    assert model_trace["context_trace_id"] == result.context_trace_id
    assert model_trace["status"] == "success"
    assert model_trace["model"] == "simulated-local-model"

    # Verify the context trace ID returned by the pipeline is valid.
    assert result.context_trace_id is not None
