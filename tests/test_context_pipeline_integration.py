
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.providers import SimulatedLocalProvider
from hamilton_assistant.trace_store import TraceStore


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
        retrieved_chunks=[
            "The City provides waste collection services."
        ],
    )

    # Send the exact assembled context to the model.
    response = provider.generate(
        result.assembly.messages,
        context_trace_id=result.context_trace_id,
    )

    # Assert: a response was generated.
    assert response

    # Retrieve the saved context.
    saved_context = trace_store.get_context(
        result.context_trace_id
    )

    assert saved_context is not None

    # Verify the exact messages sent to the model were saved.
    assert saved_context["messages"] == result.assembly.messages

    # Verify the context contains the expected information.
    assert "official" in saved_context["messages"][0]["content"].lower()

    final_user_message = saved_context["messages"][-1]["content"]

    assert "When is garbage collection?" in final_user_message
    assert "The City provides waste collection services." in final_user_message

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
