
from hamilton_assistant.context_pipeline import ContextPipeline


def test_pipeline_loads_development_prompt():
    pipeline = ContextPipeline(environment="development")

    result = pipeline.prepare(
        question="When is garbage collection?",
        history=[],
        retrieved_chunks=[],
    )

    system_message = result.assembly.messages[0]["content"]

    assert "Hamilton" in system_message
    assert "development" in system_message.lower()


def test_pipeline_loads_production_prompt():
    pipeline = ContextPipeline(environment="production")

    result = pipeline.prepare(
        question="When is garbage collection?",
        history=[],
        retrieved_chunks=[],
    )

    system_message = result.assembly.messages[0]["content"]

    assert "Hamilton" in system_message
    assert "official" in system_message.lower()


def test_pipeline_combines_memory_history_and_retrieved_information():
    pipeline = ContextPipeline(max_recent_messages=2)

    history = [
        {"role": "user", "content": "I live in Hamilton."},
        {"role": "assistant", "content": "How can I help?"},
        {"role": "user", "content": "I want recycling information."},
        {"role": "assistant", "content": "I can help with that."},
    ]

    result = pipeline.prepare(
        question="What about my previous question?",
        history=history,
        retrieved_chunks=[
            "The City provides recycling collection services."
        ],
        existing_summary="Resident is interested in recycling.",
    )

    assembly = result.assembly

    assert len(result.session_memory.messages_to_summarize) == 2
    assert len(result.session_memory.recent_messages) == 2

    assert assembly.included_memory_summary == (
        "Resident is interested in recycling."
    )

    assert len(assembly.included_history) == 2

    assert assembly.included_retrieved == [
        "The City provides recycling collection services."
    ]

    final_user_message = assembly.messages[-1]["content"]

    assert "Conversation memory:" in final_user_message
    assert "Relevant City information:" in final_user_message
    assert "Resident question:" in final_user_message


def test_pipeline_returns_older_messages_for_summarization():
    pipeline = ContextPipeline(max_recent_messages=2)

    history = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer"},
    ]

    result = pipeline.prepare(
        question="New question",
        history=history,
        retrieved_chunks=[],
    )

    assert result.session_memory.messages_to_summarize == history[:2]
    assert result.session_memory.recent_messages == history[2:]


def test_pipeline_preserves_existing_summary():
    pipeline = ContextPipeline()

    result = pipeline.prepare(
        question="What did we discuss?",
        history=[],
        retrieved_chunks=[],
        existing_summary="Resident previously asked about waste collection.",
    )

    assert result.session_memory.summary == (
        "Resident previously asked about waste collection."
    )

    assert result.assembly.included_memory_summary == (
        "Resident previously asked about waste collection."
    )
