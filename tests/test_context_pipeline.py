
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.retrieval.models import HybridRankedChunk, RetrievedChunk


def make_result(
    content,
    chunk_id=1,
    source_url="https://hamilton.ca/recycling",
):
    return HybridRankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=chunk_id,
            chunk_index=0,
            content=content,
            source_url=source_url,
            title="Recycling Collection",
            category="waste",
            metadata={},
        ),
        rank=1,
        score=1.0,
    )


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

    retrieved = make_result(
        "The City provides recycling collection services."
    )

    result = pipeline.prepare(
        question="What about my previous question?",
        history=history,
        retrieved_chunks=[retrieved],
        existing_summary="Resident is interested in recycling.",
    )

    assembly = result.assembly

    assert len(result.session_memory.messages_to_summarize) == 2
    assert len(result.session_memory.recent_messages) == 2

    assert assembly.included_memory_summary == (
        "Resident is interested in recycling."
    )

    assert len(assembly.included_history) == 2
    assert assembly.included_history == history[-2:]

    assert assembly.included_retrieved == [retrieved]

    messages = assembly.messages
    contents = [message["content"] for message in messages]

    # System prompt is first.
    assert messages[0]["role"] == "system"
    assert "Hamilton" in contents[0]

    # Conversation summary is a separate message.
    summary_index = next(
        i for i, content in enumerate(contents)
        if "Conversation memory:" in content
    )

    # Recent conversation history remains separate and chronological.
    history_messages = messages[summary_index + 1:summary_index + 3]
    assert history_messages == history[-2:]

    # Retrieved City evidence is a separate message.
    evidence_index = next(
        i for i, content in enumerate(contents)
        if "Relevant City information:" in content
    )

    evidence_message = messages[evidence_index]
    assert "The City provides recycling collection services." in (
        evidence_message["content"]
    )

    # The current resident question is always the final message.
    final_message = messages[-1]
    assert final_message["role"] == "user"
    assert "Resident question:" in final_message["content"]
    assert "What about my previous question?" in final_message["content"]

    assert summary_index < evidence_index < len(messages) - 1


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


class FakeMemorySummarizer:
    """Test summarizer that does not require an external API."""

    def summarize(self, existing_summary, messages):
        new_information = " ".join(message["content"] for message in messages)

        if existing_summary:
            return f"{existing_summary} {new_information}"

        return new_information


def test_pipeline_compresses_older_messages_when_summarizer_is_configured():
    pipeline = ContextPipeline(
        max_recent_messages=2,
        memory_summarizer=FakeMemorySummarizer(),
    )

    history = [
        {"role": "user", "content": "I live in Hamilton."},
        {"role": "assistant", "content": "How can I help?"},
        {"role": "user", "content": "I need recycling information."},
        {"role": "assistant", "content": "I can help with that."},
    ]

    result = pipeline.prepare(
        question="What about recycling?",
        history=history,
        retrieved_chunks=[],
    )

    assert result.session_memory.summary == (
        "I live in Hamilton. How can I help?"
    )

    assert result.session_memory.recent_messages == history[-2:]
    assert result.session_memory.messages_to_summarize == []

    assert result.assembly.included_memory_summary == (
        "I live in Hamilton. How can I help?"
    )

    assert result.assembly.included_history == history[-2:]


def test_pipeline_compression_preserves_existing_summary():
    pipeline = ContextPipeline(
        max_recent_messages=1,
        memory_summarizer=FakeMemorySummarizer(),
    )

    result = pipeline.prepare(
        question="What did we discuss?",
        history=[
            {"role": "user", "content": "I asked about waste collection."},
            {"role": "assistant", "content": "Check the City schedule."},
        ],
        retrieved_chunks=[],
        existing_summary="Resident is interested in recycling.",
    )

    assert result.session_memory.summary.startswith(
        "Resident is interested in recycling."
    )

    assert "waste collection" in result.session_memory.summary

    assert result.session_memory.messages_to_summarize == []


def test_pipeline_keeps_pending_messages_without_summarizer():
    pipeline = ContextPipeline(max_recent_messages=1)

    history = [
        {"role": "user", "content": "Older question"},
        {"role": "assistant", "content": "Recent answer"},
    ]

    result = pipeline.prepare(
        question="New question",
        history=history,
        retrieved_chunks=[],
    )

    assert result.session_memory.messages_to_summarize == history[:1]
    assert result.session_memory.recent_messages == history[1:]
    assert result.session_memory.summary == ""
