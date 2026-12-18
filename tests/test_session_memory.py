
import pytest

from hamilton_assistant.session_memory import (
    SessionMemoryManager,
)


def test_default_recent_message_limit():
    manager = SessionMemoryManager()

    assert manager.max_recent_messages == 6


def test_reject_zero_recent_message_limit():
    with pytest.raises(ValueError):
        SessionMemoryManager(max_recent_messages=0)


def test_preserves_recent_messages():
    manager = SessionMemoryManager(max_recent_messages=2)

    history = [
        {"role": "user", "content": "Question one"},
        {"role": "assistant", "content": "Answer one"},
        {"role": "user", "content": "Question two"},
        {"role": "assistant", "content": "Answer two"},
    ]

    memory = manager.prepare(history)

    assert memory.recent_messages == history[-2:]


def test_identifies_older_messages_for_summarization():
    manager = SessionMemoryManager(max_recent_messages=2)

    history = [
        {"role": "user", "content": "Question one"},
        {"role": "assistant", "content": "Answer one"},
        {"role": "user", "content": "Question two"},
        {"role": "assistant", "content": "Answer two"},
    ]

    memory = manager.prepare(history)

    assert memory.messages_to_summarize == history[:2]


def test_preserves_existing_summary():
    manager = SessionMemoryManager(max_recent_messages=2)

    memory = manager.prepare(
        history=[
            {"role": "user", "content": "Question one"},
            {"role": "assistant", "content": "Answer one"},
            {"role": "user", "content": "Question two"},
        ],
        existing_summary="Resident previously asked about waste collection.",
    )

    assert memory.summary == (
        "Resident previously asked about waste collection."
    )


def test_handles_short_conversation():
    manager = SessionMemoryManager(max_recent_messages=6)

    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello!"},
    ]

    memory = manager.prepare(history)

    assert memory.messages_to_summarize == []
    assert memory.recent_messages == history


def test_rejects_invalid_history_message():
    manager = SessionMemoryManager()

    with pytest.raises(ValueError):
        manager.prepare([
            {"role": "system", "content": "Unexpected instruction"}
        ])


def test_rejects_non_string_summary():
    manager = SessionMemoryManager()

    with pytest.raises(ValueError):
        manager.prepare([], existing_summary=123)


class FakeMemorySummarizer:
    """Deterministic summarizer for testing without API calls."""

    def summarize(self, existing_summary, messages):
        conversation = " ".join(
            message["content"] for message in messages
        )

        if existing_summary:
            return f"{existing_summary} {conversation}"

        return conversation


def test_compresses_older_messages():
    manager = SessionMemoryManager(max_recent_messages=2)

    history = [
        {"role": "user", "content": "I need garbage collection information."},
        {"role": "assistant", "content": "Check the City collection schedule."},
        {"role": "user", "content": "What about recycling?"},
        {"role": "assistant", "content": "Recycling has a separate schedule."},
    ]

    memory = manager.prepare(history)

    compressed = manager.compress(
        memory,
        FakeMemorySummarizer(),
    )

    assert compressed.summary == (
        "I need garbage collection information. "
        "Check the City collection schedule."
    )
    assert compressed.recent_messages == history[-2:]
    assert compressed.messages_to_summarize == []


def test_compression_preserves_existing_summary():
    manager = SessionMemoryManager(max_recent_messages=1)

    memory = manager.prepare(
        history=[
            {"role": "user", "content": "I asked about garbage collection."},
            {"role": "assistant", "content": "Check the City website."},
        ],
        existing_summary="Resident previously asked about recycling.",
    )

    compressed = manager.compress(
        memory,
        FakeMemorySummarizer(),
    )

    assert compressed.summary.startswith(
        "Resident previously asked about recycling."
    )
    assert "garbage collection" in compressed.summary


def test_compression_does_not_call_summarizer_without_older_messages():
    class UnexpectedSummarizer:
        def summarize(self, existing_summary, messages):
            raise AssertionError("Summarizer should not be called.")

    manager = SessionMemoryManager(max_recent_messages=6)

    memory = manager.prepare(
        history=[
            {"role": "user", "content": "Hello"},
        ],
        existing_summary="Existing conversation summary.",
    )

    compressed = manager.compress(
        memory,
        UnexpectedSummarizer(),
    )

    assert compressed.summary == "Existing conversation summary."
    assert compressed.recent_messages == memory.recent_messages
    assert compressed.messages_to_summarize == []


def test_rejects_summarizer_without_summarize_method():
    manager = SessionMemoryManager(max_recent_messages=1)

    memory = manager.prepare([
        {"role": "user", "content": "Older message"},
        {"role": "assistant", "content": "Recent message"},
    ])

    with pytest.raises(ValueError):
        manager.compress(memory, object())


def test_rejects_empty_summarizer_result():
    class EmptySummarizer:
        def summarize(self, existing_summary, messages):
            return " "

    manager = SessionMemoryManager(max_recent_messages=1)

    memory = manager.prepare([
        {"role": "user", "content": "Older message"},
        {"role": "assistant", "content": "Recent message"},
    ])

    with pytest.raises(ValueError):
        manager.compress(memory, EmptySummarizer())
