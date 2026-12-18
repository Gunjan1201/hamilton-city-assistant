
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
