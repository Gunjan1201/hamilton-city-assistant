
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class SessionMemory:
    """Represents the compact memory for one conversation session."""

    summary: str = ""
    recent_messages: list[dict] = field(default_factory=list)
    messages_to_summarize: list[dict] = field(default_factory=list)


class MemorySummarizer(Protocol):
    """Interface for interchangeable conversation summarizers."""

    def summarize(
        self,
        existing_summary: str,
        messages: list[dict],
    ) -> str:
        """Return an updated summary of the conversation."""
        ...


class SessionMemoryManager:
    """Separates recent messages and compresses older conversation history."""

    def __init__(self, max_recent_messages: int = 6):
        if max_recent_messages <= 0:
            raise ValueError("Maximum recent messages must be positive.")

        self.max_recent_messages = max_recent_messages

    def prepare(
        self,
        history: list[dict],
        existing_summary: str = "",
    ) -> SessionMemory:
        """Separate recent messages from older messages."""

        if not isinstance(history, list):
            raise ValueError("Conversation history must be a list.")

        if not isinstance(existing_summary, str):
            raise ValueError("Existing summary must be a string.")

        if any(
            not isinstance(message, dict)
            or message.get("role") not in {"user", "assistant"}
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in history
        ):
            raise ValueError("History contains an invalid message.")

        split_index = max(
            0,
            len(history) - self.max_recent_messages,
        )

        older_messages = history[:split_index]
        recent_messages = history[split_index:]

        return SessionMemory(
            summary=existing_summary.strip(),
            recent_messages=recent_messages.copy(),
            messages_to_summarize=older_messages.copy(),
        )

    def compress(
        self,
        memory: SessionMemory,
        summarizer: MemorySummarizer,
    ) -> SessionMemory:
        """
        Compress older messages into an updated session summary.

        The summarizer is injected so the memory manager does not depend
        on a particular LLM provider.
        """

        if not isinstance(memory, SessionMemory):
            raise ValueError("Memory must be a SessionMemory instance.")

        if not isinstance(memory.summary, str):
            raise ValueError("Memory summary must be a string.")

        if not isinstance(memory.recent_messages, list):
            raise ValueError("Recent messages must be a list.")

        if not isinstance(memory.messages_to_summarize, list):
            raise ValueError("Messages to summarize must be a list.")

        if not memory.messages_to_summarize:
            return SessionMemory(
                summary=memory.summary,
                recent_messages=memory.recent_messages.copy(),
                messages_to_summarize=[],
            )

        if not hasattr(summarizer, "summarize"):
            raise ValueError(
                "Summarizer must implement a summarize method."
            )

        updated_summary = summarizer.summarize(
            existing_summary=memory.summary,
            messages=memory.messages_to_summarize.copy(),
        )

        if not isinstance(updated_summary, str) or not updated_summary.strip():
            raise ValueError(
                "Summarizer must return a non-empty string."
            )

        return SessionMemory(
            summary=updated_summary.strip(),
            recent_messages=memory.recent_messages.copy(),
            messages_to_summarize=[],
        )
