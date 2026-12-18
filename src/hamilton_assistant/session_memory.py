
from dataclasses import dataclass, field


@dataclass
class SessionMemory:
    """Represents the compact memory for one conversation session."""

    summary: str = ""
    recent_messages: list[dict] = field(default_factory=list)
    messages_to_summarize: list[dict] = field(default_factory=list)


class SessionMemoryManager:
    """Separates older conversation messages from recent messages."""

    def __init__(self, max_recent_messages: int = 6):
        if max_recent_messages <= 0:
            raise ValueError("Maximum recent messages must be positive.")

        self.max_recent_messages = max_recent_messages

    def prepare(
        self,
        history: list[dict],
        existing_summary: str = "",
    ) -> SessionMemory:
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
