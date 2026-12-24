
from dataclasses import dataclass, field

from hamilton_assistant.retrieval.models import HybridRankedChunk


class ContextBudgetExceededError(ValueError):
    """Raised when mandatory context cannot fit within the input budget."""


@dataclass(frozen=True)
class ContextBudget:
    """Defines the total input budget and advisory component targets."""

    max_context_tokens: int = 4800
    reserved_output_tokens: int = 800

    # Advisory targets only. These do not independently reject content.
    max_system_prompt_tokens: int = 500
    max_question_tokens: int = 150
    max_evidence_tokens: int = 2500
    max_history_tokens: int = 600
    max_memory_summary_tokens: int = 250

    @property
    def available_input_tokens(self) -> int:
        return self.max_context_tokens - self.reserved_output_tokens

    def validate(self) -> None:
        if self.max_context_tokens <= 0:
            raise ValueError("Maximum context tokens must be positive.")

        if self.reserved_output_tokens < 0:
            raise ValueError("Reserved output tokens cannot be negative.")

        if self.reserved_output_tokens >= self.max_context_tokens:
            raise ValueError(
                "Reserved output tokens must be less than maximum context tokens."
            )

        component_limits = {
            "System prompt": self.max_system_prompt_tokens,
            "Question": self.max_question_tokens,
            "Evidence": self.max_evidence_tokens,
            "History": self.max_history_tokens,
            "Memory summary": self.max_memory_summary_tokens,
        }

        for name, limit in component_limits.items():
            if limit < 0:
                raise ValueError(f"{name} token target cannot be negative.")


def estimate_tokens(text: str) -> int:
    """Estimate token usage using whitespace-separated words."""
    if not text.strip():
        return 0

    return len(text.split())


@dataclass
class ContextAssembly:
    """Contains assembled messages and an inclusion report."""

    messages: list[dict]
    included_history: list[dict]
    dropped_history: list[dict]
    included_retrieved: list[HybridRankedChunk]
    dropped_retrieved: list[HybridRankedChunk]
    included_memory_summary: str | None
    estimated_input_tokens: int
    included_retrieved_indices: list[int] = field(default_factory=list)
    dropped_retrieved_indices: list[int] = field(default_factory=list)
    source_labels: dict[str, str] = field(default_factory=dict)


class ContextAssembler:
    """Builds ordered model context within a configured input budget."""

    def __init__(self, budget: ContextBudget):
        budget.validate()
        self.budget = budget

    @staticmethod
    def _build_messages(
        system_prompt: str,
        history: list[dict],
        retrieved_chunks: list[HybridRankedChunk],
        question: str,
        memory_summary: str | None,
        source_labels: dict[str, str],
    ) -> list[dict]:
        """Build distinct messages for memory, history, evidence, and question."""

        messages = [{"role": "system", "content": system_prompt}]

        if memory_summary:
            messages.append(
                {
                    "role": "user",
                    "content": "Conversation memory:\n" + memory_summary,
                }
            )

        messages.extend(history)

        if retrieved_chunks:
            evidence_parts = []

            for result in retrieved_chunks:
                chunk = result.chunk
                label = source_labels[chunk.source_url]

                evidence_parts.append(
                    f"[{label}]\n"
                    f"Title: {chunk.title}\n"
                    f"Category: {chunk.category}\n"
                    f"Official URL: {chunk.source_url}\n"
                    f"Content:\n{chunk.content}"
                )

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Relevant City information:\n"
                        + "\n\n".join(evidence_parts)
                    ),
                }
            )

        messages.append(
            {
                "role": "user",
                "content": f"Resident question:\n{question}",
            }
        )

        return messages

    @staticmethod
    def _estimate_messages(messages: list[dict]) -> int:
        return sum(
            estimate_tokens(message["content"])
            for message in messages
        )

    @staticmethod
    def _build_source_labels(
        retrieved_chunks: list[HybridRankedChunk],
    ) -> dict[str, str]:
        """Assign stable source labels using original retrieval order."""

        source_labels: dict[str, str] = {}

        for result in retrieved_chunks:
            source_url = result.chunk.source_url

            if source_url not in source_labels:
                source_labels[source_url] = f"S{len(source_labels) + 1}"

        return source_labels

    def assemble(
        self,
        system_prompt: str,
        history: list[dict],
        retrieved_chunks: list[HybridRankedChunk],
        question: str,
        memory_summary: str = "",
    ) -> ContextAssembly:

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(memory_summary, str):
            raise TypeError("Memory summary must be a string.")

        if not isinstance(history, list):
            raise TypeError("History must be a list.")

        for message in history:
            if (
                not isinstance(message, dict)
                or message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError(
                    "History messages must have valid user or assistant "
                    "roles and non-empty text content."
                )

        if not isinstance(retrieved_chunks, list) or not all(
            isinstance(chunk, HybridRankedChunk)
            for chunk in retrieved_chunks
        ):
            raise TypeError(
                "Retrieved evidence must contain HybridRankedChunk objects."
            )

        budget = self.budget.available_input_tokens
        source_labels = self._build_source_labels(retrieved_chunks)

        # Mandatory content: preserve the complete system prompt and question.
        mandatory_messages = self._build_messages(
            system_prompt=system_prompt,
            history=[],
            retrieved_chunks=[],
            question=question,
            memory_summary=None,
            source_labels=source_labels,
        )

        if self._estimate_messages(mandatory_messages) > budget:
            raise ContextBudgetExceededError(
                "System prompt and question exceed the available input token budget."
            )

        included_retrieved: list[HybridRankedChunk] = []
        dropped_retrieved: list[HybridRankedChunk] = []
        included_retrieved_indices: list[int] = []
        dropped_retrieved_indices: list[int] = []

        included_history: list[dict] = []
        dropped_history: list[dict] = []
        included_memory_summary = None

        # Priority 1: retrieved City evidence.
        # Preserve complete chunks and original retrieval order.
        for index in range(len(retrieved_chunks) - 1, -1, -1):
            chunk = retrieved_chunks[index]

            candidate_chunks = [chunk, *included_retrieved]
            candidate_indices = [index, *included_retrieved_indices]

            candidate_messages = self._build_messages(
                system_prompt=system_prompt,
                history=[],
                retrieved_chunks=candidate_chunks,
                question=question,
                memory_summary=None,
                source_labels=source_labels,
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_retrieved = candidate_chunks
                included_retrieved_indices = candidate_indices
            else:
                dropped_retrieved.append(chunk)
                dropped_retrieved_indices.append(index)

        # Restore original retrieval order for dropped evidence reporting.
        dropped_retrieved.reverse()
        dropped_retrieved_indices.reverse()

        # Priority 2: newest contiguous conversation history.
        # Preserve complete messages and chronological order.
        for index in range(len(history) - 1, -1, -1):
            candidate_history = [
                *reversed(included_history),
                history[index],
            ]
            candidate_history.reverse()

            candidate_messages = self._build_messages(
                system_prompt=system_prompt,
                history=candidate_history,
                retrieved_chunks=included_retrieved,
                question=question,
                memory_summary=None,
                source_labels=source_labels,
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_history = candidate_history
            else:
                dropped_history = history[: index + 1]
                break

        # Priority 3: optional memory summary.
        # Include the complete summary if it fits within the remaining budget.
        summary = memory_summary.strip()

        if summary:
            candidate_messages = self._build_messages(
                system_prompt=system_prompt,
                history=included_history,
                retrieved_chunks=included_retrieved,
                question=question,
                memory_summary=summary,
                source_labels=source_labels,
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_memory_summary = summary

        messages = self._build_messages(
            system_prompt=system_prompt,
            history=included_history,
            retrieved_chunks=included_retrieved,
            question=question,
            memory_summary=included_memory_summary,
            source_labels=source_labels,
        )

        estimated_input_tokens = self._estimate_messages(messages)

        return ContextAssembly(
            messages=messages,
            included_history=included_history,
            dropped_history=dropped_history,
            included_retrieved=included_retrieved,
            dropped_retrieved=dropped_retrieved,
            included_memory_summary=included_memory_summary,
            estimated_input_tokens=estimated_input_tokens,
            included_retrieved_indices=included_retrieved_indices,
            dropped_retrieved_indices=dropped_retrieved_indices,
            source_labels=source_labels,
        )
