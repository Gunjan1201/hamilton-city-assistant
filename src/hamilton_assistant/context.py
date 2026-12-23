
from dataclasses import dataclass, field


class ContextBudgetExceededError(ValueError):
    """Raised when mandatory context cannot fit within the input budget."""


@dataclass(frozen=True)
class ContextBudget:
    """Defines the token budget available for one model request."""

    max_context_tokens: int = 4000
    reserved_output_tokens: int = 500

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
    included_retrieved: list[str]
    dropped_retrieved: list[str]
    included_memory_summary: str | None
    estimated_input_tokens: int
    included_retrieved_indices: list[int] = field(default_factory=list)
    dropped_retrieved_indices: list[int] = field(default_factory=list)


class ContextAssembler:
    """Builds an ordered context within a configured token budget."""

    def __init__(self, budget: ContextBudget):
        budget.validate()
        self.budget = budget

    @staticmethod
    def _build_messages(
        system_prompt: str,
        history: list[dict],
        retrieved_chunks: list[str],
        question: str,
        memory_summary: str | None,
    ) -> list[dict]:
        user_content_parts = []

        if memory_summary:
            user_content_parts.append("Conversation memory:\n" + memory_summary)

        if retrieved_chunks:
            user_content_parts.append(
                "Relevant City information:\n" + "\n\n".join(retrieved_chunks)
            )

        user_content_parts.append(f"Resident question:\n{question}")

        return [
            {"role": "system", "content": system_prompt},
            *history,
            {
                "role": "user",
                "content": "\n\n".join(user_content_parts),
            },
        ]

    @staticmethod
    def _estimate_messages(messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"]) for message in messages)

    def assemble(
        self,
        system_prompt: str,
        history: list[dict],
        retrieved_chunks: list[str],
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
            isinstance(chunk, str) for chunk in retrieved_chunks
        ):
            raise TypeError("Retrieved chunks must all be strings.")

        budget = self.budget.available_input_tokens

        # Mandatory content must fit before optional context is considered.
        mandatory_messages = self._build_messages(
            system_prompt,
            [],
            [],
            question,
            None,
        )

        mandatory_tokens = self._estimate_messages(mandatory_messages)

        if mandatory_tokens > budget:
            raise ContextBudgetExceededError(
                "System prompt and question exceed the available input token budget."
            )

        included_retrieved = []
        dropped_retrieved = []
        included_retrieved_indices = []
        dropped_retrieved_indices = []

        included_history = []
        dropped_history = []

        included_memory_summary = None

        # Priority 1: Most relevant retrieved information.
        # Input is ordered least-to-most relevant.
        # Keep original indices so duplicate chunk text remains distinguishable.
        for index in range(len(retrieved_chunks) - 1, -1, -1):
            chunk = retrieved_chunks[index]

            candidate_chunks = [chunk, *included_retrieved]
            candidate_indices = [index, *included_retrieved_indices]

            candidate_messages = self._build_messages(
                system_prompt,
                [],
                list(reversed(candidate_chunks)),
                question,
                None,
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_retrieved = candidate_chunks
                included_retrieved_indices = candidate_indices
            else:
                dropped_retrieved.append(chunk)
                dropped_retrieved_indices.append(index)

        included_retrieved.reverse()
        included_retrieved_indices.reverse()

        dropped_retrieved.reverse()
        dropped_retrieved_indices.reverse()

        # Priority 2: Session memory.
        if memory_summary.strip():
            candidate_messages = self._build_messages(
                system_prompt,
                [],
                included_retrieved,
                question,
                memory_summary.strip(),
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_memory_summary = memory_summary.strip()

        # Priority 3: Recent conversation history.
        # Stop at the first message that does not fit.
        for index in range(len(history) - 1, -1, -1):
            candidate_history = [
                *reversed(included_history),
                history[index],
            ]

            candidate_messages = self._build_messages(
                system_prompt,
                candidate_history,
                included_retrieved,
                question,
                included_memory_summary,
            )

            if self._estimate_messages(candidate_messages) <= budget:
                included_history = list(reversed(candidate_history))
            else:
                dropped_history = history[: index + 1]
                break

        messages = self._build_messages(
            system_prompt,
            included_history,
            included_retrieved,
            question,
            included_memory_summary,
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
        )
