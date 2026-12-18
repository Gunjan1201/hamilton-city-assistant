
from dataclasses import dataclass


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
                "Reserved output tokens must be less than "
                "maximum context tokens."
            )


def estimate_tokens(text: str) -> int:
    """
    Estimate token usage using whitespace-separated words.

    This is a lightweight approximation, not an actual tokenizer.
    """
    if not text.strip():
        return 0

    return len(text.split())


@dataclass
class ContextAssembly:
    """Contains the assembled messages and an inclusion report."""

    messages: list[dict]
    included_history: list[dict]
    dropped_history: list[dict]
    included_retrieved: list[str]
    dropped_retrieved: list[str]
    included_memory_summary: str | None
    estimated_input_tokens: int


class ContextAssembler:
    """Builds an ordered context within a configured token budget."""

    def __init__(self, budget: ContextBudget):
        budget.validate()
        self.budget = budget

    def assemble(
        self,
        system_prompt: str,
        history: list[dict],
        retrieved_chunks: list[str],
        question: str,
        memory_summary: str = "",
    ) -> ContextAssembly:
        """Select and assemble context for one model request."""

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(memory_summary, str):
            raise ValueError("Memory summary must be a string.")

        if not isinstance(history, list):
            raise ValueError("History must be a list.")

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
            raise ValueError("Retrieved chunks must all be strings.")

        available_tokens = self.budget.available_input_tokens

        # System instructions and the current question are mandatory.
        mandatory_tokens = (
            estimate_tokens(system_prompt)
            + estimate_tokens(question)
        )

        if mandatory_tokens > available_tokens:
            raise ValueError(
                "System prompt and question exceed the available "
                "input token budget."
            )

        remaining_tokens = available_tokens - mandatory_tokens

        # Select retrieved information from most relevant to least
        # relevant. The input list is ordered least-to-most relevant.
        selected_retrieved_reversed = []
        dropped_retrieved_reversed = []

        for chunk in reversed(retrieved_chunks):
            chunk_tokens = estimate_tokens(chunk)

            if chunk_tokens <= remaining_tokens:
                selected_retrieved_reversed.append(chunk)
                remaining_tokens -= chunk_tokens
            else:
                dropped_retrieved_reversed.append(chunk)

        included_retrieved = list(reversed(selected_retrieved_reversed))
        dropped_retrieved = list(reversed(dropped_retrieved_reversed))

        # Include the session memory summary if budget allows.
        included_memory_summary = None

        if memory_summary.strip():
            memory_tokens = estimate_tokens(memory_summary)

            if memory_tokens <= remaining_tokens:
                included_memory_summary = memory_summary.strip()
                remaining_tokens -= memory_tokens

        # Select the newest conversation messages first.
        selected_history_reversed = []
        dropped_history_reversed = []

        for message in reversed(history):
            message_tokens = estimate_tokens(message["content"])

            if message_tokens <= remaining_tokens:
                selected_history_reversed.append(message)
                remaining_tokens -= message_tokens
            else:
                dropped_history_reversed.append(message)

        included_history = list(reversed(selected_history_reversed))
        dropped_history = list(reversed(dropped_history_reversed))

        # Assemble the final user message.
        user_content_parts = []

        if included_memory_summary:
            user_content_parts.append(
                "Conversation memory:\n" + included_memory_summary
            )

        if included_retrieved:
            user_content_parts.append(
                "Relevant City information:\n"
                + "\n\n".join(included_retrieved)
            )

        user_content_parts.append(f"Resident question:\n{question}")

        final_user_content = "\n\n".join(user_content_parts)

        messages = [
            {"role": "system", "content": system_prompt},
            *included_history,
            {"role": "user", "content": final_user_content},
        ]

        estimated_input_tokens = (
            self.budget.available_input_tokens - remaining_tokens
        )

        return ContextAssembly(
            messages=messages,
            included_history=included_history,
            dropped_history=dropped_history,
            included_retrieved=included_retrieved,
            dropped_retrieved=dropped_retrieved,
            included_memory_summary=included_memory_summary,
            estimated_input_tokens=estimated_input_tokens,
        )
