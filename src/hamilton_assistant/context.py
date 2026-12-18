
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBudget:
    """Defines the token budget available for one model request."""

    max_context_tokens: int = 4000
    reserved_output_tokens: int = 500

    @property
    def available_input_tokens(self) -> int:
        """Return the tokens available for input messages."""

        return self.max_context_tokens - self.reserved_output_tokens

    def validate(self) -> None:
        """Validate that the budget has sensible values."""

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
