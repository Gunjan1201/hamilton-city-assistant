from collections.abc import Iterator
from typing import Protocol

from openai import APIConnectionError, APITimeoutError, RateLimitError

from hamilton_assistant.retry import (
    NonRetryableError,
    RetryableError,
    call_with_retry,
)


class ModelProvider(Protocol):
    """Common interface for all model providers."""

    def generate(self, messages: list[dict]) -> str:
        ...

    def stream(self, messages: list[dict]) -> Iterator[str]:
        ...

class SimulatedLocalProvider:
    """Simulates a local model without downloading or running one."""

    def generate(self, messages: list[dict]) -> str:
        last_message = messages[-1]["content"]

        return (
            "Simulated local response: "
            f"I received your question: {last_message}"
        )

    def stream(self, messages: list[dict]) -> Iterator[str]:
        response = self.generate(messages)

        for word in response.split():
            yield word + " "


class OpenAIProvider:
    """Calls the OpenAI Responses API with controlled retries."""

    def __init__(
        self,
        client,
        model: str,
        max_output_tokens: int = 500,
        max_attempts: int = 3,
    ):
        self.client = client.with_options(max_retries=0)
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts

    def generate(self, messages: list[dict]) -> str:

        def operation():
            try:
                response = self.client.responses.create(
                    model=self.model,
                    input=messages,
                    max_output_tokens=self.max_output_tokens,
                )

                return response.output_text

            except (RateLimitError, APITimeoutError, APIConnectionError) as error:
                raise RetryableError(str(error)) from error

            except Exception as error:
                raise NonRetryableError(str(error)) from error

        return call_with_retry(
            operation,
            max_attempts=self.max_attempts,
        )

    def stream(self, messages: list[dict]) -> Iterator[str]:
        with self.client.responses.stream(
            model=self.model,
            input=messages,
            max_output_tokens=self.max_output_tokens,
        ) as stream:
            for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
