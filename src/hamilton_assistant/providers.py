
from typing import Protocol


class ModelProvider(Protocol):
    """Common interface for all model providers."""

    def generate(self, messages: list[dict]) -> str:
        ...


class SimulatedLocalProvider:
    """Simulates a local model without downloading or running one."""

    def generate(self, messages: list[dict]) -> str:
        last_message = messages[-1]["content"]

        return (
            "Simulated local response: "
            f"I received your question: {last_message}"
        )


class OpenAIProvider:
    """Calls the OpenAI Responses API."""

    def __init__(self, client, model: str, max_output_tokens: int = 500):
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, messages: list[dict]) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=messages,
            max_output_tokens=self.max_output_tokens,
        )

        return response.output_text
