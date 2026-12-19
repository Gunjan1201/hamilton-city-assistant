from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from typing import Protocol

from openai import (
    APIConnectionError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from hamilton_assistant.config import ModelConfig
from hamilton_assistant.pricing import calculate_cost
from hamilton_assistant.retry import (
    NonRetryableError,
    RetryableError,
    call_with_retry,
)
from hamilton_assistant.trace_store import TraceStore
from hamilton_assistant.tracing import ModelTrace


@dataclass(frozen=True)
class ModelUsage:
    """Token usage and estimated cost for one model request."""

    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: Decimal | None


class ModelProvider(Protocol):
    """Common interface for all model providers."""

    def generate(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> str: ...

    def stream(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> Iterator[str]: ...


class SimulatedLocalProvider:
    """Simulates a local model without downloading or running one."""

    def __init__(self, trace_store: TraceStore | None = None):
        self.trace_store = trace_store
        self.model = "simulated-local-model"

    def _generate_response(self, messages: list[dict]) -> str:
        last_message = messages[-1]["content"]

        return f"Simulated local response: I received your question: {last_message}"

    def _save_trace(
        self,
        messages: list[dict],
        response: str,
        latency_ms: float,
        context_trace_id: str | None = None,
    ) -> None:
        if self.trace_store is None:
            return

        input_tokens = sum(
            len(str(message.get("content", "")).split()) for message in messages
        )
        output_tokens = len(response.split())

        trace = ModelTrace.create(
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost=None,
            status="success",
            context_trace_id=context_trace_id,
        )

        self.trace_store.save(trace)

    def generate(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> str:
        start_time = perf_counter()

        response = self._generate_response(messages)

        latency_ms = (perf_counter() - start_time) * 1000
        self._save_trace(
            messages,
            response,
            latency_ms,
            context_trace_id,
        )
        if usage_callback is not None:
            usage_callback(
                ModelUsage(
                    model=self.model,
                    input_tokens=sum(
                        len(str(message.get("content", "")).split())
                        for message in messages
                    ),
                    output_tokens=len(response.split()),
                    estimated_cost_usd=None,
                )
            )

        return response

    def stream(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> Iterator[str]:
        start_time = perf_counter()

        response = self._generate_response(messages)

        for word in response.split():
            yield word + " "

        latency_ms = (perf_counter() - start_time) * 1000
        self._save_trace(
            messages,
            response,
            latency_ms,
            context_trace_id,
        )

        if usage_callback is not None:
            usage_callback(
                ModelUsage(
                    model=self.model,
                    input_tokens=sum(
                        len(str(message.get("content", "")).split())
                        for message in messages
                    ),
                    output_tokens=len(response.split()),
                    estimated_cost_usd=None,
                )
            )


class OpenAIProvider:
    """Calls the OpenAI Responses API with retries and request tracing."""

    def __init__(
        self,
        client,
        model: str,
        max_output_tokens: int = 500,
        max_attempts: int = 3,
        trace_store: TraceStore | None = None,
    ):
        self.client = client.with_options(max_retries=0)
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts
        self.trace_store = trace_store

    def generate(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> str:
        start_time = perf_counter()

        def operation():
            try:
                return self.client.responses.create(
                    model=self.model,
                    input=messages,
                    max_output_tokens=self.max_output_tokens,
                )

            except (
                RateLimitError,
                APITimeoutError,
                APIConnectionError,
            ) as error:
                raise RetryableError(str(error)) from error

            except Exception as error:
                raise NonRetryableError(str(error)) from error

        try:
            response = call_with_retry(
                operation,
                max_attempts=self.max_attempts,
            )

            latency_ms = (perf_counter() - start_time) * 1000

            usage = getattr(response, "usage", None)

            input_tokens = getattr(usage, "input_tokens", 0) or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0

            if usage_callback is not None and usage is not None:
                usage_callback(
                    ModelUsage(
                        model=self.model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        estimated_cost_usd=calculate_cost(
                            model=self.model,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                        ),
                    )
                )

            if self.trace_store is not None:
                estimated_cost = calculate_cost(
                    model=self.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

                trace = ModelTrace.create(
                    model=self.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    estimated_cost=estimated_cost,
                    status="success",
                    context_trace_id=context_trace_id,
                )

                self.trace_store.save(trace)

            return response.output_text

        except Exception:
            latency_ms = (perf_counter() - start_time) * 1000

            if self.trace_store is not None:
                trace = ModelTrace.create(
                    model=self.model,
                    latency_ms=latency_ms,
                    status="error",
                    context_trace_id=context_trace_id,
                )

                self.trace_store.save(trace)

            raise

    def stream(
        self,
        messages: list[dict],
        *,
        context_trace_id: str | None = None,
        usage_callback: Callable[[ModelUsage], None] | None = None,
    ) -> Iterator[str]:
        start_time = perf_counter()

        try:
            with self.client.responses.stream(
                model=self.model,
                input=messages,
                max_output_tokens=self.max_output_tokens,
            ) as stream:
                for event in stream:
                    if event.type == "response.output_text.delta":
                        yield event.delta

                response = stream.get_final_response()

            latency_ms = (perf_counter() - start_time) * 1000

            usage = getattr(response, "usage", None)

            input_tokens = getattr(usage, "input_tokens", 0) or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0

            if usage_callback is not None and usage is not None:
                usage_callback(
                    ModelUsage(
                        model=self.model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        estimated_cost_usd=calculate_cost(
                            model=self.model,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                        ),
                    )
                )

            if self.trace_store is not None:
                estimated_cost = calculate_cost(
                    model=self.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

                trace = ModelTrace.create(
                    model=self.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    estimated_cost=estimated_cost,
                    status="success",
                    context_trace_id=context_trace_id,
                )

                self.trace_store.save(trace)

        except Exception:
            latency_ms = (perf_counter() - start_time) * 1000

            if self.trace_store is not None:
                trace = ModelTrace.create(
                    model=self.model,
                    latency_ms=latency_ms,
                    status="error",
                    context_trace_id=context_trace_id,
                )

                self.trace_store.save(trace)

            raise


def create_provider(
    config: ModelConfig,
    client=None,
    trace_store: TraceStore | None = None,
) -> ModelProvider:
    """Create a provider based on the selected model configuration."""

    if config.provider == "local":
        return SimulatedLocalProvider(trace_store=trace_store)

    if config.provider in ("openai", "cheap"):
        if client is None:
            client = OpenAI()

        return OpenAIProvider(
            client=client,
            model=config.model,
            max_output_tokens=config.max_output_tokens,
            trace_store=trace_store,
        )

    raise ValueError(f"Unsupported provider: {config.provider}")
