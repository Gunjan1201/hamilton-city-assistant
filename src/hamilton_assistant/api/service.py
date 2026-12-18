import os
from collections.abc import Iterator
from typing import cast
from uuid import uuid4

from dotenv import load_dotenv

from hamilton_assistant.config import (
    ProviderName,
    get_model_config,
)
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.providers import ModelProvider, create_provider


def get_provider_name() -> ProviderName:
    """Read and validate the configured model provider."""

    load_dotenv()

    provider_name = (
        os.getenv(
            "HAMILTON_MODEL_PROVIDER",
            "local",
        )
        .strip()
        .lower()
    )

    supported_providers = {"openai", "cheap", "local"}

    if provider_name not in supported_providers:
        raise ValueError(
            f"Unsupported HAMILTON_MODEL_PROVIDER: {provider_name}. "
            "Choose one of: openai, cheap, local."
        )

    return cast(ProviderName, provider_name)


class ChatService:
    """Coordinates context preparation and model response generation."""

    def __init__(
        self,
        provider: ModelProvider,
        context_pipeline: ContextPipeline,
    ):
        self.provider = provider
        self.context_pipeline = context_pipeline

    def reply(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> dict:
        """Prepare context and generate one assistant response."""

        if not conversation_id:
            conversation_id = str(uuid4())

        context_result = self.context_pipeline.prepare(
            question=message,
            history=[],
            retrieved_chunks=[],
        )

        answer = self.provider.generate(
            context_result.assembly.messages,
            context_trace_id=context_result.context_trace_id,
        )

        return {
            "conversation_id": conversation_id,
            "answer": answer,
            "status": "completed",
        }

    def stream_reply(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> tuple[str, Iterator[str]]:
        """Prepare a conversation and return its response stream."""

        if not conversation_id:
            conversation_id = str(uuid4())

        context_result = self.context_pipeline.prepare(
            question=message,
            history=[],
            retrieved_chunks=[],
        )

        stream = self.provider.stream(
            context_result.assembly.messages,
            context_trace_id=context_result.context_trace_id,
        )

        return conversation_id, stream


def create_chat_service() -> ChatService:
    """Create the chat service using the configured provider."""

    provider_name = get_provider_name()
    model_config = get_model_config(provider_name)
    provider = create_provider(model_config)

    context_pipeline = ContextPipeline(
        environment="development",
    )

    return ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
    )
