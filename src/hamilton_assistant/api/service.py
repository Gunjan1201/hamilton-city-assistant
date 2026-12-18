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
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)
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
    """Coordinates conversation history, persistence, and model responses."""

    def __init__(
        self,
        provider: ModelProvider,
        context_pipeline: ContextPipeline,
        repository: ConversationRepository | None = None,
    ):
        self.provider = provider
        self.context_pipeline = context_pipeline
        self.repository = repository

    def _prepare_conversation(
        self,
        message: str,
        conversation_id: str | None,
    ) -> tuple[str, list[dict]]:
        """Resolve a conversation and load its previous messages."""

        if self.repository is None:
            return conversation_id or str(uuid4()), []

        if conversation_id is None:
            conversation_id = self.repository.create_conversation()
        elif not self.repository.conversation_exists(conversation_id):
            raise ValueError("Conversation was not found.")

        stored_history = self.repository.get_history(conversation_id)

        # Only role and content are needed by the context pipeline.
        history = [
            {
                "role": item["role"],
                "content": item["content"],
            }
            for item in stored_history
        ]

        return conversation_id, history

    def reply(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> dict:
        """Load history, generate a response, and persist the completed turn."""

        conversation_id, history = self._prepare_conversation(
            message,
            conversation_id,
        )

        context_result = self.context_pipeline.prepare(
            question=message,
            history=history,
            retrieved_chunks=[],
        )

        answer = self.provider.generate(
            context_result.assembly.messages,
            context_trace_id=context_result.context_trace_id,
        )

        if self.repository is not None:
            self.repository.save_turn(
                conversation_id=conversation_id,
                user_message=message,
                assistant_message=answer,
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
        """Stream a response and persist the completed or interrupted turn."""

        conversation_id, history = self._prepare_conversation(
            message,
            conversation_id,
        )

        context_result = self.context_pipeline.prepare(
            question=message,
            history=history,
            retrieved_chunks=[],
        )

        provider_stream = self.provider.stream(
            context_result.assembly.messages,
            context_trace_id=context_result.context_trace_id,
        )

        if self.repository is None:
            return conversation_id, provider_stream

        def persisted_stream() -> Iterator[str]:
            chunks: list[str] = []
            completed = False

            try:
                for chunk in provider_stream:
                    chunks.append(chunk)
                    yield chunk

                completed = True

            finally:
                try:
                    assistant_message = "".join(chunks)

                    if completed:
                        if assistant_message:
                            self.repository.save_turn(
                                conversation_id=conversation_id,
                                user_message=message,
                                assistant_message=assistant_message,
                            )
                        else:
                            self.repository.save_message(
                                conversation_id=conversation_id,
                                role="user",
                                content=message,
                            )
                    else:
                        self.repository.save_streamed_turn(
                            conversation_id=conversation_id,
                            user_message=message,
                            assistant_message=assistant_message,
                        )

                finally:
                    close = getattr(provider_stream, "close", None)
                    if close is not None:
                        close()

        return conversation_id, persisted_stream()


def create_chat_service() -> ChatService:
    """Create the chat service using the configured provider and database."""

    provider_name = get_provider_name()
    model_config = get_model_config(provider_name)
    provider = create_provider(model_config)

    context_pipeline = ContextPipeline(
        environment="development",
    )

    repository = ConversationRepository()

    return ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
        repository=repository,
    )
