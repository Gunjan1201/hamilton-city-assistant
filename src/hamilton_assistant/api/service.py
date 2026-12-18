from uuid import uuid4

from hamilton_assistant.config import get_model_config
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.providers import ModelProvider, create_provider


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


def create_chat_service() -> ChatService:
    """Create the default chat service using the simulated provider."""

    model_config = get_model_config("local")
    provider = create_provider(model_config)

    context_pipeline = ContextPipeline(
        environment="development",
    )

    return ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
    )
