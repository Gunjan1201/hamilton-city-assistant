import os
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import cast
from uuid import uuid4

from dotenv import load_dotenv

from hamilton_assistant.api.answer_generation import (
    NO_EVIDENCE_RESPONSE,
    format_retrieved_evidence,
    get_included_sources,
    select_cited_sources,
)
from hamilton_assistant.config import (
    ModelConfig,
    ProviderName,
    get_model_config,
)
from hamilton_assistant.context import ContextBudgetExceededError
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)
from hamilton_assistant.db.quota_repository import (
    QuotaRepository,
)
from hamilton_assistant.providers import (
    ModelProvider,
    ModelUsage,
    create_provider,
)
from hamilton_assistant.retrieval.retrieval_service import RetrievalService

DEFAULT_DAILY_TOKEN_LIMIT = 100_000
DEFAULT_RETRIEVAL_LIMIT = 5


class ConversationNotFoundError(ValueError):
    """Raised when a requested conversation does not exist."""


class ManagedStream:
    """Ensure stream cleanup runs even if iteration never starts."""

    def __init__(
        self,
        iterator: Iterator[str],
        cleanup: Callable[[], None],
    ):
        self._iterator = iterator
        self._cleanup = cleanup
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self._closed:
            raise StopIteration

        try:
            return next(self._iterator)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True

        try:
            close = getattr(self._iterator, "close", None)
            if close is not None:
                close()
        finally:
            self._cleanup()


def get_provider_name() -> ProviderName:
    """Read and validate the configured model provider."""

    load_dotenv()

    provider_name = os.getenv("HAMILTON_MODEL_PROVIDER", "local").strip().lower()

    supported_providers = {"openai", "cheap", "local"}

    if provider_name not in supported_providers:
        raise ValueError(
            f"Unsupported HAMILTON_MODEL_PROVIDER: {provider_name}. "
            "Choose one of: openai, cheap, local."
        )

    return cast(ProviderName, provider_name)


def get_daily_token_limit() -> int:
    """Read the configured daily token limit."""

    load_dotenv()

    raw_limit = os.getenv(
        "HAMILTON_DAILY_TOKEN_LIMIT",
        str(DEFAULT_DAILY_TOKEN_LIMIT),
    )

    try:
        limit = int(raw_limit)
    except ValueError:
        raise ValueError(
            "HAMILTON_DAILY_TOKEN_LIMIT must be a positive integer."
        ) from None

    if limit <= 0:
        raise ValueError("HAMILTON_DAILY_TOKEN_LIMIT must be a positive integer.")

    return limit


class ChatService:
    """Coordinates retrieval, conversations, generation, and quota accounting."""

    def __init__(
        self,
        provider: ModelProvider,
        context_pipeline: ContextPipeline,
        repository: ConversationRepository | None = None,
        quota_repository: QuotaRepository | None = None,
        model_config: ModelConfig | None = None,
        user_id: str = "anonymous",
        tenant_id: str = "hamilton-city",
        daily_token_limit: int = DEFAULT_DAILY_TOKEN_LIMIT,
        retrieval_service: RetrievalService | None = None,
        retrieval_limit: int = DEFAULT_RETRIEVAL_LIMIT,
    ):
        self.provider = provider
        self.context_pipeline = context_pipeline
        self.repository = repository
        self.quota_repository = quota_repository
        self.model_config = model_config
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.daily_token_limit = daily_token_limit
        self.retrieval_service = retrieval_service
        self.retrieval_limit = retrieval_limit

        if daily_token_limit <= 0:
            raise ValueError("Daily token limit must be positive.")

        if retrieval_limit <= 0:
            raise ValueError("Retrieval limit must be positive.")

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
            raise ConversationNotFoundError("Conversation was not found.")

        stored_history = self.repository.get_history(conversation_id)

        history = [
            {
                "role": item["role"],
                "content": item["content"],
            }
            for item in stored_history
        ]

        return conversation_id, history

    def _prepare_context(
        self,
        message: str,
        history: list[dict],
    ) -> tuple[object | None, list[dict[str, str]], bool]:
        """Retrieve evidence, assemble context, and prepare citations."""

        retrieved_chunks = []
        evidence_sources: dict[str, dict[str, str]] = {}

        if self.retrieval_service is not None:
            results = self.retrieval_service.retrieve(
                message,
                limit=self.retrieval_limit,
            )

            retrieved_chunks, evidence_sources = format_retrieved_evidence(results)

        try:
            context_result = self.context_pipeline.prepare(
                question=message,
                history=history,
                retrieved_chunks=retrieved_chunks,
            )
        except ContextBudgetExceededError:
            return None, [], False

        citations = get_included_sources(
            context_result.assembly.included_retrieved,
            evidence_sources,
        )

        retrieval_enabled = self.retrieval_service is not None

        has_evidence = not retrieval_enabled or bool(
            context_result.assembly.included_retrieved
        )

        return context_result, citations, has_evidence

    def _reserve_quota(
        self,
        messages: list[dict],
    ) -> str | None:
        """Reserve an estimated prompt and output budget."""

        if self.quota_repository is None:
            return None

        estimated_input_tokens = sum(
            len(str(message.get("content", "")).split()) for message in messages
        )

        max_output_tokens = (
            self.model_config.max_output_tokens
            if self.model_config is not None
            else 500
        )

        estimated_tokens = estimated_input_tokens + max_output_tokens

        reservation = self.quota_repository.reserve_tokens(
            user_id=self.user_id,
            estimated_tokens=max(1, estimated_tokens),
            daily_limit_tokens=self.daily_token_limit,
            tenant_id=self.tenant_id,
        )

        return reservation["request_id"]

    def _create_usage_callback(
        self,
        request_id: str | None,
        conversation_id: str,
    ):
        """Create an isolated usage callback for one request."""

        state = {
            "attempted": False,
            "settled": False,
        }

        def record_usage(usage: ModelUsage) -> None:
            if request_id is None or self.quota_repository is None:
                return

            state["attempted"] = True

            cost = usage.estimated_cost_usd

            if cost is not None:
                cost = Decimal(str(cost))

            self.quota_repository.settle_tokens(
                request_id=request_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                model=usage.model,
                estimated_cost_usd=cost,
                tenant_id=self.tenant_id,
                conversation_id=conversation_id,
                status="success",
            )

            state["settled"] = True

        return record_usage, state

    def _release_reservation(
        self,
        request_id: str | None,
        callback_state: dict,
    ) -> None:
        """Release a reservation only when usage settlement was not attempted."""

        if (
            request_id is None
            or self.quota_repository is None
            or callback_state["attempted"]
        ):
            return

        self.quota_repository.release_tokens(
            request_id=request_id,
            tenant_id=self.tenant_id,
        )

    def reply(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> dict:
        """Generate a grounded response and persist the conversation."""

        conversation_id, history = self._prepare_conversation(
            message,
            conversation_id,
        )

        context_result, citations, has_evidence = self._prepare_context(
            message,
            history,
        )

        if not has_evidence:
            answer = NO_EVIDENCE_RESPONSE

            if self.repository is not None:
                self.repository.save_turn(
                    conversation_id=conversation_id,
                    user_message=message,
                    assistant_message=answer,
                )

            return {
                "conversation_id": conversation_id,
                "answer": answer,
                "sources": [],
                "status": "completed",
            }

        messages = context_result.assembly.messages

        request_id = self._reserve_quota(messages)

        usage_callback, callback_state = self._create_usage_callback(
            request_id,
            conversation_id,
        )

        try:
            answer = self.provider.generate(
                messages,
                context_trace_id=context_result.context_trace_id,
                usage_callback=usage_callback,
            )

        except Exception:
            self._release_reservation(request_id, callback_state)
            raise

        citations = select_cited_sources(answer, citations)

        if self.repository is not None:
            self.repository.save_turn(
                conversation_id=conversation_id,
                user_message=message,
                assistant_message=answer,
            )

        return {
            "conversation_id": conversation_id,
            "answer": answer,
            "sources": citations,
            "status": "completed",
        }

    def stream_reply_with_sources(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> tuple[str, Iterator[str], list[dict[str, str]]]:
        """Stream a response and return its source citations."""

        conversation_id, history = self._prepare_conversation(
            message,
            conversation_id,
        )

        context_result, citations, has_evidence = self._prepare_context(
            message,
            history,
        )

        if not has_evidence:

            def no_evidence_stream() -> Iterator[str]:
                if self.repository is not None:
                    self.repository.save_turn(
                        conversation_id=conversation_id,
                        user_message=message,
                        assistant_message=NO_EVIDENCE_RESPONSE,
                    )

                yield NO_EVIDENCE_RESPONSE

            return conversation_id, no_evidence_stream(), []

        messages = context_result.assembly.messages

        request_id = self._reserve_quota(messages)

        usage_callback, callback_state = self._create_usage_callback(
            request_id,
            conversation_id,
        )

        cleanup_state = {"completed": False}

        def cleanup_reservation() -> None:
            if cleanup_state["completed"]:
                return

            cleanup_state["completed"] = True

            self._release_reservation(
                request_id,
                callback_state,
            )

        try:
            provider_stream = self.provider.stream(
                messages,
                context_trace_id=context_result.context_trace_id,
                usage_callback=usage_callback,
            )
        except Exception:
            cleanup_reservation()
            raise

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
                        citations[:] = select_cited_sources(
                            assistant_message,
                            citations,
                        )
                    else:
                        citations.clear()

                    if self.repository is not None:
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
                    try:
                        close = getattr(provider_stream, "close", None)

                        if close is not None:
                            close()

                    finally:
                        cleanup_reservation()

        return (
            conversation_id,
            ManagedStream(
                persisted_stream(),
                cleanup_reservation,
            ),
            citations,
        )

    def stream_reply(
        self,
        message: str,
        conversation_id: str | None = None,
    ) -> tuple[str, Iterator[str]]:
        """Backward-compatible streaming interface."""

        conversation_id, stream, _sources = self.stream_reply_with_sources(
            message,
            conversation_id,
        )

        return conversation_id, stream


def get_retrieval_enabled() -> bool:
    """Check whether retrieval has explicitly been enabled."""

    load_dotenv()

    value = os.getenv("HAMILTON_RETRIEVAL_ENABLED", "false").strip().lower()

    if value not in {"true", "false"}:
        raise ValueError("HAMILTON_RETRIEVAL_ENABLED must be either true or false.")

    return value == "true"


def create_chat_service() -> ChatService:
    """Create the chat service using configured providers and repositories."""

    provider_name = get_provider_name()
    model_config = get_model_config(provider_name)

    retrieval_service = None
    openai_client = None

    if get_retrieval_enabled():
        from openai import OpenAI

        from hamilton_assistant.embeddings import OpenAIEmbeddingProvider
        from hamilton_assistant.retrieval.retrieval_service import (
            RetrievalService,
        )

        openai_client = OpenAI()

        embedding_provider = OpenAIEmbeddingProvider(
            client=openai_client,
        )

        retrieval_service = RetrievalService(
            embedding_provider=embedding_provider,
            tenant_id="hamilton-city",
        )

    if openai_client is not None and provider_name in {"openai", "cheap"}:
        provider = create_provider(model_config, client=openai_client)
    else:
        provider = create_provider(model_config)

    context_pipeline = ContextPipeline(
        environment="development",
    )

    repository = ConversationRepository()
    quota_repository = QuotaRepository()

    return ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
        repository=repository,
        quota_repository=quota_repository,
        model_config=model_config,
        daily_token_limit=get_daily_token_limit(),
        retrieval_service=retrieval_service,
    )
