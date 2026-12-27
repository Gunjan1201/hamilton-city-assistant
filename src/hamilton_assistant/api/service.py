import logging
import os
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import cast
from uuid import uuid4

from dotenv import load_dotenv

from hamilton_assistant.api.answer_generation import (
    NO_EVIDENCE_RESPONSE,
    get_included_sources_for_chunks,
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
from hamilton_assistant.db.interaction_metrics_repository import (
    InteractionMetricsRepository,
)
from hamilton_assistant.db.interaction_repository import (
    InteractionRepository,
)
from hamilton_assistant.db.quota_repository import (
    QuotaRepository,
)
from hamilton_assistant.db.retrieval_repository import (
    RetrievalRepository,
)
from hamilton_assistant.providers import (
    ModelProvider,
    ModelUsage,
    create_provider,
)
from hamilton_assistant.query_preprocessing import QueryPreprocessor
from hamilton_assistant.retrieval.retrieval_service import RetrievalService

DEFAULT_DAILY_TOKEN_LIMIT = 100_000
DEFAULT_RETRIEVAL_LIMIT = 5

logger = logging.getLogger(__name__)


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


def get_retrieval_enabled() -> bool:
    """Check whether retrieval has explicitly been enabled."""

    load_dotenv()

    value = os.getenv("HAMILTON_RETRIEVAL_ENABLED", "false").strip().lower()

    if value not in {"true", "false"}:
        raise ValueError("HAMILTON_RETRIEVAL_ENABLED must be either true or false.")

    return value == "true"


def get_query_preprocessing_enabled() -> bool:
    """Check whether query preprocessing has explicitly been enabled."""

    load_dotenv()

    value = (
        os.getenv(
            "QUERY_PREPROCESSING_ENABLED",
            "false",
        )
        .strip()
        .lower()
    )

    if value not in {"true", "false"}:
        raise ValueError("QUERY_PREPROCESSING_ENABLED must be either true or false.")

    return value == "true"


def get_reranking_enabled() -> bool:
    """Check whether Voyage reranking has explicitly been enabled."""

    load_dotenv()

    value = (
        os.getenv(
            "HAMILTON_RERANKING_ENABLED",
            "false",
        )
        .strip()
        .lower()
    )

    if value not in {"true", "false"}:
        raise ValueError("HAMILTON_RERANKING_ENABLED must be either true or false.")

    return value == "true"


class ChatService:
    """Coordinates retrieval, conversations, interactions, and quota accounting."""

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
        interaction_repository: InteractionRepository | None = None,
        retrieval_repository: RetrievalRepository | None = None,
        query_preprocessor: QueryPreprocessor | None = None,
        interaction_metrics_repository: (InteractionMetricsRepository | None) = None,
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
        self.interaction_repository = interaction_repository
        self.retrieval_repository = retrieval_repository
        self.query_preprocessor = query_preprocessor
        self.interaction_metrics_repository = interaction_metrics_repository

        if daily_token_limit <= 0:
            raise ValueError("Daily token limit must be positive.")

        if retrieval_limit <= 0:
            raise ValueError("Retrieval limit must be positive.")

    def _new_metrics_state(self) -> dict:
        """Create an empty per-interaction metrics snapshot."""

        return {
            "answer_total_tokens": None,
            "answer_cost_usd": None,
            "answer_latency_ms": None,
            "preprocessing_total_tokens": None,
            "preprocessing_cost_usd": None,
            "preprocessing_latency_ms": None,
            "voyage_total_tokens": None,
            "voyage_cost_usd": None,
            "voyage_latency_ms": None,
        }

    def _persist_interaction_metrics(
        self,
        interaction_id: str,
        metrics_state: dict,
    ) -> None:
        """Persist terminal metrics without affecting interaction finalization."""

        if self.interaction_metrics_repository is None:
            return

        metrics = dict(metrics_state)

        token_values = [
            metrics["answer_total_tokens"],
            metrics["preprocessing_total_tokens"],
            metrics["voyage_total_tokens"],
        ]

        metrics["total_tokens"] = sum(
            value for value in token_values if value is not None
        )

        cost_values = [
            metrics["answer_cost_usd"],
            metrics["preprocessing_cost_usd"],
            metrics["voyage_cost_usd"],
        ]

        metrics["total_cost_usd"] = sum(
            (Decimal(str(value)) for value in cost_values if value is not None),
            Decimal(0),
        )

        latency_values = [
            metrics["answer_latency_ms"],
            metrics["preprocessing_latency_ms"],
            metrics["voyage_latency_ms"],
        ]

        metrics["total_latency_ms"] = sum(
            value for value in latency_values if value is not None
        )

        try:
            self.interaction_metrics_repository.record_metrics(
                interaction_id=interaction_id,
                metrics=metrics,
                tenant_id=self.tenant_id,
            )
        except Exception:
            logger.exception(
                "Failed to persist interaction metrics for interaction %s",
                interaction_id,
            )

    def _prepare_conversation(
        self,
        message: str,
        conversation_id: str | None,
    ) -> tuple[str, list[dict]]:
        """Resolve a conversation and load its previous messages."""

        if self.repository is None:
            return conversation_id or str(uuid4()), []

        if conversation_id is None:
            conversation_id = self.repository.create_conversation(
                user_id=self.user_id,
                tenant_id=self.tenant_id,
            )
        elif not self.repository.conversation_exists(
            conversation_id,
            tenant_id=self.tenant_id,
        ):
            raise ConversationNotFoundError("Conversation was not found.")

        stored_history = self.repository.get_history(
            conversation_id,
            tenant_id=self.tenant_id,
        )

        history = [
            {
                "role": item["role"],
                "content": item["content"],
            }
            for item in stored_history
        ]

        return conversation_id, history

    def _create_interaction(self, conversation_id: str) -> str | None:
        """Create an interaction when interaction tracking is configured."""

        if self.interaction_repository is None or self.repository is None:
            return None

        return self.interaction_repository.create_interaction(
            conversation_id=conversation_id,
            tenant_id=self.tenant_id,
        )

    def _mark_interaction_streaming(
        self,
        interaction_id: str | None,
    ) -> None:
        """Move a pending interaction into streaming state."""

        if interaction_id is None or self.interaction_repository is None:
            return

        marked = self.interaction_repository.mark_streaming(
            interaction_id=interaction_id,
            tenant_id=self.tenant_id,
        )

        if not marked:
            raise RuntimeError("Interaction could not be moved to streaming.")

    def _finalize_interaction(
        self,
        interaction_id: str | None,
        status: str,
        callback_state: dict | None = None,
        metrics_state: dict | None = None,
    ) -> None:
        """Finalize an interaction and persist its metrics snapshot."""

        if interaction_id is None or self.interaction_repository is None:
            return

        state = callback_state or {}

        finalized = self.interaction_repository.finalize_interaction(
            interaction_id=interaction_id,
            status=status,
            input_tokens=state.get("input_tokens", 0),
            output_tokens=state.get("output_tokens", 0),
            tenant_id=self.tenant_id,
        )

        if not finalized or metrics_state is None:
            return

        input_tokens = state.get("input_tokens")
        output_tokens = state.get("output_tokens")

        if input_tokens is not None and output_tokens is not None:
            metrics_state["answer_total_tokens"] = input_tokens + output_tokens

        estimated_cost = state.get("estimated_cost_usd")
        if estimated_cost is not None:
            metrics_state["answer_cost_usd"] = estimated_cost

        latency_ms = state.get("latency_ms")
        if latency_ms is not None:
            metrics_state["answer_latency_ms"] = round(latency_ms)

        self._persist_interaction_metrics(
            interaction_id,
            metrics_state,
        )

    def _save_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        interaction_id: str | None,
    ) -> None:
        """Persist a completed turn, linking its interaction when available."""

        if self.repository is None:
            return

        kwargs = {
            "conversation_id": conversation_id,
            "user_message": user_message,
            "assistant_message": assistant_message,
            "tenant_id": self.tenant_id,
        }

        if interaction_id is not None:
            kwargs["interaction_id"] = interaction_id

        self.repository.save_turn(**kwargs)

    def _save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        interaction_id: str | None,
    ) -> None:
        """Persist one message, linking its interaction when available."""

        if self.repository is None:
            return

        kwargs = {
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "tenant_id": self.tenant_id,
        }

        if interaction_id is not None:
            kwargs["interaction_id"] = interaction_id

        self.repository.save_message(**kwargs)

    def _save_streamed_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        interaction_id: str | None,
    ) -> None:
        """Persist a streamed turn, including an interrupted response."""

        if self.repository is None:
            return

        kwargs = {
            "conversation_id": conversation_id,
            "user_message": user_message,
            "assistant_message": assistant_message,
            "tenant_id": self.tenant_id,
        }

        if interaction_id is not None:
            kwargs["interaction_id"] = interaction_id

        self.repository.save_streamed_turn(**kwargs)

    def _prepare_context(
        self,
        message: str,
        history: list[dict],
        interaction_id: str | None = None,
        metrics_state: dict | None = None,
    ) -> tuple[object | None, list[dict[str, str]], bool]:
        """Retrieve structured evidence, assemble context, and prepare citations."""

        retrieved_chunks = []
        retrieval_outcome = None
        retrieval_query = message
        alternative_queries = []

        if self.query_preprocessor is not None:
            try:
                metrics_method = getattr(
                    type(self.query_preprocessor),
                    "preprocess_with_metrics",
                    None,
                )

                if callable(metrics_method):
                    preprocessing_run = self.query_preprocessor.preprocess_with_metrics(
                        message
                    )

                    preprocessing_result = (
                        preprocessing_run.result
                        if preprocessing_run is not None
                        else None
                    )

                    if preprocessing_run is not None and metrics_state is not None:
                        input_tokens = preprocessing_run.input_tokens
                        output_tokens = preprocessing_run.output_tokens

                        if input_tokens is not None and output_tokens is not None:
                            metrics_state["preprocessing_total_tokens"] = (
                                input_tokens + output_tokens
                            )

                        if preprocessing_run.estimated_cost_usd is not None:
                            metrics_state["preprocessing_cost_usd"] = (
                                preprocessing_run.estimated_cost_usd
                            )

                        if preprocessing_run.latency_ms is not None:
                            metrics_state["preprocessing_latency_ms"] = round(
                                preprocessing_run.latency_ms
                            )
                else:
                    # Preserve compatibility with preprocess-only implementations.
                    preprocessing_result = self.query_preprocessor.preprocess(message)

                if preprocessing_result is not None:
                    logger.info(
                        "Query preprocessing diagnostics: rewritten_query=%r alternatives=%r categories=%r",
                        preprocessing_result.rewritten_query,
                        preprocessing_result.alternative_queries,
                        preprocessing_result.categories,
                    )

                    rewritten_query = preprocessing_result.rewritten_query.strip()

                    if rewritten_query:
                        retrieval_query = rewritten_query

                    raw_alternatives = getattr(
                        preprocessing_result,
                        "alternative_queries",
                        [],
                    )

                    if isinstance(raw_alternatives, (list, tuple)):
                        seen_queries = {retrieval_query.casefold()}

                        for alternative in raw_alternatives:
                            if not isinstance(alternative, str):
                                continue

                            alternative = alternative.strip()

                            if not alternative:
                                continue

                            normalized = alternative.casefold()

                            if normalized in seen_queries:
                                continue

                            seen_queries.add(normalized)
                            alternative_queries.append(alternative)

                            if len(alternative_queries) == 3:
                                break

            except Exception:
                logger.exception("Query preprocessing failed. Using original query.")
                retrieval_query = message
                alternative_queries = []

        if self.retrieval_service is not None:
            retrieve_detailed = getattr(
                type(self.retrieval_service),
                "retrieve_detailed",
                None,
            )

            if callable(retrieve_detailed):
                retrieval_outcome = self.retrieval_service.retrieve_detailed(
                    retrieval_query,
                    limit=self.retrieval_limit,
                    alternative_queries=alternative_queries,
                    rerank_query=message,
                )

                retrieved_chunks = (
                    retrieval_outcome.selected_results
                    or retrieval_outcome.fused_results
                )

                if metrics_state is not None:
                    reranking_status = getattr(
                        retrieval_outcome,
                        "reranking_status",
                        "disabled",
                    )

                    if reranking_status in {"success", "fallback"}:
                        reranking_tokens = getattr(
                            retrieval_outcome,
                            "reranking_tokens",
                            None,
                        )
                        reranking_latency = getattr(
                            retrieval_outcome,
                            "reranking_latency_ms",
                            None,
                        )

                        if reranking_tokens is not None:
                            metrics_state["voyage_total_tokens"] = reranking_tokens

                        if reranking_latency is not None:
                            metrics_state["voyage_latency_ms"] = round(
                                reranking_latency
                            )
            else:
                retrieved_chunks = self.retrieval_service.retrieve(
                    retrieval_query,
                    limit=self.retrieval_limit,
                )

        try:
            context_result = self.context_pipeline.prepare(
                question=message,
                history=history,
                retrieved_chunks=retrieved_chunks,
            )

            assembly = context_result.assembly

            included_chunk_ids = [
                result.chunk.chunk_id for result in assembly.included_retrieved
            ]

            dropped_chunk_ids = [
                result.chunk.chunk_id for result in assembly.dropped_retrieved
            ]

        except ContextBudgetExceededError:
            return None, [], False

        # Telemetry is best-effort. A persistence failure must not interrupt chat.
        if (
            retrieval_outcome is not None
            and self.retrieval_repository is not None
            and interaction_id is not None
        ):
            try:
                self.retrieval_repository.record_retrieval_run(
                    interaction_id=interaction_id,
                    outcome=retrieval_outcome,
                    included_chunk_ids=included_chunk_ids,
                    dropped_chunk_ids=dropped_chunk_ids,
                    tenant_id=self.tenant_id,
                )
            except Exception:
                logger.exception(
                    "Failed to persist retrieval telemetry for interaction %s",
                    interaction_id,
                )

        citations = get_included_sources_for_chunks(
            assembly.included_retrieved,
            assembly.source_labels,
        )

        retrieval_enabled = self.retrieval_service is not None
        has_evidence = not retrieval_enabled or bool(assembly.included_retrieved)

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
        interaction_id: str | None = None,
    ):
        """Capture the first model usage report and settle quota once."""

        state = {
            "attempted": False,
            "settled": False,
            "usage_received": False,
            "input_tokens": 0,
            "output_tokens": 0,
            "model": None,
            "latency_ms": None,
            "estimated_cost_usd": None,
        }

        def record_usage(usage: ModelUsage) -> None:
            # Only the first provider usage report is authoritative.
            if state["usage_received"]:
                return

            state["usage_received"] = True
            state["input_tokens"] = usage.input_tokens
            state["output_tokens"] = usage.output_tokens
            state["model"] = usage.model
            state["latency_ms"] = usage.latency_ms
            state["estimated_cost_usd"] = usage.estimated_cost_usd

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
                interaction_id=interaction_id,
                latency_ms=usage.latency_ms,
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

        interaction_id = self._create_interaction(conversation_id)
        callback_state = None
        metrics_state = self._new_metrics_state()

        try:
            context_result, citations, has_evidence = self._prepare_context(
                message,
                history,
                interaction_id=interaction_id,
                metrics_state=metrics_state,
            )

            if not has_evidence:
                answer = NO_EVIDENCE_RESPONSE

                self._save_turn(
                    conversation_id=conversation_id,
                    user_message=message,
                    assistant_message=answer,
                    interaction_id=interaction_id,
                )

                self._finalize_interaction(
                    interaction_id,
                    "completed",
                    metrics_state=metrics_state,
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
                interaction_id,
            )

            self._mark_interaction_streaming(interaction_id)

            answer = self.provider.generate(
                messages,
                context_trace_id=context_result.context_trace_id,
                usage_callback=usage_callback,
            )

            citations = select_cited_sources(answer, citations)

            self._save_turn(
                conversation_id=conversation_id,
                user_message=message,
                assistant_message=answer,
                interaction_id=interaction_id,
            )

            self._finalize_interaction(
                interaction_id,
                "completed",
                callback_state,
                metrics_state,
            )

            return {
                "conversation_id": conversation_id,
                "answer": answer,
                "sources": citations,
                "status": "completed",
            }

        except Exception:
            if callback_state is not None:
                self._release_reservation(
                    request_id,
                    callback_state,
                )

            self._finalize_interaction(
                interaction_id,
                "failed",
                callback_state,
                metrics_state,
            )
            raise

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

        interaction_id = self._create_interaction(conversation_id)
        finalization_state = {"done": False}
        metrics_state = self._new_metrics_state()

        def finalize_once(
            status: str,
            callback_state: dict | None = None,
        ) -> None:
            if finalization_state["done"]:
                return

            self._finalize_interaction(
                interaction_id,
                status,
                callback_state,
                metrics_state,
            )
            finalization_state["done"] = True

        try:
            context_result, citations, has_evidence = self._prepare_context(
                message,
                history,
                interaction_id=interaction_id,
                metrics_state=metrics_state,
            )
        except Exception:
            finalize_once("failed")
            raise

        if not has_evidence:

            def no_evidence_stream() -> Iterator[str]:
                try:
                    self._save_turn(
                        conversation_id=conversation_id,
                        user_message=message,
                        assistant_message=NO_EVIDENCE_RESPONSE,
                        interaction_id=interaction_id,
                    )

                    finalize_once("completed")

                    yield NO_EVIDENCE_RESPONSE

                except GeneratorExit:
                    finalize_once("interrupted")
                    raise

                except Exception:
                    finalize_once("failed")
                    raise

            def cleanup_no_evidence() -> None:
                finalize_once("interrupted")

            return (
                conversation_id,
                ManagedStream(
                    no_evidence_stream(),
                    cleanup_no_evidence,
                ),
                [],
            )

        messages = context_result.assembly.messages

        request_id = None
        callback_state = None

        try:
            request_id = self._reserve_quota(messages)

            usage_callback, callback_state = self._create_usage_callback(
                request_id,
                conversation_id,
                interaction_id,
            )

            self._mark_interaction_streaming(interaction_id)

            provider_stream = self.provider.stream(
                messages,
                context_trace_id=context_result.context_trace_id,
                usage_callback=usage_callback,
            )

        except Exception:
            if callback_state is not None:
                self._release_reservation(
                    request_id,
                    callback_state,
                )

            finalize_once("failed", callback_state)
            raise

        cleanup_state = {"completed": False}

        def cleanup_reservation() -> None:
            if cleanup_state["completed"]:
                return

            cleanup_state["completed"] = True

            self._release_reservation(
                request_id,
                callback_state,
            )

        def persisted_stream() -> Iterator[str]:
            chunks: list[str] = []
            completed = False
            failed = False

            try:
                for chunk in provider_stream:
                    chunks.append(chunk)
                    yield chunk

                completed = True

            except GeneratorExit:
                raise

            except Exception:
                failed = True
                raise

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

                    try:
                        if self.repository is not None:
                            if completed:
                                if assistant_message:
                                    self._save_turn(
                                        conversation_id=conversation_id,
                                        user_message=message,
                                        assistant_message=assistant_message,
                                        interaction_id=interaction_id,
                                    )
                                else:
                                    self._save_message(
                                        conversation_id=conversation_id,
                                        role="user",
                                        content=message,
                                        interaction_id=interaction_id,
                                    )
                            else:
                                self._save_streamed_turn(
                                    conversation_id=conversation_id,
                                    user_message=message,
                                    assistant_message=assistant_message,
                                    interaction_id=interaction_id,
                                )

                    except Exception:
                        finalize_once("failed", callback_state)
                        raise

                    if failed:
                        finalize_once("failed", callback_state)
                    elif completed:
                        finalize_once("completed", callback_state)
                    else:
                        finalize_once("interrupted", callback_state)

                finally:
                    try:
                        close = getattr(provider_stream, "close", None)

                        if close is not None:
                            close()

                    finally:
                        cleanup_reservation()

        def cleanup_stream() -> None:
            try:
                finalize_once("interrupted", callback_state)
            finally:
                cleanup_reservation()

        return (
            conversation_id,
            ManagedStream(
                persisted_stream(),
                cleanup_stream,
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


def create_chat_service() -> ChatService:
    """Create the chat service using configured providers and repositories."""

    provider_name = get_provider_name()
    model_config = get_model_config(provider_name)

    retrieval_service = None
    query_preprocessor = None
    openai_client = None

    if get_retrieval_enabled():
        from openai import OpenAI

        from hamilton_assistant.embeddings import OpenAIEmbeddingProvider

        openai_client = OpenAI()

        embedding_provider = OpenAIEmbeddingProvider(
            client=openai_client,
        )

        reranker = None

        if get_reranking_enabled():
            if not os.getenv("VOYAGE_API_KEY", "").strip():
                raise ValueError(
                    "VOYAGE_API_KEY is required when reranking is enabled."
                )

            from hamilton_assistant.retrieval.voyage_reranker import (
                VoyageReranker,
            )

            reranker = VoyageReranker()

        retrieval_service = RetrievalService(
            embedding_provider=embedding_provider,
            tenant_id="hamilton-city",
            reranker=reranker,
        )

        if provider_name in {"openai", "cheap"} and get_query_preprocessing_enabled():
            query_preprocessor = QueryPreprocessor(
                client=openai_client,
                model=model_config.model,
            )

    if openai_client is not None and provider_name in {"openai", "cheap"}:
        provider = create_provider(model_config, client=openai_client)
    else:
        provider = create_provider(model_config)

    prompt_environment = (
        os.getenv(
            "PROMPT_ENVIRONMENT",
            "development",
        )
        .strip()
        .lower()
    )

    if prompt_environment not in {"development", "production"}:
        raise ValueError("PROMPT_ENVIRONMENT must be 'development' or 'production'.")

    context_pipeline = ContextPipeline(
        environment=prompt_environment,
    )

    repository = ConversationRepository()
    quota_repository = QuotaRepository()
    interaction_repository = InteractionRepository()
    retrieval_repository = RetrievalRepository()
    interaction_metrics_repository = InteractionMetricsRepository()

    return ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
        repository=repository,
        quota_repository=quota_repository,
        model_config=model_config,
        daily_token_limit=get_daily_token_limit(),
        retrieval_service=retrieval_service,
        interaction_repository=interaction_repository,
        retrieval_repository=retrieval_repository,
        query_preprocessor=query_preprocessor,
        interaction_metrics_repository=interaction_metrics_repository,
    )
