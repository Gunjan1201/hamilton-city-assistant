from unittest.mock import MagicMock

from hamilton_assistant.api.answer_generation import (
    NO_EVIDENCE_RESPONSE,
)
from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context import ContextBudget
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievalOutcome,
    RetrievedChunk,
)


class FakeProvider:
    def __init__(
        self,
        answer="Collection information is available from the City. [S1]",
    ):
        self.received_messages = None
        self.generate_calls = 0
        self.answer = answer

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.generate_calls += 1
        self.received_messages = messages
        return self.answer

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        yield self.answer


class DetailedRetrievalService:
    def __init__(self, outcome):
        self.outcome = outcome
        self.retrieve_detailed_calls = []

    def retrieve_detailed(
        self,
        query,
        *,
        limit,
        alternative_queries=None,
        rerank_query=None,
    ):
        self.retrieve_detailed_calls.append(
            {
                "query": query,
                "limit": limit,
                "alternative_queries": alternative_queries or [],
                "rerank_query": rerank_query,
            }
        )
        return self.outcome


def create_result(
    chunk_id=1,
    title="Garbage Collection",
    url="https://www.hamilton.ca/garbage",
    content="Garbage collection schedules are available online.",
):
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        source_document_id=chunk_id,
        chunk_index=0,
        content=content,
        source_url=url,
        title=title,
        category="waste_recycling",
    )

    return HybridRankedChunk(
        chunk=chunk,
        rank=1,
        score=0.1,
    )


def create_service(results, answer=None):
    provider = FakeProvider() if answer is None else FakeProvider(answer)
    retrieval_service = MagicMock()
    retrieval_service.retrieve.return_value = results

    service = ChatService(
        provider=provider,
        context_pipeline=ContextPipeline(
            environment="development",
        ),
        retrieval_service=retrieval_service,
    )

    return service, provider, retrieval_service


def test_reply_includes_retrieved_evidence_in_model_context():
    service, provider, retrieval = create_service([create_result()])

    result = service.reply("When is garbage collection?")

    assert provider.generate_calls == 1
    assert retrieval.retrieve.called

    combined_context = "\n".join(
        str(message["content"]) for message in provider.received_messages
    )

    assert "Garbage collection schedules are available online." in combined_context
    assert "[S1]" in combined_context
    assert result["status"] == "completed"


def test_reply_returns_only_source_cited_by_answer():
    service, _, _ = create_service(
        [
            create_result(),
            create_result(
                chunk_id=2,
                title="Recycling",
                url="https://www.hamilton.ca/recycling",
                content="Recycling information.",
            ),
        ],
        answer="Recycling information is available.\n\nSources:\n[S2]",
    )

    result = service.reply("Where can I find recycling information?")

    assert result["sources"] == [
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        }
    ]


def test_reply_returns_no_sources_when_answer_has_no_citations():
    service, _, _ = create_service(
        [create_result()],
        answer="Collection information is available from the City.",
    )

    result = service.reply("When is garbage collection?")

    assert result["answer"] == "Collection information is available from the City."
    assert result["sources"] == []


def test_reply_abstains_when_retrieval_returns_no_results():
    service, provider, _ = create_service([])

    result = service.reply("When is garbage collection?")

    assert result["answer"] == NO_EVIDENCE_RESPONSE
    assert result["sources"] == []
    assert provider.generate_calls == 0


def test_reply_does_not_cite_evidence_excluded_by_context_budget():
    provider = FakeProvider()
    retrieval_service = MagicMock()
    retrieval_service.retrieve.return_value = [create_result()]

    context_pipeline = ContextPipeline(
        environment="development",
        budget=ContextBudget(
            max_context_tokens=708,
            reserved_output_tokens=500,
        ),
    )

    service = ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
        retrieval_service=retrieval_service,
    )

    result = service.reply("When is garbage collection?")

    assert result["answer"] == NO_EVIDENCE_RESPONSE
    assert result["sources"] == []
    assert provider.generate_calls == 0


def test_stream_reply_returns_only_source_cited_by_answer():
    service, _, _ = create_service(
        [
            create_result(),
            create_result(
                chunk_id=2,
                title="Recycling",
                url="https://www.hamilton.ca/recycling",
                content="Recycling information.",
            ),
        ],
        answer="Recycling information is available.\n\nSources:\n[S2]",
    )

    conversation_id, stream, sources = service.stream_reply_with_sources(
        "Where can I find recycling information?"
    )

    streamed_answer = "".join(stream)

    assert conversation_id
    assert streamed_answer == ("Recycling information is available.\n\nSources:\n[S2]")
    assert sources == [
        {
            "label": "S2",
            "title": "Recycling",
            "url": "https://www.hamilton.ca/recycling",
            "category": "waste_recycling",
        }
    ]


def test_stream_reply_returns_no_sources_when_answer_has_no_citations():
    service, _, _ = create_service(
        [create_result()],
        answer="Collection information is available from the City.",
    )

    conversation_id, stream, sources = service.stream_reply_with_sources(
        "When is garbage collection?"
    )

    assert conversation_id
    assert "".join(stream) == "Collection information is available from the City."
    assert sources == []


def test_stream_reply_abstains_when_no_evidence_exists():
    service, provider, _ = create_service([])

    conversation_id, stream, sources = service.stream_reply_with_sources(
        "When is garbage collection?"
    )

    assert conversation_id
    assert "".join(stream) == NO_EVIDENCE_RESPONSE
    assert sources == []
    assert provider.generate_calls == 0


def test_detailed_retrieval_persists_included_and_dropped_chunk_ids():
    results = [
        create_result(
            chunk_id=101,
            title="Garbage Collection",
            content="Garbage collection schedules.",
        ),
        create_result(
            chunk_id=202,
            title="Recycling",
            url="https://www.hamilton.ca/recycling",
            content="Recycling collection information.",
        ),
    ]

    outcome = RetrievalOutcome(
        semantic_results=[],
        keyword_results=[],
        fused_results=results,
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=None,
        latency_ms=25,
    )

    retrieval_service = DetailedRetrievalService(outcome)
    retrieval_repository = MagicMock()

    context_pipeline = MagicMock()
    context_result = MagicMock()
    context_result.assembly.included_retrieved_indices = [1]
    context_result.assembly.dropped_retrieved_indices = [0]
    context_result.assembly.included_retrieved = [results[1]]
    context_result.assembly.dropped_retrieved = [results[0]]
    context_result.assembly.source_labels = {
        results[0].chunk.source_url: "S1",
        results[1].chunk.source_url: "S2",
    }
    context_pipeline.prepare.return_value = context_result

    provider = FakeProvider()

    service = ChatService(
        provider=provider,
        context_pipeline=context_pipeline,
        retrieval_service=retrieval_service,
        retrieval_repository=retrieval_repository,
        retrieval_limit=5,
    )

    result = service._prepare_context(
        message="Where can I find recycling information?",
        history=[],
        interaction_id="interaction-123",
    )

    assert result[2] is True

    assert retrieval_service.retrieve_detailed_calls == [
        {
            "query": "Where can I find recycling information?",
            "limit": 5,
            "alternative_queries": [],
            "rerank_query": "Where can I find recycling information?",
        }
    ]

    retrieval_repository.record_retrieval_run.assert_called_once_with(
        interaction_id="interaction-123",
        outcome=outcome,
        included_chunk_ids=[202],
        dropped_chunk_ids=[101],
        tenant_id="hamilton-city",
    )


def test_telemetry_failure_does_not_interrupt_chat():
    results = [create_result()]

    outcome = RetrievalOutcome(
        semantic_results=[],
        keyword_results=[],
        fused_results=results,
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=None,
        latency_ms=25,
    )

    retrieval_service = DetailedRetrievalService(outcome)

    retrieval_repository = MagicMock()
    retrieval_repository.record_retrieval_run.side_effect = RuntimeError(
        "Simulated telemetry persistence failure"
    )

    conversation_repository = MagicMock()
    conversation_repository.create_conversation.return_value = "conversation-123"
    conversation_repository.get_history.return_value = []

    interaction_repository = MagicMock()
    interaction_repository.create_interaction.return_value = "interaction-123"

    service = ChatService(
        provider=FakeProvider(),
        context_pipeline=ContextPipeline(environment="development"),
        repository=conversation_repository,
        interaction_repository=interaction_repository,
        retrieval_service=retrieval_service,
        retrieval_repository=retrieval_repository,
    )

    result = service.reply("When is garbage collection?")

    assert result["status"] == "completed"
    assert result["answer"]

    retrieval_repository.record_retrieval_run.assert_called_once_with(
        interaction_id="interaction-123",
        outcome=outcome,
        included_chunk_ids=[1],
        dropped_chunk_ids=[],
        tenant_id="hamilton-city",
    )

    interaction_repository.finalize_interaction.assert_called_once()
    conversation_repository.save_turn.assert_called_once()


def test_legacy_retrieval_does_not_attempt_detailed_telemetry():
    retrieval_service = MagicMock()
    retrieval_service.retrieve.return_value = [create_result()]

    retrieval_repository = MagicMock()

    service = ChatService(
        provider=FakeProvider(),
        context_pipeline=ContextPipeline(environment="development"),
        retrieval_service=retrieval_service,
        retrieval_repository=retrieval_repository,
    )

    result = service._prepare_context(
        message="When is garbage collection?",
        history=[],
        interaction_id="interaction-123",
    )

    assert result[2] is True
    retrieval_service.retrieve.assert_called_once()
    retrieval_repository.record_retrieval_run.assert_not_called()


def create_streaming_telemetry_setup(provider=None, telemetry_error=None):
    results = [create_result(chunk_id=101)]

    outcome = RetrievalOutcome(
        semantic_results=[],
        keyword_results=[],
        fused_results=results,
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=None,
        latency_ms=25,
    )

    retrieval_service = DetailedRetrievalService(outcome)
    retrieval_repository = MagicMock()

    if telemetry_error is not None:
        retrieval_repository.record_retrieval_run.side_effect = telemetry_error

    conversation_repository = MagicMock()
    conversation_repository.create_conversation.return_value = "conversation-123"
    conversation_repository.get_history.return_value = []

    interaction_repository = MagicMock()
    interaction_repository.create_interaction.return_value = "interaction-123"

    service = ChatService(
        provider=provider or FakeProvider(),
        context_pipeline=ContextPipeline(environment="development"),
        repository=conversation_repository,
        interaction_repository=interaction_repository,
        retrieval_service=retrieval_service,
        retrieval_repository=retrieval_repository,
    )

    return (
        service,
        outcome,
        retrieval_repository,
        conversation_repository,
        interaction_repository,
    )


def test_stream_reply_persists_retrieval_telemetry():
    (
        service,
        outcome,
        retrieval_repository,
        conversation_repository,
        interaction_repository,
    ) = create_streaming_telemetry_setup()

    conversation_id, stream, _sources = service.stream_reply_with_sources(
        "When is garbage collection?"
    )

    answer = "".join(stream)

    assert conversation_id == "conversation-123"
    assert answer == "Collection information is available from the City. [S1]"

    retrieval_repository.record_retrieval_run.assert_called_once_with(
        interaction_id="interaction-123",
        outcome=outcome,
        included_chunk_ids=[101],
        dropped_chunk_ids=[],
        tenant_id="hamilton-city",
    )

    interaction_repository.finalize_interaction.assert_called_once()
    conversation_repository.save_turn.assert_called_once()


def test_stream_telemetry_failure_does_not_interrupt_answer():
    (
        service,
        outcome,
        retrieval_repository,
        conversation_repository,
        interaction_repository,
    ) = create_streaming_telemetry_setup(
        telemetry_error=RuntimeError("Simulated telemetry failure")
    )

    conversation_id, stream, _sources = service.stream_reply_with_sources(
        "When is garbage collection?"
    )

    answer = "".join(stream)

    assert conversation_id == "conversation-123"
    assert answer == "Collection information is available from the City. [S1]"

    retrieval_repository.record_retrieval_run.assert_called_once_with(
        interaction_id="interaction-123",
        outcome=outcome,
        included_chunk_ids=[101],
        dropped_chunk_ids=[],
        tenant_id="hamilton-city",
    )

    interaction_repository.finalize_interaction.assert_called_once()
    conversation_repository.save_turn.assert_called_once()


def test_interrupted_stream_finalizes_interaction_as_interrupted():
    class MultiChunkProvider(FakeProvider):
        def stream(
            self,
            messages,
            *,
            context_trace_id=None,
            usage_callback=None,
        ):
            yield "First part. "
            yield "Second part."

    (
        service,
        _outcome,
        retrieval_repository,
        _conversation_repository,
        interaction_repository,
    ) = create_streaming_telemetry_setup(provider=MultiChunkProvider())

    conversation_id, stream, _sources = service.stream_reply_with_sources(
        "When is garbage collection?"
    )

    first_chunk = next(stream)
    assert first_chunk == "First part. "

    stream.close()

    assert conversation_id == "conversation-123"

    retrieval_repository.record_retrieval_run.assert_called_once()
    interaction_repository.finalize_interaction.assert_called_once()

    finalize_call = interaction_repository.finalize_interaction.call_args
    assert "interrupted" in str(finalize_call).lower()


def create_preprocessing_test_service(preprocessor):
    results = [create_result()]

    outcome = RetrievalOutcome(
        semantic_results=[],
        keyword_results=[],
        fused_results=results,
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=None,
        latency_ms=25,
    )

    retrieval_service = DetailedRetrievalService(outcome)

    context_pipeline = MagicMock()
    context_result = MagicMock()
    context_result.assembly.included_retrieved_indices = [0]
    context_result.assembly.dropped_retrieved_indices = []
    context_result.assembly.included_retrieved = [results[0]]
    context_result.assembly.dropped_retrieved = []
    context_result.assembly.source_labels = {
        results[0].chunk.source_url: "S1",
    }
    context_pipeline.prepare.return_value = context_result

    service = ChatService(
        provider=FakeProvider(),
        context_pipeline=context_pipeline,
        retrieval_service=retrieval_service,
        query_preprocessor=preprocessor,
    )

    return service, retrieval_service, context_pipeline


def test_preprocessing_rewrites_retrieval_query_but_preserves_original_question():
    original_query = "How do I report garbage that was not collected?"
    rewritten_query = "How do I report missed garbage collection?"

    preprocessor = MagicMock()
    preprocessing_result = MagicMock()
    preprocessing_result.rewritten_query = rewritten_query
    preprocessing_result.alternative_queries = []
    preprocessor.preprocess.return_value = preprocessing_result

    service, retrieval_service, context_pipeline = create_preprocessing_test_service(
        preprocessor
    )

    service._prepare_context(
        message=original_query,
        history=[],
        interaction_id="interaction-123",
    )

    assert retrieval_service.retrieve_detailed_calls == [
        {
            "query": rewritten_query,
            "limit": 5,
            "alternative_queries": [],
            "rerank_query": original_query,
        }
    ]

    preprocessor.preprocess.assert_called_once_with(original_query)

    assert context_pipeline.prepare.call_args.kwargs["question"] == original_query


def test_preprocessing_passes_three_alternative_queries_and_original_question():
    original_query = (
        "What goes in the green bin, blue box, and garbage in Hamilton?"
    )
    rewritten_query = "Hamilton waste sorting accepted materials"
    alternatives = [
        "Hamilton green bin accepted materials and food scraps",
        "Hamilton blue box accepted recyclable materials",
        "Hamilton garbage accepted items and prohibited materials",
    ]

    preprocessor = MagicMock()
    preprocessing_result = MagicMock()
    preprocessing_result.rewritten_query = rewritten_query
    preprocessing_result.alternative_queries = alternatives
    preprocessor.preprocess.return_value = preprocessing_result

    service, retrieval_service, context_pipeline = create_preprocessing_test_service(
        preprocessor
    )

    service._prepare_context(
        message=original_query,
        history=[],
        interaction_id="interaction-123",
    )

    assert retrieval_service.retrieve_detailed_calls == [
        {
            "query": rewritten_query,
            "limit": 5,
            "alternative_queries": alternatives,
            "rerank_query": original_query,
        }
    ]

    assert context_pipeline.prepare.call_args.kwargs["question"] == original_query

def test_preprocessing_failure_falls_back_to_original_query():
    original_query = "Where can I find my garbage collection schedule?"

    preprocessor = MagicMock()
    preprocessor.preprocess.side_effect = RuntimeError(
        "Simulated preprocessing failure"
    )

    service, retrieval_service, _ = create_preprocessing_test_service(preprocessor)

    service._prepare_context(
        message=original_query,
        history=[],
        interaction_id="interaction-123",
    )

    assert retrieval_service.retrieve_detailed_calls == [
        {
            "query": original_query,
            "limit": 5,
            "alternative_queries": [],
            "rerank_query": original_query,
        }
    ]


def test_simple_message_skips_preprocessing_and_uses_original_query():
    original_query = "Hello"

    preprocessor = MagicMock()
    preprocessor.preprocess.return_value = None

    service, retrieval_service, _ = create_preprocessing_test_service(preprocessor)

    service._prepare_context(
        message=original_query,
        history=[],
        interaction_id="interaction-123",
    )

    preprocessor.preprocess.assert_called_once_with(original_query)

    assert retrieval_service.retrieve_detailed_calls == [
        {
            "query": original_query,
            "limit": 5,
            "alternative_queries": [],
            "rerank_query": original_query,
        }
    ]
