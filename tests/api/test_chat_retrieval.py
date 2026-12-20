from unittest.mock import MagicMock

from hamilton_assistant.api.answer_generation import NO_EVIDENCE_RESPONSE
from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context import ContextBudget
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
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
        answer="Recycling information is available. [S2]",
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
        answer="Recycling information is available. [S2]",
    )

    conversation_id, stream, sources = service.stream_reply_with_sources(
        "Where can I find recycling information?"
    )

    streamed_answer = "".join(stream)

    assert conversation_id
    assert streamed_answer == "Recycling information is available. [S2]"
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
