from dataclasses import replace
from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.db.conversation_repository import (
    ConversationRepository,
)
from hamilton_assistant.db.interaction_repository import (
    InteractionRepository,
)
from hamilton_assistant.db.retrieval_repository import (
    RetrievalRepository,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RankedChunk,
    RetrievalFilters,
    RetrievalOutcome,
    RetrievedChunk,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def retrieval_context():
    tenant_id = f"retrieval-test-{uuid4()}"
    user_id = f"retrieval-user-{uuid4()}"

    conversations = ConversationRepository()
    interactions = InteractionRepository()
    retrieval = RetrievalRepository()

    conversation_id = conversations.create_conversation(
        user_id=user_id,
        tenant_id=tenant_id,
    )

    interaction_id = interactions.create_interaction(
        conversation_id=conversation_id,
        tenant_id=tenant_id,
    )

    yield {
        "tenant_id": tenant_id,
        "conversation_id": conversation_id,
        "interaction_id": interaction_id,
        "repository": retrieval,
    }

    with get_connection(tenant_id) as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE tenant_id = %s
              AND id = %s
            """,
            (tenant_id, conversation_id),
        )


def make_outcome():
    source_url = "https://www.hamilton.ca/garbage"

    chunk_101 = RetrievedChunk(
        chunk_id=101,
        source_document_id=1,
        chunk_index=0,
        content="Garbage collection information.",
        source_url=source_url,
        title="Garbage and Recycling",
        category="waste",
        metadata={},
    )

    chunk_102 = RetrievedChunk(
        chunk_id=102,
        source_document_id=1,
        chunk_index=1,
        content="Recycling information.",
        source_url=source_url,
        title="Garbage and Recycling",
        category="waste",
        metadata={},
    )

    chunk_103 = RetrievedChunk(
        chunk_id=103,
        source_document_id=1,
        chunk_index=2,
        content="Collection schedule information.",
        source_url=source_url,
        title="Garbage and Recycling",
        category="waste",
        metadata={},
    )

    semantic_results = [
        RankedChunk(chunk=chunk_101, rank=1, score=0.12),
        RankedChunk(chunk=chunk_102, rank=2, score=0.18),
    ]

    keyword_results = [
        RankedChunk(chunk=chunk_102, rank=1, score=0.85),
        RankedChunk(chunk=chunk_103, rank=2, score=0.62),
    ]

    fused_results = [
        HybridRankedChunk(
            chunk=chunk_102,
            rank=1,
            score=0.032,
            semantic_rank=2,
            keyword_rank=1,
            semantic_score=0.18,
            keyword_score=0.85,
        ),
        HybridRankedChunk(
            chunk=chunk_101,
            rank=2,
            score=0.016,
            semantic_rank=1,
            keyword_rank=None,
            semantic_score=0.12,
            keyword_score=None,
        ),
    ]

    return RetrievalOutcome(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        fused_results=fused_results,
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=RetrievalFilters(
            categories=("waste",),
            source_urls=(source_url,),
        ),
        latency_ms=125,
        selected_results=fused_results,
        reranking_model="voyage-rerank",
        reranking_status="success",
        reranking_latency_ms=45,
        reranking_tokens=120,
    )


def test_record_retrieval_run_persists_compact_telemetry(
    retrieval_context,
):
    context = retrieval_context

    run_id = context["repository"].record_retrieval_run(
        interaction_id=context["interaction_id"],
        outcome=make_outcome(),
        tenant_id=context["tenant_id"],
    )

    with get_connection(context["tenant_id"]) as connection:
        run = connection.execute(
            """
            SELECT
                retrieval_method,
                embedding_model,
                candidate_limit,
                final_limit,
                semantic_chunk_ids,
                keyword_chunk_ids,
                latency_ms,
                filters,
                interaction_id
            FROM retrieval_runs
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], run_id),
        ).fetchone()

    assert run is not None

    assert run[:4] == (
        "hybrid",
        "text-embedding-3-small",
        20,
        5,
    )

    assert run[4] == [101, 102]
    assert run[5] == [102, 103]
    assert run[6] == 125

    assert run[7] == {
        "categories": ["waste"],
        "source_urls": ["https://www.hamilton.ca/garbage"],
        "reranking": {
            "model": "voyage-rerank",
            "status": "success",
            "latency_ms": 45,
            "total_tokens": 120,
        },
    }

    assert str(run[8]) == context["interaction_id"]


def test_record_retrieval_run_with_empty_results(retrieval_context):
    context = retrieval_context

    outcome = replace(
        make_outcome(),
        semantic_results=[],
        keyword_results=[],
        fused_results=[],
        selected_results=[],
    )

    run_id = context["repository"].record_retrieval_run(
        interaction_id=context["interaction_id"],
        outcome=outcome,
        tenant_id=context["tenant_id"],
    )

    with get_connection(context["tenant_id"]) as connection:
        run = connection.execute(
            """
            SELECT semantic_chunk_ids, keyword_chunk_ids
            FROM retrieval_runs
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], run_id),
        ).fetchone()

    assert run == ([], [])


def test_other_tenant_cannot_read_retrieval_run(
    retrieval_context,
):
    context = retrieval_context

    run_id = context["repository"].record_retrieval_run(
        interaction_id=context["interaction_id"],
        outcome=make_outcome(),
        tenant_id=context["tenant_id"],
    )

    other_tenant = f"other-retrieval-tenant-{uuid4()}"

    with get_connection(other_tenant) as connection:
        run = connection.execute(
            """
            SELECT id
            FROM retrieval_runs
            WHERE id = %s
            """,
            (run_id,),
        ).fetchone()

    assert run is None