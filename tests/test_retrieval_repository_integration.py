from uuid import uuid4

import pytest

from hamilton_assistant.db.connection import (
    get_admin_connection,
    get_connection,
)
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

    with get_admin_connection() as connection:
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
    )


def test_record_retrieval_run_persists_all_stages(retrieval_context):
    context = retrieval_context

    run_id = context["repository"].record_retrieval_run(
        interaction_id=context["interaction_id"],
        outcome=make_outcome(),
        included_chunk_ids=[102],
        dropped_chunk_ids=[101],
        tenant_id=context["tenant_id"],
    )

    with get_admin_connection() as connection:
        run = connection.execute(
            """
            SELECT
                retrieval_method,
                embedding_model,
                candidate_limit,
                final_limit,
                semantic_count,
                keyword_count,
                fused_count,
                selected_count,
                latency_ms,
                filters,
                interaction_id
            FROM retrieval_runs
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], run_id),
        ).fetchone()

        results = connection.execute(
            """
            SELECT
                chunk_id,
                stage,
                rank,
                score,
                score_type,
                source_url,
                source_title
            FROM retrieval_results
            WHERE tenant_id = %s
              AND retrieval_run_id = %s
            ORDER BY stage, rank
            """,
            (context["tenant_id"], run_id),
        ).fetchall()

    assert run is not None
    assert run[:9] == (
        "hybrid",
        "text-embedding-3-small",
        20,
        5,
        2,
        2,
        2,
        2,
        125,
    )

    assert run[9] == {
        "categories": ["waste"],
        "source_urls": ["https://www.hamilton.ca/garbage"],
        "candidate_limits": {
            "semantic": 30,
            "keyword": 30,
            "fusion": 20,
            "final": 5,
        },
        "reranking": {
            "model": None,
            "status": "disabled",
            "latency_ms": 0,
            "total_tokens": 0,
            "scores": [],
        },
        "evidence_selection": {
            "token_budget": 2500,
            "estimated_tokens_used": 0,
        },
    }
    assert str(run[10]) == context["interaction_id"]

    stages = [row[1] for row in results]

    assert stages.count("semantic") == 2
    assert stages.count("keyword") == 2
    assert stages.count("fused") == 2
    assert stages.count("selected") == 2
    assert stages.count("context_included") == 1
    assert stages.count("context_dropped") == 1

    expected_results = {
        "semantic": [
            (101, 1, 0.12, "cosine_distance"),
            (102, 2, 0.18, "cosine_distance"),
        ],
        "keyword": [
            (102, 1, 0.85, "ts_rank_cd"),
            (103, 2, 0.62, "ts_rank_cd"),
        ],
        "fused": [
            (102, 1, 0.032, "rrf"),
            (101, 2, 0.016, "rrf"),
        ],
        "selected": [
            (102, 1, 0.032, "rrf"),
            (101, 2, 0.016, "rrf"),
        ],
        "context_included": [
            (102, 1, None, "none"),
        ],
        "context_dropped": [
            (101, 1, None, "none"),
        ],
    }

    for stage, expected_rows in expected_results.items():
        actual_rows = [
            (
                row[0],
                row[2],
                row[3],
                row[4],
            )
            for row in results
            if row[1] == stage
        ]

        assert actual_rows == expected_rows, (
            f"Unexpected persisted records for stage: {stage}"
        )

    for row in results:
        assert row[5] == "https://www.hamilton.ca/garbage"
        assert row[6] == "Garbage and Recycling"


def test_record_retrieval_run_with_empty_fused_results(
    retrieval_context,
):
    context = retrieval_context
    outcome = make_outcome()

    outcome = RetrievalOutcome(
        semantic_results=outcome.semantic_results,
        keyword_results=outcome.keyword_results,
        fused_results=[],
        embedding_model=outcome.embedding_model,
        candidate_limit=outcome.candidate_limit,
        final_limit=outcome.final_limit,
        filters=outcome.filters,
        latency_ms=outcome.latency_ms,
    )

    run_id = context["repository"].record_retrieval_run(
        interaction_id=context["interaction_id"],
        outcome=outcome,
        tenant_id=context["tenant_id"],
    )

    with get_admin_connection() as connection:
        run = connection.execute(
            """
            SELECT fused_count, selected_count
            FROM retrieval_runs
            WHERE tenant_id = %s
              AND id = %s
            """,
            (context["tenant_id"], run_id),
        ).fetchone()

        stages = connection.execute(
            """
            SELECT DISTINCT stage
            FROM retrieval_results
            WHERE tenant_id = %s
              AND retrieval_run_id = %s
            """,
            (context["tenant_id"], run_id),
        ).fetchall()

    assert run == (0, 0)
    assert {row[0] for row in stages} == {"semantic", "keyword"}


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

        results = connection.execute(
            """
            SELECT id
            FROM retrieval_results
            WHERE retrieval_run_id = %s
            """,
            (run_id,),
        ).fetchall()

    assert run is None
    assert results == []
