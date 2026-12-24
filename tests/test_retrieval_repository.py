
from contextlib import contextmanager
from dataclasses import replace
from uuid import uuid4

import pytest

import hamilton_assistant.db.retrieval_repository as retrieval_repository
from hamilton_assistant.retrieval.models import (
    RankedChunk,
    RetrievalFilters,
    RetrievalOutcome,
    RetrievedChunk,
)


def make_result(chunk_id: int, rank: int) -> RankedChunk:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        source_document_id=1,
        chunk_index=rank - 1,
        content=f"Test content for chunk {chunk_id}",
        source_url="https://www.hamilton.ca/garbage",
        title="Garbage collection",
        category="waste",
    )

    return RankedChunk(
        chunk=chunk,
        rank=rank,
        score=0.95 - (rank * 0.01),
    )


def make_outcome() -> RetrievalOutcome:
    return RetrievalOutcome(
        semantic_results=[
            make_result(101, 1),
            make_result(102, 2),
        ],
        keyword_results=[
            make_result(102, 1),
            make_result(103, 2),
        ],
        fused_results=[],
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        final_limit=5,
        filters=RetrievalFilters(
            categories=("waste",),
            source_urls=("https://www.hamilton.ca/garbage",),
        ),
        latency_ms=125,
        reranking_model="voyage-rerank",
        reranking_status="success",
        reranking_latency_ms=45,
        reranking_tokens=120,
    )


class FakeConnection:
    def __init__(self):
        self.execute_calls = []

    def execute(self, query, params):
        self.execute_calls.append((query, params))
        return type(
            "FakeCursor",
            (),
            {"fetchone": lambda self: (uuid4(),)},
        )()


def install_fake_connection(monkeypatch, connection):
    @contextmanager
    def fake_get_connection(tenant_id):
        yield connection

    monkeypatch.setattr(
        retrieval_repository,
        "get_connection",
        fake_get_connection,
    )


def test_record_retrieval_run_persists_compact_telemetry(monkeypatch):
    connection = FakeConnection()
    install_fake_connection(monkeypatch, connection)

    repository = retrieval_repository.RetrievalRepository()
    interaction_id = str(uuid4())

    run_id = repository.record_retrieval_run(
        interaction_id=interaction_id,
        outcome=make_outcome(),
        tenant_id="test-tenant",
    )

    assert run_id
    assert len(connection.execute_calls) == 1

    query, params = connection.execute_calls[0]

    normalized_query = " ".join(query.split())

    assert "INSERT INTO retrieval_runs" in normalized_query
    assert "semantic_chunk_ids, keyword_chunk_ids" in normalized_query

    assert params[0] == "test-tenant"
    assert params[1] == retrieval_repository.UUID(interaction_id)
    assert params[2] == "text-embedding-3-small"
    assert params[3:5] == (20, 5)

    # Preserve retrieval rank order and overlapping IDs.
    assert params[5] == [101, 102]
    assert params[6] == [102, 103]
    assert params[7] == 125

    filters = params[8].obj

    assert filters["categories"] == ["waste"]
    assert filters["source_urls"] == [
        "https://www.hamilton.ca/garbage"
    ]

    assert filters["reranking"] == {
        "model": "voyage-rerank",
        "status": "success",
        "latency_ms": 45,
        "total_tokens": 120,
    }


def test_record_retrieval_run_supports_empty_results(monkeypatch):
    connection = FakeConnection()
    install_fake_connection(monkeypatch, connection)

    outcome = replace(
        make_outcome(),
        semantic_results=[],
        keyword_results=[],
    )

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    params = connection.execute_calls[0][1]

    assert params[5] == []
    assert params[6] == []


def test_record_retrieval_run_uses_default_reranking_metadata(
    monkeypatch,
):
    connection = FakeConnection()
    install_fake_connection(monkeypatch, connection)

    outcome = replace(
        make_outcome(),
        reranking_model=None,
        reranking_status="disabled",
        reranking_latency_ms=0,
        reranking_tokens=0,
    )

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    filters = connection.execute_calls[0][1][8].obj

    assert filters["reranking"] == {
        "model": None,
        "status": "disabled",
        "latency_ms": 0,
        "total_tokens": 0,
    }


def test_record_retrieval_run_supports_missing_filters(monkeypatch):
    connection = FakeConnection()
    install_fake_connection(monkeypatch, connection)

    outcome = replace(make_outcome(), filters=None)

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    filters = connection.execute_calls[0][1][8].obj

    assert filters == {
        "reranking": {
            "model": "voyage-rerank",
            "status": "success",
            "latency_ms": 45,
            "total_tokens": 120,
        }
    }


def test_record_retrieval_run_rejects_invalid_interaction_id():
    repository = retrieval_repository.RetrievalRepository()

    with pytest.raises(ValueError, match="Invalid interaction ID"):
        repository.record_retrieval_run(
            interaction_id="not-a-uuid",
            outcome=make_outcome(),
        )
