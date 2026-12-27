from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from hamilton_assistant.db import retrieval_repository


def make_result(
    chunk_id: int,
    rank: int,
    score: float,
    *,
    title: str = "Garbage and Recycling",
    url: str = "https://www.hamilton.ca/garbage",
):
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        source_url=url,
        title=title,
    )
    return SimpleNamespace(chunk=chunk, rank=rank, score=score)


def make_outcome():
    return SimpleNamespace(
        semantic_results=[
            make_result(101, 1, 0.12),
            make_result(102, 2, 0.18),
        ],
        keyword_results=[
            make_result(102, 1, 0.85),
            make_result(103, 2, 0.62),
        ],
        fused_results=[
            make_result(102, 1, 0.032),
            make_result(101, 2, 0.016),
        ],
        selected_results=[
            make_result(102, 1, 0.032),
            make_result(101, 2, 0.016),
        ],
        embedding_model="text-embedding-3-small",
        candidate_limit=20,
        semantic_candidate_limit=30,
        keyword_candidate_limit=30,
        final_limit=5,
        evidence_token_budget=2500,
        evidence_tokens_used=120,
        evidence_selection={
            "selected_count": 2,
            "redundant_count": 0,
            "budget_skipped_count": 0,
            "limit_skips": 0,
        },
        reranking_model="rerank-3",
        reranking_status="success",
        reranking_latency_ms=45,
        reranking_tokens=150,
        reranking_scores=[
            {
                "chunk_id": 102,
                "rank": 1,
                "relevance_score": 0.98,
                "cross_encoder_score": 0.98,
                "final_selection_rank": 1,
            },
            {
                "chunk_id": 101,
                "rank": 2,
                "relevance_score": 0.85,
                "cross_encoder_score": 0.85,
                "final_selection_rank": 2,
            },
        ],
        query_retrievals=[
            {
                "query_index": 0,
                "query_type": "primary",
                "semantic_count": 2,
                "keyword_count": 2,
                "semantic_results": [
                    {"chunk_id": 101, "rank": 1, "score": 0.12},
                    {"chunk_id": 102, "rank": 2, "score": 0.18},
                ],
                "keyword_results": [
                    {"chunk_id": 102, "rank": 1, "score": 0.85},
                    {"chunk_id": 103, "rank": 2, "score": 0.62},
                ],
            },
            {
                "query_index": 1,
                "query_type": "alternative",
                "semantic_count": 1,
                "keyword_count": 1,
                "semantic_results": [
                    {"chunk_id": 103, "rank": 1, "score": 0.15},
                ],
                "keyword_results": [
                    {"chunk_id": 101, "rank": 1, "score": 0.72},
                ],
            },
        ],
        filters=SimpleNamespace(
            categories=("waste",),
            source_urls=("https://www.hamilton.ca/garbage",),
        ),
        latency_ms=125,
    )


class FakeConnection:
    def __init__(self):
        self.execute_calls = []
        self.executemany_calls = []
        self.run_id = uuid4()

    def execute(self, query, params):
        self.execute_calls.append((query, params))

        if "INSERT INTO retrieval_runs" in query:
            return SimpleNamespace(fetchone=lambda: (self.run_id,))

        return SimpleNamespace(fetchone=lambda: None)

    def executemany(self, query, rows):
        self.executemany_calls.append((query, rows))


@contextmanager
def fake_connection_context(connection, expected_tenant=None):
    def fake_get_connection(tenant_id):
        if expected_tenant is not None:
            assert tenant_id == expected_tenant
        yield connection

    yield fake_get_connection


def patch_connection(monkeypatch, connection, expected_tenant=None):
    @contextmanager
    def fake_get_connection(tenant_id):
        if expected_tenant is not None:
            assert tenant_id == expected_tenant
        yield connection

    monkeypatch.setattr(
        retrieval_repository,
        "get_connection",
        fake_get_connection,
    )


def test_record_retrieval_run_persists_all_stages_and_new_telemetry(
    monkeypatch,
):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection, "test-tenant")

    repository = retrieval_repository.RetrievalRepository()
    interaction_id = str(uuid4())

    run_id = repository.record_retrieval_run(
        interaction_id=interaction_id,
        outcome=make_outcome(),
        included_chunk_ids=[102],
        dropped_chunk_ids=[101],
        tenant_id="test-tenant",
    )

    assert run_id == str(connection.run_id)

    # One INSERT for retrieval_runs and one for retrieval_run_results.
    assert len(connection.execute_calls) == 2

    # Legacy retrieval_results and new query_retrieval_results writes.
    assert len(connection.executemany_calls) == 2

    run_params = connection.execute_calls[0][1]
    payload = run_params[10].obj

    assert payload["candidate_limits"] == {
        "semantic": 30,
        "keyword": 30,
        "fusion": 20,
        "final": 5,
    }

    assert payload["reranking"]["model"] == "rerank-3"
    assert payload["reranking"]["status"] == "success"
    assert payload["reranking"]["latency_ms"] == 45
    assert payload["reranking"]["total_tokens"] == 150

    assert payload["reranking"]["scores"][0]["cross_encoder_score"] == 0.98
    assert payload["reranking"]["scores"][0]["final_selection_rank"] == 1

    assert payload["evidence_selection"]["token_budget"] == 2500
    assert payload["evidence_selection"]["estimated_tokens_used"] == 120
    assert payload["evidence_selection"]["selected_count"] == 2

    assert run_params[0] == "test-tenant"
    assert run_params[1] == retrieval_repository.UUID(interaction_id)
    assert run_params[2] == "text-embedding-3-small"
    assert run_params[3:10] == (20, 5, 2, 2, 2, 2, 125)

    # Verify legacy retrieval_results rows remain unchanged.
    legacy_rows = connection.executemany_calls[0][1]
    stages = [row[3] for row in legacy_rows]

    assert stages.count("semantic") == 2
    assert stages.count("keyword") == 2
    assert stages.count("fused") == 2
    assert stages.count("selected") == 2
    assert stages.count("context_included") == 1
    assert stages.count("context_dropped") == 1

    included = next(row for row in legacy_rows if row[3] == "context_included")
    dropped = next(row for row in legacy_rows if row[3] == "context_dropped")

    assert included[2] == 102
    assert included[4] == 1
    assert included[5] is None
    assert included[6] == "none"

    assert dropped[2] == 101
    assert dropped[4] == 1
    assert dropped[5] is None
    assert dropped[6] == "none"

    # Verify per-query records preserve their original ranking order.
    query_rows = connection.executemany_calls[1][1]

    assert len(query_rows) == 2

    assert query_rows[0] == (
        "test-tenant",
        connection.run_id,
        0,
        "primary",
        [101, 102],
        [102, 103],
    )

    assert query_rows[1] == (
        "test-tenant",
        connection.run_id,
        1,
        "alternative",
        [103],
        [101],
    )

    # Verify complete stage arrays.
    run_results_sql, run_results_params = connection.execute_calls[1]

    assert "INSERT INTO retrieval_run_results" in run_results_sql

    assert run_results_params == (
        "test-tenant",
        connection.run_id,
        [102, 101],
        [102, 101],
        [102, 101],
        [102],
        [101],
    )


def test_record_retrieval_run_uses_empty_reranked_array_when_disabled(
    monkeypatch,
):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    outcome = make_outcome()
    outcome.reranking_status = "disabled"
    outcome.reranking_scores = []

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    run_results_params = connection.execute_calls[1][1]

    assert run_results_params[3] == []
    assert run_results_params[2] == [102, 101]


def test_record_retrieval_run_uses_empty_reranked_array_on_fallback(
    monkeypatch,
):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    outcome = make_outcome()
    outcome.reranking_status = "fallback"
    outcome.reranking_scores = []

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    run_results_params = connection.execute_calls[1][1]

    assert run_results_params[3] == []
    assert run_results_params[2] == [102, 101]


def test_record_retrieval_run_sorts_complete_reranking_by_rank(
    monkeypatch,
):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    outcome = make_outcome()
    outcome.reranking_scores = [
        {"chunk_id": 101, "rank": 2},
        {"chunk_id": 102, "rank": 1},
    ]

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    run_results_params = connection.execute_calls[1][1]

    assert run_results_params[3] == [102, 101]


def test_record_retrieval_run_supports_no_context_results(monkeypatch):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    outcome = make_outcome()
    outcome.fused_results = []
    outcome.selected_results = []
    outcome.reranking_scores = []

    repository = retrieval_repository.RetrievalRepository()

    run_id = repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    assert run_id
    assert len(connection.execute_calls) == 2
    assert len(connection.executemany_calls) == 2

    legacy_rows = connection.executemany_calls[0][1]

    assert len(legacy_rows) == 4
    assert all(row[3] in {"semantic", "keyword"} for row in legacy_rows)
    assert not any(row[3] in {"fused", "selected"} for row in legacy_rows)
    assert not any(
        row[3] in {"context_included", "context_dropped"} for row in legacy_rows
    )

    run_results_params = connection.execute_calls[1][1]

    assert run_results_params[2:] == ([], [], [], [], [])


def test_record_retrieval_run_preserves_selected_fallback_behavior(
    monkeypatch,
):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    outcome = make_outcome()
    outcome.selected_results = None
    outcome.reranking_status = "fallback"
    outcome.reranking_scores = []

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=outcome,
    )

    run_results_params = connection.execute_calls[1][1]

    assert run_results_params[4] == [102, 101]


def test_record_retrieval_run_rejects_invalid_interaction_id():
    repository = retrieval_repository.RetrievalRepository()

    with pytest.raises(ValueError, match="Invalid interaction ID"):
        repository.record_retrieval_run(
            interaction_id="not-a-uuid",
            outcome=make_outcome(),
        )


def test_record_retrieval_run_preserves_unknown_chunk_source(monkeypatch):
    connection = FakeConnection()
    patch_connection(monkeypatch, connection)

    repository = retrieval_repository.RetrievalRepository()

    repository.record_retrieval_run(
        interaction_id=str(uuid4()),
        outcome=make_outcome(),
        included_chunk_ids=[999],
    )

    legacy_rows = connection.executemany_calls[0][1]
    included = next(row for row in legacy_rows if row[3] == "context_included")

    assert included[2] == 999
    assert included[7] is None
    assert included[8] is None
