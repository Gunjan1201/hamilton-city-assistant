from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hamilton_assistant.retrieval.voyage_reranker import (
    VOYAGE_RERANK_MODEL,
    RerankResult,
    VoyageReranker,
)


def make_response(
    indexes=(1, 0),
    scores=(0.95, 0.25),
    total_tokens=120,
):
    return SimpleNamespace(
        results=[
            SimpleNamespace(
                index=index,
                relevance_score=score,
            )
            for index, score in zip(indexes, scores)
        ],
        total_tokens=total_tokens,
    )


@pytest.fixture
def client():
    fake_client = Mock()
    fake_client.rerank.return_value = make_response()
    return fake_client


@pytest.fixture
def reranker(client):
    return VoyageReranker(client=client)


def test_rerank_returns_voyage_order_and_scores(reranker, client):
    documents = ["Document A", "Document B"]

    response = reranker.rerank(
        query="recycling collection",
        documents=documents,
        top_k=2,
    )

    assert response.results == [
        RerankResult(index=1, relevance_score=0.95),
        RerankResult(index=0, relevance_score=0.25),
    ]
    assert response.total_tokens == 120
    assert response.model == VOYAGE_RERANK_MODEL
    assert response.latency_ms >= 0

    client.rerank.assert_called_once_with(
        query="recycling collection",
        documents=documents,
        model="rerank-3",
        top_k=2,
        truncation=True,
    )


def test_rerank_passes_none_top_k(reranker, client):
    reranker.rerank(
        query="garbage collection",
        documents=["Document A", "Document B"],
    )

    assert client.rerank.call_args.kwargs["top_k"] is None


def test_rerank_preserves_partial_result_order(client):
    client.rerank.return_value = make_response(
        indexes=(2,),
        scores=(0.88,),
    )

    reranker = VoyageReranker(client=client)

    response = reranker.rerank(
        query="recycling",
        documents=["A", "B", "C"],
        top_k=1,
    )

    assert response.results == [RerankResult(index=2, relevance_score=0.88)]


@pytest.mark.parametrize(
    ("query", "documents", "top_k", "error"),
    [
        ("", ["A"], None, ValueError),
        ("   ", ["A"], None, ValueError),
        ("query", [], None, ValueError),
        ("query", ["A", ""], None, ValueError),
        ("query", ["A", 123], None, ValueError),
        ("query", ["A"], 0, ValueError),
        ("query", ["A"], 2, ValueError),
        ("query", ["A"], True, TypeError),
        ("query", ["A"], 1.5, TypeError),
    ],
)
def test_invalid_input_is_rejected_without_provider_call(
    client,
    query,
    documents,
    top_k,
    error,
):
    reranker = VoyageReranker(client=client)

    with pytest.raises(error):
        reranker.rerank(
            query=query,
            documents=documents,
            top_k=top_k,
        )

    client.rerank.assert_not_called()


def test_invalid_client_is_rejected():
    with pytest.raises(TypeError, match="rerank"):
        VoyageReranker(client=object())


def test_provider_errors_propagate(client):
    client.rerank.side_effect = RuntimeError("Voyage unavailable")

    reranker = VoyageReranker(client=client)

    with pytest.raises(RuntimeError, match="Voyage unavailable"):
        reranker.rerank(
            query="recycling",
            documents=["Document A"],
        )


@pytest.mark.parametrize(
    "response",
    [
        None,
        SimpleNamespace(results=[], total_tokens=10),
        SimpleNamespace(results=None, total_tokens=10),
    ],
)
def test_empty_provider_response_is_rejected(client, response):
    client.rerank.return_value = response
    reranker = VoyageReranker(client=client)

    with pytest.raises(ValueError):
        reranker.rerank(
            query="recycling",
            documents=["Document A"],
        )


@pytest.mark.parametrize(
    ("indexes", "scores", "expected_exception"),
    [
        ((0, 0), (0.9, 0.8), ValueError),
        ((-1,), (0.9,), ValueError),
        ((2,), (0.9,), ValueError),
        ((True,), (0.9,), TypeError),
        ((0,), (float("nan"),), ValueError),
        ((0,), (float("inf"),), ValueError),
        ((0,), ("invalid",), ValueError),
    ],
)
def test_invalid_provider_results_are_rejected(
    client,
    indexes,
    scores,
    expected_exception,
):
    client.rerank.return_value = make_response(
        indexes=indexes,
        scores=scores,
    )

    reranker = VoyageReranker(client=client)

    with pytest.raises(expected_exception):
        reranker.rerank(
            query="recycling",
            documents=["Document A", "Document B"],
        )


@pytest.mark.parametrize("total_tokens", [-1, 1.5, True, None])
def test_invalid_token_usage_is_rejected(client, total_tokens):
    client.rerank.return_value = make_response(
        indexes=(0,),
        scores=(0.9,),
        total_tokens=total_tokens,
    )

    reranker = VoyageReranker(client=client)

    with pytest.raises(ValueError, match="token usage"):
        reranker.rerank(
            query="recycling",
            documents=["Document A"],
        )


def test_provider_cannot_return_more_results_than_top_k(client):
    client.rerank.return_value = make_response(
        indexes=(0, 1),
        scores=(0.9, 0.8),
    )

    reranker = VoyageReranker(client=client)

    with pytest.raises(ValueError, match="more results"):
        reranker.rerank(
            query="recycling",
            documents=["A", "B"],
            top_k=1,
        )
