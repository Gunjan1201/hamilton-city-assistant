from types import SimpleNamespace
from unittest.mock import MagicMock
from decimal import Decimal
import pytest

from hamilton_assistant.query_preprocessing import (
    QueryPreprocessingResult,
    QueryPreprocessor,
)


def create_result():
    return QueryPreprocessingResult(
        rewritten_query="How do I report missed garbage collection?",
        alternative_queries=[
            "Hamilton missed garbage collection procedure",
        ],
        categories=["waste_recycling"],
    )


def create_preprocessor():
    client = MagicMock()
    client.responses.parse.return_value = SimpleNamespace(output_parsed=create_result())

    return QueryPreprocessor(client=client, model="test-model"), client


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "Hello",
        "hi!",
        "Thank you",
        "good morning",
    ],
)
def test_simple_messages_skip_preprocessing(query):
    preprocessor, client = create_preprocessor()

    assert preprocessor.preprocess(query) is None
    client.responses.parse.assert_not_called()


def test_preprocess_returns_structured_result():
    preprocessor, client = create_preprocessor()

    result = preprocessor.preprocess("How do I report garbage that was not collected?")

    assert result.rewritten_query == ("How do I report missed garbage collection?")
    assert result.categories == ["waste_recycling"]
    assert len(result.alternative_queries) == 1

    client.responses.parse.assert_called_once()

    call_kwargs = client.responses.parse.call_args.kwargs
    assert call_kwargs["model"] == "test-model"
    assert call_kwargs["max_output_tokens"] == 220
    assert call_kwargs["store"] is False
    assert call_kwargs["text_format"] is QueryPreprocessingResult


def test_preprocess_rejects_missing_parsed_result():
    preprocessor, client = create_preprocessor()
    client.responses.parse.return_value = SimpleNamespace(output_parsed=None)

    with pytest.raises(ValueError, match="no parsed result"):
        preprocessor.preprocess("Where can I pay my property taxes?")


def test_invalid_category_is_rejected():
    with pytest.raises(ValueError):
        QueryPreprocessingResult(
            rewritten_query="Where can I pay my property taxes?",
            categories=["invalid_category"],
        )


def test_preprocessor_requires_structured_output_support():
    with pytest.raises(TypeError, match="responses.parse"):
        QueryPreprocessor(client=object(), model="test-model")

def test_preprocess_with_metrics_returns_result_and_usage():
    preprocessor, client = create_preprocessor()

    client.responses.parse.return_value = SimpleNamespace(
        output_parsed=create_result(),
        usage=SimpleNamespace(input_tokens=100, output_tokens=30),
    )

    run = preprocessor.preprocess_with_metrics(
        "How do I report garbage that was not collected?"
    )

    assert run is not None
    assert run.result.rewritten_query == (
        "How do I report missed garbage collection?"
    )
    assert run.input_tokens == 100
    assert run.output_tokens == 30
    assert run.latency_ms >= 0


def test_preprocess_with_metrics_skips_simple_messages():
    preprocessor, client = create_preprocessor()

    assert preprocessor.preprocess_with_metrics("Hello") is None
    client.responses.parse.assert_not_called()


def test_preprocess_remains_backward_compatible():
    preprocessor, _ = create_preprocessor()

    result = preprocessor.preprocess(
        "How do I report garbage that was not collected?"
    )

    assert isinstance(result, QueryPreprocessingResult)