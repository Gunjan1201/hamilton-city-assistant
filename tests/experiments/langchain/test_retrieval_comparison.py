import json
from pathlib import Path

import pytest

from hamilton_assistant.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
)
from experiments.langchain.evaluation.compare_retrieval import (
    RetrievalComparisonError,
    load_evaluation_cases,
    source_id_from_url,
    validate_comparison_configuration,
)


def test_loads_all_evaluation_cases():
    cases = load_evaluation_cases()

    assert len(cases) == 10
    assert cases[0]["id"] == "garbage_collection"


def test_loads_all_relevant_source_ids():
    cases = load_evaluation_cases()

    source_ids = {
        source_id
        for case in cases
        for source_id in case["relevant_source_ids"]
    }

    assert len(source_ids) == 18


def test_source_id_is_deterministic():
    url = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"

    assert source_id_from_url(url) == source_id_from_url(url)


def test_source_id_is_sha256():
    url = "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"

    import hashlib

    expected = hashlib.sha256(url.encode("utf-8")).hexdigest()

    assert source_id_from_url(url) == expected


def test_rejects_empty_source_url():
    with pytest.raises(ValueError):
        source_id_from_url("")


def test_rejects_invalid_result_limit():
    with pytest.raises(ValueError):
        validate_comparison_configuration(result_limit=0)


def test_rejects_candidate_limit_smaller_than_result_limit():
    with pytest.raises(ValueError):
        validate_comparison_configuration(
            result_limit=5,
            candidate_limit=4,
        )


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        validate_comparison_configuration(dimensions=768)


def test_accepts_default_configuration():
    assert validate_comparison_configuration() is None


def test_rejects_duplicate_case_ids(tmp_path: Path):
    data = {
        "tenant_id": "hamilton-city",
        "source_identity": "source_url",
        "cases": [
            {
                "id": "duplicate",
                "query": "First query",
                "relevant_source_urls": ["https://www.hamilton.ca/first"],
            },
            {
                "id": "duplicate",
                "query": "Second query",
                "relevant_source_urls": ["https://www.hamilton.ca/second"],
            },
        ],
    }

    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RetrievalComparisonError):
        load_evaluation_cases(path)