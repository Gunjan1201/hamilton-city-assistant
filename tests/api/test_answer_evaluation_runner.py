import json

from hamilton_assistant.api.answer_evaluation_dataset import (
    load_evaluation_cases,
)
from hamilton_assistant.api.answer_evaluation_runner import (
    evaluate_case,
    evaluate_dataset,
)


def test_evaluate_case_calculates_reference_metrics(tmp_path):
    dataset = [
        {
            "id": "garbage_collection_timing",
            "query": "When should I put my waste at the curb?",
            "should_abstain": False,
            "reference_abstained": False,
            "expected_claims": [
                {
                    "claim_id": "curb_placement_window",
                    "description": "Waste must be placed within the collection window.",
                    "supporting_source_urls": [
                        "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"
                    ],
                }
            ],
            "reference_answer": "Place waste at the curb between 7 pm and 7 am.",
            "reference_claim_annotations": [
                {
                    "claim_id": "curb_placement_window",
                    "supported": True,
                    "citation_labels": ["S1"],
                }
            ],
            "reference_citations": [
                {
                    "label": "S1",
                    "title": "Garbage & Recycling",
                    "url": "https://www.hamilton.ca/home-neighbourhood/garbage-recycling",
                    "category": "waste_recycling",
                }
            ],
            "evidence_chunk_ids": [13],
        }
    ]

    dataset_path = tmp_path / "cases.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    cases = load_evaluation_cases(dataset_path)
    evaluation = evaluate_case(cases[0])

    assert evaluation.groundedness == 1.0
    assert evaluation.citation_validity == 1.0
    assert evaluation.citation_coverage == 1.0
    assert evaluation.completeness == 1.0
    assert evaluation.abstention_correct is True


def test_evaluate_dataset_returns_case_results_and_summary(tmp_path):
    dataset = [
        {
            "id": "garbage_collection_timing",
            "query": "When should I put my waste at the curb?",
            "should_abstain": False,
            "reference_abstained": False,
            "expected_claims": [
                {
                    "claim_id": "curb_placement_window",
                    "description": "Waste must be placed within the collection window.",
                    "supporting_source_urls": [
                        "https://www.hamilton.ca/home-neighbourhood/garbage-recycling"
                    ],
                }
            ],
            "reference_answer": "Place waste at the curb between 7 pm and 7 am.",
            "reference_claim_annotations": [
                {
                    "claim_id": "curb_placement_window",
                    "supported": True,
                    "citation_labels": ["S1"],
                }
            ],
            "reference_citations": [
                {
                    "label": "S1",
                    "title": "Garbage & Recycling",
                    "url": "https://www.hamilton.ca/home-neighbourhood/garbage-recycling",
                    "category": "waste_recycling",
                }
            ],
            "evidence_chunk_ids": [13],
        }
    ]

    dataset_path = tmp_path / "cases.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    results, summary = evaluate_dataset(dataset_path)

    assert len(results) == 1
    assert results[0][0] == "garbage_collection_timing"
    assert summary.case_count == 1
    assert summary.groundedness == 1.0
    assert summary.completeness == 1.0


def test_evaluate_dataset_rejects_empty_dataset(tmp_path):
    dataset_path = tmp_path / "cases.json"
    dataset_path.write_text("[]", encoding="utf-8")

    import pytest

    with pytest.raises(ValueError, match="contains no cases"):
        evaluate_dataset(dataset_path)
