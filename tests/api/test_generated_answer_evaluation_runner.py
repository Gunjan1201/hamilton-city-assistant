from pathlib import Path

import pytest

from hamilton_assistant.api.generated_answer_evaluation_runner import (
    evaluate_generated_review,
    evaluate_generated_review_dataset,
    print_generated_answer_evaluation_report,
)
from hamilton_assistant.api.generated_answer_review import (
    load_generated_answer_reviews,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REVIEW_DATASET = (
    PROJECT_ROOT / "config" / "evaluation" / "generated_answer_reviews.json"
)


def test_garbage_answer_evaluation_identifies_missing_citation_coverage():
    reviews = load_generated_answer_reviews(REVIEW_DATASET)
    review = next(
        item for item in reviews if item.case_id == "live_garbage_curb_timing"
    )

    result = evaluate_generated_review(review)

    assert result.evaluation.groundedness == 1.0
    assert result.evaluation.completeness == 1.0
    assert result.evaluation.citation_coverage == 0.5
    assert result.irrelevant_citation_count == 0
    assert result.total_citation_count == 1


def test_recycling_answer_identifies_irrelevant_citations():
    reviews = load_generated_answer_reviews(REVIEW_DATASET)
    review = next(
        item for item in reviews if item.case_id == "live_missed_recycling_contact"
    )

    result = evaluate_generated_review(review)

    assert result.evaluation.groundedness == 1.0
    assert result.evaluation.citation_coverage == 1.0
    assert result.irrelevant_citation_count == 3
    assert result.total_citation_count == 4


def test_population_answer_preserves_human_reviewed_abstention():
    reviews = load_generated_answer_reviews(REVIEW_DATASET)
    review = next(item for item in reviews if item.case_id == "live_population_2050")

    result = evaluate_generated_review(review)

    assert review.generated_abstained is False
    assert review.reviewed_abstained is True
    assert result.evaluation.abstention_correct is True
    assert result.irrelevant_citation_count == 5
    assert result.total_citation_count == 5


def test_generated_review_dataset_evaluates_all_cases():
    results, summary = evaluate_generated_review_dataset(REVIEW_DATASET)

    assert len(results) == 3
    assert summary.case_count == 3
    assert {result.case_id for result in results} == {
        "live_garbage_curb_timing",
        "live_missed_recycling_contact",
        "live_population_2050",
    }


def test_generated_review_dataset_rejects_empty_dataset(tmp_path):
    empty_dataset = tmp_path / "empty_reviews.json"
    empty_dataset.write_text("[]", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="contains no cases",
    ):
        evaluate_generated_review_dataset(empty_dataset)


def test_generated_answer_report_includes_evaluation_metrics(capsys):
    results, summary = evaluate_generated_review_dataset(REVIEW_DATASET)

    print_generated_answer_evaluation_report(results, summary)

    output = capsys.readouterr().out

    assert "GENERATED ANSWER EVALUATION" in output
    assert "AGGREGATE RESULTS" in output
    assert "Groundedness:" in output
    assert "Citation coverage:" in output
    assert "Abstention accuracy:" in output
    assert "Irrelevant citations:" in output
