import pytest

from hamilton_assistant.api.answer_evaluation import (
    AnswerEvaluator,
    EvaluatedClaim,
    ExpectedClaim,
)

SOURCE_URL = "https://www.hamilton.ca/garbage-collection"
SECOND_SOURCE_URL = "https://www.hamilton.ca/recycling"


def create_expected_claims() -> list[ExpectedClaim]:
    return [
        ExpectedClaim(
            claim_id="collection_schedule",
            description="Residents can find their collection schedule online.",
            supporting_source_urls=frozenset({SOURCE_URL}),
        ),
        ExpectedClaim(
            claim_id="curb_placement",
            description="Residents should follow the published curb placement rules.",
            supporting_source_urls=frozenset({SOURCE_URL}),
        ),
    ]


def create_citations() -> list[dict[str, str]]:
    return [
        {
            "label": "S1",
            "title": "Garbage Collection",
            "url": SOURCE_URL,
            "category": "waste_recycling",
        },
        {
            "label": "S2",
            "title": "Recycling",
            "url": SECOND_SOURCE_URL,
            "category": "waste_recycling",
        },
    ]


def create_evaluated_claims() -> list[EvaluatedClaim]:
    return [
        EvaluatedClaim(
            claim_id="collection_schedule",
            supported=True,
            citation_labels=("S1",),
        ),
        EvaluatedClaim(
            claim_id="curb_placement",
            supported=True,
            citation_labels=("S1",),
        ),
    ]


def test_evaluate_fully_supported_answer():
    result = AnswerEvaluator.evaluate(
        evaluated_claims=create_evaluated_claims(),
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    assert result.groundedness == 1.0
    assert result.citation_validity == 1.0
    assert result.citation_coverage == 1.0
    assert result.completeness == 1.0
    assert result.abstention_correct is True

    assert result.claim_count == 2
    assert result.supported_claim_count == 2
    assert result.valid_citation_count == 2
    assert result.expected_claim_count == 2
    assert result.covered_claim_count == 2


def test_groundedness_detects_unsupported_claims():
    claims = create_evaluated_claims()
    claims[1] = EvaluatedClaim(
        claim_id="curb_placement",
        supported=False,
        citation_labels=("S1",),
    )

    result = AnswerEvaluator.evaluate(
        evaluated_claims=claims,
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    assert result.groundedness == 0.5
    assert result.supported_claim_count == 1


def test_citation_coverage_detects_missing_citations():
    claims = create_evaluated_claims()
    claims[1] = EvaluatedClaim(
        claim_id="curb_placement",
        supported=True,
        citation_labels=(),
    )

    result = AnswerEvaluator.evaluate(
        evaluated_claims=claims,
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    assert result.citation_coverage == 0.5
    assert result.completeness == 1.0


def test_citation_coverage_detects_unrelated_source():
    claims = create_evaluated_claims()
    claims[1] = EvaluatedClaim(
        claim_id="curb_placement",
        supported=True,
        citation_labels=("S2",),
    )

    result = AnswerEvaluator.evaluate(
        evaluated_claims=claims,
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    assert result.citation_coverage == 0.5
    assert result.completeness == 1.0


def test_invalid_external_citation_reduces_validity():
    citations = create_citations()
    citations[1] = {
        "label": "S2",
        "title": "Unofficial Information",
        "url": "https://example.com/garbage",
        "category": "waste_recycling",
    }

    result = AnswerEvaluator.evaluate(
        evaluated_claims=create_evaluated_claims(),
        expected_claims=create_expected_claims(),
        citations=citations,
        should_abstain=False,
        abstained=False,
    )

    assert result.citation_validity == 0.5


def test_http_citation_is_invalid():
    citations = [
        {
            "label": "S1",
            "title": "Garbage Collection",
            "url": "http://www.hamilton.ca/garbage",
            "category": "waste_recycling",
        }
    ]

    result = AnswerEvaluator.evaluate(
        evaluated_claims=[
            EvaluatedClaim(
                claim_id="collection_schedule",
                supported=True,
                citation_labels=("S1",),
            )
        ],
        expected_claims=create_expected_claims(),
        citations=citations,
        should_abstain=False,
        abstained=False,
    )

    assert result.citation_validity == 0.0
    assert result.citation_coverage == 0.0


def test_subdomain_of_official_domain_is_valid():
    citations = [
        {
            "label": "S1",
            "title": "Garbage Collection",
            "url": "https://portal.hamilton.ca/garbage",
            "category": "waste_recycling",
        }
    ]

    result = AnswerEvaluator.evaluate(
        evaluated_claims=[
            EvaluatedClaim(
                claim_id="collection_schedule",
                supported=True,
                citation_labels=("S1",),
            )
        ],
        expected_claims=create_expected_claims(),
        citations=citations,
        should_abstain=False,
        abstained=False,
    )

    assert result.citation_validity == 1.0


def test_correct_abstention():
    result = AnswerEvaluator.evaluate(
        evaluated_claims=[],
        expected_claims=[],
        citations=[],
        should_abstain=True,
        abstained=True,
    )

    assert result.abstention_correct is True
    assert result.groundedness == 1.0
    assert result.completeness == 1.0


def test_incorrect_abstention():
    result = AnswerEvaluator.evaluate(
        evaluated_claims=[],
        expected_claims=[],
        citations=[],
        should_abstain=False,
        abstained=True,
    )

    assert result.abstention_correct is False


def test_answering_when_abstention_is_required_is_incorrect():
    result = AnswerEvaluator.evaluate(
        evaluated_claims=[
            EvaluatedClaim(
                claim_id="collection_schedule",
                supported=False,
            )
        ],
        expected_claims=create_expected_claims(),
        citations=[],
        should_abstain=True,
        abstained=False,
    )

    assert result.abstention_correct is False


def test_unknown_evaluated_claim_is_rejected():
    with pytest.raises(ValueError, match="unknown IDs"):
        AnswerEvaluator.evaluate(
            evaluated_claims=[
                EvaluatedClaim(
                    claim_id="unknown_claim",
                    supported=True,
                )
            ],
            expected_claims=create_expected_claims(),
            citations=[],
            should_abstain=False,
            abstained=False,
        )


def test_duplicate_expected_claim_ids_are_rejected():
    claims = create_expected_claims()
    claims.append(claims[0])

    with pytest.raises(ValueError, match="unique"):
        AnswerEvaluator.evaluate(
            evaluated_claims=[],
            expected_claims=claims,
            citations=[],
            should_abstain=False,
            abstained=False,
        )


def test_duplicate_evaluated_claim_ids_are_rejected():
    claims = create_evaluated_claims()
    claims.append(claims[0])

    with pytest.raises(ValueError, match="unique"):
        AnswerEvaluator.evaluate(
            evaluated_claims=claims,
            expected_claims=create_expected_claims(),
            citations=create_citations(),
            should_abstain=False,
            abstained=False,
        )


def test_duplicate_citation_labels_are_rejected():
    citations = create_citations()
    citations[1]["label"] = "S1"

    with pytest.raises(ValueError, match="Duplicate citation label"):
        AnswerEvaluator.evaluate(
            evaluated_claims=create_evaluated_claims(),
            expected_claims=create_expected_claims(),
            citations=citations,
            should_abstain=False,
            abstained=False,
        )


def test_empty_evaluation_summary_is_rejected():
    with pytest.raises(ValueError, match="At least one evaluation"):
        AnswerEvaluator.summarize([])


def test_summary_calculates_average_metrics():
    first = AnswerEvaluator.evaluate(
        evaluated_claims=create_evaluated_claims(),
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    second = AnswerEvaluator.evaluate(
        evaluated_claims=[
            EvaluatedClaim(
                claim_id="collection_schedule",
                supported=True,
                citation_labels=("S1",),
            )
        ],
        expected_claims=create_expected_claims(),
        citations=create_citations(),
        should_abstain=False,
        abstained=False,
    )

    summary = AnswerEvaluator.summarize([first, second])

    assert summary.case_count == 2
    assert summary.groundedness == 1.0
    assert summary.citation_validity == 1.0
    assert summary.citation_coverage == 1.0
    assert summary.completeness == 0.75
    assert summary.abstention_accuracy == 1.0
