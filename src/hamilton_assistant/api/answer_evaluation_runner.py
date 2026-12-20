from pathlib import Path

from hamilton_assistant.api.answer_evaluation import (
    AnswerEvaluation,
    AnswerEvaluationSummary,
    AnswerEvaluator,
    EvaluatedClaim,
    ExpectedClaim,
)
from hamilton_assistant.api.answer_evaluation_dataset import (
    AnswerEvaluationCase,
    load_evaluation_cases,
)


def evaluate_case(case: AnswerEvaluationCase) -> AnswerEvaluation:
    """Evaluate the reviewed reference answer for one benchmark case."""

    expected_claims = [
        ExpectedClaim(
            claim_id=claim.claim_id,
            description=claim.description,
            supporting_source_urls=frozenset(claim.supporting_source_urls),
        )
        for claim in case.expected_claims
    ]

    evaluated_claims = [
        EvaluatedClaim(
            claim_id=annotation.claim_id,
            supported=annotation.supported,
            citation_labels=tuple(annotation.citation_labels),
        )
        for annotation in case.reference_claim_annotations
    ]

    citations = [citation.model_dump() for citation in case.reference_citations]

    abstained = case.reference_abstained

    return AnswerEvaluator.evaluate(
        evaluated_claims=evaluated_claims,
        expected_claims=expected_claims,
        citations=citations,
        should_abstain=case.should_abstain,
        abstained=abstained,
    )


def evaluate_dataset(
    path: Path | str,
) -> tuple[list[tuple[str, AnswerEvaluation]], AnswerEvaluationSummary]:
    """Evaluate all manually reviewed cases in a dataset."""

    cases = load_evaluation_cases(path)

    if not cases:
        raise ValueError("Evaluation dataset contains no cases.")

    results = [(case.id, evaluate_case(case)) for case in cases]

    summary = AnswerEvaluator.summarize([evaluation for _, evaluation in results])

    return results, summary


def print_evaluation_report(
    results: list[tuple[str, AnswerEvaluation]],
    summary: AnswerEvaluationSummary,
) -> None:
    """Print per-case metrics and aggregate benchmark results."""

    print("\nANSWER QUALITY EVALUATION")
    print("=" * 60)

    for case_id, evaluation in results:
        print(f"\nCase: {case_id}")
        print(f"  Groundedness:       {evaluation.groundedness:.3f}")
        print(f"  Citation validity:  {evaluation.citation_validity:.3f}")
        print(f"  Citation coverage:  {evaluation.citation_coverage:.3f}")
        print(f"  Completeness:       {evaluation.completeness:.3f}")
        print(f"  Abstention correct: {evaluation.abstention_correct}")
        print(
            f"  Claims:             "
            f"{evaluation.supported_claim_count}/{evaluation.claim_count} supported"
        )
        print(
            f"  Citations:          "
            f"{evaluation.covered_claim_count}/{evaluation.supported_claim_count} "
            "supported claims covered"
        )

    print("\nAGGREGATE RESULTS")
    print("=" * 60)
    print(f"Cases evaluated:     {summary.case_count}")
    print(f"Groundedness:        {summary.groundedness:.3f}")
    print(f"Citation validity:   {summary.citation_validity:.3f}")
    print(f"Citation coverage:   {summary.citation_coverage:.3f}")
    print(f"Completeness:        {summary.completeness:.3f}")
    print(f"Abstention accuracy: {summary.abstention_accuracy:.3f}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    dataset_path = (
        project_root / "config" / "evaluation" / "answer_evaluation_cases.json"
    )

    results, summary = evaluate_dataset(dataset_path)
    print_evaluation_report(results, summary)


if __name__ == "__main__":
    main()
