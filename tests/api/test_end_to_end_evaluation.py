import json

import pytest

from hamilton_assistant.api.answer_generation import NO_EVIDENCE_RESPONSE
from hamilton_assistant.api.end_to_end_evaluation import (
    generate_case_answer,
    print_end_to_end_report,
    run_end_to_end_evaluation,
    save_evaluation_run,
)


class FakeChatService:
    def __init__(self, answer, sources=None):
        self.answer = answer
        self.sources = sources or []
        self.received_messages = []

    def reply(self, message):
        self.received_messages.append(message)

        return {
            "answer": self.answer,
            "sources": self.sources,
            "status": "completed",
        }


def create_case_data(case_id="test_case"):
    return {
        "id": case_id,
        "query": "When is garbage collection?",
        "should_abstain": False,
        "reference_abstained": False,
        "expected_claims": [
            {
                "claim_id": "claim_1",
                "description": "Collection information is available.",
                "supporting_source_urls": ["https://www.hamilton.ca/garbage-recycling"],
            }
        ],
        "reference_answer": "Collection information is available.",
        "reference_claim_annotations": [
            {
                "claim_id": "claim_1",
                "supported": True,
                "citation_labels": ["S1"],
            }
        ],
        "reference_citations": [
            {
                "label": "S1",
                "title": "Garbage and Recycling",
                "url": "https://www.hamilton.ca/garbage-recycling",
                "category": "waste_recycling",
            }
        ],
        "evidence_chunk_ids": [13],
    }


def write_dataset(path, cases):
    path.write_text(
        json.dumps(cases, indent=2),
        encoding="utf-8",
    )
    return path


def test_generate_case_answer_captures_answer_and_citations(tmp_path):
    from hamilton_assistant.api.answer_evaluation_dataset import (
        AnswerEvaluationCase,
    )

    case = AnswerEvaluationCase.model_validate(create_case_data())
    sources = [
        {
            "label": "S1",
            "title": "Garbage and Recycling",
            "url": "https://www.hamilton.ca/garbage-recycling",
            "category": "waste_recycling",
        }
    ]
    chat_service = FakeChatService(
        answer="Collection information is available.",
        sources=sources,
    )

    result = generate_case_answer(case, chat_service)

    assert result.case_id == "test_case"
    assert result.answer == "Collection information is available."
    assert result.citations == sources
    assert result.status == "completed"
    assert result.abstained is False
    assert chat_service.received_messages == ["When is garbage collection?"]


def test_generate_case_answer_detects_no_evidence_abstention():
    from hamilton_assistant.api.answer_evaluation_dataset import (
        AnswerEvaluationCase,
    )

    case = AnswerEvaluationCase.model_validate(create_case_data())
    chat_service = FakeChatService(answer=NO_EVIDENCE_RESPONSE)

    result = generate_case_answer(case, chat_service)

    assert result.answer == NO_EVIDENCE_RESPONSE
    assert result.abstained is True
    assert result.citations == []


def test_run_end_to_end_evaluation_processes_all_cases(tmp_path):
    dataset_path = write_dataset(
        tmp_path / "cases.json",
        [
            create_case_data("case_1"),
            create_case_data("case_2"),
        ],
    )
    chat_service = FakeChatService(answer="Collection information is available.")

    run = run_end_to_end_evaluation(dataset_path, chat_service)

    assert run.case_count == 2
    assert [result.case_id for result in run.results] == [
        "case_1",
        "case_2",
    ]
    assert len(chat_service.received_messages) == 2


def test_save_evaluation_run_writes_json_results(tmp_path):
    dataset_path = write_dataset(
        tmp_path / "cases.json",
        [create_case_data()],
    )
    chat_service = FakeChatService(answer="Collection information is available.")
    run = run_end_to_end_evaluation(dataset_path, chat_service)

    output_path = tmp_path / "results" / "generated_answers.json"
    saved_path = save_evaluation_run(run, output_path)

    assert saved_path == output_path
    assert saved_path.exists()

    saved_data = json.loads(saved_path.read_text(encoding="utf-8"))

    assert saved_data["case_count"] == 1
    assert saved_data["results"][0]["case_id"] == "test_case"
    assert saved_data["results"][0]["answer"] == "Collection information is available."


def test_run_end_to_end_evaluation_rejects_empty_dataset(tmp_path):
    dataset_path = write_dataset(tmp_path / "empty.json", [])
    chat_service = FakeChatService(answer="Unused response.")

    with pytest.raises(
        ValueError,
        match="Evaluation dataset contains no cases",
    ):
        run_end_to_end_evaluation(dataset_path, chat_service)


def test_print_end_to_end_report_displays_answer_and_citations(
    tmp_path,
    capsys,
):
    dataset_path = write_dataset(
        tmp_path / "cases.json",
        [create_case_data()],
    )
    sources = [
        {
            "label": "S1",
            "title": "Garbage and Recycling",
            "url": "https://www.hamilton.ca/garbage-recycling",
            "category": "waste_recycling",
        }
    ]
    chat_service = FakeChatService(
        answer="Collection information is available.",
        sources=sources,
    )

    run = run_end_to_end_evaluation(dataset_path, chat_service)

    print_end_to_end_report(run)

    output = capsys.readouterr().out

    assert "END-TO-END ANSWER EVALUATION" in output
    assert "test_case" in output
    assert "Collection information is available." in output
    assert "Garbage and Recycling" in output
    assert "https://www.hamilton.ca/garbage-recycling" in output
    assert "Abstained: False" in output
    assert "Claim-level factual accuracy requires manual review." in output
