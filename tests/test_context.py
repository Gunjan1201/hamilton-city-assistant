
import pytest

from hamilton_assistant.context import (
    ContextAssembler,
    ContextBudget,
    estimate_tokens,
)


def test_default_context_budget():
    budget = ContextBudget()

    assert budget.max_context_tokens == 4000
    assert budget.reserved_output_tokens == 500
    assert budget.available_input_tokens == 3500


def test_custom_context_budget():
    budget = ContextBudget(
        max_context_tokens=8000,
        reserved_output_tokens=1000,
    )

    assert budget.available_input_tokens == 7000


def test_estimate_tokens():
    assert estimate_tokens("Hello Hamilton City Assistant") == 4


def test_estimate_tokens_empty_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0


def test_reject_zero_context_budget():
    budget = ContextBudget(max_context_tokens=0)

    with pytest.raises(ValueError):
        budget.validate()


def test_reject_negative_output_reservation():
    budget = ContextBudget(
        max_context_tokens=4000,
        reserved_output_tokens=-100,
    )

    with pytest.raises(ValueError):
        budget.validate()


def test_reject_output_reservation_equal_to_context():
    budget = ContextBudget(
        max_context_tokens=4000,
        reserved_output_tokens=4000,
    )

    with pytest.raises(ValueError):
        budget.validate()


def test_assembler_preserves_required_messages():
    assembler = ContextAssembler(ContextBudget())

    result = assembler.assemble(
        system_prompt="You are a Hamilton City assistant.",
        history=[],
        retrieved_chunks=[],
        question="When is garbage collected?",
    )

    assert result.messages[0]["role"] == "system"
    assert result.messages[-1]["role"] == "user"
    assert "When is garbage collected?" in (
        result.messages[-1]["content"]
    )


def test_assembler_prioritizes_recent_history():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=11,
            reserved_output_tokens=5,
        )
    )

    history = [
        {"role": "user", "content": "old message one two"},
        {"role": "assistant", "content": "old reply one two"},
        {"role": "user", "content": "recent question"},
    ]

    result = assembler.assemble(
        system_prompt="System instructions",
        history=history,
        retrieved_chunks=[],
        question="Current question",
    )

    assert result.included_history == [history[-1]]
    assert result.dropped_history == history[:2]


def test_assembler_prioritizes_most_relevant_retrieval():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=12,
            reserved_output_tokens=2,
        )
    )

    chunks = [
        "old unrelated information",
        "some less relevant information",
        "most relevant information",
    ]

    result = assembler.assemble(
        system_prompt="System rules",
        history=[],
        retrieved_chunks=chunks,
        question="Garbage collection schedule?",
    )

    assert result.included_retrieved == [
        "most relevant information"
    ]

    assert result.dropped_retrieved == chunks[:2]


def test_assembler_places_retrieval_before_question():
    assembler = ContextAssembler(ContextBudget())

    result = assembler.assemble(
        system_prompt="You are a City assistant.",
        history=[],
        retrieved_chunks=[
            "General waste information.",
            "Garbage collection happens weekly.",
        ],
        question="When is garbage collected?",
    )

    final_content = result.messages[-1]["content"]

    assert final_content.index(
        "Garbage collection happens weekly."
    ) < final_content.index("When is garbage collected?")


def test_assembler_rejects_empty_system_prompt():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt=" ",
            history=[],
            retrieved_chunks=[],
            question="Hello?",
        )


def test_assembler_rejects_empty_question():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt="System instructions",
            history=[],
            retrieved_chunks=[],
            question=" ",
        )


def test_assembler_rejects_invalid_history_role():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt="System instructions",
            history=[
                {"role": "system", "content": "Unexpected instruction"}
            ],
            retrieved_chunks=[],
            question="Hello?",
        )


def test_assembler_rejects_invalid_retrieved_chunks():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt="System instructions",
            history=[],
            retrieved_chunks=["Valid text", 123],
            question="Hello?",
        )


def test_assembler_rejects_mandatory_content_over_budget():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=5,
            reserved_output_tokens=2,
        )
    )

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt="one two three",
            history=[],
            retrieved_chunks=[],
            question="four five six",
        )


def test_assembler_includes_memory_summary():
    assembler = ContextAssembler(ContextBudget())

    result = assembler.assemble(
        system_prompt="System instructions",
        history=[],
        retrieved_chunks=[],
        question="What about my previous question?",
        memory_summary="Resident previously asked about recycling.",
    )

    assert result.included_memory_summary == (
        "Resident previously asked about recycling."
    )
    assert "Conversation memory:" in result.messages[-1]["content"]


def test_assembler_drops_memory_summary_when_budget_is_insufficient():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=8,
            reserved_output_tokens=2,
        )
    )

    result = assembler.assemble(
        system_prompt="one two",
        history=[],
        retrieved_chunks=[],
        question="three four",
        memory_summary="five six seven",
    )

    assert result.included_memory_summary is None


def test_assembler_rejects_invalid_memory_summary():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(ValueError):
        assembler.assemble(
            system_prompt="System instructions",
            history=[],
            retrieved_chunks=[],
            question="Hello?",
            memory_summary=123,
        )
