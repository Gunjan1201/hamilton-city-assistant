import pytest

from hamilton_assistant.context import (
    ContextAssembler,
    ContextBudget,
    estimate_tokens,
)


def test_default_context_budget():
    budget = ContextBudget()

    assert budget.max_context_tokens == 4500
    assert budget.reserved_output_tokens == 800
    assert budget.available_input_tokens == 3700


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
    assert "When is garbage collected?" in (result.messages[-1]["content"])


def test_assembler_prioritizes_recent_history():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=14,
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
            max_context_tokens=16,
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

    assert result.included_retrieved == ["most relevant information"]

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
            history=[{"role": "system", "content": "Unexpected instruction"}],
            retrieved_chunks=[],
            question="Hello?",
        )


def test_assembler_rejects_invalid_retrieved_chunks():
    assembler = ContextAssembler(ContextBudget())

    with pytest.raises(TypeError):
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

    with pytest.raises(TypeError):
        assembler.assemble(
            system_prompt="System instructions",
            history=[],
            retrieved_chunks=[],
            question="Hello?",
            memory_summary=123,
        )


def test_assembler_gracefully_drops_optional_context():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=18,
            reserved_output_tokens=2,
        )
    )

    result = assembler.assemble(
        system_prompt="system rules",
        history=[
            {
                "role": "user",
                "content": "old conversation contains several extra words",
            },
        ],
        retrieved_chunks=[
            "relevant city information",
        ],
        question="current question",
        memory_summary="old memory details",
    )

    # Mandatory content is preserved.
    assert result.messages[0]["content"] == "system rules"
    assert "current question" in result.messages[-1]["content"]

    # Higher-priority retrieved information is retained.
    assert result.included_retrieved == ["relevant city information"]

    # Optional information that cannot fit is dropped.
    assert result.included_memory_summary is None
    assert result.dropped_history == [
        {
            "role": "user",
            "content": "old conversation contains several extra words",
        }
    ]


def test_assembler_stops_history_at_first_oversized_message():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=15,
            reserved_output_tokens=5,
        )
    )

    history = [
        {"role": "user", "content": "old message"},
        {"role": "assistant", "content": "this middle message is far too large"},
        {"role": "user", "content": "new message"},
    ]

    result = assembler.assemble(
        system_prompt="system",
        history=history,
        retrieved_chunks=[],
        question="question",
    )

    assert result.included_history == [history[2]]
    assert result.dropped_history == history[:2]


def test_assembler_reports_dropped_retrieved_information():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=15,
            reserved_output_tokens=2,
        )
    )

    chunks = [
        "old city information takes many words",
        "important garbage schedule details",
    ]

    result = assembler.assemble(
        system_prompt="system",
        history=[],
        retrieved_chunks=chunks,
        question="garbage schedule",
    )

    assert result.included_retrieved == ["important garbage schedule details"]
    assert result.dropped_retrieved == ["old city information takes many words"]


def test_assembler_never_exceeds_available_input_budget():
    budget = ContextBudget(
        max_context_tokens=20,
        reserved_output_tokens=5,
    )

    assembler = ContextAssembler(budget)

    result = assembler.assemble(
        system_prompt="system instructions",
        history=[
            {"role": "user", "content": "previous question words"},
            {"role": "assistant", "content": "previous answer words"},
        ],
        retrieved_chunks=[
            "less relevant city information",
            "most relevant city information",
        ],
        question="current resident question",
        memory_summary="conversation memory summary",
    )

    assert result.estimated_input_tokens <= budget.available_input_tokens


def test_context_assembly_tracks_original_retrieved_indices():
    from hamilton_assistant.context import ContextAssembler, ContextBudget

    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=100,
            reserved_output_tokens=20,
        )
    )

    chunks = [
        "First source contains a small amount of information.",
        "Second source contains a small amount of information.",
        "Third source contains a small amount of information.",
    ]

    result = assembler.assemble(
        system_prompt="You are a City assistant.",
        history=[],
        retrieved_chunks=chunks,
        question="What information is available?",
    )

    assert result.included_retrieved_indices == [2, 1, 0]
    assert result.dropped_retrieved_indices == []
    assert result.included_retrieved == list(reversed(chunks))


def test_context_assembly_preserves_identity_of_duplicate_chunks():
    from hamilton_assistant.context import ContextAssembler, ContextBudget

    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=45,
            reserved_output_tokens=10,
        )
    )

    duplicate = "This is repeated source content with several words."

    chunks = [
        duplicate,
        duplicate,
        "A separate source containing additional information and words.",
    ]

    result = assembler.assemble(
        system_prompt="You are a City assistant.",
        history=[],
        retrieved_chunks=chunks,
        question="Explain the available information.",
    )

    all_indices = (
        result.included_retrieved_indices
        + result.dropped_retrieved_indices
    )

    assert sorted(all_indices) == [0, 1, 2]
    assert len(set(all_indices)) == 3

    for index in result.included_retrieved_indices:
        assert chunks[index] in result.included_retrieved

    for index in result.dropped_retrieved_indices:
        assert chunks[index] in result.dropped_retrieved
