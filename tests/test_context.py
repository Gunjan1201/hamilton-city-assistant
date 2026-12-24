
import pytest

from hamilton_assistant.context import (
    ContextAssembler,
    ContextBudget,
    estimate_tokens,
)
from hamilton_assistant.retrieval.models import (
    HybridRankedChunk,
    RetrievedChunk,
)


def make_result(content, chunk_id=1, source_url="https://hamilton.ca/test"):
    """Create structured retrieval evidence for context assembler tests."""
    return HybridRankedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            source_document_id=chunk_id,
            chunk_index=0,
            content=content,
            source_url=source_url,
            title="T",
            category="C",
            metadata={},
        ),
        rank=1,
        score=1.0,
    )


def test_default_context_budget():
    budget = ContextBudget()

    assert budget.max_context_tokens == 4800
    assert budget.reserved_output_tokens == 800
    assert budget.available_input_tokens == 4000

    assert budget.max_system_prompt_tokens == 500
    assert budget.max_question_tokens == 150
    assert budget.max_evidence_tokens == 2500
    assert budget.max_history_tokens == 600
    assert budget.max_memory_summary_tokens == 250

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
    assert "When is garbage collected?" in result.messages[-1]["content"]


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
            max_context_tokens=25,
            reserved_output_tokens=2,
        )
    )

    chunks = [
        make_result("old unrelated information", chunk_id=1),
        make_result("some less relevant information", chunk_id=2),
        make_result("most relevant information", chunk_id=3),
    ]

    result = assembler.assemble(
        system_prompt="System rules",
        history=[],
        retrieved_chunks=chunks,
        question="Garbage collection schedule?",
    )

    assert result.included_retrieved == [chunks[2]]
    assert result.dropped_retrieved == chunks[:2]


def test_assembler_places_retrieval_before_question():
    assembler = ContextAssembler(ContextBudget())

    result = assembler.assemble(
        system_prompt="You are a City assistant.",
        history=[],
        retrieved_chunks=[
            make_result("General waste information.", chunk_id=1),
            make_result(
                "Garbage collection happens weekly.",
                chunk_id=2,
                source_url="https://hamilton.ca/garbage",
            ),
        ],
        question="When is garbage collected?",
    )

    evidence_message = next(
        message
        for message in result.messages
        if "Relevant City information:" in message["content"]
    )
    question_message = result.messages[-1]

    assert evidence_message["content"].index(
        "Garbage collection happens weekly."
    ) >= 0
    assert "When is garbage collected?" in question_message["content"]
    assert result.messages.index(evidence_message) < result.messages.index(
        question_message
    )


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

    memory_message = next(
        message
        for message in result.messages
        if "Conversation memory:" in message["content"]
    )

    assert "Resident previously asked about recycling." in memory_message["content"]
    assert result.messages.index(memory_message) < len(result.messages) - 1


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
            max_context_tokens=26,
            reserved_output_tokens=2,
        )
    )

    history = [
        {
            "role": "user",
            "content": "old conversation contains several extra words",
        },
    ]
    evidence = make_result("relevant city information")

    result = assembler.assemble(
        system_prompt="system rules",
        history=history,
        retrieved_chunks=[evidence],
        question="current question",
        memory_summary="old memory details",
    )

    # Mandatory content is preserved.
    assert result.messages[0]["content"] == "system rules"
    assert "current question" in result.messages[-1]["content"]

    # Retrieved evidence has priority over history and summary.
    assert result.included_retrieved == [evidence]

    # The history and summary do not fit after evidence is included.
    assert result.included_history == []
    assert result.included_memory_summary is None
    assert result.dropped_history == history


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
            max_context_tokens=23,
            reserved_output_tokens=2,
        )
    )

    chunks = [
        make_result(
            "old city information takes many words",
            chunk_id=1,
        ),
        make_result(
            "important garbage schedule details",
            chunk_id=2,
        ),
    ]

    result = assembler.assemble(
        system_prompt="system",
        history=[],
        retrieved_chunks=chunks,
        question="garbage schedule",
    )

    assert result.included_retrieved == [chunks[1]]
    assert result.dropped_retrieved == [chunks[0]]
    assert result.included_retrieved_indices == [1]
    assert result.dropped_retrieved_indices == [0]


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
            make_result("less relevant city information", chunk_id=1),
            make_result("most relevant city information", chunk_id=2),
        ],
        question="current resident question",
        memory_summary="conversation memory summary",
    )

    assert result.estimated_input_tokens <= budget.available_input_tokens


def test_context_assembly_tracks_original_retrieved_indices():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=100,
            reserved_output_tokens=20,
        )
    )

    chunks = [
        make_result(
            "First source contains a small amount of information.",
            chunk_id=1,
            source_url="https://hamilton.ca/first",
        ),
        make_result(
            "Second source contains a small amount of information.",
            chunk_id=2,
            source_url="https://hamilton.ca/second",
        ),
        make_result(
            "Third source contains a small amount of information.",
            chunk_id=3,
            source_url="https://hamilton.ca/third",
        ),
    ]

    result = assembler.assemble(
        system_prompt="You are a City assistant.",
        history=[],
        retrieved_chunks=chunks,
        question="What information is available?",
    )

    assert result.included_retrieved_indices == [0, 1, 2]
    assert result.included_retrieved == chunks


def test_context_assembly_preserves_identity_of_duplicate_chunks():
    assembler = ContextAssembler(
        ContextBudget(
            max_context_tokens=45,
            reserved_output_tokens=10,
        )
    )

    duplicate = make_result(
        "This is repeated source content with several words.",
        chunk_id=1,
    )

    chunks = [
        duplicate,
        duplicate,
        make_result(
            "A separate source containing additional information and words.",
            chunk_id=2,
            source_url="https://hamilton.ca/separate",
        ),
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
        assert any(
            chunks[index] is included
            for included in result.included_retrieved
        )

    for index in result.dropped_retrieved_indices:
        assert any(
            chunks[index] is dropped
            for dropped in result.dropped_retrieved
        )

def test_component_targets_are_soft_limits():
    budget = ContextBudget(
        max_context_tokens=4800,
        reserved_output_tokens=800,
        max_system_prompt_tokens=2,
        max_question_tokens=2,
        max_evidence_tokens=2,
        max_history_tokens=2,
        max_memory_summary_tokens=2,
    )

    assembler = ContextAssembler(budget)

    system_prompt = "one two three four"
    question = "one two three four five"

    history = [
        {"role": "user", "content": "previous conversation with several words"},
    ]

    evidence = [
        make_result(
            "Hamilton provides garbage collection information with several details."
        )
    ]

    summary = "Resident previously discussed garbage and recycling services."

    result = assembler.assemble(
        system_prompt=system_prompt,
        history=history,
        retrieved_chunks=evidence,
        question=question,
        memory_summary=summary,
    )

    assert result.messages[0]["content"] == system_prompt
    assert question in result.messages[-1]["content"]
    assert result.included_retrieved == evidence
    assert result.included_history == history
    assert result.included_memory_summary == summary
    assert result.estimated_input_tokens <= budget.available_input_tokens


def test_question_is_never_truncated_to_component_target():
    assembler = ContextAssembler(
        ContextBudget(max_question_tokens=2)
    )

    question = "one two three four five six"

    result = assembler.assemble(
        system_prompt="System instructions",
        history=[],
        retrieved_chunks=[],
        question=question,
    )

    assert question in result.messages[-1]["content"]