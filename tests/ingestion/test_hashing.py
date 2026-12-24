import hashlib

import pytest

from hamilton_assistant.ingestion.hashing import (
    calculate_content_hash,
    normalize_content,
)


def test_normalizes_line_endings():
    assert normalize_content("Hello\r\nWorld\r") == "Hello\nWorld"


def test_collapses_repeated_spaces_and_tabs():
    assert normalize_content("Waste    collection\t services") == (
        "Waste collection services"
    )


def test_removes_excessive_blank_lines():
    assert normalize_content("First\n\n\n\nSecond") == "First\n\nSecond"


def test_preserves_paragraph_boundaries():
    assert normalize_content("First paragraph.\n\nSecond paragraph.") == (
        "First paragraph.\n\nSecond paragraph."
    )


def test_removes_leading_and_trailing_whitespace():
    assert normalize_content("  Hello world  \n  ") == "Hello world"


def test_identical_content_produces_identical_hash():
    first = calculate_content_hash("Waste collection services")
    second = calculate_content_hash("Waste collection services")
    assert first == second


def test_whitespace_variations_within_lines_produce_identical_hashes():
    first = calculate_content_hash("Waste collection services")
    second = calculate_content_hash("Waste   collection\tservices")
    assert first == second


def test_content_changes_produce_different_hashes():
    first = calculate_content_hash("Waste collection services")
    second = calculate_content_hash("Waste collection schedules")
    assert first != second


def test_hash_is_valid_sha256():
    content = "Waste collection services"
    expected = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert calculate_content_hash(content) == expected


def test_empty_content_has_valid_hash():
    result = calculate_content_hash("")
    assert result == hashlib.sha256(b"").hexdigest()


def test_non_string_content_raises_type_error():
    with pytest.raises(TypeError):
        normalize_content(None)  # type: ignore[arg-type]


def test_preserves_single_line_breaks():
    assert normalize_content("First line\nSecond line") == ("First line\nSecond line")


def test_preserves_heading_and_list_structure():
    content = "# Garbage\n\n## Collection\n\n- Put bins outside\n- Keep clear"
    assert normalize_content(content) == content


def test_normalizes_excessive_blank_lines_without_flattening():
    assert normalize_content("First\n\n\n\nSecond\nThird") == ("First\n\nSecond\nThird")


def test_line_break_changes_produce_different_hashes():
    first = calculate_content_hash("First\nSecond")
    second = calculate_content_hash("First Second")
    assert first != second
