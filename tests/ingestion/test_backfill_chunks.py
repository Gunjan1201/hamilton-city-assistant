
from unittest.mock import Mock

import pytest

from hamilton_assistant.ingestion import backfill_chunks as backfill_module
from hamilton_assistant.ingestion.backfill_chunks import (
    backfill_missing_chunks,
)


@pytest.fixture
def documents(monkeypatch):
    rows = [
        (
            10,
            "https://www.hamilton.ca/page-one",
            "First City document content.",
        ),
        (
            11,
            "https://www.hamilton.ca/page-two",
            "Second City document content.",
        ),
    ]

    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: rows,
    )

    return rows


def test_backfill_dry_run_does_not_write_chunks(documents):
    repository = Mock()

    summary = backfill_missing_chunks(repository=repository)

    assert summary.candidates == 2
    assert len(summary.processed) == 2
    assert summary.skipped == ()

    assert all(result.chunk_count == 1 for result in summary.processed)

    repository.replace_chunks.assert_not_called()
    repository.count_chunks.assert_not_called()


def test_backfill_apply_saves_missing_chunks(documents):
    repository = Mock()
    repository.count_chunks.return_value = 0

    summary = backfill_missing_chunks(
        apply=True,
        repository=repository,
    )

    assert summary.candidates == 2
    assert len(summary.processed) == 2

    assert repository.count_chunks.call_count == 2
    assert repository.replace_chunks.call_count == 2

    first_call = repository.replace_chunks.call_args_list[0]

    assert first_call.args[0] == 10
    assert first_call.args[1][0].content == "First City document content."


def test_backfill_skips_documents_that_already_have_chunks(documents):
    repository = Mock()
    repository.count_chunks.return_value = 3

    summary = backfill_missing_chunks(
        apply=True,
        repository=repository,
    )

    assert summary.candidates == 2
    assert summary.processed == ()
    assert summary.skipped == (10, 11)

    repository.replace_chunks.assert_not_called()


def test_backfill_rejects_documents_without_usable_content(monkeypatch):
    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: [
            (
                12,
                "https://www.hamilton.ca/empty-page",
                "   ",
            )
        ],
    )

    repository = Mock()

    with pytest.raises(ValueError, match="no usable content"):
        backfill_missing_chunks(
            apply=True,
            repository=repository,
        )

    repository.replace_chunks.assert_not_called()
