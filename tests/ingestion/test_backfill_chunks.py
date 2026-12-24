from unittest.mock import Mock

import pytest

from hamilton_assistant.ingestion import backfill_chunks as backfill_module
from hamilton_assistant.ingestion.backfill_chunks import (
    backfill_missing_chunks,
)
from hamilton_assistant.ingestion.extractor import (
    ContentBlock,
    ExtractedPage,
)
from hamilton_assistant.ingestion.storage import StorageError


@pytest.fixture
def documents(monkeypatch):
    rows = [
        (10, "https://www.hamilton.ca/page-one"),
        (11, "https://www.hamilton.ca/page-two"),
    ]

    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: rows,
    )

    return rows


@pytest.fixture
def storage():
    instance = Mock()
    instance.read_raw_html.side_effect = [
        "<html>First page</html>",
        "<html>Second page</html>",
    ]
    return instance


@pytest.fixture
def extractor():
    instance = Mock(
        side_effect=[
            ExtractedPage(
                title="First",
                content="First City document content.",
                metadata={},
                blocks=(
                    ContentBlock(
                        block_type="paragraph",
                        content="First City document content.",
                        heading_path=(),
                        metadata={},
                    ),
                ),
            ),
            ExtractedPage(
                title="Second",
                content="Second City document content.",
                metadata={},
                blocks=(
                    ContentBlock(
                        block_type="paragraph",
                        content="Second City document content.",
                        heading_path=(),
                        metadata={},
                    ),
                ),
            ),
        ]
    )
    return instance


def test_backfill_dry_run_uses_raw_html_and_structured_chunker(
    documents,
    storage,
    extractor,
):
    repository = Mock()
    structured_chunker = Mock(
        side_effect=[
            [Mock(content="First structured chunk")],
            [Mock(content="Second structured chunk")],
        ]
    )

    summary = backfill_missing_chunks(
        repository=repository,
        storage=storage,
        extractor=extractor,
        structured_chunker=structured_chunker,
    )

    assert summary.candidates == 2
    assert len(summary.processed) == 2
    assert summary.skipped == ()
    assert [result.chunk_count for result in summary.processed] == [1, 1]

    storage.read_raw_html.assert_any_call(documents[0][1])
    storage.read_raw_html.assert_any_call(documents[1][1])
    assert extractor.call_count == 2
    assert structured_chunker.call_count == 2

    repository.replace_chunks.assert_not_called()
    repository.count_chunks.assert_not_called()


def test_backfill_apply_saves_structured_chunks(
    documents,
    storage,
    extractor,
):
    repository = Mock()
    repository.count_chunks.return_value = 0

    expected_chunks = [
        Mock(content="First structured chunk"),
        Mock(content="Second structured chunk"),
    ]
    structured_chunker = Mock(
        side_effect=[
            [expected_chunks[0]],
            [expected_chunks[1]],
        ]
    )

    summary = backfill_missing_chunks(
        apply=True,
        repository=repository,
        storage=storage,
        extractor=extractor,
        structured_chunker=structured_chunker,
    )

    assert summary.candidates == 2
    assert len(summary.processed) == 2
    assert repository.count_chunks.call_count == 2
    assert repository.replace_chunks.call_count == 2

    first_call = repository.replace_chunks.call_args_list[0]
    assert first_call.args[0] == 10
    assert first_call.args[1] == [expected_chunks[0]]


def test_backfill_skips_documents_that_already_have_chunks(
    documents,
    storage,
    extractor,
):
    repository = Mock()
    repository.count_chunks.return_value = 3

    summary = backfill_missing_chunks(
        apply=True,
        repository=repository,
        storage=storage,
        extractor=extractor,
    )

    assert summary.candidates == 2
    assert summary.processed == ()
    assert summary.skipped == (10, 11)
    repository.replace_chunks.assert_not_called()


def test_backfill_rejects_documents_without_usable_content(
    monkeypatch,
    storage,
):
    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: [(12, "https://www.hamilton.ca/empty-page")],
    )
    storage.read_raw_html.return_value = "<html>Empty</html>"

    extractor = Mock(
        return_value=ExtractedPage(
            title="Empty",
            content="   ",
            metadata={},
            blocks=(),
        )
    )
    repository = Mock()

    with pytest.raises(ValueError, match="no usable extracted content"):
        backfill_missing_chunks(
            apply=True,
            repository=repository,
            storage=storage,
            extractor=extractor,
        )

    repository.replace_chunks.assert_not_called()


def test_backfill_fails_when_raw_html_is_missing(
    monkeypatch,
    storage,
):
    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: [(13, "https://www.hamilton.ca/missing-raw")],
    )
    storage.read_raw_html.side_effect = StorageError("Raw HTML missing")

    repository = Mock()

    with pytest.raises(StorageError, match="Raw HTML missing"):
        backfill_missing_chunks(
            apply=True,
            repository=repository,
            storage=storage,
        )

    repository.replace_chunks.assert_not_called()


def test_backfill_uses_flat_chunker_when_extractor_has_no_blocks(
    monkeypatch,
    storage,
):
    monkeypatch.setattr(
        backfill_module,
        "load_documents_missing_chunks",
        lambda: [(14, "https://www.hamilton.ca/legacy-page")],
    )
    storage.read_raw_html.return_value = "<html>Legacy</html>"

    extractor = Mock(
        return_value=ExtractedPage(
            title="Legacy",
            content="Legacy City document content.",
            metadata={},
            blocks=(),
        )
    )
    chunker = Mock(return_value=[Mock(content="Legacy flat chunk")])
    structured_chunker = Mock()

    summary = backfill_missing_chunks(
        storage=storage,
        extractor=extractor,
        chunker=chunker,
        structured_chunker=structured_chunker,
    )

    assert summary.processed[0].chunk_count == 1
    chunker.assert_called_once_with("Legacy City document content.")
    structured_chunker.assert_not_called()
