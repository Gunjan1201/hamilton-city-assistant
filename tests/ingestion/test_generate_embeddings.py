
import pytest

from hamilton_assistant.ingestion.generate_embeddings import build_parser


def test_cli_defaults_to_dry_run():
    parser = build_parser()
    args = parser.parse_args([])

    assert args.execute is False
    assert args.max_chunks is None
    assert args.batch_size == 10


def test_cli_accepts_execute_flag():
    parser = build_parser()
    args = parser.parse_args(["--execute", "--max-chunks", "5"])

    assert args.execute is True
    assert args.max_chunks == 5


def test_cli_accepts_custom_batch_size():
    parser = build_parser()
    args = parser.parse_args(["--batch-size", "25"])

    assert args.batch_size == 25


def test_cli_rejects_invalid_batch_size():
    from hamilton_assistant.ingestion.generate_embeddings import main

    with pytest.raises(SystemExit):
        import sys

        original_argv = sys.argv
        try:
            sys.argv = ["hamilton-embed", "--batch-size", "0"]
            main()
        finally:
            sys.argv = original_argv


def test_cli_rejects_live_execution_without_chunk_limit():
    from hamilton_assistant.ingestion.generate_embeddings import main

    with pytest.raises(SystemExit):
        import sys

        original_argv = sys.argv
        try:
            sys.argv = ["hamilton-embed", "--execute"]
            main()
        finally:
            sys.argv = original_argv
