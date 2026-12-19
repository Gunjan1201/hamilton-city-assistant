
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from hamilton_assistant.db import migrate


def test_run_migrations_reads_utf8_bom_and_executes_statements(
    tmp_path: Path,
) -> None:
    migration_file = tmp_path / "001_create_example.sql"
    migration_file.write_text(
        """
        CREATE TABLE example (
            id INTEGER PRIMARY KEY
        );

        CREATE INDEX idx_example_id ON example (id);
        """,
        encoding="utf-8-sig",
    )

    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = []

    with (
        patch.object(migrate, "MIGRATIONS_DIR", tmp_path),
        patch.object(
            migrate,
            "get_admin_connection",
        ) as mock_get_connection,
    ):
        mock_get_connection.return_value.__enter__.return_value = connection

        result = migrate.run_migrations()

    assert result == ["001"]

    executed_sql = [
        item.args[0]
        for item in connection.execute.call_args_list
    ]

    assert any(
        "CREATE TABLE example" in sql
        for sql in executed_sql
    )
    assert any(
        "CREATE INDEX idx_example_id" in sql
        for sql in executed_sql
    )


def test_run_migrations_skips_already_applied_migrations(
    tmp_path: Path,
) -> None:
    migration_file = tmp_path / "001_create_example.sql"
    migration_file.write_text(
        "CREATE TABLE example (id INTEGER PRIMARY KEY);",
        encoding="utf-8",
    )

    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [("001",)]

    with (
        patch.object(migrate, "MIGRATIONS_DIR", tmp_path),
        patch.object(
            migrate,
            "get_admin_connection",
        ) as mock_get_connection,
    ):
        mock_get_connection.return_value.__enter__.return_value = connection

        result = migrate.run_migrations()

    assert result == []

    executed_sql = [
        item.args[0]
        for item in connection.execute.call_args_list
    ]

    assert not any(
        "CREATE TABLE example" in sql
        for sql in executed_sql
    )
