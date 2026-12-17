
import sqlite3
from pathlib import Path

from hamilton_assistant.tracing import ModelTrace


class TraceStore:
    """Persists model request traces in a SQLite database."""

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._create_table()

    def _connect(self):
        return sqlite3.connect(self.database_path)

    def _create_table(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    estimated_cost REAL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, trace: ModelTrace) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO traces (
                    model,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    estimated_cost,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.model,
                    trace.input_tokens,
                    trace.output_tokens,
                    trace.latency_ms,
                    trace.estimated_cost,
                    trace.status,
                    trace.created_at.isoformat(),
                ),
            )

    def get_all(self) -> list[dict]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                "SELECT * FROM traces ORDER BY id"
            ).fetchall()

            return [dict(row) for row in rows]
