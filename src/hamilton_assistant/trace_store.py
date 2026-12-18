
import json
import sqlite3
from pathlib import Path

from hamilton_assistant.tracing import ContextTrace, ModelTrace


class TraceStore:
    """Persists model and context traces in a SQLite database."""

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
                    created_at TEXT NOT NULL,
                    context_trace_id TEXT
                )
                """
            )

            # Migrate databases created before context_trace_id existed.
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(traces)"
                ).fetchall()
            }

            if "context_trace_id" not in columns:
                connection.execute(
                    """
                    ALTER TABLE traces
                    ADD COLUMN context_trace_id TEXT
                    """
                )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_traces_context_trace_id
                ON traces(context_trace_id)
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS context_traces (
                    trace_id TEXT PRIMARY KEY,
                    messages_json TEXT NOT NULL,
                    included_history_json TEXT NOT NULL,
                    dropped_history_json TEXT NOT NULL,
                    included_retrieved_json TEXT NOT NULL,
                    dropped_retrieved_json TEXT NOT NULL,
                    included_memory_summary TEXT,
                    estimated_input_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, trace: ModelTrace) -> None:
        """Save a model execution trace."""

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
                    created_at,
                    context_trace_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.model,
                    trace.input_tokens,
                    trace.output_tokens,
                    trace.latency_ms,
                    trace.estimated_cost,
                    trace.status,
                    trace.created_at.isoformat(),
                    trace.context_trace_id,
                ),
            )

    def save_context(self, trace: ContextTrace) -> None:
        """Save the complete context assembled for a request."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO context_traces (
                    trace_id,
                    messages_json,
                    included_history_json,
                    dropped_history_json,
                    included_retrieved_json,
                    dropped_retrieved_json,
                    included_memory_summary,
                    estimated_input_tokens,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    json.dumps(trace.messages, ensure_ascii=False),
                    json.dumps(
                        trace.included_history,
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        trace.dropped_history,
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        trace.included_retrieved,
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        trace.dropped_retrieved,
                        ensure_ascii=False,
                    ),
                    trace.included_memory_summary,
                    trace.estimated_input_tokens,
                    trace.created_at.isoformat(),
                ),
            )

    def get_context(self, trace_id: str) -> dict | None:
        """Retrieve a context trace by its ID."""

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            row = connection.execute(
                """
                SELECT *
                FROM context_traces
                WHERE trace_id = ?
                """,
                (trace_id,),
            ).fetchone()

        if row is None:
            return None

        result = dict(row)

        result["messages"] = json.loads(
            result.pop("messages_json")
        )
        result["included_history"] = json.loads(
            result.pop("included_history_json")
        )
        result["dropped_history"] = json.loads(
            result.pop("dropped_history_json")
        )
        result["included_retrieved"] = json.loads(
            result.pop("included_retrieved_json")
        )
        result["dropped_retrieved"] = json.loads(
            result.pop("dropped_retrieved_json")
        )

        return result

    def get_by_context_trace_id(
        self,
        context_trace_id: str,
    ) -> list[dict]:
        """Retrieve model traces associated with a context trace."""

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                """
                SELECT *
                FROM traces
                WHERE context_trace_id = ?
                ORDER BY id
                """,
                (context_trace_id,),
            ).fetchall()

            return [dict(row) for row in rows]

    def get_all(self) -> list[dict]:
        """Return all stored model execution traces."""

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                "SELECT * FROM traces ORDER BY id"
            ).fetchall()

            return [dict(row) for row in rows]

    def get_summary(self) -> dict:
        """Return aggregate statistics for stored model requests."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,

                    SUM(
                        CASE WHEN status = 'success'
                        THEN 1 ELSE 0 END
                    ) AS successful_requests,

                    SUM(
                        CASE WHEN status = 'error'
                        THEN 1 ELSE 0 END
                    ) AS failed_requests,

                    SUM(input_tokens) AS total_input_tokens,
                    SUM(output_tokens) AS total_output_tokens,

                    SUM(estimated_cost) AS total_estimated_cost,

                    COUNT(estimated_cost) AS priced_requests

                FROM traces
                """
            ).fetchone()

        total_requests = row[0] or 0
        total_cost = row[5] or 0.0
        priced_requests = row[6] or 0
        unpriced_requests = total_requests - priced_requests

        return {
            "total_requests": total_requests,
            "successful_requests": row[1] or 0,
            "failed_requests": row[2] or 0,
            "total_input_tokens": row[3] or 0,
            "total_output_tokens": row[4] or 0,
            "total_estimated_cost": total_cost,
            "priced_requests": priced_requests,
            "unpriced_requests": unpriced_requests,
            "average_cost_per_1000_priced_requests": (
                total_cost / priced_requests * 1000
                if priced_requests > 0
                else 0.0
            ),
        }
