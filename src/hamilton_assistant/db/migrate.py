
from pathlib import Path

from hamilton_assistant.db.connection import get_admin_connection

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def run_migrations() -> list[str]:
    """Apply database migrations that have not yet been executed."""

    applied_migrations = []

    with get_admin_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )

        existing_versions = {
            row[0]
            for row in connection.execute(
                "SELECT version FROM schema_migrations"
            ).fetchall()
        }

        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))

        for migration_file in migration_files:
            version = migration_file.stem.split("_", maxsplit=1)[0]

            if version in existing_versions:
                continue

            sql = migration_file.read_text(encoding="utf-8-sig")

            statements = [
                statement.strip()
                for statement in sql.split(";")
                if statement.strip()
            ]

            for statement in statements:
                connection.execute(statement)

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (%s)
                """,
                (version,),
            )

            applied_migrations.append(version)

    return applied_migrations


if __name__ == "__main__":
    migrations = run_migrations()

    if migrations:
        print("Applied migrations:", ", ".join(migrations))
    else:
        print("Database is already up to date.")
