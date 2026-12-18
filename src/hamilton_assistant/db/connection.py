import os

import psycopg
from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo


def _build_conninfo(
    user_setting: str,
    password_setting: str,
) -> str:
    """Build PostgreSQL connection settings from environment variables."""

    load_dotenv()

    required_settings = (
        "POSTGRES_DB",
        user_setting,
        password_setting,
    )

    settings = {name: os.getenv(name) for name in required_settings}

    missing_settings = [name for name, value in settings.items() if not value]

    if missing_settings:
        raise RuntimeError(
            "Missing database environment settings: " + ", ".join(missing_settings)
        )

    try:
        port = int(os.getenv("POSTGRES_PORT", "5433"))
    except ValueError:
        raise ValueError("POSTGRES_PORT must be a valid integer.") from None

    if not 1 <= port <= 65535:
        raise ValueError("POSTGRES_PORT must be between 1 and 65535.")

    return make_conninfo(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=port,
        dbname=settings["POSTGRES_DB"],
        user=settings[user_setting],
        password=settings[password_setting],
    )


def build_database_conninfo() -> str:
    """Build connection settings for the restricted runtime role."""

    return _build_conninfo(
        "POSTGRES_RUNTIME_USER",
        "POSTGRES_RUNTIME_PASSWORD",
    )


def build_admin_database_conninfo() -> str:
    """Build connection settings for database administration and migrations."""

    return _build_conninfo(
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    )


def get_connection(tenant_id: str) -> psycopg.Connection:
    """Create a runtime connection scoped to one tenant."""

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID cannot be empty.")

    connection = psycopg.connect(build_database_conninfo())

    try:
        connection.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (tenant_id,),
        )
    except Exception:
        connection.close()
        raise

    return connection


def get_admin_connection() -> psycopg.Connection:
    """Create an administrative connection for migrations and maintenance."""

    return psycopg.connect(build_admin_database_conninfo())
