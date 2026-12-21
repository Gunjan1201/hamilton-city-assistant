import os

import psycopg
from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo


def _build_conninfo(user_setting: str, password_setting: str) -> str:
    load_dotenv()

    required_settings = ("POSTGRES_DB", user_setting, password_setting)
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

    host = os.getenv("POSTGRES_HOST", "localhost")
    sslmode = os.getenv(
        "PGSSLMODE",
        "require" if host.endswith(".neon.tech") else "prefer",
    )

    return make_conninfo(
        host=host,
        port=port,
        dbname=settings["POSTGRES_DB"],
        user=settings[user_setting],
        password=settings[password_setting],
        sslmode=sslmode,
    )


def build_database_conninfo() -> str:
    """Connection settings for normal application requests."""
    return _build_conninfo(
        "POSTGRES_RUNTIME_USER",
        "POSTGRES_RUNTIME_PASSWORD",
    )


def build_admin_database_conninfo() -> str:
    """Connection settings for administrative database operations."""
    return _build_conninfo(
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    )


def build_ingestion_conninfo() -> str:
    """Connection settings for trusted ingestion and maintenance."""
    return _build_conninfo(
        "POSTGRES_INGEST_USER",
        "POSTGRES_INGEST_PASSWORD",
    )


def get_connection(tenant_id: str) -> psycopg.Connection:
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


def get_ingestion_connection() -> psycopg.Connection:
    return psycopg.connect(build_ingestion_conninfo())


def get_admin_connection() -> psycopg.Connection:
    """Open an administrative database connection."""
    return psycopg.connect(build_admin_database_conninfo())
