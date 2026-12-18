import os

import psycopg
from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo


def build_database_conninfo() -> str:
    """Build PostgreSQL connection settings from environment variables."""

    load_dotenv()

    required_settings = (
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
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
        user=settings["POSTGRES_USER"],
        password=settings["POSTGRES_PASSWORD"],
    )


def get_connection() -> psycopg.Connection:
    """Create a PostgreSQL connection."""

    return psycopg.connect(build_database_conninfo())
