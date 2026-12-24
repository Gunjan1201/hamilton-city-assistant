import os
from pathlib import Path

import psycopg
import pytest
from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

ALLOWED_TEST_HOST = "127.0.0.1"
ALLOWED_TEST_PORT = "5433"
ALLOWED_TEST_DATABASE = "hamilton_assistant_test"

TEST_ENV_MAPPING = {
    "TEST_POSTGRES_HOST": "POSTGRES_HOST",
    "TEST_POSTGRES_PORT": "POSTGRES_PORT",
    "TEST_POSTGRES_DB": "POSTGRES_DB",
    "TEST_POSTGRES_USER": "POSTGRES_USER",
    "TEST_POSTGRES_PASSWORD": "POSTGRES_PASSWORD",
    "TEST_POSTGRES_RUNTIME_USER": "POSTGRES_RUNTIME_USER",
    "TEST_POSTGRES_RUNTIME_PASSWORD": "POSTGRES_RUNTIME_PASSWORD",
    "TEST_PGSSLMODE": "PGSSLMODE",
}


@pytest.fixture(autouse=True)
def block_unapproved_database_connections(request, monkeypatch):
    """Restrict integration tests to the isolated local test database."""

    original_connect = psycopg.connect
    is_integration = request.node.get_closest_marker("integration") is not None

    if is_integration and os.getenv("HAMILTON_RUN_DB_TESTS") == "1":
        test_env_path = Path(__file__).resolve().parents[1] / ".env.test"
        test_settings = dotenv_values(test_env_path)

        missing_settings = [
            key for key in TEST_ENV_MAPPING if not test_settings.get(key)
        ]

        if missing_settings:
            raise RuntimeError(
                "Missing settings in .env.test: " + ", ".join(missing_settings)
            )

        for test_key, app_key in TEST_ENV_MAPPING.items():
            monkeypatch.setenv(app_key, test_settings[test_key])

    def guarded_connect(*args, **kwargs):
        if not is_integration:
            raise RuntimeError(
                "Database connections are blocked in ordinary tests. "
                "Mark database tests as integration tests."
            )

        if os.getenv("HAMILTON_RUN_DB_TESTS") != "1":
            raise RuntimeError("Database tests require HAMILTON_RUN_DB_TESTS=1.")

        if len(args) > 1:
            raise RuntimeError(
                "Database tests must provide exactly one connection string."
            )

        if args and isinstance(args[0], str):
            conninfo = args[0]
        elif not args and isinstance(kwargs.get("conninfo"), str):
            conninfo = kwargs["conninfo"]
        else:
            raise RuntimeError(
                "Database tests must provide an explicit connection string."
            )

        forbidden_overrides = {
            "host",
            "port",
            "dbname",
            "database",
            "hostaddr",
            "service",
            "servicefile",
        }

        supplied_overrides = forbidden_overrides.intersection(kwargs)

        if supplied_overrides:
            raise RuntimeError(
                "Database tests must specify connection settings "
                "in the connection string only."
            )

        connection_settings = conninfo_to_dict(conninfo)

        if any(
            key in connection_settings for key in ("hostaddr", "service", "servicefile")
        ):
            raise RuntimeError(
                "Database tests cannot use hostaddr, service, or servicefile."
            )

        host = connection_settings.get("host", "").lower()
        port = connection_settings.get("port", "")
        database = connection_settings.get("dbname", "")

        if host != ALLOWED_TEST_HOST:
            raise RuntimeError(
                "Database integration tests may connect only to "
                "127.0.0.1. Remote database connections are blocked."
            )

        if port != ALLOWED_TEST_PORT:
            raise RuntimeError(
                "Database integration tests may connect only through port 5433."
            )

        if database != ALLOWED_TEST_DATABASE:
            raise RuntimeError(
                "Database integration tests may connect only to "
                "hamilton_assistant_test."
            )

        return original_connect(*args, **kwargs)

    monkeypatch.setattr(psycopg, "connect", guarded_connect)
