import os

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

ALLOWED_TEST_HOST = "127.0.0.1"
ALLOWED_TEST_PORT = "5433"
ALLOWED_TEST_DATABASE = "hamilton_assistant_test"


@pytest.fixture(autouse=True)
def block_unapproved_database_connections(request, monkeypatch):
    """Restrict integration-test connections to the isolated local test DB."""

    original_connect = psycopg.connect
    is_integration = (
        request.node.get_closest_marker("integration") is not None
    )

    def guarded_connect(*args, **kwargs):
        if not is_integration:
            raise RuntimeError(
                "Database connections are blocked in ordinary tests. "
                "Mark database tests as integration tests."
            )

        if os.getenv("HAMILTON_RUN_DB_TESTS") != "1":
            raise RuntimeError(
                "Database tests require HAMILTON_RUN_DB_TESTS=1."
            )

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

        # Do not allow keyword arguments to override the connection target.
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
            key in connection_settings
            for key in ("hostaddr", "service", "servicefile")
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
                "Database integration tests may connect only through "
                "port 5433."
            )

        if database != ALLOWED_TEST_DATABASE:
            raise RuntimeError(
                "Database integration tests may connect only to "
                "hamilton_assistant_test."
            )

        return original_connect(*args, **kwargs)

    monkeypatch.setattr(psycopg, "connect", guarded_connect)