
import psycopg
import pytest

pytestmark = pytest.mark.integration


def test_database_guard_rejects_remote_host(monkeypatch):
    monkeypatch.setenv("HAMILTON_RUN_DB_TESTS", "1")

    with pytest.raises(RuntimeError, match="127.0.0.1"):
        psycopg.connect(
            "host=example.neon.tech port=5433 "
            "dbname=hamilton_assistant_test"
        )


def test_database_guard_rejects_wrong_port(monkeypatch):
    monkeypatch.setenv("HAMILTON_RUN_DB_TESTS", "1")

    with pytest.raises(RuntimeError, match="port 5433"):
        psycopg.connect(
            "host=127.0.0.1 port=5432 "
            "dbname=hamilton_assistant_test"
        )


def test_database_guard_rejects_wrong_database(monkeypatch):
    monkeypatch.setenv("HAMILTON_RUN_DB_TESTS", "1")

    with pytest.raises(RuntimeError, match="hamilton_assistant_test"):
        psycopg.connect(
            "host=127.0.0.1 port=5433 "
            "dbname=hamilton_assistant"
        )


def test_database_guard_rejects_hostaddr(monkeypatch):
    monkeypatch.setenv("HAMILTON_RUN_DB_TESTS", "1")

    with pytest.raises(RuntimeError, match="hostaddr"):
        psycopg.connect(
            "host=127.0.0.1 port=5433 "
            "dbname=hamilton_assistant_test hostaddr=127.0.0.1"
        )


def test_database_guard_rejects_connection_target_overrides(monkeypatch):
    monkeypatch.setenv("HAMILTON_RUN_DB_TESTS", "1")

    with pytest.raises(RuntimeError, match="connection string only"):
        psycopg.connect(
            "host=127.0.0.1 port=5433 "
            "dbname=hamilton_assistant_test",
            host="example.neon.tech",
        )


def test_database_guard_requires_explicit_enablement(monkeypatch):
    monkeypatch.delenv("HAMILTON_RUN_DB_TESTS", raising=False)

    with pytest.raises(RuntimeError, match="HAMILTON_RUN_DB_TESTS=1"):
        psycopg.connect(
            "host=127.0.0.1 port=5433 "
            "dbname=hamilton_assistant_test"
        )