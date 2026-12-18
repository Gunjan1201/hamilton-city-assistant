import pytest
from psycopg.conninfo import conninfo_to_dict

from hamilton_assistant.db.connection import (
    build_admin_database_conninfo,
    build_database_conninfo,
)


def configure_database_environment(monkeypatch):
    monkeypatch.setenv("POSTGRES_DB", "hamilton_assistant")
    monkeypatch.setenv("POSTGRES_USER", "hamilton_app")
    monkeypatch.setenv("POSTGRES_PASSWORD", "admin-test-password")
    monkeypatch.setenv("POSTGRES_RUNTIME_USER", "hamilton_runtime")
    monkeypatch.setenv("POSTGRES_RUNTIME_PASSWORD", "runtime-test-password")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5433")


def test_build_runtime_database_conninfo(monkeypatch):
    configure_database_environment(monkeypatch)

    settings = conninfo_to_dict(build_database_conninfo())

    assert settings["host"] == "localhost"
    assert settings["port"] == "5433"
    assert settings["dbname"] == "hamilton_assistant"
    assert settings["user"] == "hamilton_runtime"
    assert settings["password"] == "runtime-test-password"


def test_build_admin_database_conninfo(monkeypatch):
    configure_database_environment(monkeypatch)

    settings = conninfo_to_dict(build_admin_database_conninfo())

    assert settings["user"] == "hamilton_app"
    assert settings["password"] == "admin-test-password"


def test_runtime_connection_supports_special_characters(monkeypatch):
    configure_database_environment(monkeypatch)
    monkeypatch.setenv(
        "POSTGRES_RUNTIME_PASSWORD",
        "test password with @ and #",
    )

    settings = conninfo_to_dict(build_database_conninfo())

    assert settings["password"] == "test password with @ and #"


def test_missing_runtime_setting_raises_error(monkeypatch):
    configure_database_environment(monkeypatch)
    monkeypatch.setenv("POSTGRES_RUNTIME_PASSWORD", "")

    with pytest.raises(RuntimeError, match="POSTGRES_RUNTIME_PASSWORD"):
        build_database_conninfo()


def test_missing_admin_setting_raises_error(monkeypatch):
    configure_database_environment(monkeypatch)
    monkeypatch.setenv("POSTGRES_PASSWORD", "")

    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        build_admin_database_conninfo()


def test_invalid_database_port_raises_error(monkeypatch):
    configure_database_environment(monkeypatch)
    monkeypatch.setenv("POSTGRES_PORT", "invalid")

    with pytest.raises(ValueError, match="valid integer"):
        build_database_conninfo()


def test_database_port_out_of_range_raises_error(monkeypatch):
    configure_database_environment(monkeypatch)
    monkeypatch.setenv("POSTGRES_PORT", "70000")

    with pytest.raises(ValueError, match="between 1 and 65535"):
        build_database_conninfo()
