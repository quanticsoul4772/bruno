# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that errors of the study database are explained.

The errors come from real SQLite files, because SQLite, SQLAlchemy and Optuna each
raise errors of their own.
"""

import sqlite3
from contextlib import closing

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from bruno.config import Settings
from bruno.exceptions import ConfigurationError
from bruno.phases.optimization import _load_or_create_study

# The outer errors contain the name of the study. Only the text of the database's own
# error may be searched.
STUDY_NAME = "locked malformed disk is full"

LOCKED = "Study database is locked by another process"
FULL = "Insufficient Disk Space"
DAMAGED = "Study database is damaged"
OTHER = "Failed to open the study"


@pytest.fixture(autouse=True)
def close_connections():
    """Close every connection of SQLAlchemy, or Windows can't remove the folder."""
    connections = []

    def remember(connection, _record):
        connections.append(connection)

    event.listen(Engine, "connect", remember)
    yield
    event.remove(Engine, "connect", remember)
    for connection in connections:
        connection.close()


@pytest.fixture
def run_on_connect():
    """Return a function that sets a pragma on each new connection."""
    listeners = []

    def run_on_connect(pragma):
        def listener(connection, _record):
            connection.execute(pragma)

        event.listen(Engine, "connect", listener)
        listeners.append(listener)

    yield run_on_connect
    for listener in listeners:
        event.remove(Engine, "connect", listener)


def storage_url(path) -> str:
    # Without a timeout, a locked database fails at once.
    return f"sqlite:///{path}?timeout=0"


def open_study(path):
    return _load_or_create_study(
        Settings(model="org/tiny", storage=storage_url(path), study_name=STUDY_NAME)
    )


def fail_to_open(path, capsys) -> tuple[str, str]:
    """Return the output and the message of the error."""
    capsys.readouterr()
    with pytest.raises(ConfigurationError) as error:
        open_study(path)
    assert error.value.__cause__ is not None
    return " ".join(capsys.readouterr().out.split()), str(error.value)


@pytest.fixture
def database(tmp_path):
    """A database that already has the study."""
    path = tmp_path / "study.db"
    open_study(path)
    return path


@pytest.mark.parametrize("lock", ["EXCLUSIVE", "IMMEDIATE"])
def test_locked(database, capsys, lock):
    """Another process reads and writes, or only writes."""
    before = database.read_bytes()
    with closing(sqlite3.connect(database, isolation_level=None)) as other:
        other.execute(f"BEGIN {lock}")
        output, message = fail_to_open(database, capsys)

    assert output == (
        f"{LOCKED} Solutions: "
        "1. Wait until the other process has finished, or stop it "
        "2. Set --storage to another file, which starts a new study"
    )
    assert message == f"{LOCKED}: {storage_url(database)}"
    assert "delete" not in output.lower()
    assert database.read_bytes() == before


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda _: b"This is a plain text.\n" * 500, "file is not a database"),
        (
            lambda content: content[:4096] + b"\xff" * (len(content) - 4096),
            "database disk image is malformed",
        ),
    ],
    ids=["plain_text", "overwritten"],
)
def test_damaged(database, capsys, damage, reason):
    """The file is not a database, or only its start is."""
    before = damage(database.read_bytes())
    database.write_bytes(before)
    output, message = fail_to_open(database, capsys)

    assert output == (
        f"{DAMAGED}: {reason} Set --storage to another file, which starts a new study"
    )
    assert message == f"{DAMAGED}: {storage_url(database)}"
    assert "delete" not in output.lower()
    assert database.read_bytes() == before


def test_full(tmp_path, capsys, run_on_connect):
    """SQLite has the same error for a full disk and for its own limit."""
    run_on_connect("PRAGMA max_page_count=3")
    path = tmp_path / "study.db"
    output, message = fail_to_open(path, capsys)

    assert output == f"{FULL} Free up disk space and try again"
    assert message == (
        f"Insufficient disk space for study database: {storage_url(path)}"
    )


def check_other(output, message, reason):
    assert output == f"{OTHER}: {reason} Check storage path and permissions"
    assert message == f"{OTHER}: {reason}"
    for explanation in (LOCKED, FULL, DAMAGED):
        assert explanation not in output


def test_path_is_a_folder(tmp_path, capsys):
    """Any other error is shown as it is."""
    check_other(*fail_to_open(tmp_path, capsys), "unable to open database file")


def test_name_of_the_study_is_not_searched(database, capsys, run_on_connect):
    """This error is wrapped in one that contains the name of the study."""
    run_on_connect("PRAGMA query_only=1")
    check_other(*fail_to_open(database, capsys), "attempt to write a readonly database")


def test_new_file(tmp_path):
    """A study is created if nothing is wrong."""
    path = tmp_path / "study.db"
    assert open_study(path).study_name == STUDY_NAME
    assert path.exists()
