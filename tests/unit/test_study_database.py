# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that errors of the study database are explained.

The errors come from real SQLite files, because SQLite, SQLAlchemy and Optuna each
raise errors of their own.
"""

import re
import sqlite3
import sys
from contextlib import closing
from unittest.mock import patch

import optuna
import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from bruno.config import Settings
from bruno.exceptions import ConfigurationError
from bruno.main import main
from bruno.phases import create_study

# The outer errors contain the name of the study. Only the text of the database's own
# error may be searched.
STUDY_NAME = "locked malformed disk is full"

LOCKED = "Study database is locked by another process"
FULL = "Insufficient Disk Space"
DAMAGED = "Study database is damaged"
OTHER = "Failed to open the study"

UNDECODABLE = "it contains text that can't be decoded"

POSTGRESQL_URL = "postgresql://u:secret@h/d"

STOPPED = (
    "The run has stopped. Run the same command again to continue with the trials that "
    "are saved."
)
LOCKED_RUN = (
    "Error: The study database is locked by another process, such as another run with "
    f"the same --storage. {STOPPED}"
)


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


def open_study(storage, **settings):
    return create_study(
        Settings(model="org/tiny", storage=storage, study_name=STUDY_NAME, **settings)
    )


def read_output(capsys) -> str:
    """Return the output without color codes and line breaks."""
    output = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    return " ".join(output.split())


def fail_to_open(storage, capsys) -> tuple[str, str]:
    """Return the output and the message of the error."""
    capsys.readouterr()
    with pytest.raises(ConfigurationError) as error:
        open_study(storage)
    assert error.value.__cause__ is not None
    return read_output(capsys), str(error.value)


@pytest.fixture
def database(tmp_path):
    """A database that already has the study."""
    path = tmp_path / "study.db"
    open_study(storage_url(path))
    return path


@pytest.mark.parametrize("lock", ["EXCLUSIVE", "IMMEDIATE"])
def test_locked(database, capsys, lock):
    """Another process reads and writes, or only writes."""
    before = database.read_bytes()
    with closing(sqlite3.connect(database, isolation_level=None)) as other:
        other.execute(f"BEGIN {lock}")
        output, message = fail_to_open(storage_url(database), capsys)

    assert output == (
        f"{LOCKED} Solutions: "
        "1. Wait until the other process has finished, or stop it "
        "2. Set --storage to another file, which starts a new study"
    )
    assert message == f"{LOCKED}: {storage_url(database)}"
    assert "delete" not in output.lower()
    assert database.read_bytes() == before


def check_damaged(output, message, reason, storage):
    assert output == (
        f"{DAMAGED}: {reason} Set --storage to another file, which starts a new study"
    )
    assert message == f"{DAMAGED}: {storage}"
    assert "delete" not in output.lower()


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda _: b"This is a plain text.\n" * 500, "file is not a database"),
        (
            lambda content: content[:4096] + b"\xff" * (len(content) - 4096),
            "database disk image is malformed",
        ),
        (
            lambda content: content.replace(
                b"tablealembic_version", b"table\xfflembic_version"
            ),
            "'utf-8' codec can't decode byte 0xff in position 27: invalid start byte"
            if sys.version_info >= (3, 11)
            else UNDECODABLE,
        ),
        (
            lambda content: content[:47] + b"\x7f" + content[48:],
            "unsupported file format",
        ),
    ],
    ids=["plain_text", "overwritten", "name", "header"],
)
def test_damaged(database, capsys, damage, reason):
    """The file is not a database, or parts of it are overwritten."""
    intact = database.read_bytes()
    before = damage(intact)
    assert before != intact
    database.write_bytes(before)

    storage = storage_url(database)
    check_damaged(*fail_to_open(storage, capsys), reason, storage)
    assert database.read_bytes() == before


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (
            "'{'",
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        ),
        (
            "CAST(x'22ff22' AS TEXT)",
            "Could not decode to UTF-8 column 'study_user_attributes_value_json' "
            "with text '\"\ufffd\"'",
        ),
    ],
    ids=["json", "encoding"],
)
def test_damaged_when_resuming(database, capsys, value, reason):
    """The study opens, but its attributes can't be read."""
    with closing(sqlite3.connect(database)) as connection:
        changed = connection.execute(
            f"UPDATE study_user_attributes SET value_json = {value}"
        )
        assert changed.rowcount > 0
        connection.commit()

    storage = storage_url(database)
    check_damaged(*fail_to_open(storage, capsys), reason, storage)


def check_full(output, message, storage):
    assert output == f"{FULL} Free up disk space and try again"
    assert message == f"Insufficient disk space for study database: {storage}"


def test_full(tmp_path, capsys, run_on_connect):
    """SQLite has the same error for a full disk and for its own limit."""
    run_on_connect("PRAGMA max_page_count=3")
    storage = storage_url(tmp_path / "study.db")
    check_full(*fail_to_open(storage, capsys), storage)


def test_full_when_resuming(tmp_path, capsys, run_on_connect):
    """The study opens, but there is no space for its attributes."""
    storage = storage_url(tmp_path / "study.db")
    optuna.create_study(
        study_name=STUDY_NAME, storage=storage, directions=["minimize", "minimize"]
    )
    # SQLite raises a limit below the size of the file to that size.
    run_on_connect("PRAGMA max_page_count=1")
    check_full(*fail_to_open(storage, capsys), storage)


def check_other(output, message, reason):
    assert output == f"{OTHER}: {reason} Check storage path and permissions"
    assert message == f"{OTHER}: {reason}"
    for explanation in (LOCKED, FULL, DAMAGED):
        assert explanation not in output


def test_path_is_a_folder(tmp_path, capsys):
    """Any other error is shown as it is."""
    check_other(
        *fail_to_open(storage_url(tmp_path), capsys), "unable to open database file"
    )


def test_name_of_the_study_is_not_searched(database, capsys, run_on_connect):
    """This error is wrapped in one that contains the name of the study."""
    run_on_connect("PRAGMA query_only=1")
    check_other(
        *fail_to_open(storage_url(database), capsys),
        "attempt to write a readonly database",
    )


@pytest.mark.parametrize(
    "text", ["no space left", "disk is full", "is locked", "malformed", "[/a]"]
)
def test_only_errors_of_the_database_are_searched(tmp_path, capsys, text):
    """An error in the address repeats the address, which can look like markup."""
    storage = f"sqlite:///{tmp_path / 'study.db'}?timeout={text}"
    check_other(
        *fail_to_open(storage, capsys), f"could not convert string to float: '{text}'"
    )


def test_damaged_without_a_text(database, capsys):
    """Python 3.10 raises this error if SQLite's message can't be decoded."""
    storage = storage_url(database)
    with patch(
        "bruno.phases.optimization.optuna.create_study",
        side_effect=sqlite3.DatabaseError(),
    ):
        output, message = fail_to_open(storage, capsys)
    check_damaged(output, message, UNDECODABLE, storage)


def test_markup_in_a_damaged_database(database, capsys):
    """The text of the error is not markup."""
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "[/a]")
    storage = storage_url(database)
    with patch("bruno.phases.optimization.optuna.create_study", side_effect=error):
        output, message = fail_to_open(storage, capsys)
    check_damaged(output, message, str(error), storage)
    assert "[/a]" in output


def test_address_is_only_a_file_name(capsys):
    output, message = fail_to_open("study.db", capsys)
    assert output.startswith(f"{OTHER}: Could not parse")
    assert message.startswith(f"{OTHER}: Could not parse")


def test_missing_driver(monkeypatch, capsys):
    """Optuna's message is more helpful than its cause."""
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    output, message = fail_to_open(POSTGRESQL_URL, capsys)
    assert output.startswith(f"{OTHER}: ")
    assert "Please install" in output
    assert "secret" not in output + message


def test_decoding_error_of_another_database(capsys):
    """A driver can raise it for other reasons than damage."""
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    with patch("bruno.phases.optimization.optuna.create_study", side_effect=error):
        output, message = fail_to_open(POSTGRESQL_URL, capsys)
    check_other(output, message, str(error))
    assert "secret" not in output + message


def test_other_settings_are_not_an_error_of_the_database(database, capsys):
    """This error already explains itself."""
    storage = storage_url(database)
    study = open_study(storage)
    study.add_trial(optuna.trial.create_trial(values=[0.5, 0.5]))
    capsys.readouterr()

    with pytest.raises(ConfigurationError, match="other settings") as error:
        open_study(storage, refusal_check_tokens=31)
    assert error.value.__cause__ is None
    assert read_output(capsys) == ""


def test_new_file(tmp_path):
    """A study is created if nothing is wrong."""
    path = tmp_path / "study.db"
    assert open_study(storage_url(path)).study_name == STUDY_NAME
    assert path.exists()


def run_main(error) -> None:
    """Call main() with a run that raises the error."""
    with (
        patch("bruno.main.install"),
        patch("bruno.main.run", side_effect=error),
        # main() would also print the errors that other tests have suppressed.
        patch("bruno.main.error_tracker", **{"count.return_value": 0}),
    ):
        main()


def end_run(error, capsys) -> str:
    """Return the output of a run that ends with the error."""
    with pytest.raises(SystemExit) as stopped:
        run_main(error)
    assert stopped.value.code == 1
    return read_output(capsys)


def wrapped(cause, by_optuna=True) -> Exception:
    """Return the error of a database as SQLAlchemy raises it, or Optuna."""
    error = DBAPIError("SELECT 1", {}, cause)
    error.__cause__ = cause
    if not by_optuna:
        return error
    outer = optuna.exceptions.StorageInternalError(
        "An exception is raised during the commit."
    )
    outer.__cause__ = error
    return outer


def new_study(path) -> optuna.Study:
    return optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage_url(path),
        directions=["minimize", "minimize"],
    )


@pytest.mark.parametrize("in_trial", [True, False], ids=["in_trial", "between_trials"])
def test_locked_during_a_run(tmp_path, capsys, in_trial):
    """Optuna can raise an error of its own after that of the database."""
    path = tmp_path / "study.db"
    study = new_study(path)

    with closing(sqlite3.connect(path, isolation_level=None)) as other:

        def objective(trial):
            if in_trial:
                other.execute("BEGIN EXCLUSIVE")
                trial.set_user_attr("index", 1)
            return 0.5, 0.5

        def lock(_study, _trial):
            other.execute("BEGIN EXCLUSIVE")

        with pytest.raises(Exception) as error:
            study.optimize(objective, n_trials=2, callbacks=[lock])
    assert end_run(error.value, capsys) == LOCKED_RUN


def test_full_during_a_run(tmp_path, capsys, run_on_connect):
    run_on_connect("PRAGMA max_page_count=200")
    study = new_study(tmp_path / "study.db")

    def objective(trial):
        trial.set_user_attr("parameters", "x" * 2_000_000)
        return 0.5, 0.5

    with pytest.raises(Exception) as error:
        study.optimize(objective, n_trials=2)
    assert end_run(error.value, capsys) == (
        f"Error: No disk space is left for the study database. {STOPPED}"
    )


class ServerError(Exception):
    """An error of another database than SQLite."""


@pytest.mark.parametrize("by_optuna", [True, False])
def test_other_error_during_a_run(capsys, by_optuna):
    """Only the text of SQLite's errors is searched."""
    error = wrapped(ServerError("the account is locked"), by_optuna)
    assert end_run(error, capsys) == (
        "Error: The study database failed (ServerError: the account is locked). "
        f"{STOPPED}"
    )


def test_error_of_the_database_behind_another(capsys):
    error = UnboundLocalError("updated_state")
    error.__context__ = wrapped(sqlite3.OperationalError("database is locked"))
    assert end_run(error, capsys) == LOCKED_RUN


def test_own_error_with_an_error_of_the_database(capsys):
    """An error of create_study() already explains that of the database."""
    error = ConfigurationError("Study database is damaged: study.db")
    error.__cause__ = wrapped(sqlite3.OperationalError("database is locked"))
    assert end_run(error, capsys) == "Error: Study database is damaged: study.db"


def test_interrupt_during_an_error_of_the_database(capsys):
    cause = sqlite3.OperationalError("database is locked")
    cause.__context__ = KeyboardInterrupt()
    run_main(wrapped(cause))
    assert read_output(capsys) == "Shutting down..."
