# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that the password of the storage address is not printed."""

import logging
import re
import runpy
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import optuna

# Imported before a test replaces plotly, so that it never keeps the stand-in.
import optuna.visualization  # noqa: F401
import pytest
from click.testing import CliRunner

from bruno.config import Settings, hide_password
from bruno.config_verify import print_config_summary
from bruno.exceptions import ConfigurationError
from bruno.phases import create_study
from bruno.phases.optimization import SCORING_VERSION

POSTGRESQL_URL = "postgresql://u:SECRET@h/d"
HIDDEN_POSTGRESQL_URL = "postgresql:***"

REPOSITORY = Path(__file__).parents[2]


def clean(output: str) -> str:
    """Return the output without color codes and line breaks."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        (POSTGRESQL_URL, HIDDEN_POSTGRESQL_URL),
        ("postgresql://u:SECRET@h/d?sslpassword=SEC@RET", HIDDEN_POSTGRESQL_URL),
        ("postgresql://u:SEC\nRET@h/d", HIDDEN_POSTGRESQL_URL),
        ("postgresql://u@h/d?password=SECRET", HIDDEN_POSTGRESQL_URL),
        ("mssql+pyodbc:///?odbc_connect=PWD%3DSECRET", "mssql+pyodbc:***"),
        ("sqlite+pysqlcipher://:SECRET@/x.db", "sqlite+pysqlcipher:***"),
        # Addresses with a mistake.
        ("postgresql:/u:SECRET@h/d", HIDDEN_POSTGRESQL_URL),
        ("postgresql//u:SECRET@h/d", "postgresql//u:***"),
        ("u:SECRET@h/d", "u:***"),
        ("sqlite://:SECRET@/x.db", "sqlite:***"),
        ("postgresql//u@h/d?password=SECRET", "***"),
        ("host=h password=SECRET options=a:b", "***"),
    ],
)
def test_password_is_hidden(storage, expected):
    assert hide_password(storage) == expected


@pytest.mark.parametrize(
    "storage",
    [
        "sqlite:///bruno_study.db",
        "sqlite:////w/a b.db?timeout=0",
        r"sqlite:///C:\a\b@c.db",
        "sqlite:////w/a:b@c.db",
        "sqlite://",
        "study.db",
        None,
    ],
)
def test_address_without_a_password_is_unchanged(storage):
    assert hide_password(storage) == storage


@pytest.mark.parametrize(
    ("storage", "expected"), [(POSTGRESQL_URL, HIDDEN_POSTGRESQL_URL), ("", "None")]
)
def test_config_summary(capsys, storage, expected):
    print_config_summary(Settings(model="org/tiny", storage=storage))
    output = clean(capsys.readouterr().out)
    assert f"storage: {expected} batch_size:" in output
    assert "SECRET" not in output


def fail_to_create_study(storage, capsys, **create) -> str:
    """Return the message of the error, and check that nothing has the password."""
    with patch("bruno.phases.optimization.optuna.create_study", **create) as mock:
        with pytest.raises(ConfigurationError) as error:
            create_study(Settings(model="org/tiny", storage=storage))
    # Optuna needs the password.
    assert mock.call_args.kwargs["storage"] == storage
    assert "SECRET" not in str(error.value)
    assert "SECRET" not in clean(capsys.readouterr().out)
    return str(error.value)


@pytest.mark.parametrize(
    ("attributes", "reason"),
    [
        ({}, "another version of bruno"),
        ({"scoring_version": SCORING_VERSION, "settings": {}}, "other settings"),
    ],
)
def test_study_that_cannot_be_resumed(capsys, attributes, reason):
    study = optuna.create_study(directions=["minimize", "minimize"])
    study.add_trial(optuna.trial.create_trial(values=[0.5, 0.5]))
    for name, value in attributes.items():
        study.set_user_attr(name, value)

    message = fail_to_create_study(POSTGRESQL_URL, capsys, return_value=study)
    assert reason in message
    assert f"in {HIDDEN_POSTGRESQL_URL} has trials" in message


@pytest.mark.parametrize(
    ("text", "explanation"),
    [
        ("database is locked", "Study database is locked by another process"),
        ("database or disk is full", "Insufficient disk space for study database"),
        ("file is not a database", "Study database is damaged"),
    ],
)
def test_error_of_the_database(capsys, text, explanation):
    message = fail_to_create_study(
        "sqlite+pysqlcipher://:SECRET@/x.db",
        capsys,
        side_effect=sqlite3.DatabaseError(text),
    )
    assert message == f"{explanation}: sqlite+pysqlcipher:***"


def test_visualize():
    """The command itself is called, because the group would open .env."""
    from bruno import vast

    with patch("optuna.load_study", side_effect=RuntimeError("stop")) as load_study:
        result = CliRunner().invoke(
            vast.visualize_study,
            ["--storage", POSTGRESQL_URL],
            obj={"config": None},
        )
    assert load_study.call_args.kwargs["storage"] == POSTGRESQL_URL
    output = clean(result.output)
    assert f"from {HIDDEN_POSTGRESQL_URL}..." in output
    assert "Error loading study: stop" in output
    assert "SECRET" not in output


def run_script(path, monkeypatch, *options) -> None:
    """Run a script as python would, with the address that has a password."""
    script = str(REPOSITORY / path)
    monkeypatch.setattr("sys.argv", [script, "--storage", POSTGRESQL_URL, *options])
    runpy.run_path(script, run_name="__main__")


def test_plot_script_without_a_study(monkeypatch, capsys):
    with (
        patch("optuna.load_study", side_effect=KeyError) as load_study,
        patch("optuna.study.get_all_study_summaries", return_value=[]) as summaries,
        pytest.raises(SystemExit) as error,
    ):
        run_script("scripts/visualize_study.py", monkeypatch)
    assert error.value.code == 1
    assert load_study.call_args.kwargs["storage"] == POSTGRESQL_URL
    summaries.assert_called_once_with(POSTGRESQL_URL)
    output = capsys.readouterr()
    assert "Loading study 'bruno_study'..." in output.out
    assert "not found. Check --study and --storage." in output.out
    assert "SECRET" not in output.out + output.err


def test_plot_script_lists_studies(monkeypatch, capsys):
    with patch("optuna.study.get_all_study_summaries", return_value=[]) as summaries:
        run_script("scripts/visualize_study.py", monkeypatch, "--list")
    summaries.assert_called_once_with(POSTGRESQL_URL)
    output = capsys.readouterr()
    assert "Studies:" in output.out
    assert "SECRET" not in output.out + output.err


def test_monitor_without_a_study(monkeypatch, capsys, caplog):
    for name in ("gradio", "plotly", "plotly.graph_objects"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    caplog.set_level(logging.INFO)
    with (
        patch("optuna.load_study", side_effect=KeyError) as load_study,
        patch("optuna.study.get_all_study_summaries", return_value=[]),
    ):
        run_script("examples/monitor_app.py", monkeypatch)
    assert load_study.call_args.kwargs["storage"] == POSTGRESQL_URL
    assert "Bruno Monitor - Starting..." in caplog.text
    assert "Check --study and --storage" in caplog.text
    output = capsys.readouterr()
    assert "SECRET" not in caplog.text + output.out + output.err
