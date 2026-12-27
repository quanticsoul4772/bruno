# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that the password of the storage address is not printed."""

import re
import sqlite3
from unittest.mock import patch

import optuna
import pytest
from click.testing import CliRunner

from bruno.config import Settings, hide_password
from bruno.config_verify import print_config_summary
from bruno.exceptions import ConfigurationError
from bruno.phases import create_study
from bruno.phases.optimization import SCORING_VERSION

POSTGRESQL_URL = "postgresql://u:SECRET@h/d"
HIDDEN_POSTGRESQL_URL = "postgresql://u:***@h/d"


def clean(output: str) -> str:
    """Return the output without color codes and line breaks."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ("postgresql://u:SECRET@h:5432/d", "postgresql://u:***@h:5432/d"),
        ("mysql+pymysql://u:p%40SECRET@h/d", "mysql+pymysql://u:***@h/d"),
        # A password with special characters that should have been encoded.
        ("postgresql://u:SEC@RET@h/d", HIDDEN_POSTGRESQL_URL),
        ("postgresql://u:SEC/RE:T@h/d", HIDDEN_POSTGRESQL_URL),
        ("postgresql://u:SEC?RET@h/d", HIDDEN_POSTGRESQL_URL),
        ("postgresql://me@corp:SECRET@h/d", "postgresql://me@corp:***@h/d"),
        ("postgresql://:SECRET@h/d", "postgresql://:***@h/d"),
        ("postgresql://u:SECRET@h:port/d", "postgresql://u:***@h:port/d"),
        ("postgresql://u@h/d?password=SECRET", "postgresql://u@h/d?***"),
        ("mssql+pyodbc:///?odbc_connect=PWD%3DSECRET", "mssql+pyodbc:///?***"),
        ("sqlite+pysqlcipher://:SECRET@/x.db", "sqlite+pysqlcipher://:***@/x.db"),
    ],
)
def test_password_is_hidden(storage, expected):
    assert hide_password(storage) == expected


@pytest.mark.parametrize(
    "storage",
    [
        "postgresql://u@h:5432/d",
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
    assert message == f"{explanation}: sqlite+pysqlcipher://:***@/x.db"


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
