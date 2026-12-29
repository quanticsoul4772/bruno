# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that bruno-vast reports it when Vast.ai refuses or cannot be reached.

The vastai CLI ends with status 0 even after an error, so its text has to tell.
The commands are called without their group, which would read the .env file.
"""

import sys
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from bruno import vast

ERROR = "failed with error 401: Invalid user key"

# How the releases of the vastai CLI report an error of Vast.ai.
OLD_RELEASE = (0, f"{ERROR}\n", "")
NEW_RELEASE = (0, "", f"{ERROR}\n")
NOT_STARTED = (1, "", ERROR)
FAILURES = [OLD_RELEASE, NEW_RELEASE, NOT_STARTED]

OFFER = (0, '[{"id": 1}]', "")

CHANGES = [
    (vast.stop_instance, "stopping", "Instance Stopped"),
    (vast.start_instance, "starting", "Instance starting!"),
    (vast.terminate_instance, "destroying", "Instance destroyed."),
]


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch):
    """Print long lines in one piece and let no test wait or reach Vast.ai."""
    monkeypatch.setattr(vast.console, "_width", 500)
    monkeypatch.setattr(vast, "find_vastai_cli", lambda: ["no-such-command"])
    monkeypatch.setattr(vast.time, "sleep", MagicMock())
    monkeypatch.setattr(vast, "get_ssh_info", lambda *args: ("host", 22))


def run(command, *arguments: str) -> tuple[int, str]:
    """Run a command of bruno-vast, say yes to its question, return status and text."""
    config = vast.VastConfig(api_key="key")
    result = CliRunner().invoke(command, arguments, input="y\n", obj={"config": config})
    return result.exit_code, result.output


def vastai_answers(monkeypatch, *answers: tuple[int, str, str]) -> MagicMock:
    """Let the vastai CLI give these answers, one after the other."""
    cli = MagicMock(side_effect=answers)
    monkeypatch.setattr(vast, "run_vastai_cmd", cli)
    return cli


@pytest.mark.parametrize("command, doing, success", CHANGES)
@pytest.mark.parametrize("answer", [*FAILURES, (0, f"{ERROR}\n", "a warning")])
def test_change_that_fails(monkeypatch, command, doing, success, answer):
    vastai_answers(monkeypatch, answer)
    status, output = run(command, "7")
    assert status == 1
    assert "Vast.ai did not confirm that instance 7 is" in output
    assert ERROR in output
    assert success not in output
    assert ("cost money" in output) == (command is not vast.start_instance)


@pytest.mark.parametrize("command, doing, success", CHANGES)
@pytest.mark.parametrize("text", ["no such instance\n", "", "{doing} instance 70.\n"])
def test_change_without_a_confirmation(monkeypatch, command, doing, success, text):
    vastai_answers(monkeypatch, (0, text.format(doing=doing), ""))
    status, output = run(command, "7")
    assert status == 1
    assert text.format(doing=doing) in output
    assert success not in output


@pytest.mark.parametrize("command, doing, success", CHANGES)
def test_change_that_is_confirmed(monkeypatch, command, doing, success):
    vastai_answers(monkeypatch, (0, f"{doing} instance 7.\n", "a warning"))
    status, output = run(command, "7")
    assert status == 0
    assert success in output
    assert "Error" not in output


def test_stopped_instance_still_costs_something(monkeypatch):
    vastai_answers(monkeypatch, (0, "stopping instance 7.\n", ""))
    output = run(vast.stop_instance, "7")[1]
    assert "The disk is billed until the instance is deleted." in output
    assert "bruno-vast terminate 7" in output


@pytest.mark.parametrize("reply", ["destroying instance 7.", "no such instance"])
def test_question_of_the_vastai_cli_is_answered(monkeypatch, reply):
    script = (
        "answer = input('Are you sure? [y/N] ')\n"
        f"print({reply!r} if answer == 'y' else 'Aborted.')\n"
    )
    monkeypatch.setattr(vast, "find_vastai_cli", lambda: [sys.executable, "-c", script])
    status, output = run(vast.terminate_instance, "7")
    assert status == (0 if reply.startswith("destroying") else 1)
    assert ("Instance destroyed." in output) == (status == 0)
    assert "Aborted." not in output
    if status:
        assert reply in output
        assert "Are you sure? [y/N]" not in output


@pytest.mark.parametrize("answer", FAILURES)
@pytest.mark.parametrize(
    "command", [vast.list_instances, vast.search_gpus, vast.create_pod]
)
def test_list_or_search_that_fails(monkeypatch, command, answer):
    vastai_answers(monkeypatch, answer)
    status, output = run(command)
    assert status == 1
    assert "Error: Could not" in output
    assert ERROR in output
    assert "No suitable GPU offers" not in output


@pytest.mark.parametrize(
    "command", [vast.stop_instance, vast.start_instance, vast.show_status]
)
@pytest.mark.parametrize("answer", FAILURES)
def test_instances_that_cannot_be_looked_up(monkeypatch, command, answer):
    cli = vastai_answers(monkeypatch, answer)
    status, output = run(command)
    assert status == 1
    assert ERROR in output
    assert "instance found" not in output
    assert cli.call_count == 1


def test_warning_beside_the_list_is_no_failure(monkeypatch):
    vastai_answers(monkeypatch, (0, "ID  Status\n7  running\n", "a warning"))
    status, output = run(vast.list_instances)
    assert status == 0
    assert "7  running" in output


@pytest.mark.parametrize("answer", [*FAILURES, (0, '{"success": false}', "")])
def test_instance_that_is_not_created(monkeypatch, answer):
    vastai_answers(monkeypatch, OFFER, answer)
    status, output = run(vast.create_pod)
    assert status == 1
    assert "Error: Could not get instance ID" in output
    assert (answer[1] or answer[2]).strip() in output
    assert "Instance ID:" not in output
    assert "bruno-vast list" in output


@pytest.mark.parametrize(
    "text",
    ['{"new_contract": 42}', "Started. {'success': True, 'new_contract': 42}"],
)
def test_instance_that_is_created(monkeypatch, text):
    vastai_answers(monkeypatch, OFFER, (0, text, ""))
    status, output = run(vast.create_pod)
    assert status == 0
    assert "Instance ID: 42" in output
