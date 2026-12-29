# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that the shell of the server reads the commands of bruno-vast as meant.

The commands are called without their group, which would read the .env file.
"""

import shlex
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from bruno import vast


@pytest.fixture
def server(monkeypatch):
    """Stand in for the connection and let no test reach Vast.ai or a server."""
    connection = MagicMock()
    monkeypatch.setattr(vast, "get_connection", lambda *args: connection)
    monkeypatch.setattr(vast, "run_vastai_cmd", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(vast, "subprocess", MagicMock())
    return connection


def run(command, *arguments: str, answer: str = "") -> None:
    """Run a command of bruno-vast."""
    config = vast.VastConfig(api_key="key")
    result = CliRunner().invoke(
        command, arguments, input=answer, obj={"config": config}
    )
    assert result.exception is None


def test_name_of_the_model_in_a_run(server):
    run(vast.run_abliteration, "it's (a) #1", "7")
    sent = server.run.call_args.args[0].split(" && ")[-1]
    path = "/workspace/models/it's (a) #1-bruno"
    options = ["--auto-select", "true", "--auto-select-path", path]
    assert shlex.split(sent) == ["bruno", "it's (a) #1", *options]


def test_name_of_the_folder_in_a_download(server, monkeypatch):
    """The name comes from the server, so nothing has checked it."""
    sent = []

    def answer(connection, command):
        sent.append(command)
        return "it's $a;b-bruno\n"

    monkeypatch.setattr(vast, "run_ssh_command", answer)
    monkeypatch.setattr(vast, "get_running_instance", lambda config: {"id": 7})
    run(vast.download_model, answer="n\n")
    path = "/workspace/models/it's $a;b-bruno"
    assert shlex.split(sent[1])[:3] == ["du", "-sh", path]


def test_command_with_both_kinds_of_quotes():
    connection = MagicMock()
    vast.run_ssh_command(connection, "awk '{print $3\"/\"$2}'")
    expected = """timeout 60 bash -c 'awk '"'"'{print $3"/"$2}'"'"''"""
    assert connection.run.call_args.args == (expected,)


@pytest.mark.skipif(sys.platform != "linux", reason="needs the shell of the server")
def test_disk_in_the_dashboard(server, monkeypatch, tmp_path):
    """Run the commands of the dashboard in a real shell, with a stand-in for df."""
    (tmp_path / "df").write_text(
        "#!/bin/sh\necho 'overlay 100G 40G 60G 40% /'\n", encoding="utf-8"
    )
    (tmp_path / "df").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    def answer(command, **options):
        result = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
        return MagicMock(return_code=result.returncode, ok=True, stdout=result.stdout)

    server.run = answer
    shown = []

    def live(panel, **options):
        shown.append(panel)
        raise KeyboardInterrupt

    monkeypatch.setattr(vast, "Live", live)
    monkeypatch.setattr(vast.console, "_width", 200)
    run(vast.watch_dashboard, "7")
    with vast.console.capture() as capture:
        vast.console.print(shown[0], height=40)
    assert "40G/100G (40% used)" in capture.get()
