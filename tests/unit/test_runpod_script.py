# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests of scripts/runpod.ps1 with stand-ins for WSL, RunPod and the keyboard."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "runpod.ps1"
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")

pytestmark = pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")

STAND_INS = """
function wsl { Write-Host "SENT: $($args[-1])"; Get-Content "$PSScriptRoot/answer.txt" }
function Read-Host { "yes" }
function runpodctl { $global:LASTEXITCODE = [int](Get-Content "$PSScriptRoot/answer.txt") }
function Invoke-RestMethod {
    if ((Get-Content "$PSScriptRoot/answer.txt") -ne "0") { throw "refused" }
    '{"data": {"podStop": {"id": 7}, "podResume": {"id": 7}}}' | ConvertFrom-Json
}
$env:RUNPOD_API_KEY = "none"
"""

NO_RUNPODCTL = "function Get-Command { }\n"

COMMANDS = [
    ("vast-stop", "stop", "stopping", "Instance Stopped"),
    ("vast-start", "start", "starting", "Instance starting!"),
    ("vast-terminate", "destroy", "destroying", "Instance destroyed."),
]


def run_script(folder, command, answer, more=""):
    """Run a command of a copy of the script, which has no .env file next to it."""
    shutil.copy(SCRIPT, folder)
    (folder / "answer.txt").write_text(answer, encoding="utf-8")
    (folder / "try.ps1").write_text(
        f'{STAND_INS}{more}& "$PSScriptRoot/runpod.ps1" {command} 7\nexit $LASTEXITCODE\n',
        encoding="utf-8",
    )
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        + [str(folder / "try.ps1")],
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("command, action, doing, success", COMMANDS)
def test_change_that_vastai_confirms(tmp_path, command, action, doing, success):
    result = run_script(tmp_path, command, f"{doing} instance 7.")
    assert result.returncode == 0
    assert success in result.stdout
    assert f"vastai {action} instance 7 2>&1" in result.stdout


@pytest.mark.parametrize("command, action, doing, success", COMMANDS)
@pytest.mark.parametrize("answer", ["", "failed with error 401", "{} instance 17."])
def test_change_that_vastai_refuses(tmp_path, command, action, doing, success, answer):
    result = run_script(tmp_path, command, answer.format(doing))
    assert result.returncode == 1
    assert success not in result.stdout
    assert f"did not confirm: {action} instance 7" in result.stdout


def test_terminate_answers_the_question_of_vastai(tmp_path):
    result = run_script(tmp_path, "vast-terminate", "destroying instance 7.")
    assert "SENT: echo y | vastai destroy instance 7" in result.stdout


@pytest.mark.parametrize("more", ["", NO_RUNPODCTL])
@pytest.mark.parametrize(
    "command, success",
    [
        ("stop-pod", "Pod Stopped"),
        ("start-pod", "Pod starting!"),
        ("terminate-pod", "Pod terminated."),
    ],
)
def test_change_of_a_pod(tmp_path, command, success, more):
    result = run_script(tmp_path, command, "0", more)
    assert result.returncode == 0
    assert success in result.stdout

    result = run_script(tmp_path, command, "1", more)
    assert result.returncode == 1
    assert success not in result.stdout
    assert "It may still cost money." in result.stdout


def test_script_is_ascii():
    """Windows PowerShell 5.1 can't read other characters in a file without a BOM."""
    SCRIPT.read_bytes().decode("ascii")
