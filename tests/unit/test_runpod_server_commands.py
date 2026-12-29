# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests of what scripts/runpod.ps1 sends to a server and says about it.

A real bash runs the commands. Stand-ins take the place of WSL, ssh, vastai and
the tools on the server, so nothing leaves the computer.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "runpod.ps1"
POWERSHELL = shutil.which("pwsh")

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not POWERSHELL,
    reason="needs a real bash and PowerShell 7 on Linux",
)

TRY = """
function wsl {
    if ($args[0] -eq "--status") { $global:LASTEXITCODE = [int]$env:NO_WSL; return }
    & bash -c $args[-1]
}
function Read-Host { "token" }
& "$PSScriptRoot/runpod.ps1" @args
exit $LASTEXITCODE
"""

# Like a terminal, "ssh -tt" shows what it is sent. It ends with status 0 here,
# because nobody knows if the proxy of RunPod passes on the status of the server.
SSH = """#!/bin/bash
if [ "$BROKEN" = ssh ]; then echo "Connection refused"; exit 255; fi
if [[ " $* " == *" -tt "* ]]; then
    text=$(cat)
    printf '%s\\n' "$text"
    printf '%s\\n' "$text" | bash 2>&1
    exit 0
fi
bash -c "${@: -1}"
"""

VASTAI = """#!/bin/bash
if [ "$BROKEN" = vastai ]; then echo "failed with error 401"; exit 0; fi
echo "ssh://root@server.invalid:7"
"""

TOOL = """#!/bin/bash
echo "$(basename "$0") $*" >> "$TOOL_LOG"
[ "$BROKEN" != "$(basename "$0")" ]
"""

TOOLS = ["apt-get", "pip", "nvidia-smi", "hf", "fuser", "mkdir"]

COMMANDS = {
    "setup": ("Ready!", "pip install --quiet bruno-ai"),
    "vast-setup": (
        "Ready!",
        "pip install --quiet git+https://github.com/quanticsoul4772/bruno.git",
    ),
    "hf-login": ("login complete!", "hf auth login --token token"),
    "vast-hf-login": ("login complete!", "hf auth login --token token"),
}


@pytest.fixture
def run_script(tmp_path):
    """Return a function that runs a copy of the script, which has no .env file."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert '$VAST_INSTANCE_ID = ""' in text
    text = text.replace('$VAST_INSTANCE_ID = ""', '$VAST_INSTANCE_ID = "7"')
    (tmp_path / "runpod.ps1").write_text(text, encoding="utf-8")
    (tmp_path / "try.ps1").write_text(TRY, encoding="utf-8")

    tools = tmp_path / "tools"
    tools.mkdir()
    for name, content in [
        ("ssh", SSH),
        ("vastai", VASTAI),
        *((tool, TOOL) for tool in TOOLS),
    ]:
        (tools / name).write_text(content, encoding="utf-8")
        (tools / name).chmod(0o755)

    def run(*args, broken="", no_wsl="0"):
        log = tmp_path / "tools.log"
        log.write_text("", encoding="utf-8")
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("HF_TOKEN", "VAST_API_KEY", "RUNPOD_API_KEY")
        }
        env.update(
            PATH=f"{tools}{os.pathsep}{env['PATH']}",
            HOME=str(tmp_path),
            TOOL_LOG=str(log),
            BROKEN=broken,
            NO_WSL=no_wsl,
        )
        result = subprocess.run(
            [POWERSHELL, "-NoProfile", "-File", str(tmp_path / "try.ps1"), *args],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        return result, log.read_text(encoding="utf-8").splitlines()

    return run


@pytest.mark.parametrize("command", COMMANDS)
def test_success(run_script, command):
    success, sent = COMMANDS[command]
    result, calls = run_script(command)
    assert result.returncode == 0, result.stdout
    assert success in result.stdout
    assert "ERROR" not in result.stdout
    assert sent in calls


@pytest.mark.parametrize(
    "command, broken",
    [
        ("setup", "ssh"),
        ("setup", "pip"),
        ("setup", "nvidia-smi"),
        ("vast-setup", "ssh"),
        ("vast-setup", "vastai"),
        ("vast-setup", "apt-get"),
        ("vast-setup", "pip"),
        ("vast-setup", "nvidia-smi"),
        ("hf-login", "ssh"),
        ("hf-login", "hf"),
        ("vast-hf-login", "ssh"),
        ("vast-hf-login", "vastai"),
        ("vast-hf-login", "hf"),
    ],
)
def test_failure(run_script, command, broken):
    result, _ = run_script(command, broken=broken)
    assert result.returncode == 1, result.stdout
    assert COMMANDS[command][0] not in result.stdout
    assert "ERROR:" in result.stdout


@pytest.mark.parametrize("command", COMMANDS)
def test_no_wsl(run_script, command):
    result, calls = run_script(command, no_wsl="1")
    assert result.returncode == 1, result.stdout
    assert COMMANDS[command][0] not in result.stdout
    assert "ERROR:" in result.stdout
    assert COMMANDS[command][1] not in calls


def test_setup_goes_on_without_a_process_on_the_gpu(run_script):
    # fuser ends with an error when no process uses the GPU.
    result, _ = run_script("setup", broken="fuser")
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("command", ["exec", "vast-exec"])
def test_command_with_quotes(run_script, command):
    text = "printf '<%s>' 'a  b' '$HOME' \"it's\"; echo"
    result, _ = run_script(command, text)
    assert "<a  b><$HOME><it's>" in result.stdout
