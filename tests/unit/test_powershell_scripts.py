# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that PowerShell can read every script in scripts/."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).parents[2] / "scripts").glob("*.ps1"))
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")

PARSE = """
$errors = $null
$parser = [System.Management.Automation.Language.Parser]
[void]$parser::ParseFile($args[0], [ref]$null, [ref]$errors)
$errors | ForEach-Object { "line $($_.Extent.StartLineNumber): $($_.Message)" }
"""


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda script: script.name)
def test_script_is_ascii(script):
    """Windows PowerShell 5.1 can't read other characters in a file without a BOM."""
    script.read_bytes().decode("ascii")


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda script: script.name)
def test_powershell_can_read_script(tmp_path, script):
    parse = tmp_path / "parse.ps1"
    parse.write_text(PARSE, encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        + [str(parse), str(script)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == ""
