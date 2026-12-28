# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that wrong settings end a command with an explained error."""

import math
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from bruno.cli import cli
from bruno.config import LayerRangeProfileConfig, Settings
from bruno.exceptions import ConfigurationError

COMMANDS = [[], ["show-config"]]


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    """Run each test in an empty folder, so that no other config.toml is read."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run_command(monkeypatch, capsys, command, args):
    """Run a command that must end with status 1, and return what it printed."""
    monkeypatch.setattr("sys.argv", ["bruno", *command, "--model=org/tiny", *args])
    # If the settings are accepted, this ends the run before a model is loaded.
    with patch("bruno.main.log_effective_settings", side_effect=KeyboardInterrupt):
        with pytest.raises(SystemExit) as stopped:
            cli(standalone_mode=False)
    assert stopped.value.code == 1
    output = " ".join(capsys.readouterr().out.split())
    assert "Run bruno -h or see config.default.toml" in output
    return output


@pytest.mark.parametrize("command", COMMANDS)
def test_config_file_with_a_syntax_error(monkeypatch, capsys, folder, command):
    (folder / "config.toml").write_text("n_trials = \n", encoding="utf-8")
    output = run_command(monkeypatch, capsys, command, [])
    assert "Error: Cannot read config.toml: Invalid value (at line 1" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_config_file_that_is_not_utf8(monkeypatch, capsys, folder, command):
    (folder / "config.toml").write_bytes(b'study_name = "caf\xe9"\n')
    output = run_command(monkeypatch, capsys, command, [])
    assert "Error: Cannot read config.toml: the file is not UTF-8 text" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_config_file_that_cannot_be_opened(monkeypatch, capsys, command):
    error = PermissionError(13, "Permission denied", "config.toml")
    with patch("bruno.config.TomlConfigSettingsSource", side_effect=error):
        output = run_command(monkeypatch, capsys, command, [])
    assert "Error: Cannot read config.toml: [Errno 13] Permission denied" in output


def test_settings_name_the_file_that_cannot_be_read(folder):
    (folder / "config.toml").write_text(
        "n_trials = 1\nn_trials = 2\n", encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match="Cannot read config.toml: "):
        Settings(model="org/tiny")


@pytest.mark.parametrize("command", [[], ["abliterate"], ["show-config"]])
def test_help_with_a_config_file_that_cannot_be_read(
    monkeypatch, capsys, folder, command
):
    """The error recommends bruno -h, so that must work while the file is broken."""
    (folder / "config.toml").write_text("n_trials = \n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["bruno", *command, "-h"])
    with pytest.raises(SystemExit) as stopped:
        cli(standalone_mode=False)
    assert stopped.value.code == 0
    output = capsys.readouterr().out
    assert "usage: " in output
    assert "--mpoa-min-scale" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_environment_variable_that_is_not_json(monkeypatch, capsys, command):
    monkeypatch.setenv("BRUNO_GGUF_QUANTIZATIONS", "[Q4")
    output = run_command(monkeypatch, capsys, command, [])
    assert "Error: Cannot read the settings: " in output
    assert "gguf_quantizations" in output
    assert "it must be valid JSON" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_command_line_value_that_is_not_json(monkeypatch, capsys, command):
    output = run_command(monkeypatch, capsys, command, ["--gguf-quantizations", "[Q4"])
    assert "Error: Cannot read the settings: " in output
    assert "gguf_quantizations" in output
    assert "it must be valid JSON" in output


NUMBERS = sorted(
    name for name, field in Settings.model_fields.items() if field.annotation is float
)


@pytest.mark.parametrize("name", NUMBERS)
def test_nan_is_refused(name):
    with pytest.raises(ValidationError, match="must be a number, not nan"):
        Settings(model="org/tiny", **{name: math.nan})


def test_nan_in_a_list_is_refused():
    with pytest.raises(ValidationError, match="must be a number, not nan"):
        Settings(model="org/tiny", direction_weights=[1.0, math.nan])


@pytest.mark.parametrize("name", ["range_start", "range_end", "weight_multiplier"])
def test_nan_in_a_layer_profile_is_refused(name):
    profile = {"range_start": 0.0, "range_end": 0.5, "weight_multiplier": 1.0}
    with pytest.raises(ValidationError, match="must be a number, not nan"):
        LayerRangeProfileConfig(**{**profile, name: math.nan})


def test_no_limit_is_still_accepted():
    settings = Settings(model="org/tiny", max_kl_divergence=math.inf)
    assert settings.max_kl_divergence == math.inf


@pytest.mark.parametrize("command", COMMANDS)
def test_nan_on_the_command_line(monkeypatch, capsys, command):
    output = run_command(monkeypatch, capsys, command, ["--mpoa-min-scale=nan"])
    assert "mpoa_min_scale: Value error, must be a number, not nan" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_nan_in_the_config_file(monkeypatch, capsys, folder, command):
    (folder / "config.toml").write_text("mpoa_max_scale = nan\n", encoding="utf-8")
    output = run_command(monkeypatch, capsys, command, [])
    assert "mpoa_max_scale: Value error, must be a number, not nan" in output


SCALES = "Value error, mpoa_max_scale (1.0) must be >= mpoa_min_scale (2.0)"
WEIGHTS = "Value error, ensemble_weight_probe (0.9) + ensemble_weight_pca (0.9) = 1.8"
PROFILES = "Value error, layer_range_profiles[0].range_start (0.5) must be less"


@pytest.mark.parametrize("command", COMMANDS)
def test_every_clash_is_shown(monkeypatch, capsys, command):
    args = [
        "--mpoa-min-scale=2",
        "--mpoa-max-scale=1",
        "--ensemble-weight-probe=0.9",
        "--ensemble-weight-pca=0.9",
        "--layer-range-profiles",
        '[{"range_start": 0.5, "range_end": 0.25, "weight_multiplier": 1}]',
    ]
    output = run_command(monkeypatch, capsys, command, args)
    assert "Configuration contains 3 errors:" in output
    assert SCALES in output
    assert WEIGHTS in output
    assert PROFILES in output


def test_one_clash_is_one_error():
    with pytest.raises(ValidationError) as refused:
        Settings(model="org/tiny", mpoa_min_scale=2, mpoa_max_scale=1)
    assert [error["msg"] for error in refused.value.errors()] == [SCALES]


def test_two_clashes_are_two_errors():
    with pytest.raises(ValidationError) as refused:
        Settings(
            model="org/tiny",
            mpoa_min_scale=2,
            mpoa_max_scale=1,
            ensemble_weight_probe=0.9,
            ensemble_weight_pca=0.9,
        )
    messages = [error["msg"] for error in refused.value.errors()]
    assert messages[0] == SCALES
    assert messages[1].startswith(WEIGHTS)
