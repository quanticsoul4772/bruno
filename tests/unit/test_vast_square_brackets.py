# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that bruno-vast prints text with square brackets as it is.

The console of bruno-vast reads square brackets as markup. Text from the server,
from the Vast.ai command, from the user or from an error can hold such brackets.
The commands are called without their group, which would read the .env file.
"""

import ast
import re
from pathlib import Path
from unittest.mock import MagicMock

import optuna
import pytest
from click.testing import CliRunner

from bruno import vast

SOURCE = Path(vast.__file__).read_text(encoding="utf-8")

# Rich drops [b] as a tag and raises an error for [/d].
NAME = "a[b]c[/d]e"

# What the Vast.ai command says about the instances.
RUNNING = (0, '[{"id": 7, "actual_status": "running"}]', "")

ESCAPES = ("escape", "escape_no_tag")
TAG = re.compile(r"\[[a-z#/@][^\[]*?]")

# The calls that read markup.
MARKUP_CALLS = ("print", "input", "add_row", "fit", "Panel", "update")

# Values that hold no text from outside: numbers, checked IDs, texts of bruno.
SAFE = {
    "', '.join(GPU_TIERS.keys())",
    "MODELS_DIR",
    "attempt + 1",
    "code",
    "cpu_match.group(1)",
    "disk_gb",
    "duration_str",
    "filename",
    "i",
    "instance_id",
    "len(completed)",
    "len(plots_generated)",
    "len(study.directions)",
    "local_db",
    "max_price",
    "mem_pct",
    "mem_total_gb",
    "mem_used_gb",
    "model_match.group(1)",
    "num_gpus",
    "offer_gpus",
    "offer_vram",
    "p",
    "port",
    "price",
    "relaxed_str",
    "result.returncode",
    "s.n_trials",
    "tier",
    "tier['max_price']",
    "tier['min_vram']",
    "tier_config['description']",
    "time_match.group(1)",
    "timeout",
    "util",
    "util_style",
}


def unescaped(source: str) -> list[str]:
    """Return the values that are printed as markup and are neither escaped nor safe."""
    texts = set()
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.JoinedStr):
            if any(
                isinstance(v, ast.Constant) and TAG.search(v.value) for v in node.values
            ):
                texts.add(node)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name not in MARKUP_CALLS:
                continue
            for argument in node.args:
                texts.update(
                    n for n in ast.walk(argument) if isinstance(n, ast.JoinedStr)
                )
            if ast.unparse(node.func) == "console.print" and node.args:
                value = node.args[0]
                plain = any(keyword.arg == "markup" for keyword in node.keywords)
                known = isinstance(value, (ast.Constant, ast.JoinedStr))
                panel = ast.unparse(value).startswith("Panel")
                if not (plain or known or panel or ast.unparse(value) == "table"):
                    found.add((node.lineno, ast.unparse(value)))
    for text in texts:
        for part in text.values:
            if not isinstance(part, ast.FormattedValue):
                continue
            value = part.value
            if (
                isinstance(value, ast.Call)
                and getattr(value.func, "id", None) in ESCAPES
            ):
                continue
            if ast.unparse(value) not in SAFE:
                found.add((part.lineno, ast.unparse(value)))
    return [f"{line}: {value}" for line, value in sorted(found)]


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch):
    """Print long lines in one piece and let no test reach Vast.ai or a server."""
    monkeypatch.setattr(vast.console, "_width", 500)
    monkeypatch.setattr(vast, "find_vastai_cli", lambda: [NAME])
    monkeypatch.setattr(vast, "subprocess", MagicMock())
    vast.subprocess.run.side_effect = AssertionError
    monkeypatch.setattr(vast.os, "execvp", MagicMock())
    monkeypatch.setattr(vast.time, "sleep", MagicMock())


def squeeze(text: str) -> str:
    """Return the text without white space."""
    return "".join(text.split())


def output_of(command, *arguments: str, answer: str = "") -> str:
    """Run a command of bruno-vast and return what it prints, without white space."""
    config = vast.VastConfig(api_key="key")
    result = CliRunner().invoke(
        command, arguments, input=answer, obj={"config": config}
    )
    # A command that fails ends with SystemExit.
    assert isinstance(result.exception, (SystemExit, type(None))), repr(
        result.exception
    )
    return squeeze(result.output)


def vastai_answers(monkeypatch, *answers: tuple[int, str, str]) -> None:
    """Let the Vast.ai command give these answers, one after the other."""
    monkeypatch.setattr(vast, "run_vastai_cmd", MagicMock(side_effect=answers))


def server_answers(monkeypatch, text: str) -> None:
    """Let every command on the server print this text."""
    monkeypatch.setattr(vast, "get_connection", MagicMock())
    monkeypatch.setattr(vast, "run_ssh_command", lambda *args, **kwargs: text)


def test_every_value_is_escaped():
    assert unescaped(SOURCE) == []


def test_the_check_finds_what_is_not_escaped():
    source = (
        "console.print(stdout)\n"
        "console.print(stdout, markup=False)\n"
        "console.print(f'{name} {escape_no_tag(name)} {port}')\n"
        "text += f'[green]{name}[/]'\n"
        "table.add_row(f'{name}')\n"
        "logger.error(f'{name}')\n"
    )
    assert unescaped(source) == ["1: stdout", "3: name", "4: name", "5: name"]


@pytest.mark.parametrize("command", [vast.search_gpus, vast.list_instances])
def test_output_of_the_vastai_command(monkeypatch, command):
    vastai_answers(monkeypatch, (0, NAME, ""))
    assert NAME in output_of(command)


def test_output_after_a_start(monkeypatch):
    vastai_answers(monkeypatch, (0, f"starting instance 7. {NAME}", ""))
    assert NAME in output_of(vast.start_instance, "7")


def test_error_of_the_vastai_command(monkeypatch):
    vastai_answers(monkeypatch, (1, "", NAME), (0, "[]", ""), (0, NAME, NAME))
    assert NAME in output_of(vast.stop_instance)
    assert f"CLI:{NAME}" in output_of(vast.stop_instance)
    assert output_of(vast.stop_instance, "7").count(NAME) == 2


def test_ssh_address_that_cannot_be_read(monkeypatch, capsys):
    vastai_answers(monkeypatch, (0, NAME, NAME), (1, NAME, NAME))
    config = vast.VastConfig(api_key="key")
    assert vast.get_ssh_info("7", config, verbose=True) is None
    assert squeeze(capsys.readouterr().out).count(NAME) == 3
    assert vast.get_ssh_info(NAME, config, verbose=True) is None
    assert squeeze(capsys.readouterr().out).count(NAME) == 4


def test_offer_and_answer_without_an_id(monkeypatch):
    offer = f'[{{"id": 1, "gpu_name": "{NAME}"}}]'
    vastai_answers(monkeypatch, (0, offer, ""), (0, NAME, ""))
    assert output_of(vast.create_pod).count(NAME) == 2


def test_address_of_a_new_instance(monkeypatch):
    vastai_answers(monkeypatch, (0, '[{"id": 1}]', ""), (0, '{"new_contract": 7}', ""))
    monkeypatch.setattr(vast, "get_ssh_info", lambda *args: (NAME, 22))
    assert f"SSHHost:{NAME}" in output_of(vast.create_pod)
    assert f"Connectingto{NAME}:22" in output_of(vast.connect_ssh, "7")


def test_unknown_tier():
    assert f"Unknowntier:{NAME}" in output_of(vast.search_gpus, NAME)
    assert f"InvalidGPUtier:{NAME}." in output_of(vast.create_pod, NAME)


@pytest.mark.parametrize(
    "command, before",
    [
        (vast.setup_instance, []),
        (vast.run_abliteration, ["org/model"]),
        (vast.exec_command, ["ls"]),
        (vast.show_status, []),
        (vast.show_progress, []),
        (vast.watch_dashboard, []),
        (vast.list_models, []),
        (vast.download_model, ["model"]),
        (vast.stop_instance, []),
        (vast.start_instance, []),
        (vast.terminate_instance, []),
        (vast.connect_ssh, []),
    ],
)
def test_instance_id_that_is_no_number(command, before):
    assert f"got'{NAME}'" in output_of(command, *before, NAME)


@pytest.mark.parametrize(
    "command, before",
    [
        (vast.run_abliteration, ["org/model"]),
        (vast.exec_command, ["ls"]),
        (vast.show_status, []),
        (vast.show_progress, []),
        (vast.watch_dashboard, []),
        (vast.list_models, []),
        (vast.download_model, ["model"]),
    ],
)
def test_connection_that_fails(monkeypatch, command, before):
    connection = MagicMock()
    connection.open.side_effect = OSError(NAME)
    monkeypatch.setattr(vast, "get_connection", lambda *args: connection)
    assert f":{NAME}" in output_of(command, *before, "7")


def test_ssh_error(capsys):
    connection = MagicMock()
    connection.open.side_effect = OSError(NAME)
    assert vast.safe_ssh_connect(connection) is False
    assert f"SSHerror:{NAME}" in squeeze(capsys.readouterr().out)


def test_model_and_its_folder(monkeypatch):
    monkeypatch.setattr(vast, "get_connection", lambda *args: None)
    output = output_of(vast.run_abliteration, "org/a[b]c", "7")
    assert "Model:org/a[b]c" in output
    assert "/workspace/models/org-a[b]c-bruno" in output


def test_gpu_of_the_server(monkeypatch):
    server_answers(monkeypatch, f"{NAME}, {NAME}, 1024, 2048, {NAME}")
    assert output_of(vast.show_status, "7").count(NAME) == 3
    assert f"GPU0:{NAME}-{NAME}%" in output_of(vast.show_progress, "7")
    assert f"GPU:{NAME}," in output_of(vast.setup_instance, "7")


def test_process_and_models_of_the_server(monkeypatch):
    server_answers(monkeypatch, f"bruno --model {NAME}")
    output = output_of(vast.show_progress, "7")
    assert f"bruno--model{NAME}..." in output
    assert output.count(NAME) == 2
    assert output_of(vast.list_models, "7").count(NAME) == 2


def test_dashboard(monkeypatch):
    server_answers(monkeypatch, f"{NAME}, 5, 1024, 2048, {NAME}, {NAME}")
    shown = []

    def live(panel, **options):
        shown.append(panel)
        raise KeyboardInterrupt

    monkeypatch.setattr(vast, "Live", live)
    output_of(vast.watch_dashboard, "7")
    with vast.console.capture() as capture:
        vast.console.print(shown[0], height=40)
    # Three in the row of the GPU, three in the list of models, three in the footer.
    assert squeeze(capture.get()).count(NAME) == 9


def test_choice_of_a_model_and_its_download(monkeypatch, tmp_path):
    vastai_answers(monkeypatch, RUNNING)
    server_answers(monkeypatch, "a[b]c-bruno\nd[b]e-bruno\n")
    monkeypatch.setattr(vast, "get_ssh_info", lambda *args, **kwargs: ("h[b]", 22))
    monkeypatch.setattr(vast.subprocess, "run", lambda *args: MagicMock(returncode=0))
    folder = tmp_path / "x[b]y"
    output = output_of(vast.download_model, "--local-dir", str(folder), answer="1\ny\n")
    assert "[1]a[b]c-bruno[2]d[b]e-bruno" in output
    assert "Model:a[b]c-bruno" in output
    assert "Size:a[b]c-bruno" in output
    assert "Remote:/workspace/models/a[b]c-bruno" in output
    assert output.count(squeeze(str(folder / "a[b]c-bruno"))) == 2
    assert "root@h[b]:22" in output


def test_one_model_on_the_server(monkeypatch):
    vastai_answers(monkeypatch, RUNNING)
    server_answers(monkeypatch, "a[b]c-bruno\n")
    output = output_of(vast.download_model, answer="n\n")
    assert "Foundmodel:a[b]c-bruno" in output
    assert "Startdownload?[y/N]:" in output


def test_question_before_an_instance_is_destroyed():
    output = output_of(vast.terminate_instance, "7", answer="n\n")
    assert "instance7?[y/N]:" in output
    assert "Cancelled." in output


def test_study_that_is_not_found(tmp_path):
    storage = f"sqlite:///{tmp_path.as_posix()}/a[b]c.db"
    optuna.create_study(study_name=NAME, storage=storage)
    output = output_of(vast.visualize_study, "x[b]y", "--storage", storage)
    assert "study'x[b]y'fromsqlite:///" in output
    assert "a[b]c.db..." in output
    assert "Study'x[b]y'notfound" in output
    assert f"-{NAME}(0trials)" in output


def test_study_database_that_cannot_be_fetched(monkeypatch):
    failed = MagicMock(returncode=1, stderr=NAME.encode())
    monkeypatch.setattr(vast.subprocess, "run", lambda *args, **kwargs: failed)
    monkeypatch.setattr(vast, "get_ssh_info", lambda *args: ("host", 22))
    output = output_of(vast.visualize_study, "--remote", "study", "x[b]y")
    assert "frominstancex[b]y..." in output
    assert NAME in output


def test_text_between_colons_is_no_emoji(monkeypatch):
    vastai_answers(monkeypatch, (0, "MD5:ab:cd", ""))
    assert "MD5:ab:cd" in output_of(vast.list_instances)


def test_text_between_colons_in_the_dashboard(monkeypatch):
    server_answers(monkeypatch, "a:ab:b, 5, 1024, 2048, a:ab:b, a:ab:b")
    shown = []

    def live(panel, console, **options):
        with console.capture() as capture:
            console.print(panel, height=40)
        shown.append(squeeze(capture.get()))
        raise KeyboardInterrupt

    monkeypatch.setattr(vast, "Live", live)
    output_of(vast.watch_dashboard, "7")
    assert shown[0].count("a:ab:b") == 9
