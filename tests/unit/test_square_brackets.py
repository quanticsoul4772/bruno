# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that text with square brackets is printed as it is.

The print of utils reads square brackets as markup. An error, a name or a path
that is printed without escape() can lose text or end the program.
"""

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from datasets.exceptions import DatasetNotFoundError

from bruno.config import DatasetSpecification, Settings
from bruno.config_verify import log_effective_settings, print_config_summary
from bruno.errors import print_error, print_warning
from bruno.exceptions import DatasetError
from bruno.phases import save_model_local
from bruno.utils import load_prompts

SOURCE = Path(__file__).parents[2] / "src" / "bruno"

# bruno-vast prints through a console of its own and is not checked.
NOT_CHECKED = {"vast.py"}

# Settings that hold text of the user.
TEXT_SETTINGS = {"model", "evaluate_model", "study_name", "dataset", "split", "column"}


def squeeze(text: str) -> str:
    """Return the text without white space, which the console adds to long lines."""
    return "".join(text.split())


def printed(capsys) -> str:
    """Return what was printed, without white space."""
    return squeeze(capsys.readouterr().out)


def print_names(tree: ast.Module, path: Path) -> set[str]:
    """Return the names under which a module calls the print of utils."""
    if path.name == "utils.py":
        return {"print"}
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "print"
    }


def unescaped(source: str, path: Path) -> list[str]:
    """Return the caught errors and text settings printed without escape()."""
    tree = ast.parse(source)
    names = print_names(tree, path)
    found = []

    def check(node: ast.AST, caught: frozenset[str], printing: bool) -> None:
        if isinstance(node, ast.ExceptHandler) and node.name:
            caught = caught | {node.name}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "escape":
                return
            printing = printing or node.func.id in names
        if printing and isinstance(node, ast.FormattedValue):
            value = node.value
            while (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in ("str", "repr")
                and value.args
            ):
                value = value.args[0]
            if (isinstance(value, ast.Name) and value.id in caught) or (
                isinstance(value, ast.Attribute) and value.attr in TEXT_SETTINGS
            ):
                found.append(f"{path.name}:{node.lineno}: {ast.unparse(value)}")
        for child in ast.iter_child_nodes(node):
            check(child, caught, printing)

    check(tree, frozenset(), False)
    return found


@pytest.mark.parametrize(
    "path",
    sorted(path for path in SOURCE.rglob("*.py") if path.name not in NOT_CHECKED),
    ids=lambda path: path.relative_to(SOURCE).as_posix(),
)
def test_errors_and_text_settings_are_escaped(path):
    assert unescaped(path.read_text(encoding="utf-8"), path) == []


def test_the_check_finds_what_is_not_escaped():
    source = (
        "from .utils import print as show\n"
        "try:\n"
        "    pass\n"
        "except OSError as error:\n"
        '    show(f"[red]{error}[/] {str(error)} {escape(str(error))} {count}")\n'
        "show(f\"{settings.model} {escape(settings.model)} {escape(f'[{a.split}]')}\")\n"
        'print(f"{settings.model}")\n'
    )
    assert unescaped(source, Path("sample.py")) == [
        "sample.py:5: error",
        "sample.py:5: error",
        "sample.py:6: settings.model",
    ]


def test_model_in_the_effective_settings(capsys):
    log_effective_settings(Settings(model="org/a[/b]"))
    assert "Model:org/a[/b]" in printed(capsys)


def test_model_and_data_sets_in_the_summary(capsys):
    good = DatasetSpecification(dataset="org/d[b]", split="train", column="text")
    bad = DatasetSpecification(dataset="org/e", split="train[:400]", column="text")
    print_config_summary(
        Settings(model="org/a[/b]", good_prompts=good, bad_prompts=bad)
    )
    output = printed(capsys)
    assert "model:org/a[/b]" in output
    assert "good_prompts:org/d[b][train]" in output
    assert "bad_prompts:org/e[train[:400]]" in output


def test_error_while_saving(capsys, tmp_path):
    model = MagicMock()
    model.model.save_pretrained.side_effect = OSError(
        "cannot write /models/run[/x]/model.safetensors"
    )
    assert save_model_local(model, str(tmp_path / "model")) is False
    output = printed(capsys)
    assert "Failedtosavemodel:cannotwrite/models/run[/x]/model.safetensors" in output


def test_folder_that_ends_with_a_backslash(capsys, tmp_path):
    folder = f"{tmp_path / 'model'}\\"
    assert save_model_local(MagicMock(), folder) is True
    output = printed(capsys)
    assert squeeze(f"Saving model to {folder}...") in output
    assert output.endswith(squeeze(f"Model saved to {folder}"))


def test_data_set_that_is_not_found(capsys):
    prompts = DatasetSpecification(dataset="org/d[/b]", split="train", column="text")
    with patch("bruno.utils.load_dataset", side_effect=DatasetNotFoundError("none")):
        with pytest.raises(DatasetError):
            load_prompts(prompts)
    assert "DatasetNotFound:org/d[/b]" in printed(capsys)


def test_reason_of_a_failed_feature(capsys):
    print_error(
        operation="Probe",
        reason="cannot read [/x]",
        impact="none",
        solutions=["look at list[int]"],
        context={"file": "a[b]"},
    )
    output = printed(capsys)
    assert "Reason:cannotread[/x]" in output
    assert "1.lookatlist[int]" in output
    assert "-file:a[b]" in output


def test_issue_of_a_warning(capsys):
    print_warning(
        operation="Warm-Start", issue="no profile for 'a[/b]'", recommendation="none"
    )
    assert "Issue:noprofilefor'a[/b]'" in printed(capsys)
