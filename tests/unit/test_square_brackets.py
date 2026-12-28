# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that text with square brackets is printed as it is.

The print of utils reads square brackets as markup. An error, a name or a path
that is printed without escape() can lose text or end the program.
"""

import ast
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from datasets.exceptions import DatasetNotFoundError
from rich.errors import StyleSyntaxError
from rich.markup import escape
from rich.style import Style

from bruno.config import DatasetSpecification, Settings
from bruno.config_verify import log_effective_settings, print_config_summary
from bruno.errors import print_error, print_warning
from bruno.exceptions import DatasetError
from bruno.phases import save_model_local
from bruno.utils import escape_no_tag, load_prompts
from bruno.utils import print as show

SOURCE = Path(__file__).parents[2] / "src" / "bruno"

# Settings that hold text of the user.
TEXT_SETTINGS = {"model", "evaluate_model", "study_name", "dataset", "split", "column"}

# The two functions that escape text, and what Rich reads as a tag.
ESCAPES = ("escape", "escape_no_tag")
TAG = re.compile(r"\[[a-z#/@][^\[]*?]")
OPEN_TAG = re.compile(r"(?<!\\)\[([a-z#/@][^\[]*?)]")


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
            if node.func.id in ESCAPES:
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


def misplaced(source: str, path: Path) -> list[str]:
    """Return the escaped values whose function does not fit what follows them.

    escape() belongs where a tag follows directly, escape_no_tag() elsewhere.
    """
    found = []
    for string in ast.walk(ast.parse(source)):
        if not isinstance(string, ast.JoinedStr):
            continue
        for value, after in zip(string.values, [*string.values[1:], None]):
            if not isinstance(value, ast.FormattedValue):
                continue
            call = value.value
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in ESCAPES
            ):
                continue
            tag = isinstance(after, ast.Constant) and bool(TAG.match(after.value))
            if tag != (call.func.id == "escape"):
                state = "a tag" if tag else "no tag"
                text = f"{ast.unparse(call)} has {state} after it"
                found.append((value.lineno, f"{path.name}:{value.lineno}: {text}"))
    return [message for _, message in sorted(found)]


def dropped(source: str, path: Path) -> list[str]:
    """Return the brackets in fixed texts that Rich takes for a tag and drops."""
    tree = ast.parse(source)
    names = print_names(tree, path)
    found = set()
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = call.func.id if isinstance(call.func, ast.Name) else None
        method = call.func.attr if isinstance(call.func, ast.Attribute) else None
        if name not in names and method not in ("print", "input"):
            continue
        for text in ast.walk(call):
            if isinstance(text, ast.Constant) and isinstance(text.value, str):
                for tag in OPEN_TAG.findall(text.value):
                    if tag != "/" and not is_style(tag.removeprefix("/")):
                        found.add(f"{path.name}:{text.lineno}: [{tag}]")
    return sorted(found)


def is_style(text: str) -> bool:
    """Report whether Rich knows the text as a style, such as bold red."""
    try:
        Style.parse(text)
    except StyleSyntaxError:
        return False
    return True


CHECKED = sorted(SOURCE.rglob("*.py"))


def source_name(path: Path) -> str:
    """Return the name of a source file as the tests show it."""
    return path.relative_to(SOURCE).as_posix()


@pytest.mark.parametrize("path", CHECKED, ids=source_name)
def test_errors_and_text_settings_are_escaped(path):
    assert unescaped(path.read_text(encoding="utf-8"), path) == []


@pytest.mark.parametrize("path", CHECKED, ids=source_name)
def test_escaped_values_fit_what_follows(path):
    assert misplaced(path.read_text(encoding="utf-8"), path) == []


@pytest.mark.parametrize("path", CHECKED, ids=source_name)
def test_brackets_in_fixed_texts_are_shown(path):
    assert dropped(path.read_text(encoding="utf-8"), path) == []


def test_the_check_finds_brackets_that_are_dropped():
    source = (
        "from .utils import print\n"
        "print('[bold]Go on?[/bold] [y/N] [1] [N/A]')\n"
        "console.input(f'{name}? [a/b]')\n"
        "print('Go on? \\\\[y/N]')\n"
        "text = '[c/d]'\n"
    )
    assert dropped(source, Path("sample.py")) == [
        "sample.py:2: [y/N]",
        "sample.py:3: [a/b]",
    ]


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


def test_the_check_finds_the_function_that_does_not_fit():
    source = (
        'show(f"[b]{escape(a)}[/] {escape(b)} {escape_no_tag(c)}[/] {escape_no_tag(d)}")\n'
        'text = f"{escape(e)}"\n'
    )
    assert misplaced(source, Path("sample.py")) == [
        "sample.py:1: escape(b) has no tag after it",
        "sample.py:1: escape_no_tag(c) has a tag after it",
        "sample.py:2: escape(e) has no tag after it",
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


@pytest.mark.parametrize(
    "text", ["C:\\models\\run\\", "org/a[/b]", "list[int]", "a\\[b]", "[/x]\\"]
)
def test_escaped_text_is_shown_as_it_is(capsys, text):
    show(f"{escape_no_tag(text)}")
    show(f"{escape_no_tag(text)} and more")
    show(f"[bold]{escape(text)}[/]")
    assert capsys.readouterr().out.splitlines() == [text, f"{text} and more", text]


def test_model_that_ends_with_a_backslash(capsys):
    settings = Settings(model="C:\\models\\run\\")
    log_effective_settings(settings)
    print_config_summary(settings)
    lines = capsys.readouterr().out.splitlines()
    assert "  * Model: C:\\models\\run\\" in lines
    assert "  model: C:\\models\\run\\" in lines


def test_error_texts_that_end_with_a_backslash(capsys):
    print_error(
        operation="Probe",
        reason="cannot read C:\\run\\",
        impact="none",
        solutions=["look at C:\\run\\"],
        context={"folder": "C:\\run\\"},
    )
    lines = capsys.readouterr().out.splitlines()
    assert "Reason: cannot read C:\\run\\" in lines
    assert "  1. look at C:\\run\\" in lines
    assert "  - folder: C:\\run\\" in lines
