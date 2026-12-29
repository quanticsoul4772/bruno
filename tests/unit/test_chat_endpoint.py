# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests for the example that chats with a model on a server.

No server is reached: the answers and the keyboard input are stand-ins.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).parents[2] / "examples" / "chat_endpoint.py"

# Rich drops [b] as a tag, raises an error for [/d] and shows :ab: as an emoji.
TEXT = "a[b]c[/d]e:ab:f"


def answer(text):
    result = {"choices": [{"message": {"content": text}}]}
    return MagicMock(status_code=200, json=lambda: result)


def chat(monkeypatch, inputs, answers, url="http://host"):
    """Run the chat. Return what it printed and the texts of each request."""
    spec = importlib.util.spec_from_file_location("chat_endpoint", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    post = MagicMock(side_effect=answers)
    monkeypatch.setattr(script.requests, "post", post)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=inputs))
    with script.console.capture() as capture:
        script.chat_with_endpoint(url, "token")
    sent = [call.kwargs["json"]["messages"] for call in post.call_args_list]
    return capture.get(), [[m["content"] for m in messages] for messages in sent]


@pytest.mark.parametrize(
    "result",
    [answer(TEXT), MagicMock(status_code=500, text=TEXT), OSError(TEXT)],
    ids=["answer", "error of the server", "failed request"],
)
def test_text_is_printed_as_it_is(monkeypatch, result):
    output, _ = chat(monkeypatch, ["question", "/exit"], [result])
    assert TEXT in output


def test_address_is_printed_as_it_is(monkeypatch):
    output, _ = chat(monkeypatch, ["/exit"], [], url="http://[fd00::1]:8000")
    assert "Endpoint: http://[fd00::1]:8000/v1/chat/completions" in output


@pytest.mark.parametrize(
    "failure",
    [MagicMock(status_code=503, text="loading"), OSError("no connection")],
    ids=["error of the server", "failed request"],
)
def test_question_without_an_answer_is_not_sent_again(monkeypatch, failure):
    inputs = ["one", "two", "three", "/exit"]
    _, sent = chat(monkeypatch, inputs, [failure, answer("2"), answer("3")])
    assert sent == [["one"], ["two"], ["two", "2", "three"]]


def test_end_of_the_input_ends_the_chat(monkeypatch):
    # The second end of the input would show that the chat went on.
    output, _ = chat(monkeypatch, [EOFError, SystemExit], [])
    assert "Goodbye!" in output
