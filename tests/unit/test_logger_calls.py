# SPDX-License-Identifier: AGPL-3.0-or-later

"""Warning and error calls must work with the standard library logger.

get_logger() returns a logging.Logger by default. It raises TypeError for unknown
keyword arguments, which stops a run at the moment something is being reported.
"""

import ast
import re
from pathlib import Path

import pytest
from requests.exceptions import ConnectionError

import bruno
from bruno.utils import retry_with_backoff

STANDARD_KEYWORDS = {"exc_info", "extra", "stack_info", "stacklevel"}
LEVELS = {"warning", "error", "critical", "exception"}
SOURCE = Path(bruno.__file__).parent


def logger_calls() -> list:
    """Collect warning and error calls on module-level loggers."""
    calls = []
    for path in sorted(SOURCE.rglob("*.py")):
        if path.name == "logging.py":
            continue  # Wraps both logger types and passes keywords to structlog only.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in LEVELS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logger"
            ):
                name = f"{path.relative_to(SOURCE).as_posix()}:{node.lineno}"
                calls.append(pytest.param(node, id=name))
    return calls


@pytest.mark.parametrize("call", logger_calls())
def test_call_matches_standard_logger(call):
    assert {keyword.arg for keyword in call.keywords} <= STANDARD_KEYWORDS

    message, *args = call.args
    if isinstance(message, ast.Constant):
        placeholders = re.findall(r"%[-\d.]*[sdf]", message.value.replace("%%", ""))
        assert len(placeholders) == len(args)


def test_retry_logs_and_raises_the_original_error(caplog):
    @retry_with_backoff(max_retries=1, base_delay=0)
    def download():
        raise ConnectionError("offline")

    with pytest.raises(ConnectionError, match="offline"):
        download()
    assert "Retry 1/1 of download after 0.0s: offline" in caplog.text
    assert "All 1 retries of download exhausted: offline" in caplog.text
