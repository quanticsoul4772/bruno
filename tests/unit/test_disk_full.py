# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Tests that a full disk is reported only if the disk is really full.

Every place that reports a full disk is run with errors that mean a full disk,
and with errors that only carry a path or a model name containing the words
"disk", "space" or "storage".
"""

import errno
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from datasets.exceptions import DatasetGenerationError
from safetensors import SafetensorError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

# A path that contains every word the old check looked for.
TRAP_PATH = "/workspace/disk/storage"
WINDOWS_TRAP_PATH = r"C:\disk\workspace"


def windows_error(code: int) -> OSError:
    """Build an error as Windows raises it, on every system."""
    error = OSError(errno.EINVAL, "Espace insuffisant")
    error.winerror = code
    return error


# Errors that mean the disk is full.
DISK_FULL_ERRORS = {
    "enospc": OSError(errno.ENOSPC, "No space left on device", TRAP_PATH),
    # Only the error code identifies this one, and only the text the next one.
    "edquot": OSError(errno.EDQUOT, "Quota", TRAP_PATH),
    "quota_text": OSError("Disk quota exceeded (os error 122)"),
    # A translated libc message. Only the error code identifies this one.
    "enospc_german": OSError(
        errno.ENOSPC, "Kein Speicherplatz mehr auf dem Gerat verfugbar", TRAP_PATH
    ),
    # Only the Windows code identifies these.
    "winerror_39": windows_error(39),
    "winerror_112": windows_error(112),
    "winerror_1295": windows_error(1295),
    # Libraries written in Rust raise errors without an errno.
    "windows_112": OSError("There is not enough space on the disk. (os error 112)"),
    "not_enough_disk_space": OSError("Not enough disk space. Needed: 5 GB"),
}

# Errors that do not mean the disk is full, but name a path that says "disk",
# "space" or "storage", or even "no space left".
OTHER_ERRORS = {
    "eexist_no_space_left": FileExistsError(
        errno.EEXIST, "File exists", "/no space left/model"
    ),
    "eexist": FileExistsError(errno.EEXIST, "File exists", TRAP_PATH),
    "eexist_windows": FileExistsError(errno.EEXIST, "File exists", WINDOWS_TRAP_PATH),
    "eio": OSError(errno.EIO, "Input/output error", TRAP_PATH),
    "missing_weights": OSError(
        f"Error no file named pytorch_model.bin found in directory {TRAP_PATH}."
    ),
}

DISK_FULL_IDS = list(DISK_FULL_ERRORS)
OTHER_IDS = list(OTHER_ERRORS)


def says_disk_is_full(output: str) -> bool:
    """Report whether the output blames a full disk.

    The output is wrapped to the width of the terminal, so the words of a
    message can be spread over several lines.
    """
    joined = " ".join(output.split()).lower()
    return "insufficient disk space" in joined or "disk full" in joined


# Each runner provokes the error in one of the places that report a full disk,
# and returns what that place printed.


def run_load_prompts(error: BaseException, capsys) -> str:
    """utils.load_prompts()"""
    from bruno.config import DatasetSpecification
    from bruno.utils import load_prompts

    specification = DatasetSpecification(
        dataset="org/disk-storage-space", split="train", column="text"
    )
    with patch("bruno.utils.load_dataset", side_effect=error):
        with pytest.raises(Exception):
            load_prompts(specification)
    return capsys.readouterr().out


def run_model_init(error: BaseException, capsys) -> str:
    """model.Model.__init__()"""
    from bruno.model import Model

    settings = MagicMock()
    settings.model = "org/disk-storage-space"
    settings.dtypes = [torch.float16]
    settings.device_map = "auto"

    with patch("bruno.model.AutoTokenizer.from_pretrained", return_value=MagicMock()):
        with patch(
            "bruno.model.AutoModelForCausalLM.from_pretrained", side_effect=error
        ):
            with pytest.raises(Exception):
                Model(settings)
    return capsys.readouterr().out


def run_save_circuits_to_cache(error: BaseException, capsys) -> str:
    """model.Model.save_circuits_to_cache()"""
    from bruno.model import Model

    model = MagicMock()
    model.settings.model = "org/disk-storage-space"
    with patch("builtins.open", side_effect=error):
        # Does not raise: the cache is optional.
        Model.save_circuits_to_cache(model, [], f"{TRAP_PATH}/circuits.json")
    return capsys.readouterr().out


def run_save_model_local(error: BaseException, capsys, tmp_path) -> str:
    """phases.model_saving.save_model_local()"""
    from bruno.phases import save_model_local

    model = MagicMock()
    model.model.save_pretrained.side_effect = error
    assert save_model_local(model, str(tmp_path / "model")) is False
    return capsys.readouterr().out


def run_upload_model_huggingface(error: BaseException, capsys) -> str:
    """phases.model_saving.upload_model_huggingface()"""
    from bruno.phases import upload_model_huggingface

    model = MagicMock()
    model.model.push_to_hub.side_effect = error
    settings = MagicMock()
    settings.hf_upload = "org/disk-storage-space"
    settings.hf_private = False
    settings.model = "org/disk-storage-space"

    with patch("bruno.phases.model_saving.get_token", return_value="token"):
        assert (
            upload_model_huggingface(model, settings, MagicMock(), MagicMock()) is False
        )
    return capsys.readouterr().out


def run_load_or_create_study(error: BaseException, capsys) -> str:
    """phases.optimization.create_study()"""
    from bruno.phases import create_study

    settings = MagicMock()
    settings.storage = f"sqlite:///{TRAP_PATH}/study.db"
    settings.study_name = "disk-space"
    settings.n_startup_trials = 1

    with patch("bruno.phases.optimization.optuna.create_study", side_effect=error):
        with pytest.raises(Exception):
            create_study(settings)
    return capsys.readouterr().out


def _validation_report():
    from bruno.validation import ValidationMetrics, ValidationReport

    return ValidationReport(
        model_name="org/disk-storage-space",
        baseline=ValidationMetrics(
            refusal_count=1, refusal_rate=0.5, total_bad_prompts=2, kl_divergence=0.1
        ),
    )


def run_validation_save_mkdir(error: BaseException, capsys, tmp_path) -> str:
    """validation.ValidationReport.save(), creating the directory"""
    from bruno.exceptions import ValidationFileError

    report = _validation_report()
    with patch("bruno.validation.Path.mkdir", side_effect=error):
        with pytest.raises(ValidationFileError):
            report.save(tmp_path / "workspace" / "report.json")
    return capsys.readouterr().out


def run_validation_save_write(error: BaseException, capsys, tmp_path) -> str:
    """validation.ValidationReport.save(), writing the file"""
    from bruno.exceptions import ValidationFileError

    report = _validation_report()
    with patch("bruno.validation.tempfile.mkstemp", side_effect=error):
        with pytest.raises(ValidationFileError):
            report.save(tmp_path / "report.json")
    return capsys.readouterr().out


# Runners that need no temporary directory, and those that do.
RUNNERS = {
    "load_prompts": run_load_prompts,
    "model_init": run_model_init,
    "save_circuits_to_cache": run_save_circuits_to_cache,
    "upload_model_huggingface": run_upload_model_huggingface,
    "load_or_create_study": run_load_or_create_study,
}

PATH_RUNNERS = {
    "save_model_local": run_save_model_local,
    "validation_save_mkdir": run_validation_save_mkdir,
    "validation_save_write": run_validation_save_write,
}


class TestIsDiskFull:
    """The function itself."""

    @pytest.mark.parametrize("name", DISK_FULL_IDS)
    def test_full_disk_is_recognized(self, name):
        """An error code or the usual wording means a full disk."""
        from bruno.utils import is_disk_full

        assert is_disk_full(DISK_FULL_ERRORS[name]) is True

    @pytest.mark.parametrize("name", OTHER_IDS)
    def test_other_error_is_not_a_full_disk(self, name):
        """A path can contain "disk", "space" and "storage"."""
        from bruno.utils import is_disk_full

        assert is_disk_full(OTHER_ERRORS[name]) is False

    def test_safetensors_error_is_recognized(self):
        """safetensors reports a full disk in its own error, without an errno."""
        from bruno.utils import is_disk_full

        assert (
            is_disk_full(
                SafetensorError("I/O error: No space left on device (os error 28)")
            )
            is True
        )

    @pytest.mark.parametrize(("platform", "full"), [("win32", True), ("linux", False)])
    @pytest.mark.parametrize("code", [39, 112])
    def test_code_in_text_counts_only_on_windows(
        self, monkeypatch, platform, full, code
    ):
        """On other systems, the same codes mean something else."""
        from bruno.utils import is_disk_full

        error = SafetensorError(f"Espace insuffisant (os error {code})")
        monkeypatch.setattr("sys.platform", platform)
        assert is_disk_full(error) is full


class TestEveryPlaceReportsAFullDisk:
    """Every place says that the disk is full if it is."""

    @pytest.mark.parametrize("place", list(RUNNERS))
    @pytest.mark.parametrize("name", DISK_FULL_IDS)
    def test_full_disk_is_reported(self, capsys, place, name):
        output = RUNNERS[place](DISK_FULL_ERRORS[name], capsys)
        assert says_disk_is_full(output), (
            f"{place} did not report a full disk: {output}"
        )

    @pytest.mark.parametrize("place", list(PATH_RUNNERS))
    @pytest.mark.parametrize("name", DISK_FULL_IDS)
    def test_full_disk_is_reported_with_path(self, capsys, tmp_path, place, name):
        output = PATH_RUNNERS[place](DISK_FULL_ERRORS[name], capsys, tmp_path)
        assert says_disk_is_full(output), (
            f"{place} did not report a full disk: {output}"
        )

    def test_safetensors_error_is_reported(self, capsys, tmp_path):
        """The weights are written by safetensors, which has an error of its own."""
        output = run_save_model_local(
            SafetensorError("I/O error: No space left on device (os error 28)"),
            capsys,
            tmp_path,
        )
        assert says_disk_is_full(output)

    def test_safetensors_error_during_upload_is_reported(self, capsys):
        """The weights are written to a temporary folder before the upload."""
        output = run_upload_model_huggingface(
            SafetensorError("I/O error: No space left on device (os error 28)"), capsys
        )
        assert says_disk_is_full(output)


class TestNoPlaceBlamesTheDiskWrongly:
    """No place says that the disk is full for another error."""

    @pytest.mark.parametrize("place", list(RUNNERS))
    @pytest.mark.parametrize("name", OTHER_IDS)
    def test_other_error_is_not_reported_as_full_disk(self, capsys, place, name):
        output = RUNNERS[place](OTHER_ERRORS[name], capsys)
        assert not says_disk_is_full(output), (
            f"{place} blamed the disk for {name}: {output}"
        )

    @pytest.mark.parametrize("place", list(PATH_RUNNERS))
    @pytest.mark.parametrize("name", OTHER_IDS)
    def test_other_error_is_not_reported_with_path(self, capsys, tmp_path, place, name):
        output = PATH_RUNNERS[place](OTHER_ERRORS[name], capsys, tmp_path)
        assert not says_disk_is_full(output), (
            f"{place} blamed the disk for {name}: {output}"
        )


def generation_error(cause: BaseException | None) -> DatasetGenerationError:
    """Build the error that datasets raises while it writes its cache."""
    error = DatasetGenerationError("An error occurred while generating the dataset")
    error.__cause__ = cause
    return error


def real_tokenizer() -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"a": 0}, unk_token="a"))
    )


def failing_tokenizer(error: BaseException) -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.save_pretrained.side_effect = error
    tokenizer.push_to_hub.side_effect = error
    return tokenizer


def fail_to_save_tokenizer(tokenizer, capsys, path) -> str:
    """Return the output of save_model_local()."""
    from bruno.phases import save_model_local

    model = MagicMock()
    model.tokenizer = tokenizer
    assert save_model_local(model, str(path)) is False
    return capsys.readouterr().out


def fail_to_upload_tokenizer(error: BaseException, capsys) -> str:
    """Return the output of upload_model_huggingface()."""
    from bruno.phases import upload_model_huggingface

    model = MagicMock()
    model.tokenizer = failing_tokenizer(error)
    settings = MagicMock()
    settings.hf_upload = "org/model"
    settings.hf_private = False
    with patch("bruno.phases.model_saving.get_token", return_value="token"):
        assert (
            upload_model_huggingface(model, settings, MagicMock(), MagicMock()) is False
        )
    return capsys.readouterr().out


class TestCacheOfDatasets:
    """While datasets writes its cache, it wraps the error of the file system."""

    @pytest.mark.parametrize("name", DISK_FULL_IDS)
    def test_full_disk(self, capsys, name):
        output = run_load_prompts(generation_error(DISK_FULL_ERRORS[name]), capsys)
        assert says_disk_is_full(output)

    @pytest.mark.parametrize("name", OTHER_IDS)
    def test_other_error(self, capsys, name):
        output = run_load_prompts(generation_error(OTHER_ERRORS[name]), capsys)
        assert not says_disk_is_full(output)

    def test_no_cause(self, capsys):
        output = run_load_prompts(generation_error(None), capsys)
        assert not says_disk_is_full(output)

    def test_message(self):
        from bruno.config import DatasetSpecification
        from bruno.exceptions import DatasetError
        from bruno.utils import load_prompts

        error = generation_error(OSError(errno.ENOSPC, "No space left on device"))
        with (
            patch("bruno.utils.load_dataset", side_effect=error),
            pytest.raises(DatasetError) as raised,
        ):
            load_prompts(
                DatasetSpecification(
                    dataset="org/prompts", split="train", column="text"
                )
            )
        assert str(raised.value) == (
            "Insufficient disk space to download dataset 'org/prompts'. "
            "Free up space or use smaller split."
        )


class TestSavingTheTokenizer:
    """For an error of the file system, tokenizers raises a plain Exception."""

    @pytest.mark.skipif(not Path("/dev/full").exists(), reason="Requires /dev/full")
    def test_real_full_disk(self, capsys, tmp_path):
        (tmp_path / "tokenizer.json").symlink_to("/dev/full")
        output = fail_to_save_tokenizer(real_tokenizer(), capsys, tmp_path)
        assert says_disk_is_full(output)

    def test_real_other_error(self, capsys, tmp_path):
        """A folder is where the file should be."""
        (tmp_path / "tokenizer.json").mkdir()
        output = fail_to_save_tokenizer(real_tokenizer(), capsys, tmp_path)
        assert "Failed to save model" in output
        assert not says_disk_is_full(output)

    def test_full_disk(self, capsys, tmp_path):
        error = Exception("No space left on device (os error 28)")
        output = fail_to_save_tokenizer(failing_tokenizer(error), capsys, tmp_path)
        assert says_disk_is_full(output)

    def test_unexpected_error(self, capsys, tmp_path):
        """Only a plain Exception comes from tokenizers."""
        error = RuntimeError("No space left on device")
        with pytest.raises(RuntimeError) as raised:
            fail_to_save_tokenizer(failing_tokenizer(error), capsys, tmp_path)
        assert raised.value is error


class TestUploadingTheTokenizer:
    """The tokenizer is written to a temporary folder before the upload."""

    def test_full_disk(self, capsys):
        error = Exception("No space left on device (os error 28)")
        output = fail_to_upload_tokenizer(error, capsys)
        assert says_disk_is_full(output)
        assert "Failed to upload" not in output

    @pytest.mark.parametrize(
        "error",
        [Exception("Connection reset"), RuntimeError("No space left on device")],
        ids=["network", "unexpected"],
    )
    def test_other_error(self, capsys, error):
        output = fail_to_upload_tokenizer(error, capsys)
        assert "Failed to upload to HuggingFace" in output
        assert not says_disk_is_full(output)
