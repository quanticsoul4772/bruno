# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Unit tests for main.py entry point.

The main.py run() function is complex with many side effects.
These tests focus on specific behaviors with targeted mocking.
"""

from unittest.mock import MagicMock, patch

import pytest
from datasets import Dataset
from datasets.exceptions import DatasetNotFoundError

from bruno.exceptions import (
    BatchSizeError,
    ConfigurationError,
    DatasetError,
    GateAbliterationError,
    ModelLoadError,
    MoEAbliterationError,
    ResidualExtractionError,
    WeightModificationError,
)


class TestMainEntryPoint:
    """Test main() function error handling."""

    def test_main_handles_keyboard_interrupt(self):
        """Test main() catches KeyboardInterrupt gracefully."""
        from bruno.main import main

        with patch("bruno.main.install"):
            with patch("bruno.main.run", side_effect=KeyboardInterrupt()):
                with patch("bruno.main.print") as mock_print:
                    # Should not raise
                    main()

                    # Should print shutdown message
                    mock_print.assert_called()

    def test_main_handles_keyboard_interrupt_in_context(self):
        """Test main() handles KeyboardInterrupt in __context__."""
        from bruno.main import main

        # Create an exception with KeyboardInterrupt as context
        error = RuntimeError("Masked error")
        error.__context__ = KeyboardInterrupt()

        with patch("bruno.main.install"):
            with patch("bruno.main.run", side_effect=error):
                with patch("bruno.main.print"):
                    # Should not raise because __context__ is KeyboardInterrupt
                    main()

    @pytest.mark.parametrize(
        ("error", "message"),
        [
            (WeightModificationError, "Weight Modification Error"),
            (GateAbliterationError, "Gate Abliteration Error"),
            (MoEAbliterationError, "MoE-Specific Error"),
            (ResidualExtractionError, "Residual Extraction Error"),
            (ConfigurationError, "Error: "),
            (ModelLoadError, "Error: "),
            (BatchSizeError, "Error: "),
        ],
    )
    def test_main_ends_with_an_error_status(self, error, message, capsys):
        """Test that a script can see that the run has failed."""
        from bruno.main import main

        with (
            patch("bruno.main.install"),
            patch("bruno.main.run", side_effect=error("the cause [/x]")),
            pytest.raises(SystemExit) as stopped,
        ):
            main()
        assert stopped.value.code == 1
        output = capsys.readouterr().out
        assert message in output
        assert "the cause [/x]" in output
        assert "None" not in output

    @pytest.mark.parametrize(
        ("error", "shown"),
        [
            (DatasetError("Cannot write"), True),
            (DatasetError("Cannot write: disk [/x]"), False),
            (ConfigurationError("Cannot open"), False),
        ],
    )
    def test_main_shows_the_cause_once(self, error, shown, capsys):
        """The cause is only shown if the message can't have it already."""
        from bruno.main import main

        error.__cause__ = OSError("disk [/x]")
        with (
            patch("bruno.main.install"),
            patch("bruno.main.run", side_effect=error),
            pytest.raises(SystemExit) as stopped,
        ):
            main()
        assert stopped.value.code == 1
        output = capsys.readouterr().out
        assert f"Error: {error}" in output
        assert ("OSError: disk [/x]" in output) is shown

    def test_main_shows_the_causes_of_the_cause(self, capsys):
        """The real cause can be behind another one, and causes can form a circle."""
        from bruno.main import main

        error = ModelLoadError("Cannot load: no file")
        error.__cause__ = OSError("no file")
        error.__cause__.__context__ = ConnectionError("403 [/x]")
        error.__cause__.__context__.__cause__ = error
        with (
            patch("bruno.main.install"),
            patch("bruno.main.run", side_effect=error),
            pytest.raises(SystemExit),
        ):
            main()
        output = capsys.readouterr().out
        assert "ConnectionError: 403 [/x]" in output
        assert output.count("no file") == 1

    def test_main_prints_the_summary_as_it_is(self, capsys):
        """The summary contains texts of errors, which are not markup."""
        from bruno.main import main

        with (
            patch("bruno.main.install"),
            patch("bruno.main.run"),
            patch("bruno.main.error_tracker") as tracker,
        ):
            tracker.count.return_value = 1
            tracker.get_summary.return_value = "disk [/x]"
            main()
        assert "disk [/x]" in capsys.readouterr().out

    def test_main_shuts_down_if_an_own_error_masks_the_interrupt(self, capsys):
        """An own error doesn't hide that the user stopped the run."""
        from bruno.main import main

        error = ModelLoadError("Masked error")
        error.__cause__ = OSError("stop")
        error.__cause__.__context__ = KeyboardInterrupt()
        with patch("bruno.main.install"), patch("bruno.main.run", side_effect=error):
            main()
        output = capsys.readouterr().out
        assert "Shutting down..." in output
        assert "Masked error" not in output

    def test_main_reraises_other_exceptions(self):
        """Test main() re-raises non-KeyboardInterrupt exceptions."""
        from bruno.main import main

        with patch("bruno.main.install"):
            with patch("bruno.main.run", side_effect=ValueError("Test error")):
                with pytest.raises(ValueError, match="Test error"):
                    main()


def load(name: str, config: str | None = None, split: str = "train") -> list[str]:
    """Load the column "text" of a data set."""
    from bruno.config import DatasetSpecification
    from bruno.utils import load_prompts

    return load_prompts(
        DatasetSpecification(dataset=name, config=config, split=split, column="text")
    )


class TestLoadingErrors:
    """Test that errors of other libraries about loading become bruno's own."""

    @pytest.mark.parametrize("kind", [OSError, ValueError, ImportError])
    def test_tokenizer(self, kind):
        """Transformers raises many kinds of errors."""
        from bruno.config import Settings
        from bruno.model import Model

        with (
            patch(
                "bruno.model.AutoTokenizer.from_pretrained", side_effect=kind("stop")
            ),
            pytest.raises(ModelLoadError, match=f"'org/none': {kind.__name__}: stop"),
        ):
            Model(Settings(model="org/none"))

    def test_other_model(self):
        """The model of --evaluate-model is only loaded at the end."""
        from bruno.model import Model

        model = MagicMock()
        model.reload_model.side_effect = OSError("stop")
        with pytest.raises(ModelLoadError, match="'org/none': OSError: stop"):
            Model.switch_model(model, "org/none")

    @pytest.mark.parametrize("kind", [ConnectionError, RuntimeError])
    @pytest.mark.parametrize(
        ("name", "config", "split"),
        [("org/none", None, "train"), ("allenai/c4", "en", "train[:5]")],
    )
    def test_dataset(self, name, config, split, kind):
        """Datasets raises Python's own ConnectionError, not that of requests."""
        with (
            patch("bruno.utils.load_dataset", side_effect=kind("stop")),
            pytest.raises(DatasetError, match=f"'{name}': {kind.__name__}: stop"),
        ):
            load(name, config=config, split=split)

    def test_interrupt_while_loading_a_dataset(self):
        """Ctrl+C is not an error of the data set."""
        with (
            patch("bruno.utils.load_dataset", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            load("org/none")

    def test_folder_without_a_dataset(self, tmp_path):
        with pytest.raises(DatasetError, match="FileNotFoundError: "):
            load(str(tmp_path))

    def test_dataset_is_not_found(self, capsys):
        """The data set is missing, not its config."""
        with (
            patch("bruno.utils.load_dataset", side_effect=DatasetNotFoundError("stop")),
            pytest.raises(DatasetError, match="^Dataset 'org/none' not found"),
        ):
            load("org/none")
        assert "Dataset Not Found: org/none" in capsys.readouterr().out

    def test_column_is_not_found(self):
        dataset = Dataset.from_dict({"prompt": ["a"]})
        with (
            patch("bruno.utils.load_dataset", return_value=dataset),
            pytest.raises(DatasetError, match=r"Available columns: \['prompt'\]"),
        ):
            load("org/none")

    def test_split_with_square_brackets(self, capsys):
        """A split can look like markup."""
        with (
            patch("bruno.utils.load_dataset", side_effect=ValueError("split")),
            pytest.raises(DatasetError),
        ):
            load("org/none", split="train[/2]")
        assert "Invalid Split Format: train[/2]" in capsys.readouterr().out


def test_print_keeps_colons(capsys):
    """Rich would turn :x: into an emoji."""
    from bruno.utils import print

    print("a:x:b")
    assert "a:x:b" in capsys.readouterr().out


class TestRunValidationErrors:
    """Test run() validation error handling."""

    def test_run_handles_validation_error(self):
        """Test run() handles pydantic ValidationError gracefully."""
        from pydantic import ValidationError

        from bruno.main import run

        # Create a real ValidationError by trying to create invalid Settings
        validation_error = None
        try:
            from bruno.config import Settings

            Settings(model=None)  # This should raise ValidationError
        except ValidationError as e:
            validation_error = e

        if validation_error is None:
            pytest.skip("Could not generate ValidationError")

        # Mock Settings to raise the real ValidationError
        with patch("bruno.main.Settings", side_effect=validation_error):
            with patch("bruno.main.print") as mock_print:
                with patch("bruno.main.os.environ", {}):
                    # Should end early with an error status
                    with pytest.raises(SystemExit) as stopped:
                        run()
                    assert stopped.value.code == 1

                    # Should have printed error messages
                    assert mock_print.call_count >= 1


class TestRunGPUDetection:
    """Test GPU detection in run()."""

    def test_run_detects_cuda_gpu(self):
        """Test run() prints CUDA GPU type."""
        from bruno.main import run

        with (
            patch("bruno.main.Settings") as mock_settings,
            patch("bruno.main.torch.cuda.is_available", return_value=True),
            patch("bruno.main.torch.cuda.get_device_name", return_value="NVIDIA A100"),
            patch("bruno.main.print") as mock_print,
            patch("bruno.main.Model") as mock_model_class,
        ):
            # Setup minimal settings
            settings = MagicMock()
            settings.evaluate_model = "test-model"  # Exit early via evaluate path
            mock_settings.return_value = settings

            mock_model = MagicMock()
            # Mock is_gqa_model to return proper tuple for early GQA detection
            mock_model.is_gqa_model.return_value = (False, 32, 32)
            mock_model_class.return_value = mock_model

            with patch("bruno.main.load_datasets") as mock_load_datasets:
                mock_datasets = MagicMock()
                mock_datasets.good_prompts = ["prompt"]
                mock_datasets.bad_prompts = ["bad prompt"]
                mock_load_datasets.return_value = mock_datasets
                with patch("bruno.main.Evaluator"):
                    run()

            # Check GPU type was printed
            print_calls = [str(call) for call in mock_print.call_args_list]
            assert any("NVIDIA A100" in str(call) for call in print_calls)

    def test_run_detects_no_gpu(self):
        """Test run() warns when no GPU detected."""
        from bruno.main import run

        with (
            patch("bruno.main.Settings") as mock_settings,
            patch("bruno.main.torch.cuda.is_available", return_value=False),
            patch("bruno.main.is_xpu_available", return_value=False),
            patch("bruno.main.is_mlu_available", return_value=False),
            patch("bruno.main.is_sdaa_available", return_value=False),
            patch("bruno.main.is_musa_available", return_value=False),
            patch("bruno.main.is_npu_available", return_value=False),
            patch("bruno.main.torch.backends.mps.is_available", return_value=False),
            patch("bruno.main.print") as mock_print,
            patch("bruno.main.Model") as mock_model_class,
        ):
            settings = MagicMock()
            settings.evaluate_model = "test-model"
            mock_settings.return_value = settings

            mock_model = MagicMock()
            # Mock is_gqa_model to return proper tuple for early GQA detection
            mock_model.is_gqa_model.return_value = (False, 32, 32)
            mock_model_class.return_value = mock_model

            with patch("bruno.main.load_datasets") as mock_load_datasets:
                mock_datasets = MagicMock()
                mock_datasets.good_prompts = ["prompt"]
                mock_datasets.bad_prompts = ["bad prompt"]
                mock_load_datasets.return_value = mock_datasets
                with patch("bruno.main.Evaluator"):
                    run()

            # Check warning was printed
            print_calls = [str(call) for call in mock_print.call_args_list]
            assert any("No GPU" in str(call) for call in print_calls)


class TestRunBatchSizeDetermination:
    """Test automatic batch size determination."""

    def test_run_determines_optimal_batch_size(self):
        """Test batch size auto-determination."""
        from bruno.main import run

        with (
            patch("bruno.main.Settings") as mock_settings,
            patch("bruno.main.torch.cuda.is_available", return_value=True),
            patch("bruno.main.torch.cuda.get_device_name", return_value="NVIDIA A100"),
            patch("bruno.main.torch.set_grad_enabled"),
            patch("bruno.main.torch._dynamo.config"),
            patch("bruno.main.transformers.logging"),
            patch("bruno.main.optuna.logging"),
            patch("bruno.main.warnings"),
            patch("bruno.main.print"),
            patch("bruno.main.Model") as mock_model_class,
            patch("bruno.main.load_datasets") as mock_load_datasets,
            patch("bruno.main.Evaluator"),
            patch("bruno.main.time.perf_counter") as mock_time,
        ):
            settings = MagicMock()
            settings.batch_size = 0  # Trigger auto-determination
            settings.max_batch_size = 8
            settings.evaluate_model = "test-model"  # Exit early
            mock_settings.return_value = settings

            mock_model = MagicMock()
            mock_model.get_responses.return_value = ["response"] * 8
            mock_model.tokenizer.encode.return_value = list(range(50))
            # Mock is_gqa_model to return proper tuple for early GQA detection
            mock_model.is_gqa_model.return_value = (False, 32, 32)
            mock_model_class.return_value = mock_model

            mock_datasets = MagicMock()
            mock_datasets.good_prompts = ["prompt1", "prompt2"] * 10
            mock_datasets.bad_prompts = ["bad1", "bad2"] * 10
            mock_load_datasets.return_value = mock_datasets

            # Simulate timing: 0.1s per batch
            mock_time.side_effect = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

            run()

            # Should have determined a batch size
            assert settings.batch_size > 0


class TestCommandLineArguments:
    """Test command line argument handling."""

    @pytest.mark.parametrize("command", [[], ["abliterate"], ["show-config"]])
    @pytest.mark.parametrize(
        "args",
        [
            ["org/tiny", "--n-trials", "5"],
            ["--n-trials", "5", "org/tiny"],
            ["org/tiny", "--n-trials=5"],
            ["--n-trials=5", "org/tiny"],
            ["--model=org/tiny", "--n-trials", "5"],
            ["--model", "org/tiny", "--n-trials=5"],
        ],
    )
    def test_model_and_options_in_any_order(self, monkeypatch, command, args):
        """A run and show-config read the same settings."""
        from bruno.cli import cli

        monkeypatch.setattr("sys.argv", ["bruno", *command, *args])
        with (
            patch(
                "bruno.main.log_effective_settings", side_effect=KeyboardInterrupt
            ) as run,
            patch("bruno.config_verify.print_config_summary") as show,
        ):
            cli(standalone_mode=False)
        settings = (run.call_args or show.call_args).args[0]
        assert (settings.model, settings.n_trials) == ("org/tiny", 5)

    @pytest.mark.parametrize("command", [[], ["show-config"]])
    @pytest.mark.parametrize(
        ("args", "leftover"),
        [
            (["--model=org/tiny", "--system-prompt", "be", "brief"], "brief"),
            (["--model", "org/tiny", "org/other"], "org/other"),
            (["org/other", "--model", "org/tiny"], "org/other"),
            (["--n-trials=5", "org/tiny", "--auto-select", "true"], "org/tiny"),
        ],
    )
    def test_leftover_word_is_named(self, monkeypatch, capsys, command, args, leftover):
        """A word that belongs to no option stops the command."""
        from bruno.cli import cli

        monkeypatch.setattr("sys.argv", ["bruno", *command, *args])
        with pytest.raises(SystemExit):
            cli(standalone_mode=False)
        assert f"unrecognized arguments: {leftover}" in capsys.readouterr().err

    @pytest.mark.parametrize("command", [[], ["show-config"]])
    @pytest.mark.parametrize("args", [[""], ["--model", ""], ["--n-trials=5", ""]])
    def test_empty_model_is_refused(self, monkeypatch, capsys, command, args):
        """The model can be empty if a script passes an empty variable."""
        from bruno.cli import cli

        monkeypatch.setattr("sys.argv", ["bruno", *command, *args])
        with patch("bruno.main.log_effective_settings", side_effect=KeyboardInterrupt):
            with pytest.raises(SystemExit) as error:
                cli(standalone_mode=False)
        assert error.value.code == 1
        assert "model: String should have at least 1 character" in (
            capsys.readouterr().out
        )

    @pytest.mark.parametrize("command", [[], ["show-config"]])
    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (
                ["--mpoa-min-scale=2", "--mpoa-max-scale=1"],
                "errors: Value error, mpoa_max_scale (1.0) must be >= "
                "mpoa_min_scale (2.0)",
            ),
            (
                ["--ensemble-weight-probe=0.5", "--ensemble-weight-pca=0.25"],
                "errors: Value error, ensemble_weight_probe (0.5) + "
                "ensemble_weight_pca (0.25) = 0.75",
            ),
            (
                [
                    "--layer-range-profiles",
                    '[{"range_start": 0.5, "range_end": 0.25, "weight_multiplier": 1}]',
                ],
                "errors: Value error, layer_range_profiles[0].range_start (0.5) "
                "must be less",
            ),
            (
                ["--n-trials=0"],
                "errors: n_trials: Value error, n_trials must be greater than 0",
            ),
            (
                ["--batch-size=-1", "--n-trials=0"],
                "(0 = auto-detect) n_trials: Value error, "
                "n_trials must be greater than 0",
            ),
        ],
    )
    def test_clashing_settings_are_named(
        self, monkeypatch, capsys, command, args, message
    ):
        """A check over several settings has no name, so only its message is shown."""
        from bruno.cli import cli

        monkeypatch.setattr("sys.argv", ["bruno", *command, "--model=org/tiny", *args])
        with patch("bruno.main.log_effective_settings", side_effect=KeyboardInterrupt):
            with pytest.raises(SystemExit) as error:
                cli(standalone_mode=False)
        assert error.value.code == 1
        assert message in " ".join(capsys.readouterr().out.split())
