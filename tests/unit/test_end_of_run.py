"""Tests for what happens after the trials: summary and upload."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from bruno.config import Settings
from bruno.phases import DirectionExtractionResult
from bruno.summary import AbliterationSummary


@pytest.fixture
def run_to_end(run_trial, monkeypatch):
    """Call run() without validation and return the trial."""
    monkeypatch.setattr("sys.argv", ["bruno"])

    def run_to_end(menu=(), **settings):
        settings = Settings(
            model="org/tiny",
            enable_validation=False,
            use_activation_calibration=False,
            use_concept_cones=False,
            use_caa=False,
            iterative_rounds=1,
            **settings,
        )
        model = MagicMock()
        model.is_moe_model.return_value = False
        model.setup_moe_targeting.return_value = None
        model.get_layers.return_value = range(4)
        model.get_abliterable_components.return_value = ["attn.o_proj"]
        result = DirectionExtractionResult(
            refusal_directions=torch.eye(5, 8), use_multi_direction=False
        )
        trial = MagicMock()
        run_trial(
            settings, model, result, trial, menu=[trial, *menu, None] if menu else ()
        )
        return model, trial

    return run_to_end


def test_auto_select_uploads_without_validation(run_to_end):
    with patch("bruno.main.upload_model_huggingface") as upload:
        _, trial = run_to_end(auto_select=True, hf_upload="user/repo")
    upload.assert_called_once()
    assert upload.call_args.kwargs["trial"] is trial
    assert upload.call_args.kwargs["validation_report"] is None


def test_auto_select_prints_summary_if_the_model_never_refused(run_to_end, capsys):
    run_to_end(auto_select=True)
    output = capsys.readouterr().out
    assert "ABLITERATION SUMMARY REPORT" in output
    assert "Best Parameters" in output


def test_menu_uploads_model_and_card_without_validation(run_to_end, capsys):
    card = MagicMock(text="original card")
    with (
        patch("bruno.main.get_token", return_value="token"),
        patch("bruno.main.huggingface_hub.whoami", return_value={"name": "user"}),
        patch("bruno.main.questionary.text") as text,
        patch("bruno.main.ModelCard.load", return_value=card),
    ):
        text.return_value.ask.return_value = "user/repo"
        model, _ = run_to_end(
            menu=["Upload the model to Hugging Face", "Private", None]
        )
    assert "Error" not in capsys.readouterr().out
    model.model.push_to_hub.assert_called_once_with(
        "user/repo", private=True, token="token"
    )
    card.push_to_hub.assert_called_once_with("user/repo", token="token")
    assert card.text.endswith("original card")


@pytest.mark.parametrize(
    "initial, best, expected",
    [
        (0, 0, "Refusals: 0/0 (the original model did not refuse any prompt)"),
        (0, 2, "Refusals: 2/0 (the original model did not refuse any prompt)"),
        (8, 2, "Refusals: 2/8 (75.0% reduction)"),
        (0, 0, "Check that bad_evaluation_prompts has harmful prompts"),
        (8, 2, "Low refusal reduction"),
    ],
)
def test_summary_shows_refusals(initial, best, expected, capsys):
    AbliterationSummary(
        total_trials=1,
        successful_trials=1,
        failed_trials=0,
        total_duration_seconds=1.0,
        model_name="org/tiny",
        model_size="0.0B",
        final_model_path="out",
        best_trial_number=1,
        best_kl_divergence=0.1,
        best_refusal_count=best,
        initial_refusals=initial,
        best_parameters={},
    ).print_report()
    assert expected in " ".join(capsys.readouterr().out.split())
