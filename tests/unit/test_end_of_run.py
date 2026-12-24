"""Tests for what happens after the trials: summary and upload."""

from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch

import bruno.main
from bruno.config import Settings
from bruno.exceptions import BatchSizeError
from bruno.phases import DirectionExtractionResult
from bruno.summary import AbliterationSummary
from bruno.utils import get_readme_intro
from bruno.validation import ValidationMetrics, ValidationReport

OTHER_TRIAL = {
    "index": 2,
    "refusals": 1,
    "kl_divergence": 0.0,
    "direction_index": None,
    "parameters": {},
}


@pytest.fixture
def run_to_end(run_trial, monkeypatch):
    """Call run() and return the model and the trial.

    menu has the answers after the choice of the trial. If other_trial is set, the
    menu selects a trial that is not the best one.
    """
    monkeypatch.setattr("sys.argv", ["bruno"])

    def run_to_end(menu=(), other_trial=False, trials=None, **settings):
        settings = Settings(
            model="org/tiny",
            use_activation_calibration=False,
            use_concept_cones=False,
            use_caa=False,
            iterative_rounds=1,
            **{"enable_validation": False, **settings},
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
        selected = trial
        if other_trial:
            selected = MagicMock(user_attrs=OTHER_TRIAL)
        menu = [selected, *menu, None] if menu else ()
        run_trial(settings, model, result, trial, menu=menu, **(trials or {}))
        return model, trial

    return run_to_end


@pytest.fixture
def upload_from_menu(run_to_end, capsys):
    """Upload a model from the menu and return the model and the model card."""

    def upload_from_menu(**kwargs):
        card = MagicMock(text="original card")
        with (
            patch("bruno.main.get_token", return_value="token"),
            patch("bruno.main.huggingface_hub.whoami", return_value={"name": "user"}),
            patch("bruno.main.questionary.text") as text,
            patch("bruno.main.ModelCard.load", return_value=card),
        ):
            text.return_value.ask.return_value = "user/repo"
            model, _ = run_to_end(
                menu=["Upload the model to Hugging Face", "Private", None], **kwargs
            )
        assert "Error" not in capsys.readouterr().out
        return model, card

    return upload_from_menu


def make_trials(scores):
    """Each score is a KL divergence and a number of refusals."""
    return [
        MagicMock(
            user_attrs={**OTHER_TRIAL, "kl_divergence": kl, "refusals": refusals},
            params={},
        )
        for kl, refusals in scores
    ]


def make_report(baseline_refusals=8):
    def metrics(refusals, kl, mmlu):
        return ValidationMetrics(
            refusal_count=refusals,
            refusal_rate=refusals / 10,
            total_bad_prompts=10,
            kl_divergence=kl,
            mmlu_scores={"law": mmlu},
            mmlu_average=mmlu,
        )

    report = ValidationReport(
        model_name="org/tiny",
        baseline=metrics(baseline_refusals, 0.0, 0.62),
        post_abliteration=metrics(0, 0.5, 0.6),
    )
    report.compute_improvements()
    return report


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


def test_menu_uploads_model_and_card_without_validation(upload_from_menu):
    model, card = upload_from_menu()
    model.model.push_to_hub.assert_called_once_with(
        "user/repo", private=True, token="token"
    )
    card.push_to_hub.assert_called_once_with("user/repo", token="token")
    assert card.text.endswith("original card")
    assert "## Benchmarks" not in card.text


@pytest.mark.parametrize("other_trial", [False, True])
def test_card_has_only_the_benchmarks_of_its_trial(other_trial, upload_from_menu):
    """Only the best trial is validated, but the menu offers others too."""
    with patch("bruno.main.AbliterationValidator") as validator:
        validator.return_value.get_report.return_value = make_report()
        _, card = upload_from_menu(
            other_trial=other_trial,
            enable_validation=True,
            save_validation_report=False,
        )
    card.push_to_hub.assert_called_once()
    assert ("## Benchmarks" in card.text) == (not other_trial)
    assert ("## Bruno Score" in card.text) == (not other_trial)


def test_card_shows_mmlu_in_percent():
    card = get_readme_intro(
        MagicMock(model="org/tiny", max_kl_divergence=0.3),
        MagicMock(user_attrs=OTHER_TRIAL),
        8,
        [],
        validation_report=make_report(),
    )
    assert "| **MMLU (average)** | 60.0% | 62.0% | -2.0% |" in card
    assert "| Law | 60.0% | 62.0% | -2.0% |" in card
    assert "> 88.0% capability preserved | 100.0% refusals removed" in card


@pytest.mark.parametrize(("kl", "note"), [(0.3, "good"), (0.5, "moderate")])
def test_card_follows_the_kl_limit(kl, note):
    trial = make_trials([(kl, 0)])[0]
    settings = MagicMock(model="org/tiny", max_kl_divergence=0.3)
    assert f"{kl:.2f} *({note})*" in get_readme_intro(settings, trial, 8, [])


def test_card_has_no_score_if_the_model_never_refused():
    card = get_readme_intro(
        MagicMock(model="org/tiny", max_kl_divergence=0.3),
        MagicMock(user_attrs=OTHER_TRIAL),
        0,
        [],
        validation_report=make_report(baseline_refusals=0),
    )
    assert "Bruno Score" not in card
    assert "## Benchmarks" in card


@pytest.mark.parametrize(
    "initial, best, expected",
    [
        (0, 0, "Refusals: 0/0 (the original model did not refuse any prompt)"),
        (0, 2, "Refusals: 2/0 (the original model did not refuse any prompt)"),
        (8, 2, "Refusals: 2/8 (75.0% reduction)"),
        (0, 0, "Check that bad_evaluation_prompts has harmful prompts"),
        (8, 2, "Low refusal reduction"),
        (8, 2, "Refusals of a trial above the limit: 1"),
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
        fewest_refusals=min(best, 1),
        initial_refusals=initial,
        best_parameters={},
    ).print_report()
    assert expected in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(("n_errors", "batch_size"), [(1, 4), (2, 2), (3, 2)])
def test_run_goes_on_after_out_of_memory(run_to_end, n_errors, batch_size):
    """The batch size is halved, and the third error ends the run."""
    sizes = []

    def on_score():
        sizes.append(bruno.main.Settings().batch_size)
        if len(sizes) <= n_errors:
            raise torch.cuda.OutOfMemoryError

    expected = pytest.raises(BatchSizeError) if n_errors == 3 else nullcontext()
    with expected:
        run_to_end(trials={"n_trials": 4, "on_score": on_score}, batch_size=8)
    assert len(sizes) == (3 if n_errors == 3 else 4)
    assert sizes[-1] == batch_size


@pytest.mark.parametrize(
    ("storage", "expected"),
    [("sqlite:///x.db", "Run the same command again"), ("", "The trials are lost")],
)
def test_message_after_repeated_out_of_memory(run_to_end, capsys, storage, expected):
    """The message says how to continue, or that the trials are lost."""
    on_score = MagicMock(side_effect=torch.cuda.OutOfMemoryError)
    with pytest.raises(BatchSizeError):
        run_to_end(trials={"n_trials": 4, "on_score": on_score}, storage=storage)
    assert expected in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("scores", "limit", "picked"),
    [
        ([(0.9, 0), (0.3, 4), (0.1, 9)], 0.3, (0.3, 4)),
        ([(0.2, 4), (0.1, 4)], 0.3, (0.1, 4)),
        ([(0.9, 0), (0.5, 4)], 0.3, (0.5, 4)),
        ([(0.302, 4)], 0.3, (0.302, 4)),
        ([(0.1, 9), (0.9, 0)], float("inf"), (0.9, 0)),
    ],
)
def test_auto_select_respects_the_kl_limit(run_to_end, capsys, scores, limit, picked):
    """Each score is a KL divergence and a number of refusals."""
    run_to_end(
        trials={"best_trials": make_trials(scores)},
        auto_select=True,
        max_kl_divergence=limit,
    )
    output = " ".join(capsys.readouterr().out.split())
    assert f"Refusals: {picked[1]}, KL divergence: {picked[0]:.2f})" in output
    warning = f"The lowest is {picked[0]:.4f}. The model may be damaged."
    assert (warning in output) == (picked[0] > limit)


def test_menu_lists_trials_within_the_kl_limit_first(run_to_end):
    scores = [(0.9, 0), (0.1, 9), (0.5, 2), (0.3, 4)]
    with patch("bruno.main.Choice") as choice:
        run_to_end(menu=[None], trials={"best_trials": make_trials(scores)})
    titles = [call.kwargs["title"] for call in choice.call_args_list[:4]]
    kls = [title.split("KL divergence: ")[1] for title in titles]
    assert kls == ["0.30", "0.10", "0.50", "0.90"]


def test_auto_select_without_finished_trials(run_to_end, capsys):
    run_to_end(trials={"best_trials": []}, auto_select=True)
    assert "Cannot auto-select" in capsys.readouterr().out
