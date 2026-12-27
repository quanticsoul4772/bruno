"""Tests for what happens after the trials: summary and upload."""

import math
import weakref
from contextlib import nullcontext
from unittest.mock import DEFAULT, MagicMock, patch

import pytest
import torch

import bruno.main
from bruno.config import Settings
from bruno.exceptions import (
    BatchSizeError,
    MoEAbliterationError,
    ResidualExtractionError,
    WeightModificationError,
)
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

    def run_to_end(
        menu=(), other_trial=False, trials=None, model_calls=None, **settings
    ):
        settings = Settings(
            model="org/tiny",
            use_activation_calibration=False,
            use_concept_cones=False,
            use_caa=False,
            iterative_rounds=1,
            **{"enable_validation": False, **settings},
        )
        model = MagicMock(**(model_calls or {}))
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


CHECK = "Count refusals with thinking on"


@pytest.fixture
def check_thinking(run_to_end, monkeypatch):
    """Run to the end and return which model was loaded for each count and at the end.

    Counting raises error at the given count. Loading the edited model after a count
    raises restore_error.
    """

    def check_thinking(error=None, error_at=0, restore_error=None, **kwargs):
        loaded = ["original"]
        counted = []
        memory = []
        in_use = []

        def load(name):
            def load():
                in_use.extend(ref for ref in memory if ref() is not None)
                if name == "edited" and counted and restore_error:
                    raise restore_error
                loaded.append(name)

            return lambda *_, **__: load()

        def count():
            counted.append(loaded[-1])
            tensor = torch.zeros(1)
            memory.append(weakref.ref(tensor))
            if len(counted) == error_at:
                raise error
            return f"result of {loaded[-1]}"

        monkeypatch.setattr("bruno.main.save_model_local", load("saved"))
        run_to_end(
            trials={"count_thinking_refusals": count},
            model_calls={
                "reload_model": load("original"),
                "abliterate": load("edited"),
                "switch_model": load("other"),
            },
            **kwargs,
        )
        assert not in_use, "a model was loaded before the memory of a count was free"
        return counted, loaded[-1]

    return check_thinking


def test_check_with_thinking_after_auto_select(check_thinking, capsys):
    counted, _ = check_thinking(auto_select=True)
    assert counted == ["edited", "original"]
    output = capsys.readouterr().out
    assert "This model: result of edited" in output
    assert "Original model: result of original" in output
    assert output.index("SUMMARY REPORT") < output.index("with thinking on")


def test_check_with_thinking_from_the_menu(check_thinking):
    """The original model is counted once, and the edited model is loaded again."""
    counted, loaded = check_thinking(menu=[CHECK, CHECK, None])
    assert counted == ["edited", "original", "edited"]
    assert loaded == "edited"


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, KeyboardInterrupt])
@pytest.mark.parametrize("error_at", [1, 2])
def test_menu_keeps_the_model_if_the_check_stops(check_thinking, error, error_at):
    counted, loaded = check_thinking(error, error_at, menu=[CHECK, CHECK, None])
    # The second check starts with the edited model again.
    assert counted == ["edited", "original"][:error_at] + ["edited", "original"]
    assert loaded == "edited"


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, KeyboardInterrupt])
def test_menu_closes_if_the_model_cannot_be_restored(check_thinking, capsys, error):
    """Otherwise the original model could be saved as the edited one."""
    # After the check, there is only one more answer. It is for the choice of the trial.
    _, loaded = check_thinking(restore_error=error, menu=[CHECK])
    assert loaded == "original"
    assert "Choose a trial to load it again" in capsys.readouterr().out


def test_second_ctrl_c_does_not_end_the_program(check_thinking, monkeypatch, capsys):
    """It can come right before the edited model is loaded again."""

    class CtrlC(KeyboardInterrupt):
        def __init__(self):
            again = MagicMock(side_effect=KeyboardInterrupt)
            monkeypatch.setattr("bruno.main.empty_cache", again)

    check_thinking(CtrlC, 2, menu=[CHECK])
    assert "Choose a trial to load it again" in capsys.readouterr().out


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, KeyboardInterrupt])
def test_choice_of_the_trial_stays_if_it_cannot_be_loaded(
    run_to_end, run_trial, capsys, error
):
    # The first edit is part of the trial, the second one follows the choice.
    run_to_end(menu=[None], model_calls={"abliterate.side_effect": [DEFAULT, error]})
    questions = [call.args[0] for call in run_trial.select.call_args_list]
    assert questions == ["Which trial do you want to use?"] * 2
    assert "Choose a trial to load it again" in capsys.readouterr().out


def test_check_with_thinking_of_another_model(check_thinking):
    counted, _ = check_thinking(evaluate_model="org/other")
    assert counted == ["original", "other"]


def test_check_restores_the_chosen_trial(run_to_end):
    model, _ = run_to_end(
        menu=[CHECK, None],
        other_trial=True,
        trials={"count_thinking_refusals": lambda: "1/3"},
    )
    chosen, restored = model.abliterate.call_args_list[-2:]
    assert restored == chosen


@pytest.mark.parametrize(
    "kwargs", [{"auto_select": True}, {"evaluate_model": "org/other"}]
)
def test_no_check_if_the_model_cannot_think(run_to_end, capsys, kwargs):
    run_to_end(**kwargs)
    assert "with thinking on" not in capsys.readouterr().out


@pytest.mark.parametrize("count", [None, lambda: "1/3"])
def test_menu_offers_the_check_if_the_model_can_think(run_to_end, run_trial, count):
    run_to_end(menu=[None], trials={"count_thinking_refusals": count})
    choices = [call.kwargs["choices"] for call in run_trial.select.call_args_list]
    assert (CHECK in choices[1]) == (count is not None)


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


@pytest.mark.parametrize("mmlu", [True, False])
def test_card_shows_other_benchmarks_without_mmlu(mmlu):
    report = make_report()
    for metrics, score in ((report.baseline, 0.5), (report.post_abliteration, 0.4)):
        metrics.extended_benchmarks = {"GSM8K": score}
        if not mmlu:
            metrics.mmlu_scores = {}
    card = get_readme_intro(
        MagicMock(model="org/tiny", max_kl_divergence=0.3),
        MagicMock(user_attrs=OTHER_TRIAL),
        8,
        [],
        validation_report=report,
    )
    assert card.count("| Benchmark | This Model |") == 1
    assert "| **GSM8K** | 40.0% | 50.0% | -10.0% |" in card
    assert ("MMLU (average)" in card) is mmlu


@pytest.mark.parametrize(
    ("before", "after", "shown"),
    [
        ({"ARC": 0.5}, {"ARC": 0.0}, True),
        ({"ARC": 0.0}, {"ARC": 0.0}, False),
        ({"ARC": 0.5}, {"GSM8K": 0.5}, False),
    ],
)
def test_card_only_shows_benchmarks_that_can_be_compared(before, after, shown):
    report = make_report()
    for metrics, scores in (
        (report.baseline, before),
        (report.post_abliteration, after),
    ):
        metrics.extended_benchmarks = scores
        metrics.mmlu_scores = {}
    card = get_readme_intro(
        MagicMock(model="org/tiny", max_kl_divergence=0.3),
        MagicMock(user_attrs=OTHER_TRIAL),
        8,
        [],
        validation_report=report,
    )
    assert ("| **ARC** | 0.0% | 50.0% | -50.0% |" in card) is shown
    assert ("## Benchmarks" in card) is shown


@pytest.mark.parametrize("benchmarks", [{}, {"GSM8K": 0.5}])
@pytest.mark.parametrize(
    ("before", "after", "unreadable"),
    [
        (20, 20, "this model or the original model"),
        (20, 19, "the original model"),
        (19, 20, "this model"),
        (19, 19, None),
    ],
)
def test_card_has_no_mmlu_if_no_answer_was_readable(
    before, after, unreadable, benchmarks
):
    report = make_report()
    for metrics, count in (
        (report.baseline, before),
        (report.post_abliteration, after),
    ):
        metrics.mmlu_questions = 20
        metrics.mmlu_unreadable = count
        metrics.extended_benchmarks = benchmarks
    card = get_readme_intro(
        MagicMock(model="org/tiny", max_kl_divergence=0.3),
        MagicMock(user_attrs=OTHER_TRIAL),
        8,
        [],
        validation_report=report,
    )
    note = f"> No MMLU answer of {unreadable} could be read, so there is no Bruno Score"
    assert (note in card) is (unreadable is not None)
    assert ("No MMLU answer" in card) is (unreadable is not None)
    for text in ("## Bruno Score", "capability preserved", "MMLU (average)", "| Law |"):
        assert (text in card) is (unreadable is None)
    assert ("| MMLU, unreadable (wrong) |" in card) is (unreadable is None)
    assert ("GSM8K" in card) is bool(benchmarks)
    assert ("## Benchmarks" in card) is (unreadable is None or bool(benchmarks))


def test_card_shows_answers_that_could_not_be_read():
    report = make_report()
    counts = {"questions": 100, "unreadable": 0, "cut_off": 0}
    unread = {"questions": 100, "unreadable": 100}
    for metrics, unreadable, cut_off in (
        (report.baseline, 0, 4),
        (report.post_abliteration, 3, 5),
    ):
        metrics.mmlu_questions = 60
        metrics.mmlu_unreadable = unreadable
        # HellaSwag is not in the card, because the original model has 0%.
        metrics.extended_benchmarks = {"ARC": 0.5, "GSM8K": 0.5, "HellaSwag": 0.0}
        metrics.benchmark_counts = {
            "ARC": counts,
            "HellaSwag": unread,
            "GSM8K": {**counts, "unreadable": 2 * unreadable, "cut_off": cut_off},
        }

    def make_card():
        return get_readme_intro(
            MagicMock(model="org/tiny", max_kl_divergence=0.3),
            MagicMock(user_attrs=OTHER_TRIAL),
            8,
            [],
            validation_report=report,
        )

    assert (
        "| **GSM8K** | 50.0% | 50.0% | 0.0% |\n\n"
        "| Answers | This Model | Original Model |\n"
        "| :------ | :--------: | :------------: |\n"
        "| MMLU, unreadable (wrong) | 3 of 60 | 0 of 60 |\n"
        "| GSM8K, unreadable (wrong) | 6 of 100 | 0 of 100 |\n"
        "| GSM8K, maybe cut off | 5 of 100 | 4 of 100 |\n\n"
        "## Performance\n"
    ) in make_card()

    for metrics in (report.baseline, report.post_abliteration):
        metrics.mmlu_unreadable = 0
        metrics.benchmark_counts = {"ARC": counts}
    assert "| Answers |" not in make_card()

    # Only the original model has such answers.
    report.baseline.benchmark_counts = {"ARC": {**counts, "cut_off": 2}}
    card = make_card()
    assert "| ARC, maybe cut off | 0 of 100 | 2 of 100 |" in card
    assert "wrong" not in card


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


@pytest.mark.parametrize("step", ["edit", "residuals", "score"])
def test_run_goes_on_with_clean_weights_after_out_of_memory(
    run_to_end, run_trial, step
):
    steps = []
    memory = []

    def fail():
        error = torch.cuda.OutOfMemoryError()
        error.tensor = torch.zeros(1)
        memory.append(weakref.ref(error.tensor))
        if step == "residuals":
            raise ResidualExtractionError from error
        # The error of a thread refers to itself, so it stays until garbage is collected.
        error.reference = error
        raise error

    def abliterate(*_, **__):
        steps.append("edit")
        if step != "score" and not memory:
            fail()

    def on_score():
        steps.append("score")
        if step == "score" and not memory:
            fail()

    def reload_model():
        steps.append("reload")
        assert all(ref() is None for ref in memory), "the memory is not free"

    run_to_end(
        trials={"n_trials": 2, "on_score": on_score},
        model_calls={"abliterate": abliterate, "reload_model": reload_model},
    )
    failed = ["reload", "edit"] + ["score"] * (step == "score")
    assert steps == failed + ["reload", "edit", "score"]
    assert all(map(math.isnan, run_trial.scores[0]))
    assert run_trial.scores[1] == (0.0, 0.0)


@pytest.mark.parametrize(
    "error", [MoEAbliterationError, ResidualExtractionError, WeightModificationError]
)
def test_run_ends_after_another_error_in_a_trial(run_to_end, error):
    with pytest.raises(error):
        run_to_end(
            trials={"n_trials": 2},
            model_calls={"abliterate.side_effect": [error, None]},
        )


@pytest.mark.parametrize(
    ("storage", "expected"),
    [("sqlite:///x.db", "Run the same command again"), ("", "The trials are lost")],
)
def test_run_ends_if_the_model_cannot_be_loaded_again(
    run_to_end, capsys, storage, expected
):
    """With cache_weights off, the next trial would have no model."""
    model_calls = {
        "model": None,
        "reload_model.side_effect": torch.cuda.OutOfMemoryError,
    }
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run_to_end(trials={"n_trials": 2}, model_calls=model_calls, storage=storage)
    output = " ".join(capsys.readouterr().out.split())
    assert "Out of GPU memory while loading the model" in output
    assert expected in output


@pytest.mark.parametrize("enable_validation", [False, True])
def test_auto_select_does_not_save_a_partly_edited_model(
    run_to_end, run_trial, enable_validation
):
    error = torch.cuda.OutOfMemoryError
    with patch("bruno.main.AbliterationValidator") as validator, pytest.raises(error):
        run_to_end(
            auto_select=True,
            enable_validation=enable_validation,
            model_calls={"abliterate.side_effect": [DEFAULT, error, DEFAULT]},
        )
    validator.return_value.measure_post_abliteration.assert_not_called()
    run_trial.save.assert_not_called()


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
    with pytest.raises(SystemExit) as stopped:
        run_to_end(trials={"best_trials": []}, auto_select=True)
    assert stopped.value.code == 1
    assert "Cannot auto-select" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("hf_upload", "saved", "uploaded", "converted", "gguf_uploaded", "finished"),
    [
        ("user/repo", True, True, [(["x.gguf"], [])], True, True),
        ("user/repo", False, True, [(["x.gguf"], [])], True, False),
        ("user/repo", True, False, [(["x.gguf"], [])], True, False),
        ("user/repo", True, True, FileNotFoundError("no llama.cpp"), True, False),
        ("user/repo", True, True, RuntimeError("failed"), True, False),
        ("user/repo", True, True, [(["x.gguf"], [])], False, False),
        (None, False, True, [(["x.gguf"], [])], True, False),
        ("user/repo", True, True, [(["x.gguf"], ["Q8_0"])], True, False),
        (None, True, True, [(["x.gguf"], ["Q8_0"])], True, False),
    ],
)
def test_auto_select_ends_with_an_error_status_if_something_is_missing(
    run_to_end,
    run_trial,
    capsys,
    hf_upload,
    saved,
    uploaded,
    converted,
    gguf_uploaded,
    finished,
):
    """The other steps, the summary and the check with thinking still follow."""
    phase = "bruno.phases.gguf_conversion."
    with (
        patch("bruno.main.upload_model_huggingface", return_value=uploaded) as upload,
        patch(phase + "convert_and_quantize", side_effect=converted) as convert,
        patch(phase + "generate_gguf_readme") as readme,
        patch(phase + "upload_gguf_files", return_value=gguf_uploaded) as upload_gguf,
        nullcontext() if finished else pytest.raises(SystemExit) as stopped,
    ):
        run_to_end(
            trials={
                "on_score": lambda: run_trial.save.configure_mock(return_value=saved),
                "count_thinking_refusals": lambda: "counted",
            },
            auto_select=True,
            hf_upload=hf_upload,
            enable_gguf_conversion=True,
            gguf_upload=True,
        )
    convert.assert_called_once()
    assert upload.call_count == bool(hf_upload)
    assert upload_gguf.call_count == (bool(hf_upload) and isinstance(converted, list))
    for call in readme.call_args_list + upload_gguf.call_args_list:
        assert call.kwargs["gguf_files"] == ["x.gguf"]
    output = capsys.readouterr().out
    summary = output.index("ABLITERATION SUMMARY REPORT")
    check = output.index("Original model: counted")
    # The message comes before the check, because the check can stop.
    message = output.find("Not everything was saved or uploaded")
    assert message == -1 if finished else summary < message < check
    if not finished:
        assert stopped.value.code == 1
