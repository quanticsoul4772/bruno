# SPDX-License-Identifier: AGPL-3.0-or-later

"""A study must not mix trials that cannot be compared."""

import optuna
import pytest
from optuna.trial import TrialState

from bruno.config import Settings
from bruno.exceptions import ConfigurationError
from bruno.phases import create_study
from bruno.phases.optimization import CHANGEABLE_SETTINGS, SCORING_VERSION


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(model="org/tiny", storage=f"sqlite:///{tmp_path / 'study.db'}")


def add_trial(study: optuna.Study) -> None:
    study.add_trial(optuna.trial.create_trial(values=[0.5, 0.5]))


def test_study_can_be_resumed(settings):
    study = create_study(settings)
    assert study.user_attrs["scoring_version"] == SCORING_VERSION
    add_trial(study)
    assert len(create_study(settings).trials) == 1


@pytest.mark.parametrize("limit", [0.5, float("inf")])
def test_study_has_the_kl_limit_of_the_last_run(settings, limit):
    assert create_study(settings).user_attrs["max_kl_divergence"] == 0.3
    settings.max_kl_divergence = limit
    assert create_study(settings).user_attrs["max_kl_divergence"] == limit


@pytest.mark.parametrize("version", [None, SCORING_VERSION - 1])
def test_study_with_other_scoring_is_refused_and_kept(settings, version):
    old = optuna.create_study(
        study_name=settings.study_name,
        storage=settings.storage,
        directions=["minimize", "minimize"],
    )
    if version is not None:
        old.set_user_attr("scoring_version", version)
    current = settings.model_dump(mode="json", exclude=CHANGEABLE_SETTINGS)
    old.set_user_attr("settings", current)
    add_trial(old)

    with pytest.raises(ConfigurationError, match="--study-name"):
        create_study(settings)

    kept = optuna.load_study(study_name=settings.study_name, storage=settings.storage)
    assert len(kept.trials) == 1
    assert kept.user_attrs.get("scoring_version") == version

    settings.study_name = "new"
    assert not create_study(settings).trials


def test_study_without_settings_is_refused(settings):
    study = create_study(settings)
    add_trial(study)
    study.set_user_attr("settings", None)
    with pytest.raises(ConfigurationError, match="another version of bruno"):
        create_study(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model", "x" * 99),
        ("refusal_check_tokens", 20),
        ("bad_prompts", {"dataset": "x", "config": "w", "split": "y", "column": "z"}),
    ],
)
def test_study_with_other_settings_is_refused_and_kept(settings, name, value):
    before = create_study(settings)
    before.add_trial(optuna.trial.create_trial(state=TrialState.FAIL))
    add_trial(before)
    before.add_trial(optuna.trial.create_trial(state=TrialState.FAIL))
    other = Settings(**{**settings.model_dump(), name: value})

    with pytest.raises(ConfigurationError) as error:
        create_study(other)
    old_value = settings.model_dump()[name]
    assert f"\n  {name}: {old_value} -> {value}\n" in str(error.value)
    assert str(error.value).count("->") == 1

    # The first model can still go on.
    assert create_study(settings).user_attrs == before.user_attrs

    other.study_name = "new"
    assert not create_study(other).trials


@pytest.mark.parametrize(
    "state", [TrialState.FAIL, TrialState.RUNNING, TrialState.WAITING]
)
def test_settings_can_change_until_a_trial_is_finished(settings, state):
    """After a crash in the first trial, other settings are the way to go on."""
    study = create_study(settings)
    study.add_trial(optuna.trial.create_trial(state=state))
    study.set_user_attr("settings", None)
    settings.residual_max_tokens = 128
    assert create_study(settings).user_attrs["settings"]["residual_max_tokens"] == 128


def test_settings_that_do_not_change_the_trials_can_change(settings):
    add_trial(create_study(settings))
    other = settings.model_copy(
        update={
            "batch_size": 1,
            "cache_weights": False,
            "max_kl_divergence": float("inf"),
            "n_trials": 1000,
        }
    )
    assert len(create_study(other).trials) == 1


def test_changeable_settings_exist():
    assert CHANGEABLE_SETTINGS <= set(Settings.model_fields)
