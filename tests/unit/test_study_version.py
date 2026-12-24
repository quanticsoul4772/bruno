# SPDX-License-Identifier: AGPL-3.0-or-later

"""A study must not mix trials that were scored in different ways."""

import optuna
import pytest

from bruno.config import Settings
from bruno.exceptions import ConfigurationError
from bruno.phases import create_study
from bruno.phases.optimization import SCORING_VERSION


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
    add_trial(old)

    with pytest.raises(ConfigurationError, match="--study-name"):
        create_study(settings)

    kept = optuna.load_study(study_name=settings.study_name, storage=settings.storage)
    assert len(kept.trials) == 1
    assert kept.user_attrs.get("scoring_version") == version

    settings.study_name = "new"
    assert not create_study(settings).trials
