# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Optimization phase for heretic.

This module handles Optuna-based optimization:
- Study creation and resumption
- Warm-start parameter injection
- Trial execution and scoring
"""

import json
import sqlite3
from typing import Callable

import optuna
from optuna import Study
from optuna.samplers import TPESampler
from optuna.study import StudyDirection
from rich.markup import escape
from sqlalchemy.exc import DBAPIError

from ..config import Settings, hide_password
from ..exceptions import ConfigurationError
from ..model import Model
from ..transfer import (
    detect_model_family,
    get_model_profile,
    get_warm_start_params,
    get_warm_start_variations,
)
from ..utils import is_disk_full, print

# Increase this whenever the same edit would get a different score, so that a study
# never mixes trials that are not comparable.
SCORING_VERSION = 4

# Settings that change the edits and their scores by no more than rounding. They can
# change between two runs of a study. All others must stay the same, so that its trials
# are comparable.
CHANGEABLE_SETTINGS = {
    "auto_select",
    "auto_select_path",
    "batch_size",
    "benchmark_samples",
    "benchmark_suites",
    "cache_weights",
    "compile",
    "device_map",
    "enable_gguf_conversion",
    "enable_validation",
    "evaluate_model",
    "gguf_cleanup_f16",
    "gguf_imatrix",
    "gguf_imatrix_dataset",
    "gguf_output_dir",
    "gguf_quantizations",
    "gguf_upload",
    "hf_private",
    "hf_upload",
    "max_batch_size",
    "max_kl_divergence",
    "mmlu_categories",
    "mmlu_few_shot",
    "mmlu_samples_per_category",
    "model_family",
    "n_startup_trials",
    "n_trials",
    "neural_detection_batch_size",
    "run_extended_benchmarks",
    "run_mmlu_validation",
    "sacred_overlap_threshold",
    "save_validation_report",
    "storage",
    "study_name",
    "thinking_check_tokens",
    "use_warm_start_params",
    "validate_abliteration",
    "validation_report_path",
    "warm_start_n_trials",
}

# What SQLite and its Python module say about a damaged database.
DAMAGE_MESSAGES = (
    "malformed",
    "not a database",
    "unsupported file format",
    "Could not decode",
)


def create_study(settings: Settings) -> Study:
    """Create or load an Optuna study with persistent storage.

    Args:
        settings: Configuration settings

    Returns:
        Optuna Study object, ready for optimization

    Raises:
        ConfigurationError: If the study cannot be opened, or if it holds trials
            from another version of bruno, of another model or with other settings
    """
    try:
        study = _load_or_create_study(settings)
        current = settings.model_dump(mode="json", exclude=CHANGEABLE_SETTINGS)
        saved = study.user_attrs.get("settings")

        if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
            if (
                study.user_attrs.get("scoring_version") != SCORING_VERSION
                or saved is None
            ):
                raise ConfigurationError(
                    f"Study '{settings.study_name}' in "
                    f"{hide_password(settings.storage)} has trials from "
                    "another version of bruno. They cannot be compared with new trials. "
                    "Set --study-name to a new name. The existing study is not changed."
                )
            changed = [
                f"\n  {name}: {saved.get(name)} -> {value}"
                for name, value in current.items()
                if saved.get(name) != value
            ]
            if changed:
                raise ConfigurationError(
                    f"Study '{settings.study_name}' in "
                    f"{hide_password(settings.storage)} has trials with "
                    f"other settings:{''.join(changed)}\n"
                    "They cannot be compared with new trials. Use the settings of the study, "
                    "or set --study-name to a new name. The existing study is not changed."
                )
        study.set_user_attr("scoring_version", SCORING_VERSION)
        study.set_user_attr("settings", current)
        # The monitor app reads the limit from here.
        study.set_user_attr("max_kl_divergence", settings.max_kl_divergence)
        return study
    except ConfigurationError:
        raise
    except Exception as e:
        raise _explain_study_error(e, settings) from e


def _get_database_error(error: BaseException) -> BaseException:
    """Return the error of the database itself.

    SQLAlchemy wraps it, and Optuna sometimes wraps that again. These outer errors
    can blame something else, such as invalid data if the database is locked. They
    also contain SQL and the name of the study. Other errors are kept, because they
    can say more than their cause, such as Optuna's about a missing driver.
    """
    while (
        isinstance(error, (optuna.exceptions.StorageInternalError, DBAPIError))
        and error.__cause__ is not None
    ):
        error = error.__cause__
    return error


def _explain_study_error(error: Exception, settings: Settings) -> ConfigurationError:
    """Print what is wrong with the study database, and return the error to raise."""
    cause = _get_database_error(error)
    # Other errors can repeat the storage address, which can contain any word.
    reason = str(cause) if isinstance(cause, sqlite3.Error) else ""

    if "is locked" in reason:
        print("[red]Study database is locked by another process[/]")
        print("[yellow]Solutions:[/]")
        print("  1. Wait until the other process has finished, or stop it")
        print("  2. Set --storage to another file, which starts a new study")
        return ConfigurationError(
            "Study database is locked by another process: "
            f"{hide_password(settings.storage)}"
        )

    if "disk is full" in reason or (isinstance(cause, OSError) and is_disk_full(cause)):
        print("[red]Insufficient Disk Space[/]")
        print("[yellow]Free up disk space and try again[/]")
        return ConfigurationError(
            "Insufficient disk space for study database: "
            f"{hide_password(settings.storage)}"
        )

    # Drivers of other databases can raise decoding errors for other reasons.
    undecodable = isinstance(cause, (UnicodeDecodeError, json.JSONDecodeError)) and (
        settings.storage or ""
    ).startswith("sqlite")
    # Python 3.10 raises an error without a text if SQLite's message can't be decoded.
    textless = isinstance(cause, sqlite3.DatabaseError) and not reason
    if undecodable or textless or any(message in reason for message in DAMAGE_MESSAGES):
        damage = str(cause) or "it contains text that can't be decoded"
        print(f"[red]Study database is damaged: {escape(damage)}[/]")
        print("[yellow]Set --storage to another file, which starts a new study[/]")
        return ConfigurationError(
            f"Study database is damaged: {hide_password(settings.storage)}"
        )

    print(f"[red]Failed to open the study: {escape(str(cause))}[/]")
    print("[yellow]Check storage path and permissions[/]")
    return ConfigurationError(f"Failed to open the study: {cause}")


def get_database_error(errors: list[BaseException]) -> BaseException | None:
    """Return the first error of the study database among these, without its wrappers."""
    for error in errors:
        if isinstance(error, (optuna.exceptions.StorageInternalError, DBAPIError)):
            return _get_database_error(error)
    return None


def explain_database_error(cause: BaseException) -> str:
    """Explain an error of the study database that ended the run.

    Args:
        cause: The error of the database itself, as get_database_error() returns it
    """
    # Other errors can repeat the storage address, which can contain any word.
    text = str(cause) if isinstance(cause, sqlite3.Error) else ""
    if "is locked" in text:
        problem = (
            "The study database is locked by another process, "
            "such as another run with the same --storage."
        )
    elif "disk is full" in text:
        problem = "No disk space is left for the study database."
    else:
        problem = f"The study database failed ({type(cause).__name__}: {cause})."
    return (
        f"{problem} The run has stopped. Run the same command again to continue "
        "with the trials that are saved."
    )


def _load_or_create_study(settings: Settings) -> Study:
    """Open the study in the configured storage, creating it if needed."""
    return optuna.create_study(
        study_name=settings.study_name,
        storage=settings.storage,
        load_if_exists=True,
        sampler=TPESampler(
            n_startup_trials=settings.n_startup_trials,
            n_ei_candidates=128,
            multivariate=True,
        ),
        directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
    )


def enqueue_warm_start_trials(
    study: Study,
    settings: Settings,
    model: Model,
) -> bool:
    """Enqueue warm-start trials if enabled and no trials completed.

    Args:
        study: The Optuna study
        settings: Configuration settings
        model: The loaded model instance

    Returns:
        True if warm-start trials were enqueued, False otherwise
    """
    completed_trials = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )

    if not settings.use_warm_start_params or completed_trials > 0:
        return False

    components = model.get_abliterable_components()
    warm_start_params = get_warm_start_params(
        model_name=settings.model,
        n_layers=len(model.get_layers()),
        components=components,
        override_family=settings.model_family,
    )

    if warm_start_params is None:
        return False

    family = settings.model_family or detect_model_family(settings.model)
    profile = get_model_profile(settings.model, settings.model_family)

    print()
    print(
        f"[cyan]Warm-start enabled for model family: [bold]{escape(str(family))}[/][/]"
    )
    if profile:
        print(f"  * Profile: {profile.description}")
        print(
            f"  * Recommended max_weight_position: {profile.recommended_max_weight_position:.0%} of layers"
        )

    variations = get_warm_start_variations(
        warm_start_params,
        n_variations=settings.warm_start_n_trials,
        n_layers=len(model.get_layers()),
    )

    print(f"  * Enqueuing {len(variations)} warm-start trials...")
    first_component = components[0] if components else None

    for i, params in enumerate(variations):
        study.enqueue_trial(params)
        if first_component:
            weight_key = f"{first_component}.max_weight"
            weight_val = params.get(weight_key, "N/A")
            weight_str = (
                f"{weight_val:.2f}"
                if isinstance(weight_val, (int, float))
                else str(weight_val)
            )
            if i == 0:
                print(f"    * Base trial: max_weight={weight_str}")
            else:
                print(f"    * Variation {i}: max_weight={weight_str}")

    return True


def run_optimization(
    study: Study,
    objective: Callable,
    n_trials: int,
) -> None:
    """Run the Optuna optimization loop.

    Args:
        study: The Optuna study
        objective: The objective function to optimize
        n_trials: Maximum number of trials to run
    """
    completed_trials = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    remaining_trials = max(0, n_trials - completed_trials)

    if completed_trials > 0:
        print()
        print(
            f"[cyan]Resuming from trial {completed_trials + 1} ({completed_trials} completed trials found)[/]"
        )

    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials)
    else:
        print(f"[green]All {n_trials} trials already completed![/]")
