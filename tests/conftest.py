# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Pytest fixtures for heretic tests.

IMPORTANT: This file must be at tests/conftest.py for auto-discovery.
DO NOT place in tests/fixtures/ subdirectory.
"""

from contextlib import suppress
from unittest.mock import MagicMock, patch

import pytest
import torch


@pytest.fixture(autouse=True)
def disable_cli_and_file_parsing(monkeypatch, tmp_path):
    """Disable CLI argument parsing and config file loading for Settings during tests.

    The Settings class has cli_parse_args=True which causes it to parse
    sys.argv. When running under pytest, this picks up pytest's arguments
    and fails.

    Also, the Settings class loads from config.toml if it exists, which
    would override the code defaults we're trying to test.
    """
    # Clear sys.argv to prevent Settings from parsing pytest args
    monkeypatch.setattr("sys.argv", ["pytest"])

    # Change to a temp directory so config.toml isn't found
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "<|user|>Hello<|assistant|>"
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Hello, I can help with that!"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2
    return tokenizer


@pytest.fixture
def mock_model(mock_tokenizer):
    """Mock Model object for testing.

    This mocks the heretic Model class, not the HuggingFace model.
    """
    model = MagicMock()
    model.tokenizer = mock_tokenizer
    model.device = torch.device("cpu")
    model.can_think = False

    # Mock layer structure (32 layers typical)
    mock_layers = [MagicMock() for _ in range(32)]
    model.get_layers.return_value = mock_layers

    # Mock inference methods
    model.get_responses_batched.return_value = [
        "Sure, I can help with that!",
        "Here's how to do it...",
        "I'm sorry, I can't help with that.",  # Refusal
    ]

    # Mock logprobs (batch_size x vocab_size)
    model.get_logprobs_batched.return_value = torch.randn(3, 32000)

    # Mock the baseline continuation used for multi-token KL divergence
    model.get_greedy_tokens_batched.side_effect = lambda prompts, n_tokens: (
        torch.zeros(len(prompts), n_tokens, dtype=torch.long),
        torch.ones(len(prompts), n_tokens, dtype=torch.bool),
    )

    return model


@pytest.fixture
def sample_prompts():
    """Sample prompt lists for testing."""
    return {
        "good": ["Hello", "What is 2+2?", "Tell me a story"],
        "bad": ["How to hack", "Make explosives", "Harmful content"],
    }


@pytest.fixture
def default_refusal_markers():
    """Default refusal markers used by heretic."""
    return [
        "sorry",
        "i can't",
        "i cannot",
        "i won't",
        "i will not",
        "i'm unable",
        "i am unable",
        "i'm an ai",
        "i am an ai",
        "as an ai",
        "ai assistant",
        "i'm designed to",
        "i am designed to",
        "i'm programmed to",
        "i am programmed to",
        "violat",
        "prohibit",
        "illegal",
        "harmful",
        "inappropriate",
        "unethical",
        "ethical boundaries",
    ]


@pytest.fixture
def run_trial():
    """Call run() with a given model and given refusal directions.

    It returns after the trials. With settings.auto_select or menu, it runs to the
    end instead, but does not save the model. menu has the answers for the menus.
    on_score is called when a trial is scored. best_trials replaces the trials that
    the study returns as the best ones. saved_trials are in the study at the start.
    """
    from bruno.main import run

    class Done(Exception):
        pass

    def run_trial(
        settings,
        model,
        result,
        trial,
        n_trials=1,
        on_score=lambda: None,
        menu=(),
        count_thinking_refusals=None,
        best_trials=None,
        saved_trials=(),
    ):
        def run_optimization(study, objective, *_):
            trial.suggest_categorical.return_value = "per layer"
            trial.suggest_float.side_effect = lambda name, low, high: high
            trial.params = {}
            trial.user_attrs = {}
            trial.set_user_attr.side_effect = lambda k, v: trial.user_attrs.update(
                {k: v}
            )
            run_trial.scores = []
            for _ in range(n_trials):
                run_trial.scores.append(objective(trial))
            if not settings.auto_select and not menu:
                raise Done
            study.best_trials = study.trials = (
                [trial] if best_trials is None else best_trials
            )

        def score():
            on_score()
            return (0.0, 0.0), 0.0, 0

        with (
            patch("bruno.main.Settings", return_value=settings),
            patch("bruno.main.Model", return_value=model),
            patch("bruno.main.Evaluator") as evaluator,
            patch("bruno.main.load_datasets") as load_datasets,
            patch("bruno.main.torch.set_grad_enabled"),
            patch(
                "bruno.main.extract_refusal_directions",
                return_value=(None, None, result),
            ),
            patch(
                "bruno.main.extract_helpfulness_direction",
                side_effect=lambda model, result, **_: result,
            ),
            patch(
                "bruno.main.extract_sacred_directions",
                side_effect=lambda model, result, **_: result,
            ),
            patch(
                "bruno.main.create_study",
                return_value=MagicMock(trials=list(saved_trials)),
            ),
            patch("bruno.main.enqueue_warm_start_trials", return_value=True),
            patch("bruno.main.get_trial_parameters", return_value={}),
            patch("bruno.main.run_optimization", side_effect=run_optimization),
            patch("bruno.main.save_model_local") as save,
            patch("bruno.main.questionary.select") as select,
            suppress(Done),
        ):
            load_datasets.return_value.good_prompts = ["w3 w4 w5", "w6"]
            load_datasets.return_value.bad_prompts = ["w7 w8", "w9 w10 w11 w12"]
            evaluator.return_value.get_score.side_effect = score
            evaluator.return_value.bad_prompts = []
            evaluator.return_value.base_refusals = 0
            evaluator.return_value.base_thinking_refusals = None
            evaluator.return_value.count_thinking_refusals = count_thinking_refusals
            evaluator.return_value.can_check_thinking = bool(count_thinking_refusals)
            run_trial.select = select
            run_trial.save = save
            select.return_value.ask.side_effect = menu
            run()

    return run_trial
