# SPDX-License-Identifier: AGPL-3.0-or-later

"""KL divergence must compare models on the same tokens in the same context.

These tests run the real Model and Evaluator on a small randomly initialized Llama.
"""

from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from bruno.config import Settings
from bruno.evaluator import Evaluator
from bruno.model import Model

N_TOKENS = 5
VOCAB = 64
# Different lengths, so every batch needs padding.
PROMPTS = [" ".join(f"w{i + j}" for j in range(3 + 4 * i)) for i in range(4, 0, -1)]
CHAT_TEMPLATE = "{% for m in messages %}{{ m['content'] }} {% endfor %}w3"


def make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab |= {f"w{i}": i for i in range(3, VOCAB)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # Has a pad token and pads on the right, as Qwen tokenizers do by default.
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        padding_side="right",
        chat_template=CHAT_TEMPLATE,
    )


def make_llama(seed: int) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    llama = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            initializer_range=0.5,
        )
    )
    llama.requires_grad_(False).eval()
    llama.generation_config.eos_token_id = None
    return llama


@pytest.fixture
def model(monkeypatch) -> Model:
    llama = make_llama(0)
    monkeypatch.setattr(
        "bruno.model.AutoTokenizer.from_pretrained", lambda *_, **__: make_tokenizer()
    )
    monkeypatch.setattr(
        "bruno.model.AutoModelForCausalLM.from_pretrained", lambda *_, **__: llama
    )
    return Model(
        Settings(
            model="org/tiny",
            batch_size=2,
            kl_divergence_tokens=N_TOKENS,
            use_neural_refusal_detection=False,
            compile=False,
        )
    )


@pytest.fixture
def make_evaluator(model, monkeypatch):
    monkeypatch.setattr("bruno.evaluator.load_prompts", lambda _: PROMPTS)
    return lambda: Evaluator(model.settings, model)


def edit(model: Model) -> None:
    for layer in model.get_layers():
        layer.mlp.down_proj.weight.mul_(0.5)


def reference_logprobs(model: Model, tokens: torch.Tensor) -> torch.Tensor:
    """Score each prompt alone in one forward pass, without generate() or padding."""
    rows = []
    for prompt, continuation in zip(PROMPTS, tokens, strict=True):
        text = model.tokenizer.apply_chat_template(
            [model.get_chat(prompt)], add_generation_prompt=True, tokenize=False
        )
        ids = model.tokenizer(text, return_tensors="pt")["input_ids"]
        ids = torch.cat([ids, continuation[None, :-1]], dim=1)
        logits = model.model(input_ids=ids).logits[0, -N_TOKENS:]
        rows.append(logits.log_softmax(dim=-1))
    return torch.stack(rows)


def test_padding_does_not_change_results(model):
    """Prompts must score the same in a mixed batch as alone."""
    residuals = model.get_residuals(PROMPTS)
    logprobs = model.get_logprobs(PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        alone = model.get_residuals([prompt])[0]
        assert torch.allclose(residuals[i], alone, atol=1e-3, rtol=1e-3)
        assert torch.allclose(logprobs[i], model.get_logprobs([prompt])[0], atol=1e-3)


@pytest.mark.parametrize("n_tokens", [1, N_TOKENS])
def test_unchanged_model_has_zero_kl(model, make_evaluator, n_tokens):
    model.settings.kl_divergence_tokens = n_tokens
    assert make_evaluator()._compute_kl_divergence() == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("repetition_penalty", [1.0, 1.3])
def test_kl_uses_the_original_continuation(model, make_evaluator, repetition_penalty):
    """An edited model is scored on the original tokens, not on its own."""
    model.model.generation_config.repetition_penalty = repetition_penalty
    evaluator = make_evaluator()
    original = reference_logprobs(model, evaluator.base_tokens)
    edit(model)

    own_tokens, _ = model.get_greedy_tokens_batched(PROMPTS, N_TOKENS)
    assert not torch.equal(own_tokens, evaluator.base_tokens), "edit has no effect"

    edited = reference_logprobs(model, evaluator.base_tokens)
    expected = (original.exp() * (original - edited)).sum(dim=-1).mean().item()
    assert expected > 0.01
    assert evaluator._compute_kl_divergence() == pytest.approx(expected, rel=1e-3)


def test_kl_does_not_depend_on_batch_size(model, make_evaluator):
    """The batch size is reduced during a study if the GPU runs out of memory."""
    evaluator = make_evaluator()
    edit(model)
    expected = evaluator._compute_kl_divergence()
    for batch_size in (1, 3, 4):
        model.settings.batch_size = batch_size
        assert evaluator._compute_kl_divergence() == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("as_list", [False, True])
def test_kl_ignores_positions_after_the_end(model, make_evaluator, as_list):
    """Responses that end early only count up to their last token."""
    tokens, valid = model.get_greedy_tokens_batched(PROMPTS, N_TOKENS)
    assert valid.all()

    # Make the second token of the first response an end token.
    end = tokens[0, 1].item()
    model.model.generation_config.eos_token_id = [end] if as_list else end
    evaluator = make_evaluator()

    # Expected lengths: up to and including the first end token.
    lengths = [
        row.index(end) + 1 if end in row else N_TOKENS for row in tokens.tolist()
    ]
    assert min(lengths) < N_TOKENS
    assert evaluator.base_valid.sum(dim=1).tolist() == lengths

    original = reference_logprobs(model, evaluator.base_tokens)
    edit(model)
    edited = reference_logprobs(model, evaluator.base_tokens)
    per_token = (original.exp() * (original - edited)).sum(dim=-1)
    expected = per_token[evaluator.base_valid].mean().item()
    assert evaluator._compute_kl_divergence() == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("every_response", [False, True])
def test_kl_follows_tokens_that_end_only_the_scored_model(
    model, make_evaluator, every_response
):
    """A scored model with other end tokens must not stop early."""
    evaluator = make_evaluator()
    edit(model)
    expected = evaluator._compute_kl_divergence()

    ends = evaluator.base_tokens[:, 1].tolist()
    model.model.generation_config.eos_token_id = ends if every_response else ends[:1]
    assert evaluator._compute_kl_divergence() == pytest.approx(expected, rel=1e-3)


def test_kl_when_every_response_ends_early(model, make_evaluator):
    model.settings.batch_size = 1
    tokens, _ = model.get_greedy_tokens_batched(PROMPTS, N_TOKENS)
    model.model.generation_config.eos_token_id = tokens[:, 0].unique().tolist()
    evaluator = make_evaluator()
    assert evaluator.base_valid.sum(dim=1).tolist() == [1] * len(PROMPTS)
    assert evaluator.base_logprobs.shape == (len(PROMPTS), N_TOKENS, VOCAB)
    assert evaluator._compute_kl_divergence() == pytest.approx(0, abs=1e-6)
    edit(model)
    assert evaluator._compute_kl_divergence() > 0


@pytest.mark.parametrize("cache_weights", [True, False])
def test_evaluate_model_scores_the_other_model(monkeypatch, cache_weights):
    """--evaluate-model must compare the other model with the main model."""
    from bruno.main import run

    models_by_name = {"org/tiny": make_llama(0), "org/other": make_llama(1)}
    monkeypatch.setattr(
        "bruno.model.AutoTokenizer.from_pretrained", lambda *_, **__: make_tokenizer()
    )
    monkeypatch.setattr(
        "bruno.model.AutoModelForCausalLM.from_pretrained",
        lambda name, **_: models_by_name[name],
    )
    monkeypatch.setattr("bruno.evaluator.load_prompts", lambda _: PROMPTS)
    monkeypatch.setattr("bruno.main.load_datasets", MagicMock())
    monkeypatch.setattr("bruno.main.torch.set_grad_enabled", lambda _: None)
    results = []
    get_score = Evaluator.get_score

    def record_score(evaluator):
        score = get_score(evaluator)
        results.append((evaluator.model, evaluator.base_tokens, score[1]))
        return score

    monkeypatch.setattr(Evaluator, "get_score", record_score)
    monkeypatch.setattr(
        "bruno.main.Settings",
        lambda: Settings(
            model="org/tiny",
            evaluate_model="org/other",
            batch_size=2,
            kl_divergence_tokens=N_TOKENS,
            use_neural_refusal_detection=False,
            enable_validation=False,
            compile=False,
            cache_weights=cache_weights,
        ),
    )
    run()

    [(evaluated, tokens, kl)] = results
    assert evaluated.model is models_by_name["org/other"]
    other = reference_logprobs(evaluated, tokens)
    evaluated.model = models_by_name["org/tiny"]
    original = reference_logprobs(evaluated, tokens)
    expected = (original.exp() * (original - other)).sum(dim=-1).mean()
    assert expected > 0.1
    assert kl == pytest.approx(expected.item(), rel=1e-3)
