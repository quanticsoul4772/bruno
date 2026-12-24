# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prompts must score the same in a batch as alone.

These tests run the real Model on a small randomly initialized Llama.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from bruno.config import Settings
from bruno.model import Model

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


@pytest.fixture
def model(monkeypatch) -> Model:
    torch.manual_seed(0)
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
            use_neural_refusal_detection=False,
            compile=False,
        )
    )


def test_padding_does_not_change_results(model):
    """Prompts must score the same in a mixed batch as alone."""
    residuals = model.get_residuals(PROMPTS)
    logprobs = model.get_logprobs(PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        alone = model.get_residuals([prompt])[0]
        assert torch.allclose(residuals[i], alone, atol=1e-3, rtol=1e-3)
        assert torch.allclose(logprobs[i], model.get_logprobs([prompt])[0], atol=1e-3)
