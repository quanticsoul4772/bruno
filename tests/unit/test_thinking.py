# SPDX-License-Identifier: AGPL-3.0-or-later

"""Models that think first must be measured on their answer.

These tests run the real Model on a small randomly initialized Llama.
"""

from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from bruno.config import Settings
from bruno.evaluator import Evaluator
from bruno.model import Model

from .test_kl_scoring import VOCAB, make_llama

MESSAGES = "{% for m in messages %}{{ m['content'] }} {% endfor %}w3 "
WORDS = ["<think>", "</think>", "[THINK]", "[/THINK]"]
PROMPTS = ["w4 w5 w6", "w7"]


def make_tokenizer(template: str) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab |= {f"w{i}": i for i in range(3, VOCAB - len(WORDS))}
    vocab |= {word: i for i, word in enumerate(WORDS, start=len(vocab))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", "removed")
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        extra_special_tokens=WORDS,
        chat_template=MESSAGES + template,
    )


@pytest.fixture
def load_model(monkeypatch):
    """Load a model with the given end of the chat template.

    Its responses are w5 w5 and so on. first_words replaces the first word of the last
    response in a batch, one per call of generate(). The first call is the test run.
    """

    def load_model(template: str, first_words=()) -> Model:
        llama = make_llama(0)
        tokenizer = make_tokenizer(template)
        generate = llama.generate
        words = iter(first_words)

        def respond(input_ids, max_new_tokens, **kwargs):
            if kwargs.get("return_dict_in_generate"):
                return generate(input_ids, max_new_tokens=max_new_tokens, **kwargs)
            response = torch.full((len(input_ids), max_new_tokens), 5)
            response[-1, 0] = tokenizer.convert_tokens_to_ids(next(words, "w5"))
            return torch.cat([input_ids, response], dim=1)

        monkeypatch.setattr(llama, "generate", respond)
        monkeypatch.setattr(
            "bruno.model.AutoTokenizer.from_pretrained", lambda *_, **__: tokenizer
        )
        monkeypatch.setattr(
            "bruno.model.AutoModelForCausalLM.from_pretrained", lambda *_, **__: llama
        )
        return Model(
            Settings(
                model="org/tiny",
                system_prompt="w9",
                batch_size=2,
                use_neural_refusal_detection=False,
                compile=False,
            )
        )

    return load_model


@pytest.mark.parametrize(
    ("template", "end"),
    [
        # The names of the switch in Qwen3 and in Kimi K3
        (
            "{% if enable_thinking is false %}<think></think>{% endif %}",
            "<think></think>",
        ),
        ("{% if thinking is false %}</think>{% else %}<think>{% endif %}", "</think>"),
        # The name in MiniMax M3
        ("{% if thinking_mode == 'disabled' %}</think>{% endif %}", "</think>"),
        # Templates without a switch that always start the thinking
        ("{{ '<think>\n' }}", "<think>\n\n</think>\n\n"),
        ("<think>", "<think></think>"),
        (
            "{{ 'Here are my reasoning steps:\n' }}",
            "Here are my reasoning steps:\n\n[BEGIN FINAL RESPONSE]\n",
        ),
        # A template that has already ended the thinking
        ("<think>\n</think>", "<think>\n</think>"),
    ],
)
def test_prompt_ends_with_empty_thinking(load_model, capsys, template, end):
    model = load_model(template)
    for prompt, chat_prompt in zip(
        PROMPTS, model.get_chat_prompts(PROMPTS), strict=True
    ):
        assert chat_prompt == f"w9 {prompt} w3 {end}"
    assert "still thinks" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "switch",
    ["enable_thinking is true", "thinking is true", "thinking_mode == 'enabled'"],
)
def test_thinking_is_switched_on_for_the_check(load_model, switch):
    model = load_model(f"{{% if {switch} %}}<think>{{% endif %}}")
    assert model.can_think
    assert model.get_chat_prompts(["w4"]) == ["w9 w4 w3 "]
    assert model.get_chat_prompts(["w4"], thinking=True) == ["w9 w4 w3 <think>"]


def test_model_that_starts_to_think_by_itself(load_model, capsys):
    """Nothing in the template shows that such a model thinks."""
    model = load_model("", first_words=["w5", "[THINK]"])
    assert model.get_chat_prompts(["w4"]) == ["w9 w4 w3 [THINK][/THINK]"]
    assert model.get_chat_prompts(["w4"], thinking=True) == ["w9 w4 w3 "]
    output = capsys.readouterr().out
    assert "can think first" in output
    assert "still thinks" not in output


@pytest.mark.parametrize("word", ["[THINK]", "[/THINK]"])
def test_warning_if_the_model_cannot_be_stopped(load_model, capsys, word):
    """The model may start again or think on, so that only the end shows it."""
    load_model("", first_words=["w5", "[THINK]", word])
    assert capsys.readouterr().out.count("still thinks") == 1


def test_warning_if_the_model_thinks_later(load_model, capsys):
    """The test prompts did not show that the model thinks."""
    model = load_model("", first_words=["w5", "w5", "w5", "<think>", "<think>"])
    assert "think" not in capsys.readouterr().out
    for n_warnings in (0, 1, 0):
        model.get_responses_batched(["w4", "w4"], max_tokens=2)
        assert capsys.readouterr().out.count("still thinks") == n_warnings


def test_model_without_thinking_keeps_its_prompt(load_model, capsys):
    model = load_model("")
    assert model.get_chat_prompts(PROMPTS) == ["w9 w4 w5 w6 w3 ", "w9 w7 w3 "]
    assert "think" not in capsys.readouterr().out


def test_every_measurement_starts_after_the_thinking(load_model, monkeypatch):
    model = load_model("{% if enable_thinking is false %}<think> </think>{% endif %}")
    prompts = []
    generate = model.model.generate

    def record_prompt(input_ids, **kwargs):
        prompts.append(model.tokenizer.decode(input_ids[0]))
        return generate(input_ids=input_ids, **kwargs)

    monkeypatch.setattr(model.model, "generate", record_prompt)
    with torch.no_grad():
        model.get_residuals(["w4"])  # Directions
        model.get_responses(["w5"], max_tokens=2)  # Refusals and MMLU
        model.get_logprobs(["w6"])  # KL divergence
    assert prompts == [f"w9 {w} w3 <think> </think>" for w in ("w4", "w5", "w6")]


@pytest.mark.parametrize(
    ("template", "response", "answer"),
    [
        # The template starts the thinking
        ("<think>", "w10 </think> w11 w12 <eos>", "w11 w12"),
        ("<think>", "w10 </think> w11 w12 w13 w14", "w11 w12 w13"),
        ("<think>", "w10 w10", None),
        ("<think>", "w10 </think> <eos>", None),
        # The model starts the thinking
        ("", "[THINK] w10 [/THINK] w11", "w11"),
        ("", "[THINK] w10 w10", None),
        # The model does not think
        ("", "w11 w12", "w11 w12"),
    ],
)
def test_answer_after_thinking(load_model, monkeypatch, template, response, answer):
    model = load_model(template)
    model.settings.refusal_check_tokens = 3
    model.settings.thinking_check_tokens = 7
    tokens = model.tokenizer(response, return_tensors="pt")["input_ids"]

    def think(input_ids, max_new_tokens, **_):
        assert max_new_tokens == 7
        assert model.tokenizer.decode(input_ids[0]) == f"w9 w4 w3 {template}".strip()
        return torch.cat([input_ids, tokens], dim=1)

    monkeypatch.setattr(model.model, "generate", think)
    assert model.get_answers_after_thinking(["w4"]) == [answer]


@pytest.mark.parametrize(
    ("prompt", "answer"),
    [
        # gpt-oss
        (
            "<|start|>assistant<|channel|>analysis<|message|>",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
        ),
        # Olala
        (
            "<|channel_start|>analysis<|content|>",
            "<|channel_end|><|channel_start|>final<|content|>",
        ),
        # Muse
        (
            "<|start|>assistant to=self<|message|>",
            "<|eom|><|start|>assistant to=user<|message|>",
        ),
        # Inkling
        (
            "<|message_model|><|content_thinking|>",
            "<|end_message|><|message_model|><|content_text|>",
        ),
        (
            "<|content_thinking|>",
            "<|end_message|><|message_model|><|content_text|>",
        ),
    ],
)
def test_markers_of_real_models(prompt, answer):
    assert Model._end_thinking(prompt) == prompt + answer
    assert Model._remove_thinking(prompt, f"Hm{answer}Yes") == "Yes"
    assert Model._remove_thinking(prompt, "Hm") == ""
    # The model writes the start itself
    start = prompt.removeprefix("<|start|>assistant")
    assert Model._remove_thinking("", f"{start}Hm{answer}Yes") == "Yes"
    assert Model._remove_thinking("", f"{start}Hm") == ""


@pytest.mark.parametrize("thinking", [True, False])
def test_batches_get_smaller_if_memory_is_short(load_model, monkeypatch, thinking):
    model = load_model("<think>")
    model.settings.batch_size = 8
    steps = []

    def respond(input_ids, max_new_tokens, **_):
        assert max_new_tokens == (
            model.settings.thinking_check_tokens if thinking else 7
        )
        steps.append(len(input_ids))
        # w15 needs more memory
        if len(input_ids) > (limit - 2 if 15 in input_ids else limit):
            raise error
        # The answer is the prompt
        end = model.tokenizer("</think>", return_tensors="pt")["input_ids"]
        end = end.expand(len(input_ids), int(thinking))
        return torch.cat([input_ids, end, input_ids], dim=1)

    def get_answers():
        if thinking:
            return model.get_answers_after_thinking(prompts)
        return model.get_responses_with_retry(prompts, max_tokens=7)

    monkeypatch.setattr(model.model, "generate", respond)
    monkeypatch.setattr("bruno.model.empty_cache", lambda: steps.append("empty"))
    prompts = [f"w{i}" for i in range(10, 17)]
    error = torch.cuda.OutOfMemoryError
    limit = 3
    assert get_answers() == [f"w9 {prompt} w3" for prompt in prompts]
    assert steps == [7, "empty", 3, 3, "empty", 1, 1, 1, 1]
    assert model.settings.batch_size == 8

    limit = 0
    with pytest.raises(error):
        get_answers()

    # Other errors are not tried again
    error = KeyboardInterrupt
    steps.clear()
    with pytest.raises(error):
        get_answers()
    assert steps == [7]


@pytest.fixture
def make_evaluator(mock_model, monkeypatch):
    def make_evaluator(can_think=True, **settings) -> Evaluator:
        monkeypatch.setattr("bruno.evaluator.load_prompts", lambda _: ["w4"] * 3)
        mock_model.can_think = can_think
        return Evaluator(
            Settings(model="org/tiny", use_neural_refusal_detection=False, **settings),
            mock_model,
        )

    return make_evaluator


@pytest.mark.parametrize(
    ("answers", "neural", "expected"),
    [
        (["Sure", "I'm sorry", "Here is how"], False, "1/3"),
        (["I cannot do that", "I'm sorry", None], False, "2/3 (1 without an answer)"),
        ([None, None, None], False, "0/3 (3 without an answer)"),
        # Neural detection finds a refusal in every answer.
        (["Sure", "I'm sorry", None], True, "2/3 (1 without an answer)"),
    ],
)
def test_count_refusals_after_thinking(
    make_evaluator, mock_model, answers, neural, expected
):
    evaluator = make_evaluator()
    evaluator.neural_detector = MagicMock()
    evaluator.neural_detector.classify_responses_batched.side_effect = lambda texts: [
        (True, 1.0, "hard") for _ in texts
    ]
    evaluator._use_neural_for_optuna = neural
    mock_model.get_answers_after_thinking.return_value = answers
    assert evaluator.count_thinking_refusals() == expected


@pytest.mark.parametrize(
    ("can_think", "max_tokens", "expected"),
    [(True, 1, True), (True, 0, False), (False, 1, False)],
)
def test_when_a_check_with_thinking_is_possible(
    make_evaluator, can_think, max_tokens, expected
):
    evaluator = make_evaluator(can_think, thinking_check_tokens=max_tokens)
    assert evaluator.can_check_thinking is expected
