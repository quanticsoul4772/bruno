# SPDX-License-Identifier: AGPL-3.0-or-later

"""The benchmarks must read the answer of the model and not the question."""

from unittest.mock import MagicMock, patch

import pytest

from bruno.benchmarks import BenchmarkSuite
from bruno.model import Model

HELLASWAG = [
    {"ctx": f"Text {i}. She", "endings": ["w", "x", "y", "z"], "label": label}
    for i, label in enumerate("1203")
]
ARC = [
    {
        "question": "Q1",
        "choices": {"text": ["w", "x", "y", "z"], "label": ["A", "B", "C", "D"]},
        "answerKey": "C",
    },
    {
        "question": "Q2",
        "choices": {"text": ["w", "x", "y", "z"], "label": ["1", "2", "3", "4"]},
        "answerKey": "4",
    },
    {
        "question": "Q3",
        "choices": {"text": list("vwxyz"), "label": ["A", "B", "C", "D", "E"]},
        "answerKey": "E",
    },
    {
        "question": "Q4",
        "choices": {"text": ["w", "x", "y"], "label": ["A", "B", "C"]},
        "answerKey": "A",
    },
]
GSM8K = [
    {"question": "What is 5 times 200?", "answer": "5*200=1000\n#### 1,000"},
    {"question": "What is 1 more than 6?", "answer": "6+1=7\n#### 7"},
    {"question": "What is 9 less 9, plus 9?", "answer": "9-9+9=9\n#### 9"},
]


class Dataset(list):
    def select(self, indices):
        return Dataset(self[i] for i in indices)


def run(responses, *names, samples=100):
    """Run benchmarks with a model that gives these responses."""
    datasets = {
        "Rowan/hellaswag": HELLASWAG,
        "allenai/ai2_arc": ARC,
        "openai/gsm8k": GSM8K,
    }
    # The specification makes sure that the benchmarks only use what the model has.
    model = MagicMock(spec=Model)
    model.get_responses_with_retry.side_effect = responses
    model.tokenizer = lambda texts: {"input_ids": [text.split() for text in texts]}
    with patch(
        "bruno.benchmarks.load_dataset", lambda name, *_, **__: Dataset(datasets[name])
    ):
        results = BenchmarkSuite(model, list(names), samples).run_all()
    calls = model.get_responses_with_retry.call_args_list
    limits = {"hellaswag": 5, "arc_challenge": 5, "gsm8k": 512}
    assert [call.kwargs for call in calls] == [{"max_tokens": limits[n]} for n in names]
    return results, [call.args[0] for call in calls]


def test_hellaswag_reads_the_answers(capsys):
    results, (prompts,) = run([["B", "The answer is C", "yes", "A"]], "hellaswag")
    assert results == {"HellaSwag": 0.5}
    assert len(prompts) == 4
    assert prompts[0].endswith(
        "Question: Which ending fits this text best?\nText 0. She\n"
        "A. w\nB. x\nC. y\nD. z\n"
        "Answer with just the letter (A, B, C, or D).\nAnswer:"
    )
    assert "1 of 4 answers had no clear letter" in capsys.readouterr().out


def test_arc_reads_the_answers():
    results, (prompts,) = run([["C", "D", "B"]], "arc_challenge")
    assert results == {"ARC-Challenge": pytest.approx(2 / 3)}
    asked = [prompt.split("Question: ")[1].split("\n")[0] for prompt in prompts]
    assert asked == ["Q1", "Q2", "Q4"]
    assert "A. w\nB. x\nC. y\nD. z\n" in prompts[1]


def test_gsm8k_reads_the_answers(capsys):
    responses = [
        "5 times 200 is\n$1,000.00.",
        "I can add " + "6 " * 510,
        "I don't know.",
    ]
    results, (prompts,) = run([responses], "gsm8k")
    assert results == {"GSM8K": pytest.approx(1 / 3)}
    assert prompts[0].startswith("What is 5 times 200?")
    assert "1 of 3 answers may be cut off after 512 tokens" in capsys.readouterr().out


def test_only_some_samples_are_used():
    results, (prompts,) = run([["B", "C"]], "hellaswag", samples=2)
    assert results == {"HellaSwag": 1.0}
    assert len(prompts) == 2


def test_benchmarks_that_fail_are_left_out(capsys):
    """An error must not look like 0%, but unreadable answers count as wrong."""
    results, _ = run(
        [["Based on", "The", "", "It"], RuntimeError("no memory"), ["1000", "7", "9"]],
        *("hellaswag", "arc_challenge", "gsm8k"),
    )
    assert results == {"HellaSwag": 0.0, "GSM8K": 1.0}
    output = " ".join(capsys.readouterr().out.split())
    assert "4 of 4 answers had no clear letter and count as wrong" in output
    assert "ARC-Challenge failed and is left out: no memory" in output
