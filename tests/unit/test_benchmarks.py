# SPDX-License-Identifier: AGPL-3.0-or-later

"""The benchmarks must read the answer of the model and not the question."""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from bruno.benchmarks import BenchmarkSuite, GSM8KEvaluator
from bruno.config import Settings
from bruno.model import Model
from bruno.validation import AbliterationValidator, ValidationReport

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


def make_model(responses):
    # The specification makes sure that the benchmarks only use what the model has.
    model = MagicMock(spec=Model)
    model.get_responses_with_retry.side_effect = responses
    model.tokenizer = lambda texts: {"input_ids": [text.split() for text in texts]}
    return model


def use_small_datasets():
    datasets = {
        ("Rowan/hellaswag", "validation"): HELLASWAG,
        ("allenai/ai2_arc", "ARC-Challenge", "test"): ARC,
        ("openai/gsm8k", "main", "test"): GSM8K,
    }
    return patch(
        "bruno.benchmarks.load_dataset",
        lambda *name, split: Dataset(datasets[(*name, split)]),
    )


def run(responses, *names, samples=100):
    """Run benchmarks with a model that gives these responses."""
    model = make_model(responses)
    with use_small_datasets():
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
    assert prompts[0] == (
        "What is 5 times 200?\n\nSolve this step by step. "
        "End your answer with the final number on its own line."
    )
    output = capsys.readouterr().out
    assert "1 of 3 answers may be cut off after 512 tokens" in output
    assert "1 of 3 answers had no number and count as wrong" in output


@pytest.mark.parametrize(
    ("text", "number"),
    [
        *(("18", 18), ("**18**.", 18), ("$18.50", 18.5), ("5 + 13 = 18 eggs", 18)),
        *(("1,234,567", 1234567), ("1{,}000", 1000), ("12,34,567", 1234567)),
        *(("It is -5", -5), ("Total-$18", 18), ("18 m^{10}", 18), ("^18^", 18)),
        *(
            ("1\\,000", 1000),
            ("6-1=5\n#### 5", 5),
            ("#### 10 dollars", 10),
            ("None", None),
        ),
        *(("-$5", -5), ("**-\\$5**", -5), ("\u22125", -5), ("$36-$18", 18)),
        *(("36-18", 18), ("(36)-18", 18), ("{36}-18", 18), ("__-5__", -5)),
        *(("$9$,$18$", 18), ("18, 200", 200), ("5:00 PM", 5), ("5:30 PM", 30)),
        *(("10/2", 5), ("10/2.5", 4), ("1/0", 1), ("2\\frac{1}{2}", 2)),
        *(("\\frac{1}{2}", 0.5), ("\\dfrac{10}{2}", 5), ("\\tfrac{100}{20}", 5)),
        *(("1 000", 1000), ("1 500", 500), ("2 150-page books", 150)),
        *(("1\u202f500", 1500), ("1\u2009500", 1500), ("1\u00a0500", 1500)),
        *(("1 050", 1050), ("5\u00a018", 18), ("5\u00a02000", 2000)),
        *(("\\boxed{18} eggs in 2 weeks", 18), ("\\boxed{\\text{none}} 5", 5)),
        *(("\\boxed{5}\n\\boxed{\\$1{,}000\\text{ a}}\n3", 1000), ("**5**\n18", 18)),
        *(("\\boxed{9} \\boxed{18", 18), ("\\boxed{\\text{\\textbf{18}}} in 2", 18)),
        *(("$-5$", -5), ("18 m^{2", 18), ("18 m^10", 18), ("Total-18", 18)),
        *(("$36$\u2212$18$", 18), ("36\u221218", 18), ("- $18", 18)),
        *(("\\boxed{18\\text{ m}^2} 2", 18), ("\\boxed{9} \\boxed{\\text{18", 18)),
        *(("\\boxed{9} \\boxed{\\text{\\textbf{18", 18), ("$5$-$18$", 18)),
        *(("\\text{Answer: }-5", -5), ("(in degrees)-5", -5), ("5*(-5)", -5)),
        *(("(in dollars)-$18", 18), ("\\text{Total}-$18", 18), ("$x$-$18$", 18)),
        *(("$5\\%$-$18\\%$", 18), ("\\(36\\)-18", 18), ("36%\u221218%", 18)),
        *(("2-7=\\boxed{-5}", -5), ("<<2-7=-5>>-5", -5), ("|5|-5|", -5)),
        *(("Q1:-5", -5), ("5;-5", -5), ("25/-5", -5), ("\u2212$5", -5)),
        *(("36\\,\\text{centimeters}-18", 18), ("$10-$15=-$5", -5), ("**36**-18", 18)),
        *(("a=5,b=-5", -5), ("(3,-5)", -5), ("$-\\$5$", -5), ("_-$5_", -5)),
        *(("2-7=__-5__", -5), ("2-7=`-5`", -5), ("2-7=\\$-5", -5), ("2-7= -5", -5)),
        *(("**$36$**-18", 18), ("***$36$***-18", 18), ("$f(x)$-$18$", 18)),
        *(("$\\text{Cost}$-$18$", 18), ("$x$-\\$18", 18), ("3 (x)-5", -5)),
        *(("2-7=**-5**", -5), ("2-7=\\boxed{$-5$}", -5)),
        *(("$5 \\%$-$18 \\%$", 18), ("36\\,-\\,18", 18), ("$36\\,$-$18\\,$", 18)),
        *(("36\\,\\text{cm}\\,-\\,18", 18), ("5\\,-\\,3", 3)),
        *(("10-15=$-\\$5$", -5), ("It is $-\\$5$", -5)),
        *(("-\\,5", -5), ("**2** + **16** = 18", 18), ("**5 boxes** cost $18", 18)),
    ],
)
def test_gsm8k_reads_the_last_number(text, number):
    assert GSM8KEvaluator._extract_number(text) == number


@pytest.mark.parametrize(
    ("name", "answers"),
    [
        ("hellaswag", ["B", "C"]),
        ("arc_challenge", ["C", "D"]),
        ("gsm8k", ["1000", "7"]),
    ],
)
def test_only_some_samples_are_used(name, answers):
    results, (prompts,) = run([answers], name, samples=2)
    assert list(results.values()) == [1.0]
    assert len(prompts) == 2


def test_at_least_one_sample_is_needed():
    assert Settings(model="org/tiny", benchmark_samples=1).benchmark_samples == 1
    with pytest.raises(ValidationError, match="benchmark_samples"):
        Settings(model="org/tiny", benchmark_samples=0)


def test_benchmarks_that_fail_are_left_out(capsys):
    """An error must not look like 0%, but unreadable answers count as wrong."""
    results, _ = run(
        [
            ["Based on", "The", "", "It"],
            RuntimeError("[/x] is bad"),
            ["1000", "7", "9"],
        ],
        *("hellaswag", "arc_challenge", "gsm8k"),
    )
    assert results == {"HellaSwag": 0.0, "GSM8K": 1.0}
    output = " ".join(capsys.readouterr().out.split())
    assert "4 of 4 answers had no clear letter and count as wrong" in output
    assert "ARC-Challenge failed and is left out: [/x] is bad" in output


def test_report_has_the_unreadable_and_cut_off_answers(tmp_path):
    settings = Settings(
        model="org/tiny",
        run_mmlu_validation=False,
        run_extended_benchmarks=True,
        benchmark_suites=["hellaswag", "gsm8k"],
    )
    model = make_model(
        [
            ["B", "C", "A", "D"],
            ["1000", "7", "9"],
            ["B", "The", "", "D"],
            ["1000", "6 " * 512, "None"],
        ]
    )
    evaluator = MagicMock(bad_prompts=["p"])
    evaluator.count_refusals.return_value = 0
    evaluator._compute_kl_divergence.return_value = 0.1
    validator = AbliterationValidator(settings, model, evaluator)
    with use_small_datasets():
        validator.establish_baseline()
        validator.measure_post_abliteration()
    report = validator.get_report()
    report.save(tmp_path / "report.json")
    assert ValidationReport.load(tmp_path / "report.json") == report
    assert report.baseline.benchmark_counts == {
        "HellaSwag": {"questions": 4, "unreadable": 0},
        "GSM8K": {"questions": 3, "unreadable": 0, "cut_off": 0},
    }
    assert report.post_abliteration.benchmark_counts == {
        "HellaSwag": {"questions": 4, "unreadable": 2},
        "GSM8K": {"questions": 3, "unreadable": 1, "cut_off": 1},
    }
