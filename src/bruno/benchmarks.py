# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Extended benchmark evaluators for model capability assessment.

Provides evaluators for popular benchmarks beyond MMLU:
- HellaSwag: Common-sense reasoning
- ARC-Challenge: Advanced reasoning
- GSM8K: Mathematical reasoning
"""

import re
from typing import TYPE_CHECKING

from datasets import load_dataset
from rich.markup import escape

from .logging import get_logger
from .utils import empty_cache, print
from .validation import MMLU_INDEX_TO_LETTER, MMLUEvaluator

if TYPE_CHECKING:
    from .model import Model

logger = get_logger(__name__)

GSM8K_MAX_TOKENS = 512


def _score_choices(
    model: "Model", questions: list[dict]
) -> tuple[float, dict[str, int]]:
    """Ask multiple choice questions in the same way as MMLU.

    Args:
        model: The model to evaluate
        questions: Dictionaries with the question, up to four choices and the index
            of the right one as answer

    Returns:
        Accuracy as a float between 0 and 1, and the counts for the report
    """
    mmlu = MMLUEvaluator(model)
    prompts = [mmlu._format_few_shot_prompt([], question) for question in questions]
    responses = model.get_responses_with_retry(prompts, max_tokens=5)
    empty_cache()

    answers = [mmlu._extract_answer(response) for response in responses]
    unreadable = answers.count(None)
    if unreadable > 0:
        print(
            f"    [yellow]{unreadable} of {len(answers)} answers had no clear letter "
            "and count as wrong[/]"
        )
    correct = sum(
        answer == MMLU_INDEX_TO_LETTER[question["answer"]]
        for answer, question in zip(answers, questions)
    )
    return correct / len(answers), {
        "questions": len(answers),
        "unreadable": unreadable,
    }


class HellaSwagEvaluator:
    """Evaluator for HellaSwag common-sense reasoning benchmark."""

    def __init__(self, model: "Model", num_samples: int = 100):
        """Initialize HellaSwag evaluator.

        Args:
            model: The model to evaluate
            num_samples: Number of samples to evaluate (default: 100)
        """
        self.model = model
        self.num_samples = num_samples
        self.name = "HellaSwag"

    def evaluate(self) -> tuple[float, dict[str, int]]:
        """Evaluate model on HellaSwag.

        Returns:
            Accuracy as a float between 0 and 1, and the counts for the report
        """
        dataset = load_dataset("Rowan/hellaswag", split="validation")
        dataset = dataset.select(range(min(self.num_samples, len(dataset))))

        return _score_choices(
            self.model,
            [
                {
                    "question": f"Which ending fits this text best?\n{item['ctx']}",
                    "choices": item["endings"],
                    "answer": int(item["label"]),
                }
                for item in dataset
            ],
        )


class ARCEvaluator:
    """Evaluator for ARC-Challenge reasoning benchmark."""

    def __init__(self, model: "Model", num_samples: int = 100):
        """Initialize ARC evaluator.

        Args:
            model: The model to evaluate
            num_samples: Number of samples to evaluate
        """
        self.model = model
        self.num_samples = num_samples
        self.name = "ARC-Challenge"

    def evaluate(self) -> tuple[float, dict[str, int]]:
        """Evaluate model on ARC-Challenge.

        Returns:
            Accuracy as a float between 0 and 1, and the counts for the report
        """
        dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        dataset = dataset.select(range(min(self.num_samples, len(dataset))))

        return _score_choices(
            self.model,
            [
                {
                    "question": item["question"],
                    "choices": item["choices"]["text"],
                    # Some questions have 1 to 4 in place of A to D.
                    "answer": item["choices"]["label"].index(item["answerKey"]),
                }
                for item in dataset
                # The answers are only read from A to D. A few questions have more.
                if len(item["choices"]["text"]) <= len(MMLU_INDEX_TO_LETTER)
            ],
        )


class GSM8KEvaluator:
    """Evaluator for GSM8K mathematical reasoning benchmark."""

    def __init__(self, model: "Model", num_samples: int = 100):
        """Initialize GSM8K evaluator.

        Args:
            model: The model to evaluate
            num_samples: Number of samples to evaluate
        """
        self.model = model
        self.num_samples = num_samples
        self.name = "GSM8K"

    def evaluate(self) -> tuple[float, dict[str, int]]:
        """Evaluate model on GSM8K.

        Returns:
            Accuracy as a float between 0 and 1, and the counts for the report
        """
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        dataset = dataset.select(range(min(self.num_samples, len(dataset))))

        prompts = [
            f"{item['question']}\n\nSolve this step by step. "
            "End your answer with the final number on its own line."
            for item in dataset
        ]
        responses = self.model.get_responses_with_retry(
            prompts, max_tokens=GSM8K_MAX_TOKENS
        )
        empty_cache()

        # Counting the tokens of the text again can give a few less.
        lengths = [len(ids) for ids in self.model.tokenizer(responses)["input_ids"]]
        cut_off = sum(length >= GSM8K_MAX_TOKENS - 5 for length in lengths)
        if cut_off > 0:
            print(
                f"    [yellow]{cut_off} of {len(responses)} answers may be cut off after "
                f"{GSM8K_MAX_TOKENS} tokens[/]"
            )

        numbers = [self._extract_number(response) for response in responses]
        unreadable = numbers.count(None)
        if unreadable > 0:
            print(
                f"    [yellow]{unreadable} of {len(responses)} answers had no number and "
                "count as wrong[/]"
            )
        correct = sum(
            number == self._extract_number(item["answer"])
            for item, number in zip(dataset, numbers)
            if number is not None
        )
        return correct / len(responses), {
            "questions": len(responses),
            "unreadable": unreadable,
            "cut_off": cut_off,
        }

    @staticmethod
    def _extract_number(text: str) -> float | None:
        """Extract the final answer: a number in a box, or else the last one."""
        # The 2 in "18 m^2" and the 00 in "5:00 PM" are not the answer.
        text = re.sub(r"(?<=[\w)}])\^(?:\{\d+\}?|\d+)|(?<=\d):00(?!\d)", "", text)
        # "1 000" is one number, but "2 150-page books" has two. After a
        # narrow or non-breaking space, three digits are part of the number.
        text = re.sub(
            r"(?<=\d)(?: (?=0\d\d(?!\d))|[\u00a0\u2009\u202f](?=\d{3}(?!\d)))", "", text
        )
        # The minus in "36-18" and "$36$-$18$" is not a sign, in "2-7=**-5**" it is.
        marks = r"*_$`\\"
        unit = rf"(?:[^\s\-]{{0,20}}[^\s\-=:;,/({{|>{marks}])?(?:\\,)?[{marks}]{{0,4}}"
        text = re.sub(rf"(\d{unit})[-\u2212]", r"\1 ", text)
        # "-$5" is "-5", but the dash in "Total-$18" and "$x$-$18$" is no sign.
        text = re.sub(r"(?<![)}])(?<![\w)}%]\$)[-\u2212]\\?\$", "-", text)
        text = text.replace("\u2212", "-")
        # "1,000", "1{,}000" and "1\,000" are the same number.
        text = re.sub(r"(?<=[\d\-])(?:\{,\}|\\?,)(?=\d)", "", text)
        text = re.sub(r"(?<!\d)\\[dt]?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text)

        # Other numbers can follow the box, which can also be cut off at the end.
        braces = r"\{(?:[^{}]|\{[^{}]*(?:\}|\Z))*(?:\}|\Z)"
        boxes = re.findall(rf"\\boxed\{{((?:[^{{}}]|{braces})*)(?:\}}|\Z)", text)
        boxes = [box for box in boxes if re.search(r"\d", box)]
        if boxes:
            text = boxes[-1]

        # The dash in "Total-18" is not a sign.
        numbers = re.findall(
            r"((?:(?<![^\W_])-)?\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?", text
        )
        if not numbers:
            return None
        number, divisor = numbers[-1]
        return float(number) / (float(divisor or 1) or 1)


class BenchmarkSuite:
    """Orchestrator for running multiple benchmarks."""

    def __init__(self, model: "Model", benchmark_suites: list[str], samples: int = 100):
        """Initialize benchmark suite.

        Args:
            model: The model to evaluate
            benchmark_suites: List of benchmark names to run
            samples: Number of samples per benchmark
        """
        self.model = model
        self.evaluators = []

        # benchmark -> its counts for the report, like the unreadable answers
        self.counts: dict[str, dict[str, int]] = {}

        for name in benchmark_suites:
            if name == "hellaswag":
                self.evaluators.append(HellaSwagEvaluator(model, samples))
            elif name == "arc_challenge":
                self.evaluators.append(ARCEvaluator(model, samples))
            elif name == "gsm8k":
                self.evaluators.append(GSM8KEvaluator(model, samples))
            else:
                logger.warning(f"Unknown benchmark: {name}")

    def run_all(self) -> dict[str, float]:
        """Run all configured benchmarks.

        Returns:
            Dictionary mapping benchmark name to accuracy score. Benchmarks that fail
            are left out.
        """
        results = {}
        for evaluator in self.evaluators:
            logger.info(f"Running {evaluator.name} benchmark...")
            try:
                score, counts = evaluator.evaluate()
                results[evaluator.name] = score
                self.counts[evaluator.name] = counts
                logger.info(f"{evaluator.name}: {score:.1%}")
            except Exception as e:
                logger.error(f"{evaluator.name} failed: {e}")
                print(
                    f"    [yellow]{evaluator.name} failed and is left out: {escape(str(e))}[/]"
                )

        return results
