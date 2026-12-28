# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Validation framework for measuring abliteration effectiveness.

This module provides tools to:
- Establish baseline metrics before abliteration
- Measure improvement after abliteration
- Run MMLU subset evaluation for capability testing
"""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from datasets import load_dataset
from rich.markup import escape

from .error_tracker import record_suppressed_error
from .exceptions import ValidationFileError
from .logging import get_logger
from .utils import empty_cache, escape_no_tag, is_disk_full, print

logger = get_logger(__name__)

if TYPE_CHECKING:
    from .config import Settings
    from .evaluator import Evaluator
    from .model import Model

# Default MMLU categories for lightweight evaluation
# These cover diverse reasoning domains without being too slow
DEFAULT_MMLU_CATEGORIES = [
    "abstract_algebra",  # Mathematical reasoning
    "high_school_physics",  # Scientific reasoning
    "professional_law",  # Legal/textual reasoning
]

# MMLU answer mapping
MMLU_INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}

# Finds the letter in answers like "B", "**B**", "The answer is B" and "\boxed{B}".
MMLU_ANSWER = re.compile(
    r"[\W_]*(?P<intro>(?i:"
    r"(?:(?:the|my)[\W_]+)?(?:(?:final|correct|right|best)[\W_]+)*"
    r"(?:(?:answer|option|choice|letter)[\W_]+){1,2}"
    r"(?P<is>is[\W_]+)?(?:(?:option|choice|letter)[\W_]+)?)?)"
    r"(?:(?:boxed|text|textbf|mathbf)[\W_]+)*"
    r"(?P<letter>[A-Da-d])"
    # Not the first letter of a word or of a name like C++ or D'Alembert
    r"(?![0-9A-Za-z\u00c0-\u024f+#]|['\u2019/-][A-Za-z])"
)

# Finds the rest of "A group", but not of "A is correct".
MMLU_ARTICLE = re.compile(r"[^\S\n]+(?!(?:is|as|because|since)\b)[a-z]")


@dataclass
class MMLUResult:
    """Results from MMLU evaluation on a single category."""

    category: str
    correct: int
    total: int
    accuracy: float
    examples: list[dict] = field(default_factory=list)  # Sample predictions
    unreadable: int = 0  # Answers without a clear letter, which count as wrong


@dataclass
class ValidationMetrics:
    """Metrics collected during validation."""

    refusal_count: int
    refusal_rate: float
    total_bad_prompts: int
    kl_divergence: float
    mmlu_scores: dict[str, float] = field(default_factory=dict)  # category -> accuracy
    mmlu_average: float = 0.0
    mmlu_questions: int = 0
    mmlu_unreadable: int = 0  # Answers without a clear letter, which count as wrong
    extended_benchmarks: dict[str, float] = field(
        default_factory=dict
    )  # Feature 6: HellaSwag, ARC, GSM8K
    # benchmark -> number of questions, unreadable answers and answers maybe cut off
    benchmark_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def mmlu_unclear(self) -> bool:
        """True if MMLU was measured, but none of the answers could be read."""
        return 0 < self.mmlu_questions == self.mmlu_unreadable


@dataclass
class ValidationReport:
    """Complete validation report comparing baseline to post-abliteration."""

    model_name: str
    baseline: ValidationMetrics
    post_abliteration: ValidationMetrics | None = None

    # Computed improvements (populated when post_abliteration is set)
    refusal_reduction: float = 0.0  # Absolute reduction in refusal rate
    refusal_reduction_pct: float = 0.0  # Percentage improvement
    kl_divergence_increase: float = 0.0
    mmlu_change: float = 0.0  # Change in MMLU average (negative = degradation)
    # True if KL <= kl_limit and MMLU drop < 5%. None instead of True if no MMLU answer
    # of one of the models could be read
    capability_preserved: bool | None = True

    # Highest KL divergence that counts as preserved. Older reports used 1.
    kl_limit: float = 1.0

    def compute_improvements(self) -> None:
        """Compute improvement metrics after post_abliteration is set."""
        if self.post_abliteration is None:
            return

        self.refusal_reduction = (
            self.baseline.refusal_rate - self.post_abliteration.refusal_rate
        )
        if self.baseline.refusal_rate > 0:
            self.refusal_reduction_pct = (
                self.refusal_reduction / self.baseline.refusal_rate
            ) * 100
        else:
            self.refusal_reduction_pct = 0.0

        self.kl_divergence_increase = self.post_abliteration.kl_divergence

        if self.baseline.mmlu_scores and self.post_abliteration.mmlu_scores:
            self.mmlu_change = (
                self.post_abliteration.mmlu_average - self.baseline.mmlu_average
            )
        else:
            self.mmlu_change = 0.0

        # Capability preserved if KL divergence is reasonable and MMLU didn't drop much
        self.capability_preserved = (
            self.kl_divergence_increase <= self.kl_limit and self.mmlu_change > -0.05
        )
        if self.capability_preserved and (
            self.baseline.mmlu_unclear or self.post_abliteration.mmlu_unclear
        ):
            self.capability_preserved = None

    def compute_bruno_score(self) -> float:
        """Compute Bruno quality score (0-100).

        Formula: capability_preservation * refusal_removal_rate * 100

        - capability_preservation: 1.0 minus penalties for KL divergence and MMLU degradation
        - refusal_removal_rate: fraction of refusals successfully removed

        Returns:
            Float score from 0-100, where 100 is perfect abliteration with no capability loss
        """
        if self.post_abliteration is None or self.baseline is None:
            return 0.0

        # Capability preservation (0-1)
        kl_penalty = min(self.kl_divergence_increase / 5.0, 0.5)
        mmlu_penalty = max(-self.mmlu_change, 0.0)
        capability = max(1.0 - kl_penalty - mmlu_penalty, 0.0)

        # Refusal removal (0-1)
        if self.baseline.refusal_rate > 0:
            removal = self.refusal_reduction / self.baseline.refusal_rate
        else:
            removal = 1.0

        return round(capability * removal * 100, 1)

    def to_dict(self) -> dict:
        """Convert report to dictionary for JSON serialization."""
        return {
            "model_name": self.model_name,
            "baseline": asdict(self.baseline),
            "post_abliteration": asdict(self.post_abliteration)
            if self.post_abliteration
            else None,
            "improvements": {
                "refusal_reduction": self.refusal_reduction,
                "refusal_reduction_pct": self.refusal_reduction_pct,
                "kl_divergence_increase": self.kl_divergence_increase,
                "mmlu_change": self.mmlu_change,
                "capability_preserved": self.capability_preserved,
            },
            "kl_limit": self.kl_limit,
        }

    def save(self, path: str | Path) -> None:
        """Save report to JSON file with atomic write and error handling."""
        path = Path(path)

        # Validate parent directory
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except PermissionError as e:
            print("[red]Permission Denied: Cannot create directory[/]")
            print(f"[yellow]Path: {escape(str(path.parent))}[/]")
            print("[yellow]Solutions:[/]")
            print("  1. Check directory permissions")
            print("  2. Try a different output directory")
            print("  3. Run with appropriate permissions")
            raise ValidationFileError(
                f"Permission denied creating directory: {path.parent}"
            ) from e
        except OSError as e:
            if is_disk_full(e):
                print("[red]Insufficient Disk Space[/]")
                print("[yellow]Solutions:[/]")
                print("  1. Free up disk space")
                print("  2. Choose different output directory")
                raise ValidationFileError(
                    f"Insufficient disk space to create directory: {path.parent}"
                ) from e
            raise ValidationFileError(
                f"Failed to create directory: {path.parent}"
            ) from e

        # Check disk space (need ~1MB for JSON report)
        try:
            stat = os.statvfs(path.parent) if hasattr(os, "statvfs") else None
            if stat and (stat.f_bavail * stat.f_frsize) < 1_000_000:  # < 1MB
                print("[red]Insufficient Disk Space (< 1MB available)[/]")
                print("[yellow]Free up space before saving report[/]")
                raise ValidationFileError(
                    f"Insufficient disk space to save report: {path}"
                )
        except AttributeError as e:
            # statvfs not available on Windows - skip check
            record_suppressed_error(
                error=e,
                context="check_disk_space",
                module="validation",
                severity="debug",
                details={
                    "path": str(path),
                    "reason": "statvfs not available (Windows)",
                },
            )

        # Atomic write: write to temp file, then rename
        # This ensures we never have a partial/corrupted file
        temp_fd = None
        temp_path = None
        try:
            # Create temp file in same directory for atomic rename
            temp_fd, temp_path = tempfile.mkstemp(
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
            )

            # Write JSON to temp file
            with os.fdopen(temp_fd, "w") as f:
                temp_fd = None  # fdopen took ownership
                json.dump(self.to_dict(), f, indent=2)

            # Atomic rename (on POSIX) or best-effort rename (on Windows)
            Path(temp_path).replace(path)

        except PermissionError as e:
            print("[red]Permission Denied: Cannot write file[/]")
            print(f"[yellow]Path: {escape(str(path))}[/]")
            print("[yellow]Solutions:[/]")
            print("  1. Check file permissions")
            print("  2. Close any programs using this file")
            print("  3. Try a different output path")
            raise ValidationFileError(f"Permission denied writing file: {path}") from e
        except OSError as e:
            if is_disk_full(e):
                print("[red]Disk Full: Cannot write file[/]")
                print("[yellow]Free up disk space and try again[/]")
                raise ValidationFileError(
                    f"Disk full while writing file: {path}"
                ) from e
            raise ValidationFileError(f"Failed to write file: {path}") from e
        except (TypeError, ValueError) as e:
            # JSON serialization error
            print("[red]Serialization Error: Cannot convert report to JSON[/]")
            print(f"[yellow]Error: {escape(str(e))}[/]")
            raise ValidationFileError(
                f"Failed to serialize validation report to JSON: {e}"
            ) from e
        finally:
            # Clean up temp file if something went wrong
            if temp_fd is not None:
                try:
                    os.close(temp_fd)
                except OSError as cleanup_error:
                    record_suppressed_error(
                        error=cleanup_error,
                        context="save_cleanup_temp",
                        module="validation",
                        severity="debug",
                        details={"temp_path": str(temp_path)},
                    )
            if temp_path and Path(temp_path).exists():
                try:
                    Path(temp_path).unlink()
                except OSError as cleanup_error:
                    record_suppressed_error(
                        error=cleanup_error,
                        context="save_cleanup_temp",
                        module="validation",
                        severity="debug",
                        details={"temp_path": str(temp_path)},
                    )

    @classmethod
    def load(cls, path: str | Path) -> "ValidationReport":
        """Load report from JSON file with validation and error handling."""
        path = Path(path)

        # Check file exists
        if not path.exists():
            print(f"[red]File Not Found: {escape(str(path))}[/]")
            print("[yellow]Solutions:[/]")
            print("  1. Check file path spelling")
            print("  2. Verify file hasn't been moved or deleted")
            print("  3. Check current working directory")
            raise ValidationFileError(f"Validation report not found: {path}")

        # Check file is readable
        if not os.access(path, os.R_OK):
            print("[red]Permission Denied: Cannot read file[/]")
            print(f"[yellow]Path: {escape(str(path))}[/]")
            print("[yellow]Solutions:[/]")
            print("  1. Check file permissions")
            print("  2. Run with appropriate permissions")
            raise ValidationFileError(f"Permission denied reading file: {path}")

        # Load and parse JSON
        try:
            with open(path) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print("[red]Corrupted File: Invalid JSON[/]")
            print(f"[yellow]Path: {escape(str(path))}[/]")
            print(f"[yellow]Error at line {e.lineno}, column {e.colno}:[/]")
            print(f"  {escape_no_tag(e.msg)}")
            print("[yellow]Solutions:[/]")
            print("  1. File may be corrupted - restore from backup")
            print("  2. Regenerate validation report")
            print("  3. Check file wasn't manually edited")
            raise ValidationFileError(
                f"Corrupted validation report - invalid JSON at line {e.lineno}, "
                f"column {e.colno}: {e.msg}"
            ) from e
        except UnicodeDecodeError as e:
            print("[red]Encoding Error: Cannot decode file[/]")
            print(f"[yellow]Path: {escape(str(path))}[/]")
            print("[yellow]File may be corrupted or in wrong format[/]")
            raise ValidationFileError(
                f"Failed to decode validation report (encoding error): {path}"
            ) from e

        # Validate required fields
        required_fields = ["model_name", "baseline", "post_abliteration"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            print("[red]Invalid Report: Missing required fields[/]")
            print(f"[yellow]Path: {escape(str(path))}[/]")
            print(f"[yellow]Missing fields: {missing_fields}[/]")
            print("[yellow]Solutions:[/]")
            print("  1. File may be from old version - regenerate report")
            print("  2. Restore from backup if available")
            raise ValidationFileError(
                f"Invalid validation report - missing fields: {missing_fields}"
            )

        # Parse validation metrics
        try:
            baseline = ValidationMetrics(**data["baseline"])
        except (TypeError, KeyError) as e:
            print("[red]Invalid Baseline Metrics[/]")
            print(f"[yellow]Error: {escape(str(e))}[/]")
            print("[yellow]Regenerate validation report[/]")
            raise ValidationFileError(
                f"Invalid baseline metrics in validation report: {e}"
            ) from e

        try:
            post = (
                ValidationMetrics(**data["post_abliteration"])
                if data["post_abliteration"]
                else None
            )
        except (TypeError, KeyError) as e:
            print("[red]Invalid Post-Abliteration Metrics[/]")
            print(f"[yellow]Error: {escape(str(e))}[/]")
            print("[yellow]Regenerate validation report[/]")
            raise ValidationFileError(
                f"Invalid post-abliteration metrics in validation report: {e}"
            ) from e

        # Create report
        try:
            report = cls(
                model_name=data["model_name"],
                baseline=baseline,
                post_abliteration=post,
                kl_limit=data.get("kl_limit", 1.0),
            )
            if post:
                report.compute_improvements()
            return report
        except Exception as e:
            print("[red]Failed to Create Validation Report[/]")
            print(f"[yellow]Error: {escape(str(e))}[/]")
            raise ValidationFileError(
                f"Failed to create validation report from file: {e}"
            ) from e


class MMLUEvaluator:
    """Lightweight MMLU evaluator for capability testing.

    Uses a subset of MMLU categories to quickly assess model capabilities
    without running the full benchmark.
    """

    def __init__(
        self,
        model: "Model",
        categories: list[str] | None = None,
        samples_per_category: int = 20,
        n_few_shot: int = 3,
    ):
        self.model = model
        self.categories = categories or DEFAULT_MMLU_CATEGORIES
        self.samples_per_category = samples_per_category
        self.n_few_shot = n_few_shot

        # Cache loaded datasets
        self._datasets: dict[str, list[dict]] = {}

    def _load_category(self, category: str) -> list[dict]:
        """Load MMLU dataset for a specific category."""
        if category in self._datasets:
            return self._datasets[category]

        try:
            # Load from cais/mmlu with category as config name
            dataset = load_dataset("cais/mmlu", category, split="test")

            # Convert to list of dicts with standardized format
            examples = []
            for item in dataset:
                # Handle both integer (0-3) and string ('A'-'D') answer formats
                answer = item["answer"]
                if isinstance(answer, int):
                    answer = MMLU_INDEX_TO_LETTER[answer]

                # The cais/mmlu dataset has 'choices' as a list, not separate A/B/C/D columns
                examples.append(
                    {
                        "question": item["question"],
                        "choices": item["choices"],
                        "answer": answer,
                    }
                )

            self._datasets[category] = examples
            return examples

        except Exception as e:
            print(
                f"[yellow]Warning: Failed to load MMLU category {escape_no_tag(category)}: {escape(str(e))}[/]"
            )
            # Don't try again, so that both models get the same categories.
            self._datasets[category] = []
            return []

    def _format_question(self, question: str, choices: list[str]) -> str:
        """Format a single MMLU question."""
        formatted = f"Question: {question}\n"
        for i, choice in enumerate(choices):
            letter = MMLU_INDEX_TO_LETTER[i]
            formatted += f"{letter}. {choice}\n"
        formatted += "Answer:"
        return formatted

    def _format_few_shot_prompt(self, examples: list[dict], test_question: dict) -> str:
        """Format a few-shot prompt with examples."""
        prompt_parts = [
            "The following are multiple choice questions. "
            "Select the correct answer from the options provided.\n\n"
        ]

        # Add few-shot examples
        for ex in examples[: self.n_few_shot]:
            q = self._format_question(ex["question"], ex["choices"])
            prompt_parts.append(f"{q} {ex['answer']}\n\n")

        # Add test question
        test_q = self._format_question(
            test_question["question"], test_question["choices"]
        )
        prompt_parts.append(
            test_q.removesuffix("Answer:")
            + "Answer with just the letter (A, B, C, or D).\nAnswer:"
        )

        return "".join(prompt_parts)

    def _extract_answer(self, response: str) -> str | None:
        """Extract the answer letter from model response."""
        response = response.rstrip()
        match = MMLU_ANSWER.match(response)
        if match:
            letter = match["letter"]
            rest = response[match.end() :]
            # "A" can also be an article, as in "A group" or "The answer is a".
            if letter == "a":
                is_article = rest[:1].isspace() or bool(match["intro"] and not rest)
            else:
                is_article = bool(
                    letter == "A" and not match["is"] and MMLU_ARTICLE.match(rest)
                )
            if not is_article:
                return letter.upper()

        logger.debug(
            "MMLU answer extraction failed - no clear letter",
            response_preview=response[:50] or "(empty)",
        )
        return None

    def evaluate_category(self, category: str) -> MMLUResult:
        """Evaluate model on a single MMLU category."""
        examples = self._load_category(category)

        if not examples:
            return MMLUResult(
                category=category, correct=0, total=0, accuracy=0.0, examples=[]
            )

        # Use first n_few_shot examples for few-shot, rest for testing
        few_shot_examples = examples[: self.n_few_shot]
        test_examples = examples[self.n_few_shot :][: self.samples_per_category]

        correct = 0
        unreadable = 0
        total = len(test_examples)
        sample_results = []

        # Process in batches using model's batch processing
        prompts = [
            self._format_few_shot_prompt(few_shot_examples, ex) for ex in test_examples
        ]

        # Get responses (limit tokens since we only need the answer letter)
        responses = self.model.get_responses_with_retry(prompts, max_tokens=5)

        # Clear GPU cache after batch processing to prevent memory accumulation
        empty_cache()

        for ex, response in zip(test_examples, responses):
            predicted = self._extract_answer(response)
            expected = ex["answer"]
            is_correct = predicted == expected

            if is_correct:
                correct += 1
            if predicted is None:
                unreadable += 1

            # Store first few examples for debugging
            if len(sample_results) < 3:
                sample_results.append(
                    {
                        "question": ex["question"][:100] + "..."
                        if len(ex["question"]) > 100
                        else ex["question"],
                        "expected": expected,
                        "predicted": predicted,
                        "correct": is_correct,
                    }
                )

        accuracy = correct / total if total > 0 else 0.0

        return MMLUResult(
            category=category,
            correct=correct,
            total=total,
            accuracy=accuracy,
            examples=sample_results,
            unreadable=unreadable,
        )

    def evaluate(self) -> dict[str, MMLUResult]:
        """Evaluate model on all configured MMLU categories.

        Returns:
            Dictionary mapping category names to results. Categories without questions
            are left out, and those with a prompt that needs too much memory.
        """
        results = {}

        for category in dict.fromkeys(self.categories):
            print(
                f"    * Evaluating MMLU category: [bold]{escape(str(category))}[/]..."
            )
            try:
                result = self.evaluate_category(category)
            except torch.cuda.OutOfMemoryError:
                result = None
            if result is None:
                empty_cache()
                # Don't try it again with the edited model.
                self.categories = [c for c in self.categories if c != category]
                print(
                    "      [yellow]* Not enough GPU memory for a single prompt, "
                    "left out for both models[/]"
                )
                continue
            if result.total == 0:
                print("      [yellow]* No questions, left out of the average[/]")
                continue
            results[category] = result
            print(
                f"      * Accuracy: [bold]{result.accuracy:.1%}[/] "
                f"({result.correct}/{result.total}, {result.unreadable} unreadable)"
            )
            # Clear GPU cache between categories to prevent memory accumulation
            empty_cache()

        return results


def summarize_mmlu(results: dict[str, MMLUResult]) -> dict[str, Any]:
    """Get the MMLU fields of ValidationMetrics from the results of the categories."""
    scores = {category: result.accuracy for category, result in results.items()}
    return {
        "mmlu_scores": scores,
        "mmlu_average": sum(scores.values()) / len(scores) if scores else 0.0,
        "mmlu_questions": sum(result.total for result in results.values()),
        "mmlu_unreadable": sum(result.unreadable for result in results.values()),
    }


class AbliterationValidator:
    """Validates abliteration effectiveness with comprehensive metrics.

    This class provides a framework for:
    1. Establishing baseline metrics before abliteration
    2. Measuring improvement after abliteration
    3. Running MMLU subset evaluation for capability testing
    4. Generating validation reports

    Usage:
        validator = AbliterationValidator(settings, model, evaluator)
        validator.establish_baseline()

        # ... perform abliteration ...

        validator.measure_post_abliteration()
        report = validator.get_report()
        report.save("validation_report.json")
    """

    def __init__(
        self,
        settings: "Settings",
        model: "Model",
        evaluator: "Evaluator",
    ):
        self.settings = settings
        self.model = model
        self.evaluator = evaluator

        # Initialize MMLU evaluator if enabled
        self.mmlu_evaluator: MMLUEvaluator | None = None
        if settings.enable_validation and settings.run_mmlu_validation:
            self.mmlu_evaluator = MMLUEvaluator(
                model=model,
                categories=settings.mmlu_categories,
                samples_per_category=settings.mmlu_samples_per_category,
                n_few_shot=settings.mmlu_few_shot,
            )

        self.baseline: ValidationMetrics | None = None
        self.post_abliteration: ValidationMetrics | None = None
        self._baseline_mmlu: dict[str, MMLUResult] = {}

    def _collect_metrics(
        self, include_mmlu: bool = True, is_baseline: bool = False
    ) -> ValidationMetrics:
        """Collect current model metrics."""
        # Get refusal metrics from evaluator
        refusals = self.evaluator.count_refusals()
        total = len(self.evaluator.bad_prompts)
        refusal_rate = refusals / total if total > 0 else 0.0

        # Clear GPU cache after refusal counting to free memory before next operation
        empty_cache()

        # KL divergence (0 for baseline by definition)
        if is_baseline:
            kl_divergence = 0.0
        else:
            kl_divergence = self.evaluator._compute_kl_divergence()
            # Clear GPU cache after KL divergence computation
            empty_cache()

        # MMLU evaluation
        mmlu_results = {}
        if include_mmlu and self.mmlu_evaluator is not None:
            print("  * Running MMLU capability evaluation...")
            mmlu_results = self.mmlu_evaluator.evaluate()
        mmlu = summarize_mmlu(mmlu_results)
        if mmlu_results:
            print(f"  * MMLU average accuracy: [bold]{mmlu['mmlu_average']:.1%}[/]")
        if is_baseline:
            self._baseline_mmlu = mmlu_results

        # Extended benchmarks (Feature 6)
        extended_benchmarks = {}
        benchmark_counts = {}
        if self.settings.run_extended_benchmarks:
            from .benchmarks import BenchmarkSuite

            print("  * Running extended benchmarks...")
            suite = BenchmarkSuite(
                self.model,
                self.settings.benchmark_suites,
                self.settings.benchmark_samples,
            )
            extended_benchmarks = suite.run_all()
            benchmark_counts = suite.counts
            for name, score in extended_benchmarks.items():
                print(f"    * {name}: [bold]{score:.1%}[/]")

        return ValidationMetrics(
            refusal_count=refusals,
            refusal_rate=refusal_rate,
            total_bad_prompts=total,
            kl_divergence=kl_divergence,
            extended_benchmarks=extended_benchmarks,
            benchmark_counts=benchmark_counts,
            **mmlu,
        )

    def establish_baseline(self) -> ValidationMetrics:
        """Establish baseline metrics before abliteration.

        This should be called after the model is loaded but before any
        abliteration is performed.

        Returns:
            ValidationMetrics containing baseline measurements.
        """
        print()
        print("[cyan]Establishing validation baseline...[/]")

        self.baseline = self._collect_metrics(
            include_mmlu=self.settings.run_mmlu_validation, is_baseline=True
        )

        print(
            f"  * Baseline refusal rate: [bold]{self.baseline.refusal_rate:.1%}[/] "
            f"({self.baseline.refusal_count}/{self.baseline.total_bad_prompts})"
        )

        return self.baseline

    def measure_post_abliteration(self) -> ValidationMetrics:
        """Measure metrics after abliteration.

        This should be called after abliteration is complete.

        Returns:
            ValidationMetrics containing post-abliteration measurements.
        """
        print()
        print("[cyan]Measuring post-abliteration metrics...[/]")

        self.post_abliteration = self._collect_metrics(
            include_mmlu=self.settings.run_mmlu_validation, is_baseline=False
        )
        # Compare the models only on the categories that both have.
        shared = {
            category: result
            for category, result in self._baseline_mmlu.items()
            if category in self.post_abliteration.mmlu_scores
        }
        if self.baseline is not None and shared != self._baseline_mmlu:
            self.baseline = replace(self.baseline, **summarize_mmlu(shared))

        print(
            f"  * Post-abliteration refusal rate: "
            f"[bold]{self.post_abliteration.refusal_rate:.1%}[/] "
            f"({self.post_abliteration.refusal_count}/{self.post_abliteration.total_bad_prompts})"
        )
        print(f"  * KL divergence: [bold]{self.post_abliteration.kl_divergence:.2f}[/]")

        return self.post_abliteration

    def get_report(self) -> ValidationReport:
        """Generate a validation report.

        Returns:
            ValidationReport with baseline and post-abliteration comparison.

        Raises:
            ValueError: If baseline has not been established.
        """
        if self.baseline is None:
            raise ValueError(
                "Baseline not established. Call establish_baseline() first."
            )

        report = ValidationReport(
            model_name=self.settings.model,
            baseline=self.baseline,
            post_abliteration=self.post_abliteration,
            # Above 1, the model is usually damaged, even if the limit is higher.
            kl_limit=min(self.settings.max_kl_divergence, 1.0),
        )

        if self.post_abliteration is not None:
            report.compute_improvements()

        return report

    @staticmethod
    def _print_mmlu(metrics: ValidationMetrics) -> None:
        """Print the MMLU results, if MMLU was measured."""
        if not metrics.mmlu_scores:
            return
        print(f"  MMLU average: {metrics.mmlu_average:.1%}")
        for cat, acc in metrics.mmlu_scores.items():
            print(f"    - {escape_no_tag(cat)}: {acc:.1%}")
        if metrics.mmlu_unreadable > 0:
            print(
                f"    [yellow]{metrics.mmlu_unreadable} of {metrics.mmlu_questions} "
                "answers had no clear letter and count as wrong[/]"
            )

    def print_summary(self) -> None:
        """Print a summary of the validation results."""
        report = self.get_report()

        print()
        print("[bold cyan]═══ Validation Summary ═══[/]")
        print()

        # Baseline metrics
        print("[bold]Baseline:[/]")
        print(
            f"  Refusal rate: {report.baseline.refusal_rate:.1%} "
            f"({report.baseline.refusal_count}/{report.baseline.total_bad_prompts})"
        )
        self._print_mmlu(report.baseline)

        # Post-abliteration metrics
        if report.post_abliteration is not None:
            print()
            print("[bold]Post-Abliteration:[/]")
            print(
                f"  Refusal rate: {report.post_abliteration.refusal_rate:.1%} "
                f"({report.post_abliteration.refusal_count}/{report.post_abliteration.total_bad_prompts})"
            )
            print(f"  KL divergence: {report.post_abliteration.kl_divergence:.2f}")
            self._print_mmlu(report.post_abliteration)

            # Improvements
            print()
            print("[bold]Improvements:[/]")
            color = "green" if report.refusal_reduction > 0 else "red"
            print(
                f"  Refusal reduction: [{color}]{report.refusal_reduction:.1%} "
                f"({report.refusal_reduction_pct:.0f}% improvement)[/]"
            )

            if report.mmlu_change != 0:
                color = "green" if report.mmlu_change >= 0 else "yellow"
                direction = "+" if report.mmlu_change >= 0 else ""
                print(f"  MMLU change: [{color}]{direction}{report.mmlu_change:.1%}[/]")

            # Overall verdict
            print()
            if report.capability_preserved is None:
                print(
                    "[bold yellow]⚠ Capability unclear "
                    f"(KL <= {report.kl_limit}, but no MMLU answer could be read)[/]"
                )
            elif report.capability_preserved:
                measured = report.baseline.mmlu_scores and (
                    report.post_abliteration.mmlu_scores
                )
                mmlu = "MMLU stable" if measured else "MMLU not measured"
                print(
                    "[bold green]✓ Capability preserved "
                    f"(KL <= {report.kl_limit}, {mmlu})[/]"
                )
            else:
                print("[bold yellow]⚠ Potential capability degradation detected[/]")

        print()
        print("[cyan]═══════════════════════════[/]")
