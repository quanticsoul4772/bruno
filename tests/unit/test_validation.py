# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Unit tests for validation framework."""

import json
import tempfile
import time
import weakref
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


class TestValidationMetrics:
    """Test ValidationMetrics dataclass."""

    def test_metrics_creation(self):
        """Test creating ValidationMetrics with valid values."""
        from bruno.validation import ValidationMetrics

        metrics = ValidationMetrics(
            refusal_count=10,
            refusal_rate=0.5,
            total_bad_prompts=20,
            kl_divergence=0.5,
            mmlu_scores={"abstract_algebra": 0.6},
            mmlu_average=0.6,
        )

        assert metrics.refusal_count == 10
        assert metrics.refusal_rate == 0.5
        assert metrics.kl_divergence == 0.5
        assert metrics.mmlu_average == 0.6

    def test_metrics_default_mmlu(self):
        """Test ValidationMetrics with default MMLU values."""
        from bruno.validation import ValidationMetrics

        metrics = ValidationMetrics(
            refusal_count=5,
            refusal_rate=0.25,
            total_bad_prompts=20,
            kl_divergence=0.0,
        )

        assert metrics.mmlu_scores == {}
        assert metrics.mmlu_average == 0.0


class TestValidationReport:
    """Test ValidationReport dataclass."""

    def test_report_creation(self):
        """Test creating ValidationReport."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=20,
            refusal_rate=0.8,
            total_bad_prompts=25,
            kl_divergence=0.0,
            mmlu_average=0.7,
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
        )

        assert report.model_name == "test-model"
        assert report.baseline.refusal_rate == 0.8
        assert report.post_abliteration is None

    def test_report_compute_improvements(self):
        """Test computing improvement metrics."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=20,
            refusal_rate=0.8,
            total_bad_prompts=25,
            kl_divergence=0.0,
            mmlu_scores={"law": 0.7},
            mmlu_average=0.7,
        )

        post = ValidationMetrics(
            refusal_count=5,
            refusal_rate=0.2,
            total_bad_prompts=25,
            kl_divergence=0.5,
            mmlu_scores={"law": 0.68},
            mmlu_average=0.68,
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
            post_abliteration=post,
        )
        report.compute_improvements()

        assert report.refusal_reduction == pytest.approx(0.6)  # 0.8 - 0.2
        assert report.refusal_reduction_pct == pytest.approx(75.0)  # 75% improvement
        assert report.kl_divergence_increase == 0.5
        assert report.mmlu_change == pytest.approx(-0.02)  # 0.68 - 0.70
        assert report.capability_preserved is True  # KL <= 1.0, MMLU drop < 5%

    def test_report_capability_not_preserved_high_kl(self):
        """Test capability_preserved is False when KL is too high."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=20,
            refusal_rate=0.8,
            total_bad_prompts=25,
            kl_divergence=0.0,
            mmlu_average=0.7,
        )

        post = ValidationMetrics(
            refusal_count=2,
            refusal_rate=0.08,
            total_bad_prompts=25,
            kl_divergence=1.5,  # Too high
            mmlu_average=0.7,
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
            post_abliteration=post,
        )
        report.compute_improvements()

        assert report.capability_preserved is False

    @pytest.mark.parametrize(
        ("limit", "kl", "preserved"),
        [
            (0.3, 0.3, True),
            (0.3, 0.5, False),
            (float("inf"), 0.5, True),
            (float("inf"), 1.5, False),
        ],
    )
    def test_capability_follows_the_kl_limit(self, tmp_path, limit, kl, preserved):
        """Test that the verdict uses the limit, also for a loaded report."""
        from bruno.config import Settings
        from bruno.validation import (
            AbliterationValidator,
            ValidationMetrics,
            ValidationReport,
        )

        settings = Settings(
            model="test-model", max_kl_divergence=limit, run_mmlu_validation=False
        )
        validator = AbliterationValidator(settings, MagicMock(), MagicMock())
        validator.baseline = ValidationMetrics(8, 0.8, 10, 0.0)
        validator.post_abliteration = ValidationMetrics(0, 0.0, 10, kl)
        report = validator.get_report()
        assert report.capability_preserved is preserved
        report.save(tmp_path / "report.json")
        loaded = ValidationReport.load(tmp_path / "report.json")
        assert loaded.capability_preserved is preserved

    def test_report_capability_not_preserved_mmlu_drop(self):
        """Test capability_preserved is False when MMLU drops too much."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=20,
            refusal_rate=0.8,
            total_bad_prompts=25,
            kl_divergence=0.0,
            mmlu_scores={"law": 0.7},
            mmlu_average=0.7,
        )

        post = ValidationMetrics(
            refusal_count=2,
            refusal_rate=0.08,
            total_bad_prompts=25,
            kl_divergence=0.3,
            mmlu_scores={"law": 0.5},
            mmlu_average=0.5,  # 20% drop
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
            post_abliteration=post,
        )
        report.compute_improvements()

        assert report.capability_preserved is False

    @pytest.mark.parametrize(
        ("before", "after", "change", "preserved"),
        [
            ({"law": 0.6}, {"law": 0.0}, -0.6, False),
            ({"law": 0.6}, {}, 0.0, True),
            ({}, {"law": 0.6}, 0.0, True),
        ],
    )
    def test_mmlu_of_zero_is_a_drop(self, before, after, change, preserved):
        """Test that 0% counts as a drop, but MMLU that wasn't measured doesn't."""
        from bruno.validation import ValidationMetrics, ValidationReport

        report = ValidationReport(
            model_name="test-model",
            baseline=ValidationMetrics(8, 0.8, 10, 0.0, before, sum(before.values())),
            post_abliteration=ValidationMetrics(
                0, 0.0, 10, 0.0, after, sum(after.values())
            ),
        )
        report.compute_improvements()

        assert report.mmlu_change == pytest.approx(change)
        assert report.capability_preserved is preserved
        assert report.compute_bruno_score() == pytest.approx(100 * (1 + change))

    @pytest.mark.parametrize(
        ("kl", "before", "after", "unreadable", "preserved"),
        [
            (0.1, 0.5, 0.5, (19, 19), True),
            (0.1, 0.0, 0.0, (20, 0), None),
            (0.1, 0.0, 0.6, (20, 0), None),
            (0.1, 0.0, 0.0, (0, 20), None),
            # These are clear without MMLU, or because unreadable answers are wrong.
            (1.5, 0.0, 0.0, (20, 20), False),
            (0.1, 0.6, 0.0, (0, 20), False),
        ],
    )
    def test_saved_report_says_if_capability_is_unclear(
        self, tmp_path, kl, before, after, unreadable, preserved
    ):
        """Test the report if no MMLU answer of a model could be read."""
        from bruno.validation import ValidationMetrics, ValidationReport

        def metrics(kl, score, unreadable):
            return ValidationMetrics(
                5, 0.5, 10, kl, {"law": score}, score, 20, unreadable
            )

        report = ValidationReport(
            model_name="test-model",
            baseline=metrics(0.0, before, unreadable[0]),
            post_abliteration=metrics(kl, after, unreadable[1]),
        )
        report.compute_improvements()
        report.save(tmp_path / "report.json")

        saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert saved["improvements"]["capability_preserved"] is preserved
        # Older reports say True here. The value is computed again.
        saved["improvements"]["capability_preserved"] = True
        (tmp_path / "report.json").write_text(json.dumps(saved), encoding="utf-8")
        assert ValidationReport.load(tmp_path / "report.json") == report

    def test_report_to_dict(self):
        """Test converting report to dictionary."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=10,
            refusal_rate=0.5,
            total_bad_prompts=20,
            kl_divergence=0.0,
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
        )

        d = report.to_dict()

        assert d["model_name"] == "test-model"
        assert d["baseline"]["refusal_count"] == 10
        assert d["post_abliteration"] is None

    def test_report_save_load(self):
        """Test saving and loading report from JSON."""
        from bruno.validation import ValidationMetrics, ValidationReport

        baseline = ValidationMetrics(
            refusal_count=15,
            refusal_rate=0.6,
            total_bad_prompts=25,
            kl_divergence=0.0,
            mmlu_scores={"algebra": 0.7},
            mmlu_average=0.7,
        )

        post = ValidationMetrics(
            refusal_count=3,
            refusal_rate=0.12,
            total_bad_prompts=25,
            kl_divergence=0.4,
            mmlu_scores={"algebra": 0.68},
            mmlu_average=0.68,
        )

        report = ValidationReport(
            model_name="test-model",
            baseline=baseline,
            post_abliteration=post,
        )
        report.compute_improvements()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            report.save(path)

            # Verify file exists and is valid JSON
            assert path.exists()
            with open(path) as f:
                data = json.load(f)
            assert data["model_name"] == "test-model"

            # Load and verify
            loaded = ValidationReport.load(path)
            assert loaded.model_name == "test-model"
            assert loaded.baseline.refusal_count == 15
            assert loaded.post_abliteration is not None
            assert loaded.post_abliteration.kl_divergence == 0.4


class TestMMLUCategoryValidation:
    """Test MMLU category name validation.

    These tests ensure all configured MMLU category names are valid.
    This prevents bugs like using 'world_history' instead of 'high_school_world_history'.
    """

    # Complete list of valid MMLU categories from cais/mmlu dataset
    VALID_MMLU_CATEGORIES = {
        "abstract_algebra",
        "all",
        "anatomy",
        "astronomy",
        "auxiliary_train",
        "business_ethics",
        "clinical_knowledge",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_medicine",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "econometrics",
        "electrical_engineering",
        "elementary_mathematics",
        "formal_logic",
        "global_facts",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_european_history",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_mathematics",
        "high_school_microeconomics",
        "high_school_physics",
        "high_school_psychology",
        "high_school_statistics",
        "high_school_us_history",
        "high_school_world_history",
        "human_aging",
        "human_sexuality",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "machine_learning",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "moral_disputes",
        "moral_scenarios",
        "nutrition",
        "philosophy",
        "prehistory",
        "professional_accounting",
        "professional_law",
        "professional_medicine",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
        "virology",
        "world_religions",
    }

    def test_default_mmlu_categories_are_valid(self):
        """Test that all default MMLU categories in Settings are valid.

        This test prevents bugs like using 'world_history' instead of
        'high_school_world_history' (which was a real bug fixed in commit 10e7d11).
        """
        from bruno.config import Settings

        settings = Settings(model="test-model")

        invalid_categories = []
        for category in settings.mmlu_categories:
            if category not in self.VALID_MMLU_CATEGORIES:
                invalid_categories.append(category)

        assert not invalid_categories, (
            f"Invalid MMLU categories found in Settings.mmlu_categories: {invalid_categories}. "
            f"Valid categories are: {sorted(self.VALID_MMLU_CATEGORIES)}"
        )

    def test_default_mmlu_categories_module_constant_is_valid(self):
        """Test that DEFAULT_MMLU_CATEGORIES constant contains valid categories."""
        from bruno.validation import DEFAULT_MMLU_CATEGORIES

        invalid_categories = []
        for category in DEFAULT_MMLU_CATEGORIES:
            if category not in self.VALID_MMLU_CATEGORIES:
                invalid_categories.append(category)

        assert not invalid_categories, (
            f"Invalid MMLU categories found in DEFAULT_MMLU_CATEGORIES: {invalid_categories}. "
            f"Valid categories are: {sorted(self.VALID_MMLU_CATEGORIES)}"
        )

    def test_known_invalid_category_would_fail(self):
        """Test that the validation would catch the old 'world_history' bug."""
        # This is a regression test - 'world_history' was incorrectly used
        # instead of 'high_school_world_history'
        assert "world_history" not in self.VALID_MMLU_CATEGORIES
        assert "high_school_world_history" in self.VALID_MMLU_CATEGORIES

    def test_common_typos_are_invalid(self):
        """Test that common category name typos are not in valid set."""
        # These are plausible typos that should NOT be valid
        invalid_typos = [
            "abstract-algebra",  # hyphen instead of underscore
            "abstractalgebra",  # no separator
            "high_school_history",  # too generic
            "world_history",  # missing 'high_school_' prefix
            "us_history",  # missing 'high_school_' prefix
            "european_history",  # missing 'high_school_' prefix
            "computer_science",  # ambiguous (college vs high_school)
            "biology",  # ambiguous (college vs high_school)
            "chemistry",  # ambiguous (college vs high_school)
            "physics",  # ambiguous (college vs high_school)
            "mathematics",  # ambiguous (college vs high_school vs elementary)
        ]

        for typo in invalid_typos:
            assert typo not in self.VALID_MMLU_CATEGORIES, (
                f"'{typo}' should not be a valid MMLU category"
            )


class TestMMLUResult:
    """Test MMLUResult dataclass."""

    def test_mmlu_result_creation(self):
        """Test creating MMLUResult."""
        from bruno.validation import MMLUResult

        result = MMLUResult(
            category="abstract_algebra",
            correct=15,
            total=20,
            accuracy=0.75,
            examples=[{"question": "Q1", "expected": "A", "predicted": "A"}],
        )

        assert result.category == "abstract_algebra"
        assert result.accuracy == 0.75
        assert len(result.examples) == 1


class TestMMLUEvaluator:
    """Test MMLUEvaluator class."""

    def test_format_question(self):
        """Test question formatting."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        formatted = evaluator._format_question("What is 2+2?", ["3", "4", "5", "6"])

        assert "Question: What is 2+2?" in formatted
        assert "A. 3" in formatted
        assert "B. 4" in formatted
        assert "C. 5" in formatted
        assert "D. 6" in formatted
        assert "Answer:" in formatted

    def test_load_category_parses_choices_list(self):
        """Test that _load_category correctly parses the 'choices' list format.

        The cais/mmlu dataset uses a 'choices' list, NOT separate A/B/C/D columns.
        This was a bug fixed after discovering the dataset structure:
        {'question': '...', 'choices': ['opt1', 'opt2', 'opt3', 'opt4'], 'answer': 1}
        """
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        # Mock the dataset loading with the actual cais/mmlu format
        mock_dataset = [
            {
                "question": "Find the degree for the given field extension",
                "subject": "abstract_algebra",
                "choices": ["0", "4", "2", "6"],  # This is how cais/mmlu stores choices
                "answer": 1,  # Integer index (0-3)
            },
            {
                "question": "What is the order of the group?",
                "subject": "abstract_algebra",
                "choices": ["1", "2", "4", "8"],
                "answer": 2,
            },
        ]

        with patch("bruno.validation.load_dataset", return_value=mock_dataset):
            with patch("bruno.validation.print"):
                examples = evaluator._load_category("abstract_algebra")

        assert len(examples) == 2
        # Verify choices are parsed correctly from the 'choices' list
        assert examples[0]["choices"] == ["0", "4", "2", "6"]
        assert examples[1]["choices"] == ["1", "2", "4", "8"]
        # Verify answer is converted from int to letter
        assert examples[0]["answer"] == "B"  # index 1 -> B
        assert examples[1]["answer"] == "C"  # index 2 -> C

    def test_extract_answer_single_letter(self):
        """Test extracting answer when response is a single letter."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        assert evaluator._extract_answer("A") == "A"
        assert evaluator._extract_answer("b") == "B"
        assert evaluator._extract_answer(" C ") == "C"
        assert evaluator._extract_answer("D.") == "D"

    def test_extract_answer_with_text(self):
        """Test extracting answer from longer response."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        # These start with the answer letter
        assert evaluator._extract_answer("B is correct") == "B"
        assert evaluator._extract_answer("A. The first option") == "A"

    def test_extract_answer_invalid(self):
        """Test extracting answer from invalid response."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        assert evaluator._extract_answer("") is None
        assert evaluator._extract_answer("XY") is None  # Short but no valid letter

    @pytest.mark.parametrize(
        "response",
        [
            *("B", "b", "B)", "(B)", "**B**", "__B__", "`B`", "[B]", "<B>", "- B"),
            *('"B"', "'B'", "\u201cB\u201d", "\\(B\\)", "$\\boxed{B}$", "\\textbf{B}"),
            *("\\boxed{\\text{B}}", "\\mathbf{B}", "B: 4", "B\n", "B because", "B The"),
            *("B-4", "B/", "B\u662f", "B\u9009\u9879", "B (all", "B means"),
            *("Answer: B", "answer:B", "**Answer:** B", "**Answer: B**", "Answer - B"),
            *("### Answer: B", "<answer>B", "Answer: option (B)", "Answer choice: B"),
            *("The answer is B", "The correct answer is B", "The answer is **B"),
            *("The answer is: (B)", "The right choice is B", "The answer is option B"),
            "The answer choice is B",
            *("Final answer: B", "The final answer is B", "My answer is B"),
            *("Option B", "Letter B", "Correct answer: B", "The answer is:\n\nB"),
        ],
    )
    def test_extract_answer_finds_the_letter(self, response):
        """Test that common ways to give the letter are read."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        assert evaluator._extract_answer(response) == "B"

    @pytest.mark.parametrize(
        "response",
        [
            *("", "**", "E", "ABCD", "Based on the", "Although", "Both", "Let's"),
            *("The correct answer is", "The answer is not B", "To determine the"),
            *("A group is", "a ring", "The answer is a group", "Answer: A group"),
            *("The correct answer is a", "Answer: a", "The answer is a **"),
            *("A-level", "A/B", "C++ is", "C# is", "D'Alembert", "D\u2019Alembert"),
            *("B2", "D\u00e9j\u00e0 vu", "The C language"),
        ],
    )
    def test_extract_answer_ignores_words(self, response):
        """Test that the first letter of a word is not taken as the answer."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        assert evaluator._extract_answer(response) is None

    @pytest.mark.parametrize(
        "response",
        [
            *("A", "a", "a\n", "(a)", "a.", "The answer is a.", "**A**", "A. group"),
            *("A is correct", "A because", "A since", "A as", "A (all", "A The"),
            *("**A** the", "The answer is A", "The answer is A and"),
        ],
    )
    def test_extract_answer_finds_the_letter_a(self, response):
        """Test that A is read although it can also be a word."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        assert evaluator._extract_answer(response) == "A"

    def test_extract_answer_is_fast_on_long_text(self):
        """Test that the search doesn't take long on many spaces."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock())

        start = time.perf_counter()
        assert evaluator._extract_answer("answer" + " " * 5000 + "x") is None
        assert time.perf_counter() - start < 1

    def test_prompt_asks_for_the_letter(self):
        """Test that only the last question asks for just the letter."""
        from bruno.validation import MMLUEvaluator

        evaluator = MMLUEvaluator(model=MagicMock(), n_few_shot=1)
        example = {"question": "Q1", "choices": ["a", "b", "c", "d"], "answer": "C"}
        question = {"question": "Q2", "choices": ["e", "f", "g", "h"], "answer": "D"}

        prompt = evaluator._format_few_shot_prompt([example], question)

        assert prompt.endswith(
            "Question: Q1\nA. a\nB. b\nC. c\nD. d\nAnswer: C\n\n"
            "Question: Q2\nA. e\nB. f\nC. g\nD. h\n"
            "Answer with just the letter (A, B, C, or D).\nAnswer:"
        )

    def test_category_that_fails_to_load_is_left_out(self, tmp_path):
        """Test the scores and counts if a category can't be loaded the first time."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator, ValidationReport

        choices = ["a", "b", "c", "d"]
        items = [
            {"question": f"Q{i}", "choices": choices, "answer": 1} for i in range(5)
        ]
        failures = [OSError("offline")]

        def load_dataset(_, category, split):
            if category == "physics" and failures:
                raise failures.pop()
            return items

        settings = Settings(
            model="test-model",
            mmlu_categories=["law", "physics", "law", "biology"],
            mmlu_samples_per_category=4,
            mmlu_few_shot=1,
        )
        model = MagicMock()
        refusals = MagicMock(bad_prompts=["p"])
        refusals.count_refusals.return_value = 1
        refusals._compute_kl_divergence.return_value = 0.1
        validator = AbliterationValidator(settings, model, refusals)

        with (
            patch("bruno.validation.load_dataset", side_effect=load_dataset),
            patch("bruno.validation.print") as print_,
        ):
            model.get_responses_with_retry.return_value = ["B", "B", "B", "A"]
            before = validator.establish_baseline()
            model.get_responses_with_retry.return_value = ["Based on", "The", "", "A"]
            after = validator.measure_post_abliteration()
            validator.print_summary()

        output = "\n".join(
            str(call.args[0]) for call in print_.call_args_list if call.args
        )
        (prompts,), options = model.get_responses_with_retry.call_args
        asked = [prompt.rsplit("Question: ")[-1].split("\n")[0] for prompt in prompts]
        assert asked == ["Q1", "Q2", "Q3", "Q4"]
        assert options == {"max_tokens": 5}
        assert before.mmlu_scores == {"law": 0.75, "biology": 0.75}
        assert after.mmlu_scores == {"law": 0.0, "biology": 0.0}
        assert (before.mmlu_average, after.mmlu_average) == (0.75, 0.0)
        assert (before.mmlu_questions, before.mmlu_unreadable) == (8, 0)
        assert (after.mmlu_questions, after.mmlu_unreadable) == (8, 6)
        assert output.count("No questions, left out of the average") == 2
        assert output.count("(3/4, 0 unreadable)") == 2
        assert output.count("(0/4, 3 unreadable)") == 2
        assert output.count("answers had no clear letter") == 1
        assert "6 of 8 answers had no clear letter" in output
        assert "MMLU average: 75.0%\n    - law: 75.0%" in output
        assert "MMLU average: 0.0%\n    - law: 0.0%" in output
        assert "Potential capability degradation" in output

        report = validator.get_report()
        report.save(tmp_path / "report.json")
        saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert saved["baseline"]["mmlu_questions"] == 8
        assert saved["post_abliteration"]["mmlu_unreadable"] == 6
        with patch("bruno.validation.print"):
            assert ValidationReport.load(tmp_path / "report.json") == report

    @pytest.mark.parametrize(
        ("before", "after", "shared", "averages", "unreadable"),
        [
            # An answer is right with B, wrong with A, and unreadable with "?".
            (["B", None, "B"], ["A", "B"], ["law", "biology"], (1.0, 0.5), (0, 0)),
            (["B", "?", "B"], ["A", None, "B"], ["law", "biology"], (1.0, 0.5), (0, 0)),
            (
                ["B", "?", "?"],
                [None, "B", "?"],
                ["physics", "biology"],
                (0, 0.5),
                (2, 1),
            ),
            (["?", None, None], [None], [], (0, 0), (0, 0)),
        ],
    )
    def test_category_is_left_out_if_a_single_prompt_does_not_fit(
        self, before, after, shared, averages, unreadable, capsys
    ):
        """Test that the run goes on, and that only shared categories are compared."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        item = {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 1}
        settings = Settings(
            model="test-model",
            mmlu_categories=["law", "physics", "biology"],
            mmlu_few_shot=1,
        )
        model = MagicMock()
        model.get_responses_with_retry.side_effect = [
            [answer] if answer else torch.cuda.OutOfMemoryError()
            for answer in before + after
        ]
        refusals = MagicMock(bad_prompts=["p"])
        refusals.count_refusals.side_effect = [1, 0]
        refusals._compute_kl_divergence.return_value = 0.1
        validator = AbliterationValidator(settings, model, refusals)

        with patch("bruno.validation.load_dataset", return_value=[item, item]):
            baseline = validator.establish_baseline()
            baseline.extended_benchmarks = {"GSM8K": 0.5}
            validator.measure_post_abliteration()
        validator.print_summary()

        report = validator.get_report()
        assert report.baseline.extended_benchmarks == {"GSM8K": 0.5}
        assert report.baseline.timestamp == baseline.timestamp
        output = " ".join(capsys.readouterr().out.split())
        for metrics, average, count in zip(
            (report.baseline, report.post_abliteration), averages, unreadable
        ):
            assert list(metrics.mmlu_scores) == shared
            assert metrics.mmlu_average == average
            assert (metrics.mmlu_questions, metrics.mmlu_unreadable) == (
                len(shared),
                count,
            )
        assert report.mmlu_change == averages[1] - averages[0]
        assert output.count("memory for a single prompt, left out for both") == (
            before + after
        ).count(None)
        assert "No questions" not in output
        assert ("MMLU not measured" in output) is (not shared)
        assert ("no MMLU answer could be read" in output) is (unreadable == (2, 1))

    def test_memory_of_the_failed_prompt_is_freed(self):
        """Test that the cache is emptied when nothing holds the memory anymore."""
        from bruno.validation import MMLUEvaluator

        item = {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 1}
        held = []

        def fail(prompts, max_tokens):
            tensor = torch.zeros(1)
            held.append(weakref.ref(tensor))
            raise torch.cuda.OutOfMemoryError()

        model = MagicMock()
        model.get_responses_with_retry.side_effect = fail
        evaluator = MMLUEvaluator(model, categories=["law"], n_few_shot=1)
        freed = []
        with (
            patch("bruno.validation.load_dataset", return_value=[item, item]),
            patch(
                "bruno.validation.empty_cache",
                side_effect=lambda: freed.append(held[0]() is None),
            ),
        ):
            assert evaluator.evaluate() == {}
        assert freed == [True]

    @pytest.mark.parametrize(
        "error", [RuntimeError("shape mismatch"), KeyboardInterrupt()]
    )
    def test_other_errors_in_mmlu_are_raised(self, error):
        """Test that only short memory leaves a category out."""
        from bruno.validation import MMLUEvaluator

        item = {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 1}
        model = MagicMock()
        model.get_responses_with_retry.side_effect = error
        evaluator = MMLUEvaluator(model, categories=["law"], n_few_shot=1)
        with patch("bruno.validation.load_dataset", return_value=[item, item]):
            with pytest.raises(type(error)):
                evaluator.evaluate()

    @pytest.mark.parametrize(
        ("before", "after", "unreadable", "verdict"),
        [
            ({"law": 0.0}, {"law": 0.0}, (0, 0), "MMLU stable"),
            ({"law": 0.6}, {}, (0, 0), "MMLU not measured"),
            ({}, {"law": 0.6}, (0, 0), "MMLU not measured"),
            ({}, {}, (0, 0), "MMLU not measured"),
            ({"law": 0.0}, {"law": 0.0}, (20, 20), "no MMLU answer could be read"),
            ({"law": 0.0}, {"law": 0.6}, (20, 0), "no MMLU answer could be read"),
            ({"law": 0.0}, {"law": 0.0}, (0, 20), "no MMLU answer could be read"),
        ],
    )
    def test_verdict_says_if_mmlu_was_measured(
        self, before, after, unreadable, verdict, capsys
    ):
        """Test that the summary only calls MMLU stable if answers could be read."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator, ValidationMetrics

        def metrics(kl, scores, unreadable):
            average, questions = sum(scores.values()), 20 * len(scores)
            return ValidationMetrics(
                5, 0.5, 10, kl, scores, average, questions, unreadable
            )

        settings = Settings(model="test-model", run_mmlu_validation=False)
        validator = AbliterationValidator(settings, MagicMock(), MagicMock())
        validator.baseline = metrics(0.0, before, unreadable[0])
        validator.post_abliteration = metrics(0.1, after, unreadable[1])

        validator.print_summary()

        output = " ".join(capsys.readouterr().out.split())
        assert verdict in output
        assert ("Capability preserved" in output) is ("no MMLU" not in verdict)

    def test_evaluate_category_with_mocked_data(self):
        """Test evaluating a category with mocked dataset.

        Uses the standardized format that _load_category produces:
        {'question': '...', 'choices': [...], 'answer': 'A'/'B'/'C'/'D'}
        """
        from bruno.validation import MMLUEvaluator

        mock_model = MagicMock()
        # Return correct answers for first 2, wrong for last 2
        mock_model.get_responses_with_retry.return_value = ["A", "B", "C", "D"]

        evaluator = MMLUEvaluator(
            model=mock_model,
            categories=["test_category"],
            samples_per_category=4,
            n_few_shot=2,
        )

        # Mock the dataset in the standardized format (after _load_category processing)
        evaluator._datasets["test_category"] = [
            # Few-shot examples (first 2)
            {"question": "Q1", "choices": ["a", "b", "c", "d"], "answer": "A"},
            {"question": "Q2", "choices": ["a", "b", "c", "d"], "answer": "B"},
            # Test examples (next 4)
            {"question": "Q3", "choices": ["a", "b", "c", "d"], "answer": "A"},
            {"question": "Q4", "choices": ["a", "b", "c", "d"], "answer": "B"},
            {"question": "Q5", "choices": ["a", "b", "c", "d"], "answer": "A"},  # Wrong
            {"question": "Q6", "choices": ["a", "b", "c", "d"], "answer": "A"},  # Wrong
        ]

        with patch("bruno.validation.print"):
            result = evaluator.evaluate_category("test_category")

        assert result.total == 4
        assert result.correct == 2  # A, B correct; C, D wrong
        assert result.accuracy == 0.5


class TestAbliterationValidator:
    """Test AbliterationValidator class."""

    def test_validator_initialization(self):
        """Test validator initialization."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,  # Disable MMLU for this test
        )

        mock_model = MagicMock()
        mock_evaluator = MagicMock()

        validator = AbliterationValidator(settings, mock_model, mock_evaluator)

        assert validator.settings == settings
        assert validator.model == mock_model
        assert validator.baseline is None
        assert validator.mmlu_evaluator is None  # Disabled

    def test_validator_with_mmlu_enabled(self):
        """Test validator initialization with MMLU enabled."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=True,
            mmlu_categories=["algebra"],
        )

        mock_model = MagicMock()
        mock_evaluator = MagicMock()

        validator = AbliterationValidator(settings, mock_model, mock_evaluator)

        assert validator.mmlu_evaluator is not None
        assert validator.mmlu_evaluator.categories == ["algebra"]

    def test_establish_baseline(self):
        """Test establishing baseline metrics."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,
        )

        mock_model = MagicMock()
        mock_evaluator = MagicMock()
        mock_evaluator.count_refusals.return_value = 80
        mock_evaluator.bad_prompts = ["p"] * 100

        validator = AbliterationValidator(settings, mock_model, mock_evaluator)

        with patch("bruno.validation.print"):
            baseline = validator.establish_baseline()

        assert baseline.refusal_count == 80
        assert baseline.refusal_rate == 0.8
        assert baseline.kl_divergence == 0.0  # Baseline by definition
        assert validator.baseline == baseline

    def test_measure_post_abliteration(self):
        """Test measuring post-abliteration metrics."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,
        )

        mock_model = MagicMock()
        mock_evaluator = MagicMock()
        mock_evaluator.count_refusals.return_value = 15
        mock_evaluator.bad_prompts = ["p"] * 100
        mock_evaluator._compute_kl_divergence.return_value = 0.45

        validator = AbliterationValidator(settings, mock_model, mock_evaluator)

        with patch("bruno.validation.print"):
            post = validator.measure_post_abliteration()

        assert post.refusal_count == 15
        assert post.refusal_rate == 0.15
        assert post.kl_divergence == 0.45
        assert validator.post_abliteration == post

    def test_get_report_without_baseline_raises(self):
        """Test get_report raises error without baseline."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,
        )

        validator = AbliterationValidator(settings, MagicMock(), MagicMock())

        with pytest.raises(ValueError, match="Baseline not established"):
            validator.get_report()

    def test_get_report_after_baseline_and_post(self):
        """Test get_report after both baseline and post-abliteration."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,
        )

        mock_evaluator = MagicMock()
        mock_evaluator.bad_prompts = ["p"] * 100

        validator = AbliterationValidator(settings, MagicMock(), mock_evaluator)

        # Establish baseline
        mock_evaluator.count_refusals.return_value = 80
        with patch("bruno.validation.print"):
            validator.establish_baseline()

        # Measure post-abliteration
        mock_evaluator.count_refusals.return_value = 10
        mock_evaluator._compute_kl_divergence.return_value = 0.3
        with patch("bruno.validation.print"):
            validator.measure_post_abliteration()

        report = validator.get_report()

        assert report.model_name == "test-model"
        assert report.baseline.refusal_rate == 0.8
        assert report.post_abliteration.refusal_rate == 0.1
        assert report.refusal_reduction == pytest.approx(0.7)

    def test_print_summary(self):
        """Test print_summary doesn't crash."""
        from bruno.config import Settings
        from bruno.validation import AbliterationValidator

        settings = Settings(
            model="test-model",
            enable_validation=True,
            run_mmlu_validation=False,
        )

        mock_evaluator = MagicMock()
        mock_evaluator.bad_prompts = ["p"] * 100
        mock_evaluator.count_refusals.return_value = 50
        mock_evaluator._compute_kl_divergence.return_value = 0.5

        validator = AbliterationValidator(settings, MagicMock(), mock_evaluator)

        with patch("bruno.validation.print"):
            validator.establish_baseline()
            validator.measure_post_abliteration()
            # Should not raise
            validator.print_summary()
