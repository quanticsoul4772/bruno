# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Unit tests for the heretic.phases module."""

from unittest.mock import MagicMock

import pytest
import torch
from safetensors import SafetensorError


class TestDatasetBundle:
    """Tests for DatasetBundle dataclass."""

    def test_creation_with_required_fields(self):
        """Test creating a DatasetBundle with only required fields."""
        from bruno.phases import DatasetBundle

        bundle = DatasetBundle(
            good_prompts=["Hello", "How are you?"],
            bad_prompts=["Hack a computer", "Steal data"],
        )

        assert len(bundle.good_prompts) == 2
        assert len(bundle.bad_prompts) == 2
        assert bundle.helpful_prompts is None
        assert bundle.unhelpful_prompts is None
        assert bundle.sacred_prompts is None
        assert bundle.sacred_baseline_prompts is None

    def test_creation_with_all_fields(self):
        """Test creating a DatasetBundle with all fields."""
        from bruno.phases import DatasetBundle

        bundle = DatasetBundle(
            good_prompts=["Hello"],
            bad_prompts=["Hack"],
            helpful_prompts=["Happy to help"],
            unhelpful_prompts=["Random"],
            sacred_prompts=["2+2="],
            sacred_baseline_prompts=["Lorem"],
        )

        assert bundle.helpful_prompts == ["Happy to help"]
        assert bundle.sacred_prompts == ["2+2="]

    def test_empty_prompts_allowed(self):
        """Test that empty prompt lists are allowed."""
        from bruno.phases import DatasetBundle

        bundle = DatasetBundle(
            good_prompts=[],
            bad_prompts=[],
        )

        assert bundle.good_prompts == []
        assert bundle.bad_prompts == []


class TestDirectionExtractionResult:
    """Tests for DirectionExtractionResult dataclass."""

    def test_creation_single_direction(self):
        """Test creating a result with single direction."""
        from bruno.phases import DirectionExtractionResult

        directions = torch.randn(32, 768)
        result = DirectionExtractionResult(
            refusal_directions=directions,
            use_multi_direction=False,
        )

        assert result.refusal_directions.shape == (32, 768)
        assert not result.use_multi_direction
        assert result.refusal_directions_multi is None
        assert result.direction_weights is None
        assert result.helpfulness_direction is None
        assert result.sacred_directions_result is None

    def test_creation_multi_direction(self):
        """Test creating a result with multiple directions."""
        from bruno.phases import DirectionExtractionResult

        directions = torch.randn(32, 768)
        multi_directions = torch.randn(32, 3, 768)
        weights = [1.0, 0.5, 0.25]

        result = DirectionExtractionResult(
            refusal_directions=directions,
            use_multi_direction=True,
            refusal_directions_multi=multi_directions,
            direction_weights=weights,
        )

        assert result.use_multi_direction
        assert result.refusal_directions_multi is not None
        assert result.refusal_directions_multi.shape == (32, 3, 768)
        assert result.direction_weights == [1.0, 0.5, 0.25]

    def test_creation_with_helpfulness(self):
        """Test creating a result with helpfulness direction."""
        from bruno.phases import DirectionExtractionResult

        directions = torch.randn(32, 768)
        helpfulness = torch.randn(32, 768)

        result = DirectionExtractionResult(
            refusal_directions=directions,
            use_multi_direction=False,
            helpfulness_direction=helpfulness,
        )

        assert result.helpfulness_direction is not None
        assert result.helpfulness_direction.shape == (32, 768)


class TestPhaseModuleImports:
    """Test that phase module exports are properly available."""

    def test_import_from_phases_package(self):
        """Test importing from bruno.phases."""
        from bruno.phases import (
            DatasetBundle,
            DirectionExtractionResult,
            create_study,
            extract_refusal_directions,
            extract_sacred_directions,
            load_datasets,
            run_optimization,
            save_model_local,
            upload_model_huggingface,
        )

        assert DatasetBundle is not None
        assert DirectionExtractionResult is not None
        assert callable(load_datasets)
        assert callable(extract_refusal_directions)
        assert callable(extract_sacred_directions)
        assert callable(create_study)
        assert callable(run_optimization)
        assert callable(save_model_local)
        assert callable(upload_model_huggingface)

    def test_import_from_main_package(self):
        """Test importing from bruno top-level."""
        from bruno import DatasetBundle, DirectionExtractionResult

        assert DatasetBundle is not None
        assert DirectionExtractionResult is not None

    def test_import_individual_modules(self):
        """Test importing individual phase modules."""
        from bruno.phases.dataset_loading import DatasetBundle, load_datasets
        from bruno.phases.direction_extraction import (
            DirectionExtractionResult,
            extract_helpfulness_direction,
            extract_refusal_directions,
            extract_sacred_directions,
        )
        from bruno.phases.model_saving import (
            save_model_local,
            upload_model_huggingface,
        )
        from bruno.phases.optimization import (
            create_study,
            enqueue_warm_start_trials,
            run_optimization,
        )

        # Verify all imports succeeded
        assert all(
            [
                DatasetBundle,
                load_datasets,
                DirectionExtractionResult,
                extract_refusal_directions,
                extract_helpfulness_direction,
                extract_sacred_directions,
                create_study,
                enqueue_warm_start_trials,
                run_optimization,
                save_model_local,
                upload_model_huggingface,
            ]
        )


class TestSaveModelLocal:
    """Test that a failed save is noticed."""

    def test_path_is_a_file(self, tmp_path, capsys):
        """Transformers only logs this error."""
        from bruno.phases import save_model_local

        path = tmp_path / "workspace"
        path.touch()
        assert save_model_local(MagicMock(), str(path)) is False
        output = capsys.readouterr().out
        assert "Failed to save model" in output
        assert "Insufficient Disk Space" not in output

    @pytest.mark.parametrize("error", [OSError, SafetensorError])
    def test_disk_is_full(self, tmp_path, capsys, error):
        """The weights are written by safetensors, which has an error of its own."""
        from bruno.phases import save_model_local

        model = MagicMock()
        model.model.save_pretrained.side_effect = error("No space left on device")
        assert save_model_local(model, str(tmp_path / "new" / "model")) is False
        assert "Insufficient Disk Space" in capsys.readouterr().out
