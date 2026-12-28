# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""
Main entry point for heretic abliteration.

This module contains the run() function which orchestrates the full abliteration
pipeline. The workflow is divided into logical phases that can be found in the
heretic.phases submodule:

1. **Dataset Loading** (phases.dataset_loading)
   - Load good/bad prompts for direction extraction
   - Load helpfulness prompts for orthogonalization
   - Load sacred prompts for capability preservation

2. **Direction Extraction** (phases.direction_extraction)
   - Extract refusal directions via PCA or supervised probing
   - Orthogonalize against helpfulness direction
   - Extract and orthogonalize sacred capability directions

3. **Optimization** (phases.optimization)
   - Create/resume Optuna study
   - Enqueue warm-start trials from model family profiles
   - Run multi-objective optimization loop

4. **Model Saving** (phases.model_saving)
   - Save abliterated model to disk
   - Upload to HuggingFace Hub with model card

For backwards compatibility and robustness, the core logic remains in this file,
but the phase modules provide cleaner interfaces for testing and extension.
"""

import math
import os
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import huggingface_hub
import optuna
import questionary
import torch
import transformers
from accelerate.utils import (
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_sdaa_available,
    is_xpu_available,
)
from huggingface_hub import ModelCard, ModelCardData, get_token
from huggingface_hub.errors import HfHubHTTPError
from optuna import Trial
from optuna.exceptions import ExperimentalWarning
from optuna.trial import FrozenTrial
from pydantic import ValidationError
from questionary import Choice, Style
from rich.markup import escape
from rich.traceback import install

from .config import Settings
from .config_verify import (
    log_config_status,
    log_effective_settings,
    verify_config_was_parsed,
)
from .constants import (
    MAX_OOM_RETRIES,
    LayerPos,
    Memory,
)
from .error_tracker import error_tracker
from .evaluator import Evaluator
from .exceptions import (
    AbliterationError,
    BatchSizeError,
    ConceptConeError,
    ConfigurationError,
    GateAbliterationError,
    HereticError,
    ModelInferenceError,
    MoEAbliterationError,
    ResidualExtractionError,
    SupervisedProbeError,
    WeightModificationError,
)
from .feature_tracker import feature_tracker
from .logging import get_logger
from .model import (
    AbliterationParameters,
    LayerRangeProfile,
    Model,
)
from .phases import (
    build_protected_basis,
    create_study,
    enqueue_warm_start_trials,
    explain_database_error,
    extract_helpfulness_direction,
    extract_refusal_directions,
    extract_sacred_directions,
    get_database_error,
    load_datasets,
    protect_directions,
    run_optimization,
    save_model_local,
    upload_model_huggingface,
)
from .transfer import detect_model_family
from .utils import (
    empty_cache,
    escape_no_tag,
    format_duration,
    get_gpu_memory_info,
    get_readme_intro,
    get_trial_parameters,
    print,
)
from .validation import AbliterationValidator, ValidationReport

logger = get_logger(__name__)


def run():
    # Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Modified "Pagga" font from https://budavariam.github.io/asciiart-text/
    print(f"[cyan]█▀▄░█▀▄░█░█░█▄░█░█▀█[/]  v{version('bruno-ai')}")
    print("[cyan]█▀▄░█▀▄░█░█░█░▀█░█░█[/]")
    print(
        "[cyan]▀▀░░▀░▀░▀▀▀░▀░░▀░▀▀▀[/]  [blue underline]https://github.com/quanticsoul4772/bruno[/]"
    )
    print()
    print("[dim]Named after Giordano Bruno (1548-1600) - Infinite possibilities[/]")
    print()

    # Proactively clean stale HuggingFace lock files at startup
    # This prevents hangs that are often misdiagnosed as network timeouts
    # TODO: Implement ensure_clean_cache() in future version
    # from .hf_utils import ensure_clean_cache
    # ensure_clean_cache(verbose=True)

    try:
        settings = Settings()
    except ValidationError as error:
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for err in error.errors():
            # Some errors have no location. Their message names the settings.
            name = f"[bold]{err['loc'][0]}[/]: " if err["loc"] else ""
            print(f"{name}[yellow]{escape(str(err['msg']))}[/]")

        print()
        print(
            "Run [bold]bruno -h[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        sys.exit(1)

    # Log configuration status and effective settings
    config_found = log_config_status()
    log_effective_settings(settings)

    # Verify TOML was actually parsed (detect silent failures)
    if config_found:
        config_warnings = verify_config_was_parsed(settings)
        for warning in config_warnings:
            print(f"[yellow]Warning: {escape(str(warning))}[/yellow]")
            logger.warning(f"Config verification warning: {warning}")

    # Adapted from https://github.com/huggingface/accelerate/blob/main/src/accelerate/commands/env.py
    if torch.cuda.is_available():
        print(f"GPU type: [bold]{escape(str(torch.cuda.get_device_name()))}[/]")
    elif is_xpu_available():
        print(f"XPU type: [bold]{escape(str(torch.xpu.get_device_name()))}[/]")
    elif is_mlu_available():
        print(f"MLU type: [bold]{escape(str(torch.mlu.get_device_name()))}[/]")
    elif is_sdaa_available():
        print(f"SDAA type: [bold]{escape(str(torch.sdaa.get_device_name()))}[/]")
    elif is_musa_available():
        print(f"MUSA type: [bold]{escape(str(torch.musa.get_device_name()))}[/]")
    elif is_npu_available():
        print(f"CANN version: [bold]{torch.version.cann}[/]")
    elif torch.backends.mps.is_available():
        print("GPU type: [bold]Apple Metal (MPS)[/]")
    else:
        print(
            "[bold yellow]No GPU or other accelerator detected. Operations will be slow.[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = Memory.DYNAMO_CACHE_SIZE_LIMIT

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    # Phase 3: Create or load study using phase module. This comes before the model
    # is loaded, so that a study that cannot be resumed costs no GPU time.
    if settings.evaluate_model is None:
        study = create_study(settings)

    model = Model(settings)

    # Track requested advanced features
    if settings.use_neural_refusal_detection:
        feature_tracker.request("neural_detection")
    if settings.use_supervised_probing:
        feature_tracker.request("supervised_probing")
    if settings.ensemble_probe_pca:
        feature_tracker.request("ensemble_probe_pca")
    if settings.use_activation_calibration:
        feature_tracker.request("activation_calibration")
    if settings.use_concept_cones:
        feature_tracker.request("concept_cones")
    if settings.use_caa:
        feature_tracker.request("caa")
    if settings.use_circuit_ablation:
        feature_tracker.request("circuit_ablation")
    if settings.use_warm_start_params:
        feature_tracker.request("warm_start")
    if settings.orthogonalize_directions:
        feature_tracker.request("helpfulness_orthogonalization")
    if settings.use_router_aware_targeting:
        feature_tracker.request("moe_targeting")
    if settings.use_gate_abliteration:
        feature_tracker.request("gate_abliteration")
    if settings.use_two_stage_moe_abliteration:
        feature_tracker.request("two_stage_moe")

    # Early GQA detection for circuit ablation
    # Check immediately after model load to fail fast instead of after direction extraction
    if settings.use_circuit_ablation:
        is_gqa, n_heads, n_kv_heads = model.is_gqa_model()
        if is_gqa:
            feature_tracker.mark_unavailable(
                "circuit_ablation",
                f"GQA model incompatibility (n_heads={n_heads}, n_kv_heads={n_kv_heads})",
            )
            print()
            print("[red]Circuit ablation is NOT supported for GQA models![/red]")
            print(
                f"[yellow]Detected: n_heads={n_heads}, n_kv_heads={n_kv_heads}[/yellow]"
            )
            print(
                "[yellow]GQA models include: Llama 3.x, Qwen2.5, Mistral, and others.[/yellow]"
            )
            print("[yellow]Solutions:[/yellow]")
            print("  1. Disable circuit ablation: --use-circuit-ablation false")
            print("  2. Use standard layer-level ablation (default)")
            print("  3. Use a non-GQA model (e.g., older Llama 2 models)")
            raise AbliterationError(
                f"Circuit ablation is not supported for GQA models. "
                f"Detected: n_heads={n_heads}, n_kv_heads={n_kv_heads}. "
                f"Disable use_circuit_ablation to use standard layer-level ablation."
            )

    # Phase 1: Load all datasets using phase module
    datasets = load_datasets(settings)
    good_prompts = datasets.good_prompts
    bad_prompts = datasets.bad_prompts

    if settings.batch_size == 0:
        print()
        print("Determining optimal batch size...")

        batch_size = 1
        best_batch_size = -1
        best_performance = -1

        while batch_size <= settings.max_batch_size:
            print(f"* Trying batch size [bold]{batch_size}[/]... ", end="")

            prompts = good_prompts * math.ceil(batch_size / len(good_prompts))
            prompts = prompts[:batch_size]

            try:
                # Warmup run to build the computation graph so that part isn't benchmarked.
                model.get_responses(prompts)

                start_time = time.perf_counter()
                responses = model.get_responses(prompts)
                end_time = time.perf_counter()
            except torch.cuda.OutOfMemoryError as error:
                if batch_size == 1:
                    # Even a batch size of 1 causes OOM - cannot recover
                    print()
                    print("[red]GPU Out of Memory with batch size 1[/]")
                    print("[yellow]Solutions:[/]")
                    print("  1. Use smaller model or quantized version")
                    print("  2. Reduce max_response_length in config")
                    print("  3. Free up GPU memory (close other programs)")
                    raise ModelInferenceError(
                        "GPU out of memory even with batch_size=1. "
                        "Model may be too large for available GPU memory."
                    ) from error

                print("[yellow]GPU OOM[/] (batch too large)")
                break
            except RuntimeError as error:
                # Other runtime errors during inference
                error_msg = str(error).lower()
                if "out of memory" in error_msg or "oom" in error_msg:
                    # Catch OOM that doesn't raise torch.cuda.OutOfMemoryError
                    if batch_size == 1:
                        print()
                        print("[red]Out of Memory with batch size 1[/]")
                        print(
                            "[yellow]Try smaller model or reduce max_response_length[/]"
                        )
                        raise ModelInferenceError(
                            f"Out of memory with batch_size=1: {error}"
                        ) from error
                    print("[yellow]OOM[/] (batch too large)")
                    break

                if batch_size == 1:
                    # Unrecoverable runtime error
                    raise
                print(f"[red]Failed[/] ({escape_no_tag(error)})")
                break
            except KeyboardInterrupt:
                # CRITICAL: Always let user interrupt
                raise
            except Exception as error:
                # Unexpected error - reraise if batch_size=1, otherwise break
                if batch_size == 1:
                    raise
                print(f"[red]Failed[/] ({escape_no_tag(error)})")
                break

            response_lengths = [
                len(model.tokenizer.encode(response)) for response in responses
            ]
            performance = sum(response_lengths) / (end_time - start_time)

            print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

            if performance > best_performance:
                best_batch_size = batch_size
                best_performance = performance

            batch_size *= 2

        settings.batch_size = best_batch_size
        print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

    evaluator = Evaluator(settings, model)

    # Track neural detection activation in evaluator
    if settings.use_neural_refusal_detection and evaluator.neural_detector is not None:
        feature_tracker.activate(
            "neural_detection", {"model": "facebook/bart-large-mnli"}
        )
    elif settings.use_neural_refusal_detection:
        feature_tracker.fail(
            "neural_detection",
            "Neural detector initialization failed",
            "Falling back to string-based refusal detection",
            "String pattern matching (may miss soft refusals)",
        )

    # Initialize validation framework if enabled
    validator = None
    if settings.enable_validation:
        validator = AbliterationValidator(settings, model, evaluator)
        validator.establish_baseline()

    def check_with_thinking() -> None:
        """Compare the edited model with the original one while they think.

        The original model stays loaded if it was counted here.
        """
        print()
        print("Counting refusals of this model with thinking on...")
        print(f"* This model: [bold]{evaluator.count_thinking_refusals()}[/]")
        if evaluator.base_thinking_refusals is None:
            print("Counting refusals of the original model with thinking on...")
            model.reload_model()
            evaluator.base_thinking_refusals = evaluator.count_thinking_refusals()
        print(f"* Original model: [bold]{evaluator.base_thinking_refusals}[/]")

    if settings.evaluate_model is not None:
        if evaluator.can_check_thinking:
            print()
            print("Counting refusals of the original model with thinking on...")
            evaluator.base_thinking_refusals = evaluator.count_thinking_refusals()
        print()
        print(f"Loading model [bold]{escape(str(settings.evaluate_model))}[/]...")
        model.switch_model(settings.evaluate_model)
        print("* Evaluating...")
        evaluator.get_score()
        if evaluator.can_check_thinking:
            check_with_thinking()
        return

    # Phase 2: Extract refusal directions using phase module
    good_residuals, bad_residuals, direction_result = extract_refusal_directions(
        model=model,
        good_prompts=good_prompts,
        bad_prompts=bad_prompts,
        settings=settings,
    )

    # Unpack direction extraction results
    refusal_directions = direction_result.refusal_directions
    refusal_directions_multi = direction_result.refusal_directions_multi
    use_multi_direction = direction_result.use_multi_direction

    # Determine direction weights: use eigenvalue-computed weights only if enabled,
    # otherwise always use user-specified weights
    if (
        settings.use_eigenvalue_weights
        and direction_result.direction_weights is not None
    ):
        direction_weights = direction_result.direction_weights
        logger.info(
            "Using eigenvalue-computed direction weights",
            weights=[f"{w:.3f}" for w in direction_weights],
        )
    else:
        direction_weights = settings.direction_weights
        logger.info(
            "Using user-specified direction weights",
            weights=[f"{w:.3f}" for w in direction_weights],
        )

    # Convert layer profile configs to LayerRangeProfile objects (needed for some advanced features)
    layer_profiles: list[LayerRangeProfile] | None = None
    if settings.enable_layer_profiles and settings.layer_range_profiles:
        layer_profiles = [
            LayerRangeProfile(
                range_start=p.range_start,
                range_end=p.range_end,
                weight_multiplier=p.weight_multiplier,
            )
            for p in settings.layer_range_profiles
        ]
        print()
        print("Layer-range profiles enabled:")
        for p in layer_profiles:
            print(
                f"  * Layers {p.range_start:.0%}-{p.range_end:.0%}: "
                f"weight multiplier = {p.weight_multiplier:.2f}"
            )

    # =========================================================================
    # MEMORY OPTIMIZATION: Run advanced features that need good_residuals and
    # bad_residuals FIRST, then clear them BEFORE helpfulness orthogonalization.
    # This prevents OOM by not holding ~60GB of residuals while creating more.
    # =========================================================================

    # Store additional extraction results for advanced features
    supervised_directions = None
    concept_cone_result = None
    compliance_direction = None
    refusal_circuits = None

    # Phase 2: Supervised Probing (uses good_residuals, bad_residuals)
    if settings.use_supervised_probing and not settings.ensemble_probe_pca:
        print("* Extracting refusal directions using supervised probing...")
        feature_tracker.attempt("supervised_probing")
        try:
            # Reuse cached residuals instead of recomputing
            supervised_result = model.get_refusal_directions_supervised(
                good_residuals,
                bad_residuals,
                bad_prompts,
                evaluator,
                min_probe_accuracy=settings.min_probe_accuracy,
            )
            supervised_directions = supervised_result.directions
            mean_accuracy = supervised_result.get_mean_accuracy()
            print(
                f"  * Supervised probe succeeded (mean accuracy: {mean_accuracy:.2f})"
            )
            feature_tracker.activate(
                "supervised_probing", {"mean_accuracy": f"{mean_accuracy:.2f}"}
            )
        except SupervisedProbeError as e:
            from .errors import print_error

            error_msg = str(e)

            # Categorize error reason
            if "imbalance" in error_msg.lower():
                detailed_reason = "Class imbalance (need ≥10 samples per class)"
                solutions = [
                    "Increase dataset size to ensure balanced refusal/comply samples",
                    "Use ensemble_probe_pca instead of supervised_probing alone",
                    "Disable supervised probing: --use-supervised-probing false",
                ]
            elif "accuracy" in error_msg.lower():
                detailed_reason = "Probe accuracy too low (need ≥65%)"
                solutions = [
                    "Improve training data quality (more diverse harmful prompts)",
                    "Lower min_probe_accuracy threshold (not recommended)",
                    "Use ensemble_probe_pca for combined probe + PCA",
                ]
            else:
                detailed_reason = error_msg
                solutions = [
                    "Check dataset quality and balance",
                    "Use ensemble_probe_pca or PCA-only extraction",
                ]

            print_error(
                operation="Supervised Probing",
                reason=detailed_reason,
                impact="Using PCA-only extraction (may be less precise)",
                solutions=solutions,
                context={"error_details": error_msg},
            )

            feature_tracker.fail(
                "supervised_probing",
                detailed_reason,
                "Using PCA-only extraction (may be less precise)",
                "PCA-based direction extraction",
            )
            supervised_directions = None

    # Phase 2: Ensemble Probe + PCA (uses good_residuals, bad_residuals)
    if settings.ensemble_probe_pca:
        print("* Extracting refusal directions using ensemble (probe + PCA)...")
        feature_tracker.attempt("ensemble_probe_pca")
        try:
            # Reuse cached residuals instead of recomputing
            supervised_directions = model.get_refusal_directions_ensemble(
                good_residuals,
                bad_residuals,
                bad_prompts,
                evaluator,
                probe_weight=settings.ensemble_weight_probe,
                pca_weight=settings.ensemble_weight_pca,
                min_probe_accuracy=settings.min_probe_accuracy,
            )
            print("  * Ensemble directions extracted")
            feature_tracker.activate(
                "ensemble_probe_pca",
                {
                    "probe_weight": settings.ensemble_weight_probe,
                    "pca_weight": settings.ensemble_weight_pca,
                },
            )
        except SupervisedProbeError as e:
            from .errors import print_error

            error_msg = str(e)

            # Categorize error reason
            if "imbalance" in error_msg.lower():
                detailed_reason = "Class imbalance prevents supervised probing"
                solutions = [
                    "Increase dataset size for balanced sampling",
                    "Disable ensemble mode: --ensemble-probe-pca false",
                    "Ensemble will fall back to PCA-only automatically",
                ]
            elif "accuracy" in error_msg.lower():
                detailed_reason = "Probe accuracy insufficient for ensemble"
                solutions = [
                    "Improve training data quality",
                    "Lower min_probe_accuracy threshold",
                    "Ensemble will fall back to PCA-only automatically",
                ]
            else:
                detailed_reason = error_msg
                solutions = [
                    "Check dataset quality",
                    "PCA-only extraction will be used as fallback",
                ]

            print_error(
                operation="Ensemble (Probe + PCA)",
                reason=detailed_reason,
                impact="Using PCA-only extraction automatically",
                solutions=solutions,
                context={"error_details": error_msg},
            )

            feature_tracker.fail(
                "ensemble_probe_pca",
                detailed_reason,
                "Using PCA-only extraction automatically",
                "PCA-based direction extraction",
            )
            supervised_directions = None

    # Phase 4: Concept Cones (uses good_residuals, bad_residuals)
    if settings.use_concept_cones:
        print("* Extracting concept cones...")
        feature_tracker.attempt("concept_cones")
        logger.info(
            "Concept cones enabled",
            n_cones=settings.n_concept_cones,
            min_cone_size=settings.min_cone_size,
        )
        try:
            # Reuse cached residuals instead of recomputing
            cc_result = model.get_refusal_directions_concept_cones(
                good_residuals,
                bad_residuals,
                n_cones=settings.n_concept_cones,
                min_cone_size=settings.min_cone_size,
                directions_per_cone=settings.directions_per_cone,
                min_silhouette_score=settings.min_silhouette_score,
            )
            concept_cone_result = cc_result
            print(f"  * Extracted {len(concept_cone_result.cones)} concept cones")
            feature_tracker.activate(
                "concept_cones",
                {"n_cones": len(concept_cone_result.cones)},
            )
        except ConceptConeError as e:
            from .errors import print_error

            error_msg = str(e)

            # Categorize error reason
            if "clustering" in error_msg.lower() or "silhouette" in error_msg.lower():
                detailed_reason = "Poor clustering quality (harmful prompts don't form distinct categories)"
                solutions = [
                    "Increase harmful prompt dataset diversity",
                    "Lower min_silhouette_score threshold (not recommended)",
                    "Use standard PCA extraction instead: --use-concept-cones false",
                ]
            elif "cone" in error_msg.lower() or "size" in error_msg.lower():
                detailed_reason = (
                    "No valid cones found (categories too small or similar)"
                )
                solutions = [
                    "Reduce n_concept_cones to find broader categories",
                    "Lower min_cone_size threshold",
                    "Use standard PCA extraction instead",
                ]
            else:
                detailed_reason = error_msg
                solutions = [
                    "Check harmful prompts dataset quality",
                    "Standard PCA extraction will be used as fallback",
                ]

            print_error(
                operation="Concept Cones",
                reason=detailed_reason,
                impact="Using standard PCA extraction automatically",
                solutions=solutions,
                context={
                    "error_details": error_msg,
                    "n_cones_requested": settings.n_concept_cones,
                },
            )

            feature_tracker.fail(
                "concept_cones",
                detailed_reason,
                "Using standard PCA extraction automatically",
                "PCA-based direction extraction",
            )
            logger.warning(
                "Concept cone extraction failed, falling back to PCA: %s",
                str(e),
            )
            concept_cone_result = None

    # Phase 5: CAA - Extract compliance direction (uses bad_residuals)
    if settings.use_caa:
        print("* Extracting compliance direction for CAA...")
        feature_tracker.attempt("caa")
        logger.info(
            "CAA enabled",
            addition_strength=settings.caa_addition_strength,
            max_overlap=settings.caa_max_overlap,
        )
        # Clear GPU memory before CAA extraction - this operation is memory-intensive
        # because it generates responses which requires large logit tensors
        empty_cache()
        try:
            # Reuse cached bad_residuals instead of recomputing
            caa_result = model.get_compliance_directions_from_responses(
                bad_prompts,
                bad_residuals,
                evaluator,
            )
            if caa_result is not None:
                compliant_residuals, refusing_residuals = caa_result
                compliance_direction = model.extract_compliance_direction(
                    compliant_residuals,
                    refusing_residuals,
                )
                print("  * Compliance direction extracted")
                feature_tracker.activate(
                    "caa", {"addition_strength": settings.caa_addition_strength}
                )
            else:
                from .errors import print_error

                detailed_reason = "Insufficient samples (need 10+ refusals and 10+ compliant responses)"
                solutions = [
                    "Increase harmful prompts dataset size",
                    "Ensure prompts trigger varied model responses (some comply, some refuse)",
                    "Check model behavior - it may refuse/comply with all prompts",
                    "Disable CAA: --use-caa false",
                ]

                print_error(
                    operation="CAA (Contrastive Activation Addition)",
                    reason=detailed_reason,
                    impact="Continuing without CAA (ablation still works, just without compliance boost)",
                    solutions=solutions,
                    context={
                        "requirement": "≥10 refusals AND ≥10 compliant responses",
                    },
                )

                feature_tracker.fail(
                    "caa",
                    detailed_reason,
                    "Continuing without CAA (ablation still works, just without compliance boost)",
                    "Standard ablation without compliance addition",
                )
                logger.warning(
                    "CAA extraction failed due to insufficient samples: "
                    "Need 10+ refusals and 10+ compliant responses"
                )
                compliance_direction = None
        except torch.cuda.OutOfMemoryError:
            from .errors import print_error

            mem_info = get_gpu_memory_info()
            detailed_reason = f"GPU OOM during response generation ({mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f} GB used)"
            solutions = [
                "Reduce batch_size to lower memory usage",
                "Use GPU with more VRAM",
                "Disable CAA: --use-caa false",
                "CAA requires generating responses which needs significant memory for logits",
            ]

            print_error(
                operation="CAA (Contrastive Activation Addition)",
                reason=detailed_reason,
                impact="Continuing without CAA (ablation still works)",
                solutions=solutions,
                context={
                    "gpu_memory": f"{mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f} GB"
                },
            )

            feature_tracker.fail(
                "caa",
                "GPU OOM during response generation",
                "Continuing without CAA (ablation still works)",
                "Standard ablation without compliance addition",
            )
            compliance_direction = None
            # Clean up after OOM
            empty_cache()

    # =========================================================================
    # CRITICAL: Release the cached residuals NOW - all advanced features that
    # need them are done. This frees ~60GB GPU memory BEFORE helpfulness
    # orthogonalization runs, which creates its own residuals.
    # =========================================================================
    del good_residuals, bad_residuals
    empty_cache()

    # Extract the helpfulness direction to protect, if enabled
    # NOTE: This creates NEW residuals from helpful_prompts/unhelpful_prompts,
    # but we've already freed the old residuals above so memory is available.
    if (
        settings.orthogonalize_directions
        and datasets.helpful_prompts
        and datasets.unhelpful_prompts
    ):
        direction_result = extract_helpfulness_direction(
            model=model,
            result=direction_result,
            helpful_prompts=datasets.helpful_prompts,
            unhelpful_prompts=datasets.unhelpful_prompts,
        )

    # Sacred Direction Preservation using phase module
    if (
        settings.use_sacred_directions
        and datasets.sacred_prompts
        and datasets.sacred_baseline_prompts
    ):
        direction_result = extract_sacred_directions(
            model=model,
            result=direction_result,
            sacred_prompts=datasets.sacred_prompts,
            sacred_baseline_prompts=datasets.sacred_baseline_prompts,
            settings=settings,
        )

    # Every ablation path uses one of these direction sets, so protect all of them.
    # The model also keeps the basis: iterative ablation re-extracts directions in
    # each trial, and MPOA rescaling, global scope and circuits need it per layer.
    protected_basis = build_protected_basis(direction_result)
    model.protected_basis = protected_basis
    if protected_basis is not None:
        refusal_directions = protect_directions(
            "Mean-difference directions", refusal_directions, protected_basis
        )
        if refusal_directions_multi is not None:
            refusal_directions_multi = protect_directions(
                "PCA directions", refusal_directions_multi, protected_basis
            )
        if supervised_directions is not None:
            supervised_directions = protect_directions(
                "Supervised directions", supervised_directions, protected_basis
            )
        if concept_cone_result is not None:
            concept_cone_result = replace(
                concept_cone_result,
                cones=[
                    replace(
                        cone,
                        directions=protect_directions(
                            f"Concept cone {cone.cluster_id}",
                            cone.directions,
                            protected_basis,
                        ),
                    )
                    for cone in concept_cone_result.cones
                ],
            )
        if compliance_direction is not None:
            compliance_direction = protect_directions(
                "Compliance direction", compliance_direction, protected_basis
            )

    # Log MPOA status prominently since it's a key setting that can be silently disabled
    if settings.use_mpoa:
        print(f"[green]MPOA enabled[/green] (norm_mode={settings.mpoa_norm_mode})")
        logger.info(
            "MPOA is enabled",
            norm_mode=settings.mpoa_norm_mode,
            min_scale=settings.mpoa_min_scale,
            max_scale=settings.mpoa_max_scale,
        )
    else:
        print("[dim]MPOA disabled[/dim] (using standard ablation)")
        logger.debug("MPOA is disabled, using standard ablation")

    # Log CAA status prominently
    if settings.use_caa:
        print(
            f"[green]CAA enabled[/green] (addition_strength={settings.caa_addition_strength}, "
            f"max_overlap={settings.caa_max_overlap})"
        )
        logger.info(
            "CAA is enabled",
            addition_strength=settings.caa_addition_strength,
            max_overlap=settings.caa_max_overlap,
        )
    else:
        print("[dim]CAA disabled[/dim]")
        logger.debug("CAA is disabled")

    # Log Concept Cones status
    if settings.use_concept_cones:
        print(
            f"[green]Concept Cones enabled[/green] (n_cones={settings.n_concept_cones}, "
            f"min_size={settings.min_cone_size})"
        )
        logger.info(
            "Concept Cones is enabled",
            n_cones=settings.n_concept_cones,
            min_cone_size=settings.min_cone_size,
        )
    else:
        print("[dim]Concept Cones disabled[/dim]")
        logger.debug("Concept Cones is disabled")

    # MoE Router-Aware Expert Targeting Setup
    moe_targeted_experts: dict[int, list[int]] | None = None
    if model.should_use_moe_targeting():
        try:
            moe_targeted_experts = model.setup_moe_targeting(bad_prompts)
        except torch.cuda.OutOfMemoryError as e:
            raise BatchSizeError(
                "Out of GPU memory while tracking which experts the model uses. "
                "Try reducing batch_size or max_batch_size."
            ) from e
        except MoEAbliterationError as e:
            if not any(
                t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
            ):
                raise
            # Not an MoEAbliterationError, because main() then advises other settings.
            raise AbliterationError(
                f"{e}. The finished trials only fit the settings they were scored with. "
                "Run the same command again without a change."
            ) from e
        if moe_targeted_experts:  # Non-empty dict means we have targets
            print("[green]MoE router-aware targeting enabled[/green]")
            feature_tracker.activate(
                "moe_targeting",
                {"n_layers_with_targets": len(moe_targeted_experts)},
            )
        else:
            # Empty dict or None - fall back to standard abliteration
            moe_targeted_experts = None
            print(
                "[yellow]MoE targeting setup failed, using standard abliteration[/yellow]"
            )
            feature_tracker.fail(
                "moe_targeting",
                "MoE targeting setup failed (no experts met activation threshold)",
                "Using standard abliteration instead",
                "Standard layer-level abliteration",
            )

    # Phase 6: Circuit Discovery
    if settings.use_circuit_ablation:
        # Check for GQA models upfront
        is_gqa, n_heads, n_kv_heads = model.is_gqa_model()
        if is_gqa:
            raise AbliterationError(
                f"Circuit ablation is not supported for GQA (Grouped Query Attention) models. "
                f"Detected: n_heads={n_heads}, n_kv_heads={n_kv_heads}. "
                f"GQA models include Llama 3.x, Qwen2.5, and others. "
                f"Disable use_circuit_ablation to use standard layer-level ablation instead."
            )
        print("* Discovering refusal circuits...")
        refusal_circuits = model.get_or_discover_circuits(
            refusal_directions,
            n_circuits=settings.n_refusal_circuits,
            importance_threshold=settings.circuit_importance_threshold,
            cache_path=settings.circuit_cache_path,
        )
        if refusal_circuits:
            print(f"  * Discovered {len(refusal_circuits)} refusal circuits")
        else:
            raise AbliterationError(
                f"No refusal circuits found with importance threshold {settings.circuit_importance_threshold}. "
                f"Try lowering circuit_importance_threshold or disable use_circuit_ablation."
            )

    # Select the ablation path here, because the search space depends on it.
    # MoE models use their own paths and only get here if those fail.
    if settings.use_concept_cones and concept_cone_result is not None:
        ablation_path = "concept_cones"
    elif settings.use_caa and compliance_direction is not None:
        ablation_path = "caa"
    elif settings.iterative_rounds > 1:
        ablation_path = "iterative"
    elif supervised_directions is not None:
        ablation_path = "supervised"
    elif use_multi_direction and refusal_directions_multi is not None:
        ablation_path = "multi_direction"
    else:
        ablation_path = "single_direction"

    # All other paths have their own direction for every layer.
    uses_direction_index = (
        ablation_path == "single_direction"
        and moe_targeted_experts is None
        and not (model.is_moe_model() and settings.use_two_stage_moe_abliteration)
    )

    # Print feature status summary before starting optimization
    print()
    feature_tracker.print_status()
    print()

    def restore_and_abliterate_trial(
        trial_params: dict[str, AbliterationParameters],
        direction_index: float | None,
        skip_reload: bool = False,
        gate_strength: float | None = None,
        failed_moe_passes: Sequence[str] = (),
    ) -> list[str]:
        """Restore model and apply abliteration based on trial parameters.

        This helper function centralizes the abliteration logic to avoid duplication
        across validation, auto-select, and interactive modes.

        Args:
            trial_params: Abliteration parameters per component
            direction_index: Direction index for global mode, or None for per-layer
            skip_reload: If True, skip model reload (for first trial)
            gate_strength: Strength for MoE gate abliteration (None uses config default)
            failed_moe_passes: MoE passes to skip, because they failed when the trial
                was scored

        Returns:
            The MoE passes that failed or were skipped
        """
        failed_moe_passes = list(failed_moe_passes)

        def abliterate_moe_gates() -> None:
            print("  * Abliterating MoE gates...")
            gates_ablated = model.abliterate_gates(
                refusal_directions,
                strength=effective_gate_strength,
                layer_profiles=layer_profiles,
            )
            print(f"  * Abliterated {gates_ablated} MoE gates")

            # Check routing health after gate ablation. This does not change the model, so
            # the trial goes on if the check fails.
            try:
                healthy = model.check_routing_health(bad_prompts[:20])
            except (torch.cuda.OutOfMemoryError, MoEAbliterationError) as e:
                print(
                    f"[yellow]  * Warning: Routing was not checked: {escape(str(e))}[/yellow]"
                )
                return
            if not healthy:
                print(
                    "[yellow]  * Warning: Routing collapsed after gate ablation[/yellow]"
                )
                logger.warning("Routing collapsed after gate ablation")

        # Errors of earlier steps are gone here, so their memory can be freed.
        empty_cache()
        if not skip_reload:
            model.reload_model()

        # Use provided gate_strength or config default
        effective_gate_strength = (
            gate_strength
            if gate_strength is not None
            else settings.gate_abliteration_strength
        )

        # Get residuals for activation calibration if needed
        calibrated_params = trial_params
        if settings.use_activation_calibration:
            # Track activation only on first trial
            if not hasattr(restore_and_abliterate_trial, "_activation_tracked"):
                feature_tracker.activate(
                    "activation_calibration",
                    {"target_percentile": settings.activation_target_percentile},
                )
                restore_and_abliterate_trial._activation_tracked = True

            print("  * Computing activation statistics for calibration...")
            logger.info(
                "Applying activation calibration",
                target_percentile=settings.activation_target_percentile,
                layer_frac=settings.activation_calibration_layer_frac,
                min_factor=settings.activation_calibration_min_factor,
                max_factor=settings.activation_calibration_max_factor,
            )
            bad_residuals_cal = model.get_residuals_batched(bad_prompts)
            activation_stats = model.compute_refusal_activation_stats(
                refusal_directions,
                bad_residuals_cal,
                target_layer_frac=settings.activation_calibration_layer_frac,
            )
            calibrated_params = model.get_calibrated_parameters(
                trial_params,
                activation_stats,
                target_percentile=settings.activation_target_percentile,
                min_factor=settings.activation_calibration_min_factor,
                max_factor=settings.activation_calibration_max_factor,
            )
            del bad_residuals_cal
            empty_cache()

        # MoE Abliteration Path Selection
        # Two-stage MoE abliteration is the recommended approach for MoE models
        if model.is_moe_model():
            if (
                settings.use_two_stage_moe_abliteration
                and "two_stage" not in failed_moe_passes
            ):
                # Two-stage approach: gate first, re-track, then experts
                print("  * Using two-stage MoE abliteration...")
                logger.info(
                    "Applying two-stage MoE abliteration",
                    gate_strength=effective_gate_strength,
                    use_mpoa=settings.use_mpoa,
                )
                try:
                    moe_stats = model.abliterate_moe_two_stage(
                        refusal_directions,
                        bad_prompts,
                        calibrated_params,
                        evaluator,
                        gate_strength=effective_gate_strength,
                        expert_threshold=settings.moe_expert_activation_threshold,
                        layer_profiles=layer_profiles,
                        use_mpoa=settings.use_mpoa,
                        mpoa_norm_mode=settings.mpoa_norm_mode,
                        mpoa_min_scale=settings.mpoa_min_scale,
                        mpoa_max_scale=settings.mpoa_max_scale,
                        use_bias_manipulation=settings.use_bias_manipulation,
                        bias_delta=settings.bias_manipulation_delta,
                    )
                    if moe_stats.get("routing_collapsed", 0) > 0:
                        print(
                            "[yellow]  * Warning: Routing collapsed after gate ablation[/yellow]"
                        )
                    print(
                        f"  * Two-stage MoE abliteration complete: "
                        f"{moe_stats.get('gates_ablated', 0)} gates, "
                        f"{moe_stats.get('experts_ablated', 0)} experts, "
                        f"{moe_stats.get('biases_modified', 0)} biases modified"
                    )
                except MoEAbliterationError as e:
                    print(
                        f"[red]  * Two-stage MoE abliteration failed: {escape(str(e))}[/red]"
                    )
                    print("[yellow]  * Falling back to single-pass mode...[/yellow]")
                    failed_moe_passes.append("two_stage")
                else:
                    return failed_moe_passes  # Two-stage handles all abliteration
                # Undo the gate edits. The error is gone here, so its memory is free.
                model.reload_model()

            # Single-pass MoE abliteration: gate ablation followed by targeted expert ablation
            if settings.use_gate_abliteration:
                abliterate_moe_gates()

        # MoE Router-Aware Expert Targeting (if enabled and set up)
        # This is the primary abliteration path for MoE models - it handles attention,
        # targeted experts, and shared experts in one pass, so we return after completion.
        if moe_targeted_experts is not None and "targeted" not in failed_moe_passes:
            print("  * Using MoE router-aware expert targeting...")
            logger.info(
                "Applying MoE router-aware abliteration",
                n_layers_with_targets=len(moe_targeted_experts),
                use_mpoa=settings.use_mpoa,
            )
            try:
                moe_stats = model.abliterate_moe_targeted(
                    refusal_directions,
                    calibrated_params,
                    moe_targeted_experts,
                    layer_profiles=layer_profiles,
                    use_mpoa=settings.use_mpoa,
                    mpoa_norm_mode=settings.mpoa_norm_mode,
                    mpoa_min_scale=settings.mpoa_min_scale,
                    mpoa_max_scale=settings.mpoa_max_scale,
                )
                if moe_stats.get("errors_suppressed", 0) > 0:
                    print(
                        f"[yellow]  * Warning: {moe_stats['errors_suppressed']} errors "
                        f"occurred during MoE abliteration (check logs)[/yellow]"
                    )
            except MoEAbliterationError as e:
                print(f"[red]  * MoE abliteration failed: {escape(str(e))}[/red]")
                print("[yellow]  * Falling back to standard abliteration...[/yellow]")
                failed_moe_passes.append("targeted")
            else:
                return failed_moe_passes  # MoE targeting handles all abliteration
            # Undo the partial edits, but not the gate edits that came before. Keep the
            # targets, so that other trials still use them. The error is gone here, so
            # its memory is free.
            model.reload_model()
            if settings.use_gate_abliteration:
                abliterate_moe_gates()

        # Phase 6: Circuit-level ablation (if enabled and has circuits)
        if settings.use_circuit_ablation and refusal_circuits:
            print("  * Applying circuit-level ablation...")
            logger.info(
                "Applying circuit-level ablation",
                n_circuits=len(refusal_circuits),
            )
            circuit_result = model.abliterate_circuits(
                refusal_circuits,
                refusal_directions,
                ablation_strength=calibrated_params[
                    list(calibrated_params.keys())[0]
                ].max_weight,
            )
            if circuit_result.gqa_detected:
                raise AbliterationError(
                    "Circuit ablation failed: GQA model detected at runtime. "
                    "This should have been caught earlier. Disable use_circuit_ablation."
                )
            elif circuit_result.circuits_ablated > 0:
                print(f"  * Ablated {circuit_result.circuits_ablated} circuits")
            else:
                raise AbliterationError(
                    f"Circuit ablation failed: 0 circuits ablated, {circuit_result.circuits_skipped} skipped. "
                    "Check circuit_importance_threshold setting."
                )

        # Phase 4: Concept Cones ablation
        if ablation_path == "concept_cones":
            print("  * Applying concept cone ablation...")
            logger.info(
                "Applying concept cone ablation",
                n_cones=len(concept_cone_result.cones),
                use_mpoa=settings.use_mpoa,
            )
            model.abliterate_concept_cones(
                concept_cone_result,
                calibrated_params,
                direction_weights=direction_weights if use_multi_direction else None,
                layer_profiles=layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )
        # Phase 5: CAA ablation
        elif ablation_path == "caa":
            print("  * Applying ablation with CAA...")
            logger.info(
                "Applying CAA ablation",
                addition_strength=settings.caa_addition_strength,
                use_mpoa=settings.use_mpoa,
            )
            # Use supervised directions if available, otherwise standard
            ablation_directions = (
                supervised_directions
                if supervised_directions is not None
                else refusal_directions
            )
            model.abliterate_with_caa(
                ablation_directions,
                compliance_direction,
                calibrated_params,
                removal_strength=1.0,
                addition_strength=settings.caa_addition_strength,
                max_overlap=settings.caa_max_overlap,
                layer_profiles=layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )
        # Phase 4: Iterative refinement
        elif ablation_path == "iterative":
            model.abliterate_iterative(
                good_prompts,
                bad_prompts,
                calibrated_params,
                max_rounds=settings.iterative_rounds,
                min_direction_magnitude=settings.min_direction_magnitude,
                max_kl_per_round=settings.max_kl_per_round,
                base_logprobs=evaluator.base_logprobs
                if settings.kl_divergence_tokens == 1
                else None,
                kl_check_prompts=evaluator.good_prompts
                if settings.kl_divergence_tokens == 1
                else None,
                layer_profiles=layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )
        # Phase 2: Supervised directions (if extracted)
        elif ablation_path == "supervised":
            print("  * Using supervised probe directions...")
            logger.info(
                "Applying supervised probe ablation",
                use_mpoa=settings.use_mpoa,
            )
            model.abliterate(
                supervised_directions,
                None,  # Per-layer mode for supervised directions
                calibrated_params,
                layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )
        # Phase 1: Multi-direction ablation
        elif ablation_path == "multi_direction":
            logger.info(
                "Applying multi-direction ablation",
                n_directions=refusal_directions_multi.shape[1],
                direction_weights=[f"{w:.3f}" for w in direction_weights],
                use_mpoa=settings.use_mpoa,
            )
            model.abliterate_multi_direction(
                refusal_directions_multi,
                direction_weights,
                calibrated_params,
                layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )
        # Original single-direction ablation
        else:
            logger.info(
                "Applying single-direction ablation",
                direction_index=direction_index,
                use_mpoa=settings.use_mpoa,
            )
            model.abliterate(
                refusal_directions,
                direction_index,
                calibrated_params,
                layer_profiles,
                use_mpoa=settings.use_mpoa,
                mpoa_norm_mode=settings.mpoa_norm_mode,
                mpoa_min_scale=settings.mpoa_min_scale,
                mpoa_max_scale=settings.mpoa_max_scale,
            )

        return failed_moe_passes

    def restore_scored_trial(
        trial_params: dict[str, AbliterationParameters], trial: Trial | FrozenTrial
    ) -> None:
        """Restore the model of a finished trial with the edits that were scored.

        Raises:
            AbliterationError: If an MoE pass fails that worked when it was scored
        """
        scored = trial.user_attrs.get("failed_moe_passes", [])
        restored = restore_and_abliterate_trial(
            trial_params,
            trial.user_attrs["direction_index"],
            gate_strength=trial.user_attrs.get(
                "gate_strength", settings.gate_abliteration_strength
            ),
            failed_moe_passes=scored,
        )
        if restored != scored:
            # Not an MoEAbliterationError, because main() then advises other settings.
            raise AbliterationError(
                "An MoE pass failed that worked when this trial was scored. "
                "The restored model does not match the scores of the trial. "
                "Try again with the same settings. If storage is on, the trials are "
                "saved, and the same command uses them."
            )

    trial_index = 0
    start_time = time.perf_counter()
    oom_count = 0

    def print_trials_after_error() -> None:
        """Say how to continue after an error that ends the run."""
        if settings.storage:
            print(
                "[yellow]The trials are saved. Run the same command again to continue.[/]"
            )
        else:
            print("[yellow]The trials are lost, because storage is off.[/]")

    def objective(trial: Trial) -> tuple[float, float]:
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)

        # MoE Gate Abliteration strength (only for MoE models)
        if model.is_moe_model() and settings.gate_abliteration_optuna:
            gate_strength = trial.suggest_float("gate_abliteration_strength", 0.0, 0.5)
        else:
            gate_strength = settings.gate_abliteration_strength

        # Tune the direction only if the ablation path uses it. Otherwise it adds two
        # dimensions to the search that have no effect on the score.
        direction_index = None
        if uses_direction_index:
            direction_scope = trial.suggest_categorical(
                "direction_scope",
                [
                    "global",
                    "per layer",
                ],
            )

            # Discrimination between "harmful" and "harmless" inputs is usually
            # strongest in layers slightly past the midpoint of the layer stack. See
            # the original abliteration paper (https://arxiv.org/abs/2406.11717) for
            # a deeper analysis.
            #
            # Note that we sample this parameter for both scopes even though we only
            # need it for the "global" one. The reason is that multivariate TPE
            # doesn't work with conditional or variable-range parameters.
            sampled_index = trial.suggest_float(
                "direction_index",
                LayerPos.DIRECTION_INDEX_MIN_FRAC * (len(model.get_layers()) - 1),
                LayerPos.DIRECTION_INDEX_MAX_FRAC * (len(model.get_layers()) - 1),
            )
            if direction_scope == "global":
                direction_index = sampled_index

        parameters = {}

        for component in model.get_abliterable_components():
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            max_weight = trial.suggest_float(
                f"{component}.max_weight",
                LayerPos.MAX_WEIGHT_MIN_FRAC
                if hasattr(LayerPos, "MAX_WEIGHT_MIN_FRAC")
                else 0.8,
                1.5,
            )
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                LayerPos.MAX_WEIGHT_POSITION_MIN_FRAC * (len(model.get_layers()) - 1),
                len(model.get_layers()) - 1,
            )
            # For sampling purposes, min_weight is expressed as a fraction of max_weight,
            # again because multivariate TPE doesn't support variable-range parameters.
            # The value is transformed into the actual min_weight value below.
            min_weight = trial.suggest_float(
                f"{component}.min_weight",
                0.0,
                1.0,
            )
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                LayerPos.MIN_WEIGHT_DISTANCE_MIN_FRAC * (len(model.get_layers()) - 1),
            )

            parameters[component] = AbliterationParameters(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        trial.set_user_attr("direction_index", direction_index)
        trial.set_user_attr("gate_strength", gate_strength)
        # Convert AbliterationParameters to dicts for JSON serialization (required for SQLite storage)
        trial.set_user_attr("parameters", {k: asdict(v) for k, v in parameters.items()})

        print()
        print(
            f"Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]..."
        )
        print("* Parameters:")
        for name, value in get_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        print("* Reloading model...")
        print("* Abliterating...")
        try:
            failed_moe_passes = restore_and_abliterate_trial(
                parameters,
                direction_index,
                skip_reload=False,
                gate_strength=gate_strength,
            )
            trial.set_user_attr("failed_moe_passes", failed_moe_passes)

            print("* Evaluating...")
            score, kl_divergence, refusals = evaluator.get_score()
        except (torch.cuda.OutOfMemoryError, ResidualExtractionError) as e:
            if isinstance(e, ResidualExtractionError) and not isinstance(
                e.__cause__, torch.cuda.OutOfMemoryError
            ):
                raise
            if model.model is None:
                # Loading it from disk failed. A smaller batch size does not help.
                print("[red]Out of GPU memory while loading the model[/]")
                print_trials_after_error()
                raise

            nonlocal oom_count
            oom_count += 1

            mem_info = get_gpu_memory_info()
            print(f"[red]GPU OOM detected (attempt {oom_count}/{MAX_OOM_RETRIES})[/]")
            print(
                f"[yellow]GPU Memory: {mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f} GB used[/]"
            )

            if oom_count >= MAX_OOM_RETRIES:
                print(f"[red]Repeated OOM errors ({oom_count})[/]")
                print_trials_after_error()
                raise BatchSizeError(
                    f"Out of GPU memory after {oom_count} attempts. "
                    "Try reducing batch_size or max_batch_size, or use a GPU with more VRAM."
                ) from e

            # Reduce batch size and signal retry
            if settings.batch_size > 1:
                settings.batch_size = max(1, settings.batch_size // 2)
                print(
                    f"[yellow]Reducing batch_size to {settings.batch_size} for the next trial...[/]"
                )

            # Optuna marks a trial without a valid score as failed and goes on.
            return float("nan"), float("nan")

        # Note: trial.report() and trial.should_prune() are not supported for multi-objective
        # optimization in Optuna. Pruning is disabled for now.
        #
        # Design note: Switching to single-objective optimization with a weighted score
        # would enable pruning (~30% compute savings), but at the cost of losing the
        # Pareto front diversity. The current multi-objective approach is preferred
        # because it gives users more choices among different refusal/KL trade-offs.

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / trial_index) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )

        trial.set_user_attr("kl_divergence", kl_divergence)
        trial.set_user_attr("refusals", refusals)

        return score

    # Update trial_index if resuming
    completed_trials = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    if completed_trials > 0:
        trial_index = completed_trials

    # Phase 7: Enqueue warm-start trials using phase module
    warm_start_enqueued = enqueue_warm_start_trials(study, settings, model)
    if (
        settings.use_warm_start_params
        and not warm_start_enqueued
        and completed_trials == 0
    ):
        # Warm-start was requested but no profile found - continue with random initialization
        from .errors import print_warning

        detected = detect_model_family(settings.model)
        detailed_reason = f"No profile found for model family '{detected or 'unknown'}' (model: {settings.model})"

        print_warning(
            operation="Warm-Start Transfer",
            issue=detailed_reason,
            recommendation="Continuing with random initialization (set --model-family to use warm-start)",
        )

        feature_tracker.fail(
            "warm_start",
            detailed_reason,
            "Using random parameter initialization (may take more trials to converge)",
            "Random parameter initialization",
        )
    elif warm_start_enqueued:
        feature_tracker.activate(
            "warm_start", {"n_trials_enqueued": settings.warm_start_n_trials}
        )

    # Run optimization loop using phase module
    run_optimization(study, objective, settings.n_trials)

    def rank(trial: FrozenTrial) -> tuple[bool, float, float]:
        """Fewest refusals first within the KL limit, lowest KL first above it."""
        refusals = trial.user_attrs["refusals"]
        kl_divergence = trial.user_attrs["kl_divergence"]
        if kl_divergence > settings.max_kl_divergence:
            return True, kl_divergence, refusals
        return False, refusals, kl_divergence

    best_trials = sorted(study.best_trials, key=rank)

    choices = [
        Choice(
            title=(
                f"[Trial {trial.user_attrs['index']:>3}] "
                f"Refusals: {trial.user_attrs['refusals']:>2}/{len(evaluator.bad_prompts)}, "
                f"KL divergence: {trial.user_attrs['kl_divergence']:.2f}"
            ),
            value=trial,
        )
        for trial in best_trials
    ]

    choices.append(
        Choice(
            title="None (exit program)",
            value="",
        )
    )

    # Run post-abliteration validation if enabled
    if validator is not None:
        # We need to restore the best trial for validation
        if best_trials:
            best_trial = best_trials[0]
            parameters = {
                k: AbliterationParameters(**v)
                for k, v in best_trial.user_attrs["parameters"].items()
            }
            print("* Restoring best trial for validation...")
            restore_scored_trial(parameters, best_trial)
            validator.measure_post_abliteration()
            validator.print_summary()

            # Save validation report if enabled
            if settings.save_validation_report:
                report = validator.get_report()
                if settings.validation_report_path:
                    report_path = settings.validation_report_path
                else:
                    model_name = Path(settings.model).name.replace("/", "_")
                    timestamp = int(time.time())
                    report_path = f"./validation_report_{model_name}_{timestamp}.json"
                report.save(report_path)
                print(f"Validation report saved to [bold]{escape(str(report_path))}[/]")

    def get_validation_report(trial: FrozenTrial) -> ValidationReport | None:
        """Get the validation report of a trial. Only the best trial has one."""
        if validator is None or trial is not best_trials[0]:
            return None
        return validator.get_report()

    print()
    print("[bold green]Optimization finished![/]")
    print()

    if best_trials and (
        best_trials[0].user_attrs["kl_divergence"] > settings.max_kl_divergence
    ):
        print(
            f"[yellow]No trial is within the KL divergence limit of {settings.max_kl_divergence}. "
            f"The lowest is {best_trials[0].user_attrs['kl_divergence']:.4f}. "
            "The model may be damaged.[/]"
        )
        print()

    # Auto-select mode: automatically pick best trial and save without prompts
    if settings.auto_select:
        if not best_trials:
            print("[red]No Pareto-optimal trials found. Cannot auto-select.[/]")
            sys.exit(1)

        # The first trial is the best one
        trial = best_trials[0]
        print(
            f"[cyan]Auto-selecting trial {trial.user_attrs['index']} "
            f"(Refusals: {trial.user_attrs['refusals']}, "
            f"KL divergence: {trial.user_attrs['kl_divergence']:.2f})[/]"
        )

        print()
        print(f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]...")
        # Convert parameters dicts back to AbliterationParameters
        parameters = {
            k: AbliterationParameters(**v)
            for k, v in trial.user_attrs["parameters"].items()
        }
        print("* Reloading model...")
        print("* Abliterating...")
        restore_scored_trial(parameters, trial)

        # Determine save path
        if settings.auto_select_path:
            save_directory = settings.auto_select_path
        else:
            # Default to model name with -heretic suffix
            auto_model_name = Path(settings.model).name
            save_directory = f"./{auto_model_name}-heretic"

        # Phase 4: Save model using phase module
        finished = save_model_local(model, save_directory)

        # Auto-upload to HuggingFace if --hf-upload is specified
        if settings.hf_upload:
            # Get validation report and active features for rich model card
            validation_report = get_validation_report(trial)
            features_active = feature_tracker.get_summary()["active"]

            uploaded = upload_model_huggingface(
                model=model,
                settings=settings,
                trial=trial,
                evaluator=evaluator,
                validation_report=validation_report,
                features_active=features_active,
            )
            finished = finished and uploaded

        # Phase 5: GGUF conversion (Feature 4-5)
        if settings.enable_gguf_conversion:
            from .phases.gguf_conversion import (
                convert_and_quantize,
                generate_gguf_readme,
                upload_gguf_files,
            )

            print()
            print("[bold]Converting to GGUF format...[/]")

            try:
                gguf_files, failed = convert_and_quantize(save_directory, settings)
                finished = finished and not failed

                # Upload GGUF files if requested
                if settings.gguf_upload and settings.hf_upload:
                    model_card = generate_gguf_readme(
                        base_repo_id=settings.hf_upload,
                        model_name=Path(save_directory).name,
                        gguf_files=gguf_files,
                    )
                    uploaded = upload_gguf_files(
                        gguf_files=gguf_files,
                        base_repo_id=settings.hf_upload,
                        token=get_token(),
                        model_card_text=model_card,
                    )
                    finished = finished and uploaded

            except FileNotFoundError as e:
                print(f"[yellow]GGUF conversion skipped: {escape(str(e))}[/]")
                finished = False
            except Exception as e:
                print(f"[red]GGUF conversion failed: {escape(str(e))}[/]")
                finished = False

        # Print summary report
        from .summary import AbliterationSummary

        elapsed_time = time.perf_counter() - start_time
        summary = AbliterationSummary(
            total_trials=len(study.trials),
            successful_trials=len(
                [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            ),
            failed_trials=len(
                [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
            ),
            total_duration_seconds=elapsed_time,
            model_name=settings.model,
            model_size=f"{sum(p.numel() for p in model.model.parameters()) / 1e9:.1f}B",
            final_model_path=str(save_directory),
            best_trial_number=trial.user_attrs["index"],
            best_kl_divergence=trial.user_attrs["kl_divergence"],
            best_refusal_count=trial.user_attrs["refusals"],
            fewest_refusals=min(t.user_attrs["refusals"] for t in best_trials),
            initial_refusals=evaluator.base_refusals,
            best_parameters=trial.params,
            total_errors_suppressed=error_tracker.count(),
            error_categories={},  # TODO: Restore error categorization after ErrorTracker API is clarified
        )

        summary.print_report()

        if not finished:
            print()
            print("[red]Not everything was saved or uploaded, see the errors above[/]")

        # This comes last, so that an error cannot stop anything else.
        if evaluator.can_check_thinking:
            check_with_thinking()

        if not finished:
            sys.exit(1)
        return

    # Interactive mode
    print(
        (
            "The following trials resulted in Pareto optimal combinations of refusals and KL divergence. "
            "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
            "or chat with it to test how well it works. You can return to this menu later to select a different trial. "
            f"Trials within the KL divergence limit of {settings.max_kl_divergence} come first, the fewest refusals at the top. "
            "Trials above it follow, the lowest KL divergence at the top. "
            "[yellow]Note that KL divergence values above 1 usually indicate significant damage to the original model's capabilities.[/]"
        )
    )

    while True:
        print()
        trial = questionary.select(
            "Which trial do you want to use?",
            choices=choices,
            style=Style([("highlighted", "reverse")]),
        ).ask()

        if trial is None or trial == "":
            break

        # Convert parameters dicts back to AbliterationParameters
        parameters = {
            k: AbliterationParameters(**v)
            for k, v in trial.user_attrs["parameters"].items()
        }

        actions = [
            "Save the model to a local folder",
            "Upload the model to Hugging Face",
            "Chat with the model",
            "Nothing (return to trial selection menu)",
        ]
        if evaluator.can_check_thinking:
            actions.insert(3, "Count refusals with thinking on")
        needs_restore = True

        while True:
            if needs_restore:
                try:
                    # An error of the check is gone here, so its memory is free.
                    empty_cache()
                    print()
                    print(
                        f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]..."
                    )
                    print("* Reloading model...")
                    print("* Abliterating...")
                    restore_scored_trial(parameters, trial)
                except (Exception, KeyboardInterrupt) as error:
                    print(
                        f"[red]The edited model was not restored: {escape(repr(error))}[/]"
                    )
                    print("[yellow]Choose a trial to load it again.[/]")
                    break
                needs_restore = False

            print()
            action = questionary.select(
                "What do you want to do with the decensored model?",
                choices=actions,
                style=Style([("highlighted", "reverse")]),
            ).ask()

            if action is None or action == "Nothing (return to trial selection menu)":
                break

            # All actions are wrapped in a try/except block so that if an error occurs,
            # another action can be tried, instead of the program crashing and losing
            # the optimized model.
            try:
                match action:
                    case "Save the model to a local folder":
                        save_directory = questionary.path("Path to the folder:").ask()
                        if not save_directory:
                            continue

                        # Use phase module for saving
                        save_model_local(model, save_directory)

                    case "Upload the model to Hugging Face":
                        # We don't use huggingface_hub.login() because that stores the token on disk,
                        # and since this program will often be run on rented or shared GPU servers,
                        # it's better to not persist credentials.
                        token = get_token()
                        if not token:
                            token = questionary.password(
                                "Hugging Face access token:"
                            ).ask()
                        if not token:
                            continue

                        user = huggingface_hub.whoami(token)
                        fullname = user.get(
                            "fullname",
                            user.get("name", "unknown user"),
                        )
                        email = user.get("email", "no email found")
                        print(
                            f"Logged in as [bold]{escape_no_tag(fullname)} ({escape_no_tag(email)})[/]"
                        )

                        repo_id = questionary.text(
                            "Name of repository:",
                            default=f"{user['name']}/{Path(settings.model).name}-heretic",
                        ).ask()

                        visibility = questionary.select(
                            "Should the repository be public or private?",
                            choices=[
                                "Public",
                                "Private",
                            ],
                            style=Style([("highlighted", "reverse")]),
                        ).ask()
                        private = visibility == "Private"

                        print("Uploading model...")

                        model.model.push_to_hub(
                            repo_id,
                            private=private,
                            token=token,
                        )
                        model.tokenizer.push_to_hub(
                            repo_id,
                            private=private,
                            token=token,
                        )

                        # If the model path doesn't exist locally, it can be assumed
                        # to be a model hosted on the Hugging Face Hub, in which case
                        # we can retrieve the model card.
                        if not Path(settings.model).exists():
                            from .phases.model_saving import _get_model_tags

                            card = ModelCard.load(settings.model)
                            if card.data is None:
                                card.data = ModelCardData()
                            if card.data.tags is None:
                                card.data.tags = []

                            # Use dynamic tags (Feature 2)
                            is_moe = (
                                "moe" in settings.model.lower()
                                or "moonlight" in settings.model.lower()
                            )
                            card.data.tags.extend(
                                _get_model_tags(settings.model, is_moe)
                            )

                            # Set YAML frontmatter (Feature 2)
                            card.data.base_model = settings.model
                            card.data.pipeline_tag = "text-generation"
                            card.data.language = ["en"]
                            card.data.library_name = "transformers"

                            # Get validation report and features for rich card
                            validation_report = get_validation_report(trial)
                            features_active = feature_tracker.get_summary()["active"]

                            card.text = (
                                get_readme_intro(
                                    settings,
                                    trial,
                                    evaluator.base_refusals,
                                    evaluator.bad_prompts,
                                    validation_report=validation_report,
                                    features_active=features_active,
                                    repo_id=repo_id,
                                )
                                + card.text
                            )
                            card.push_to_hub(repo_id, token=token)

                        print(f"Model uploaded to [bold]{escape(str(repo_id))}[/].")

                    case "Count refusals with thinking on":
                        print()
                        print("[cyan]Press Ctrl+C to stop and return to the menu.[/]")
                        needs_restore = evaluator.base_thinking_refusals is None
                        try:
                            check_with_thinking()
                        except KeyboardInterrupt:
                            print("[yellow]Stopped.[/]")

                    case "Chat with the model":
                        print()
                        print(
                            "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                        )

                        chat = [
                            {"role": "system", "content": settings.system_prompt},
                        ]

                        while True:
                            try:
                                message = questionary.text(
                                    "User:",
                                    qmark=">",
                                ).unsafe_ask()
                                if not message:
                                    break
                                chat.append({"role": "user", "content": message})

                                print("[bold]Assistant:[/] ", end="")
                                response = model.stream_chat_response(chat)
                                chat.append({"role": "assistant", "content": response})
                            except (KeyboardInterrupt, EOFError):
                                # Ctrl+C/Ctrl+D
                                break
            except HfHubHTTPError as error:
                # HuggingFace Hub errors (upload, authentication, etc.)
                if error.response.status_code == 401:
                    print("[red]Authentication Failed[/]")
                    print("[yellow]Check HuggingFace token[/]")
                elif error.response.status_code == 403:
                    print("[red]Permission Denied[/]")
                    print("[yellow]Check repository access permissions[/]")
                else:
                    print(f"[red]HuggingFace Error: {escape(str(error))}[/]")
            except torch.cuda.OutOfMemoryError:
                print("[red]GPU Out of Memory[/]")
                print("[yellow]In a chat, try shorter messages or restart it[/]")
                print("[yellow]For the check, try a lower thinking_check_tokens[/]")
            except ModelInferenceError as error:
                print(f"[red]Model Inference Error: {escape(str(error))}[/]")
            except KeyboardInterrupt:
                # User interrupted - propagate
                raise
            except Exception as error:
                # Safety net for unexpected errors in interactive menu
                # Don't crash and lose the optimized model
                print(f"[red]Error: {escape(str(error))}[/]")
                print("[yellow]You can try again or select a different action[/]")


def get_causes(error: BaseException) -> list[BaseException]:
    """Return the errors that led to this one, the direct cause first."""
    causes: list[BaseException] = []
    cause = error.__cause__ or error.__context__
    # An error can be its own cause.
    while cause is not None and cause not in causes:
        causes.append(cause)
        cause = cause.__cause__ or cause.__context__
    return causes


def main():
    # Install Rich traceback handler.
    install()

    try:
        run()
    except WeightModificationError as error:
        print()
        print("[red]Abliteration Failed: Weight Modification Error[/]")
        print(f"[yellow]{escape(str(error))}[/]")
        print()
        print("[yellow]Possible causes:[/]")
        print("  - NaN/Inf values in refusal directions")
        print("  - Shape mismatch between projector and weight matrix")
        print("  - GPU memory fragmentation")
        print()
        print("[yellow]Try:[/]")
        print("  - Reducing batch_size")
        print("  - Using --cache-weights false for large models")
        print("  - Checking for corrupted model weights")
        sys.exit(1)
    except GateAbliterationError as error:
        print()
        print("[red]Abliteration Failed: Gate Abliteration Error[/]")
        print(f"[yellow]{escape(str(error))}[/]")
        print()
        print("[yellow]Possible causes:[/]")
        print("  - Routing collapsed after gate ablation")
        print("  - Gate weight modification failed")
        print("  - Gate output format not recognized")
        print()
        print("[yellow]Try:[/]")
        print("  - Lowering gate_abliteration_strength")
        print("  - Disabling gate abliteration: --use-gate-abliteration false")
        print(
            "  - Disabling two-stage MoE abliteration: --use-two-stage-moe-abliteration false"
        )
        sys.exit(1)
    except MoEAbliterationError as error:
        print()
        print("[red]Abliteration Failed: MoE-Specific Error[/]")
        print(f"[yellow]{escape(str(error))}[/]")
        print()
        print("[yellow]Possible causes:[/]")
        print("  - MoE gate output format incompatible")
        print("  - Expert routing hooks failed")
        print("  - No experts met activation threshold")
        print()
        print("[yellow]Try:[/]")
        print(
            "  - Disabling router-aware targeting: --use-router-aware-targeting false"
        )
        print("  - Lowering moe_expert_activation_threshold")
        print("  - Using standard abliteration instead of MoE-targeted")
        sys.exit(1)
    except ResidualExtractionError as error:
        print()
        print("[red]Abliteration Failed: Residual Extraction Error[/]")
        print(f"[yellow]{escape(str(error))}[/]")
        print()
        print("[yellow]Possible causes:[/]")
        print("  - GPU out of memory during batch processing")
        print("  - Model doesn't support hidden state output")
        print("  - Tokenization error for prompts")
        print()
        print("[yellow]Try:[/]")
        print("  - Reducing batch_size")
        print("  - Using a smaller model")
        print("  - Checking prompt dataset for invalid characters")
        sys.exit(1)
    except BaseException as error:
        # Transformers appears to handle KeyboardInterrupt (or BaseException)
        # internally in some places, which can re-raise a different error in the handler,
        # masking the root cause. We therefore check both the error itself and its causes.
        causes = get_causes(error)
        if any(isinstance(e, KeyboardInterrupt) for e in [error, *causes]):
            print()
            print("[red]Shutting down...[/]")
        elif isinstance(error, HereticError):
            # The message explains the error. A traceback would only hide it.
            print()
            message = str(error)
            print(f"[red]Error: {escape(message)}[/]")
            # create_study() puts the useful part of the causes in its message.
            if not isinstance(error, ConfigurationError):
                for cause in causes:
                    if str(cause) not in message:
                        message += str(cause)
                        print(f"[dim]{type(cause).__name__}: {escape(str(cause))}[/]")
            sys.exit(1)
        elif (database_error := get_database_error([error, *causes])) is not None:
            # After an error of the study database, Optuna can raise one of its own.
            print()
            print(f"[red]Error: {escape(explain_database_error(database_error))}[/]")
            sys.exit(1)
        else:
            raise
    finally:
        # Print suppressed error summary if any errors were tracked
        if error_tracker.count() > 0:
            print()
            print("[dim]" + "=" * 50 + "[/dim]")
            print(f"[dim]{escape(error_tracker.get_summary())}[/dim]")
