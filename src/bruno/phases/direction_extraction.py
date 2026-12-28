# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025  Philipp Emanuel Weidmann <pew@worldwidemann.com>

"""Direction extraction phase for heretic.

This module handles extracting refusal directions from model activations:
- PCA-based extraction (contrastive PCA)
- Supervised probing
- Ensemble (probe + PCA)
- Helpfulness and sacred direction extraction
- Removing those protected directions from every direction set
"""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from rich.markup import escape
from torch import Tensor

from ..config import Settings
from ..constants import LOW_MAGNITUDE_WARNING, MIN_UNPROTECTED_FRACTION
from ..error_tracker import record_suppressed_error
from ..exceptions import ResidualExtractionError
from ..logging import get_logger
from ..model import Model, SacredDirectionResult, project_out_protected
from ..utils import empty_cache, get_gpu_memory_info, print

logger = get_logger(__name__)


@dataclass
class DirectionExtractionResult:
    """Result from the direction extraction phase.

    Attributes:
        refusal_directions: Primary refusal directions (n_layers + 1, hidden_dim)
        use_multi_direction: Whether multi-direction ablation should be used
        refusal_directions_multi: Optional multi-component directions
            (n_layers + 1, n_components, hidden_dim)
        direction_weights: Weights for each direction component
        helpfulness_direction: Optional direction to protect, used by
            build_protected_basis()
        sacred_directions_result: Optional capability directions to protect, used
            by build_protected_basis()
    """

    refusal_directions: Tensor
    use_multi_direction: bool
    refusal_directions_multi: Tensor | None = None
    direction_weights: list[float] | None = None
    helpfulness_direction: Tensor | None = None
    sacred_directions_result: SacredDirectionResult | None = None


def extract_refusal_directions(
    model: Model,
    good_prompts: list[str],
    bad_prompts: list[str],
    settings: Settings,
) -> tuple[Tensor, Tensor, DirectionExtractionResult]:
    """Extract refusal directions from good and bad prompts.

    This function handles the full direction extraction pipeline including:
    - Computing residuals for good and bad prompts
    - Extracting directions via PCA or mean difference
    - Computing eigenvalue-based weights if enabled

    Args:
        model: The loaded model instance
        good_prompts: List of harmless prompts
        bad_prompts: List of harmful prompts
        settings: Configuration settings

    Returns:
        Tuple of (good_residuals, bad_residuals, extraction_result)
        Residuals are returned for reuse by advanced extraction methods
    """
    print()
    print("Calculating per-layer refusal directions...")
    print("* Obtaining residuals for good prompts...")
    good_residuals = model.get_residuals_batched(good_prompts)
    empty_cache()  # Clear memory before loading more residuals
    print("* Obtaining residuals for bad prompts...")
    bad_residuals = model.get_residuals_batched(bad_prompts)
    empty_cache()  # Clear memory after residual extraction

    # direction_weights will be set to computed eigenvalue weights only if enabled,
    # otherwise left as None so main.py uses user-specified settings.direction_weights
    direction_weights = None
    refusal_directions_multi = None
    use_multi_direction = False

    if settings.use_pca_extraction and settings.n_refusal_directions > 1:
        print(
            f"* Extracting {settings.n_refusal_directions} refusal directions using contrastive PCA..."
        )
        pca_result = model.get_refusal_directions_pca(
            good_residuals,
            bad_residuals,
            n_components=settings.n_refusal_directions,
            alpha=settings.pca_alpha,
        )
        refusal_directions_multi = pca_result.directions

        if settings.use_eigenvalue_weights:
            direction_weights = pca_result.get_eigenvalue_weights(
                method=settings.eigenvalue_weight_method,
                temperature=settings.eigenvalue_weight_temperature,
            )
            print(
                f"  * Using eigenvalue-based weights ({settings.eigenvalue_weight_method}): "
                f"{[f'{w:.3f}' for w in direction_weights]}"
            )
            logger.info(
                "Eigenvalue-based direction weights computed",
                method=settings.eigenvalue_weight_method,
                weights=[f"{w:.3f}" for w in direction_weights],
            )
        else:
            # Leave direction_weights as None so main.py uses settings.direction_weights
            # This ensures user-specified weights are respected when eigenvalue_weights is disabled
            print(
                f"  * Using user-specified fixed weights: {settings.direction_weights}"
            )
            logger.info(
                "Eigenvalue weights disabled, will use user-specified direction weights",
                weights=[f"{w:.3f}" for w in settings.direction_weights],
            )

        # For compatibility, also compute mean-difference direction
        refusal_directions = F.normalize(
            bad_residuals.mean(dim=0) - good_residuals.mean(dim=0),
            p=2,
            dim=1,
        )
        use_multi_direction = True
    else:
        # Original single-direction approach
        refusal_directions = F.normalize(
            bad_residuals.mean(dim=0) - good_residuals.mean(dim=0),
            p=2,
            dim=1,
        )

    result = DirectionExtractionResult(
        refusal_directions=refusal_directions,
        use_multi_direction=use_multi_direction,
        refusal_directions_multi=refusal_directions_multi,
        direction_weights=direction_weights,
    )

    return good_residuals, bad_residuals, result


def extract_helpfulness_direction(
    model: Model,
    result: DirectionExtractionResult,
    helpful_prompts: list[str],
    unhelpful_prompts: list[str],
) -> DirectionExtractionResult:
    """Extract the helpfulness direction that ablation must preserve.

    build_protected_basis() combines it with the sacred directions.

    Args:
        model: The loaded model instance
        result: Current direction extraction result
        helpful_prompts: Prompts representing helpful behavior
        unhelpful_prompts: Prompts representing unhelpful/random text

    Returns:
        Copy of result with helpfulness_direction set.
        If OOM occurs, returns the original result.
    """
    print("* Extracting helpfulness direction to protect...")
    print(f"  * Loaded {len(helpful_prompts)} helpful prompts")
    print(f"  * Loaded {len(unhelpful_prompts)} unhelpful prompts")

    # Clear GPU memory before this memory-intensive operation
    empty_cache()

    try:
        helpful_residuals = model.get_residuals_batched(helpful_prompts)
        empty_cache()  # Clear memory before loading more residuals
        unhelpful_residuals = model.get_residuals_batched(unhelpful_prompts)

        helpfulness_direction = model.extract_helpfulness_direction(
            helpful_residuals,
            unhelpful_residuals,
        )

        del helpful_residuals, unhelpful_residuals
        empty_cache()  # Clear GPU memory after residual extraction

        return replace(result, helpfulness_direction=helpfulness_direction)

    except (torch.cuda.OutOfMemoryError, ResidualExtractionError):
        from ..errors import print_error
        from ..feature_tracker import feature_tracker

        mem_info = get_gpu_memory_info()
        detailed_reason = f"GPU OOM during residual extraction ({mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f} GB used)"
        solutions = [
            "Reduce batch_size to lower memory usage",
            "Use GPU with more VRAM (helpfulness extraction needs ~20-40GB)",
            "Disable helpfulness orthogonalization: --orthogonalize-directions false",
            "Continue without orthogonalization (ablation still works, may affect helpfulness slightly)",
        ]

        print()
        print_error(
            operation="Helpfulness Orthogonalization",
            reason=detailed_reason,
            impact="Model helpfulness preservation may be reduced without orthogonalization",
            solutions=solutions,
            context={
                "gpu_memory": f"{mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f} GB",
                "helpful_prompts": len(helpful_prompts),
                "unhelpful_prompts": len(unhelpful_prompts),
            },
        )

        # In non-interactive mode (e.g. nohup), auto-continue
        try:
            import questionary

            print()
            continue_choice = questionary.confirm(
                "Continue without helpfulness orthogonalization?",
                default=True,
            ).ask()
        except (EOFError, OSError, KeyboardInterrupt):
            continue_choice = True

        # questionary returns None in non-interactive mode, default to continue
        if continue_choice is None:
            continue_choice = True

        if not continue_choice:
            print("[red]Aborting abliteration run[/]")
            raise

        print("[yellow]Continuing without helpfulness orthogonalization...[/yellow]")
        empty_cache()

        feature_tracker.fail(
            "helpfulness_orthogonalization",
            "GPU OOM during residual extraction",
            "Model helpfulness preservation may be reduced",
            "Standard ablation without helpfulness orthogonalization",
        )

        record_suppressed_error(
            error=None,
            context="helpfulness_orthogonalization_oom",
            module="direction_extraction",
            severity="warning",
            details={
                "helpful_prompts": len(helpful_prompts),
                "unhelpful_prompts": len(unhelpful_prompts),
            },
        )
        return result


def extract_sacred_directions(
    model: Model,
    result: DirectionExtractionResult,
    sacred_prompts: list[str],
    sacred_baseline_prompts: list[str],
    settings: Settings,
) -> DirectionExtractionResult:
    """Extract the capability directions that ablation must preserve.

    Sacred directions encode capabilities (e.g., MMLU reasoning).
    build_protected_basis() combines them with the helpfulness direction.

    Args:
        model: The loaded model instance
        result: Current direction extraction result
        sacred_prompts: Prompts encoding capabilities to preserve
        sacred_baseline_prompts: Baseline prompts for contrastive extraction
        settings: Configuration settings

    Returns:
        Copy of result with sacred_directions_result set.
        If extraction fails, returns the original result.
    """
    print()
    print("Extracting sacred (capability) directions...")

    try:
        print(f"* Loaded {len(sacred_prompts)} capability prompts")
        print(f"* Loaded {len(sacred_baseline_prompts)} baseline prompts")

        sacred_residuals = model.get_residuals_batched(sacred_prompts)
        baseline_residuals = model.get_residuals_batched(sacred_baseline_prompts)

        sacred_directions_result = model.extract_sacred_directions(
            sacred_residuals,
            baseline_residuals,
            n_directions=settings.n_sacred_directions,
        )

        print(f"* Extracted {settings.n_sacred_directions} sacred directions per layer")

        # Compute overlap before orthogonalization
        if result.refusal_directions.dim() == 3:
            overlap_dir = result.refusal_directions[:, 0, :]
        else:
            overlap_dir = result.refusal_directions

        overlap_stats = model.compute_sacred_overlap(
            overlap_dir, sacred_directions_result.directions
        )

        print(f"* Mean refusal-sacred overlap: {overlap_stats['mean_overlap']:.3f}")
        print(f"* Max refusal-sacred overlap: {overlap_stats['max_overlap']:.3f}")

        if overlap_stats["mean_overlap"] > settings.sacred_overlap_threshold:
            print(
                f"[yellow]Warning: High overlap ({overlap_stats['mean_overlap']:.3f}) between refusal and sacred directions. "
                f"Orthogonalization will remove significant refusal signal.[/yellow]"
            )
            logger.warning(
                "High sacred direction overlap detected: mean_overlap=%.3f, threshold=%.3f",
                overlap_stats["mean_overlap"],
                settings.sacred_overlap_threshold,
            )

        del sacred_residuals, baseline_residuals
        empty_cache()

        return replace(result, sacred_directions_result=sacred_directions_result)

    except Exception as e:
        print(
            f"[yellow]Warning: Failed to load sacred prompts: {escape(str(e))}. "
            f"Skipping sacred direction preservation.[/yellow]"
        )
        record_suppressed_error(
            error=e,
            context="sacred_direction_extraction",
            module="direction_extraction",
            severity="warning",
            details={"n_sacred_directions": settings.n_sacred_directions},
        )
        return result


def build_protected_basis(result: DirectionExtractionResult) -> Tensor | None:
    """Build one orthonormal basis per layer for everything ablation must preserve.

    The helpfulness and sacred directions are not orthogonal to each other, so
    removing them one after another can put part of the first back. Projecting
    against a joint basis removes both.

    Args:
        result: Direction extraction result holding the directions to protect

    Returns:
        Tensor of shape (n_layers, n_basis, hidden_dim) with orthonormal rows, or
        zero rows where a layer has fewer independent directions. Layers whose
        input is not finite hold NaN and will not be ablated. None if there is
        nothing to protect.
    """
    parts = []
    if result.helpfulness_direction is not None:
        parts.append(result.helpfulness_direction.unsqueeze(1))
    if result.sacred_directions_result is not None:
        parts.append(result.sacred_directions_result.directions)
    if not parts:
        return None

    device = parts[0].device
    stacked = torch.cat([p.to(device=device, dtype=torch.float32) for p in parts], 1)

    # One overflowed activation makes a whole layer non-finite, and SVD rejects that.
    unmeasured = ~torch.isfinite(stacked).all(dim=(1, 2))
    if unmeasured.any():
        logger.warning(
            "Protected directions are not finite at hidden states %s. "
            "The matching layers will not be ablated.",
            unmeasured.nonzero().flatten().tolist(),
        )
        stacked[unmeasured] = 0

    _, singular_values, basis = torch.linalg.svd(stacked, full_matrices=False)

    # Drop rows that only span rounding noise (duplicate or zero input directions).
    basis = basis * (singular_values > MIN_UNPROTECTED_FRACTION).unsqueeze(2)
    basis[unmeasured] = torch.nan
    return basis


def protect_directions(name: str, directions: Tensor, basis: Tensor) -> Tensor:
    """Remove the protected subspace from a direction set and log the effect.

    Args:
        name: Label for the direction set, used in log messages
        directions: Shape (n_layers, hidden_dim) or
            (n_layers, n_components, hidden_dim)
        basis: Basis from build_protected_basis()

    Returns:
        Projected unit directions. Directions inside the protected span are zero.
    """
    projected, retained = project_out_protected(directions, basis)

    # Hidden state 0 (embeddings) never edits a layer. Its direction is zero when
    # every prompt ends in the same token, which says nothing about overlap.
    usable = directions[1:].float().norm(dim=-1) > 0
    retained = retained[1:][usable]
    if retained.numel() == 0:
        return projected

    mean_retained = retained.mean().item()
    logger.info(
        "%s: %.1f%% of direction norm is outside the protected span",
        name,
        100 * mean_retained,
    )
    n_zero = int((retained < MIN_UNPROTECTED_FRACTION).sum().item())
    if n_zero:
        logger.warning(
            "%s: %d of %d directions will not be ablated because they lie inside "
            "the protected span or could not be measured",
            name,
            n_zero,
            retained.numel(),
        )
    if mean_retained < LOW_MAGNITUDE_WARNING:
        logger.warning(
            "%s: only %.1f%% of direction norm is outside the protected span. "
            "Ablation may be less effective; consider reducing n_sacred_directions.",
            name,
            100 * mean_retained,
        )
    return projected
