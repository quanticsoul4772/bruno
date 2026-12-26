"""Tests for edits that fail. A partly edited model must not be used."""

from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, patch

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from bruno.exceptions import (
    MoEAbliterationError,
    ResidualExtractionError,
    WeightModificationError,
)
from bruno.model import AbliterationParameters, Model

N_LAYERS = 2
DIM = 8
OOM = torch.cuda.OutOfMemoryError
DIRECTIONS = torch.nn.functional.normalize(torch.ones(N_LAYERS + 1, DIM), dim=1)
PARAMETERS = {
    name: AbliterationParameters(1.0, 0.0, 1.0, 10.0)
    for name in ("attn.o_proj", "mlp.down_proj")
}


class TinyMoE(torch.nn.Module):
    """Two routed experts and a shared expert, named as in DeepSeek models."""

    def __init__(self) -> None:
        super().__init__()

        def expert() -> torch.nn.Module:
            module = torch.nn.Module()
            module.down_proj = torch.nn.Linear(DIM, DIM, bias=False)
            return module.requires_grad_(False)

        self.experts = torch.nn.ModuleList([expert(), expert()])
        self.shared_experts = expert()


@pytest.fixture
def model():
    model = Model.__new__(Model)
    model.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=DIM,
            intermediate_size=DIM,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=2,
        )
    ).requires_grad_(False)
    model.settings = SimpleNamespace(
        validate_abliteration=True, use_moe_shared_experts=True
    )
    model._cached_layers = None
    model.protected_basis = None
    model.get_residuals_batched = lambda prompts: torch.full(
        (1, N_LAYERS + 1, DIM), float(len(prompts))
    )
    return model


def single(model, **kwargs):
    return model.abliterate(DIRECTIONS, None, PARAMETERS, **kwargs)


def multi_direction(model, **kwargs):
    directions = DIRECTIONS.unsqueeze(1).expand(-1, 2, -1)
    return model.abliterate_multi_direction(
        directions, [1.0, 0.5], PARAMETERS, **kwargs
    )


def concept_cones(model, direction_weights=None, **kwargs):
    cone = SimpleNamespace(
        cluster_id=0, size=1, directions=DIRECTIONS.unsqueeze(1).expand(-1, 2, -1)
    )
    return model.abliterate_concept_cones(
        SimpleNamespace(cones=[cone, cone]), PARAMETERS, direction_weights, **kwargs
    )


def concept_cones_with_weights(model, **kwargs):
    return concept_cones(model, [1.0, 0.5], **kwargs)


def caa(model, **kwargs):
    other = DIRECTIONS * torch.tensor([1.0, -1.0] * (DIM // 2))
    return model.abliterate_with_caa(DIRECTIONS, other, PARAMETERS, **kwargs)


def caa_with_several_directions(model, **kwargs):
    directions = DIRECTIONS.unsqueeze(1).expand(-1, 2, -1)
    other = DIRECTIONS * torch.tensor([1.0, -1.0] * (DIM // 2))
    return model.abliterate_with_caa(directions, other, PARAMETERS, **kwargs)


def iterative(model, **kwargs):
    return model.abliterate_iterative(["a"], ["b", "c"], PARAMETERS, **kwargs)


PATHS = [
    single,
    multi_direction,
    concept_cones,
    concept_cones_with_weights,
    caa,
    caa_with_several_directions,
    iterative,
]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    ("error", "expected"),
    [(OOM("CUDA out of memory"), OOM), (RuntimeError("x"), WeightModificationError)],
)
def test_failed_edit_is_not_skipped(model, path, error, expected):
    path(model, use_mpoa=True)
    model._apply_mpoa_projection = MagicMock(side_effect=[None, error, None])
    with pytest.raises(expected) as raised:
        path(model, use_mpoa=True)
    assert error in (raised.value, raised.value.__cause__)
    assert model._apply_mpoa_projection.call_count == 2


def test_out_of_memory_for_the_projector_is_not_skipped(model):
    projector = MagicMock()
    projector.to.side_effect = [projector, OOM]
    with patch("bruno.model.torch.outer", return_value=projector), pytest.raises(OOM):
        single(model)


@pytest.mark.parametrize("step", ["matrix", "projector", "addition"])
@pytest.mark.parametrize(
    ("error", "expected"), [(OOM, OOM), (RuntimeError, WeightModificationError)]
)
def test_failed_addition_is_not_skipped(model, step, error, expected):
    model.settings.validate_abliteration = False  # The mocks have no numbers.
    model.abliterate = MagicMock(return_value={})
    o_proj = MagicMock()
    projector = MagicMock()
    projector.to.return_value = projector
    model._get_attn_o_proj = MagicMock(return_value=o_proj)
    failing = {
        "matrix": model._get_attn_o_proj,
        "projector": projector.to,
        "addition": o_proj.data.add_,
    }[step]
    results = [DEFAULT, error] + [DEFAULT] * 4
    if step == "projector":  # It is also called once per layer to change the type.
        results = [DEFAULT] * 3 + [error, DEFAULT]
    failing.side_effect = results
    with patch("bruno.model.torch.outer", return_value=projector):
        with pytest.raises(expected) as raised:
            caa(model)
    if expected is WeightModificationError:
        assert "at layer 1" in str(raised.value)
    assert o_proj.data.add_.call_count == (2 if step == "addition" else 1)


def test_failed_second_round_is_not_skipped(model):
    error = ResidualExtractionError("x")
    first_round = [torch.zeros(1, N_LAYERS + 1, DIM), torch.ones(1, N_LAYERS + 1, DIM)]
    model.get_residuals_batched = MagicMock(side_effect=[*first_round, error])
    with pytest.raises(ResidualExtractionError):
        iterative(model)


def test_failed_kl_check_is_not_skipped(model):
    model.get_logprobs_batched = MagicMock(side_effect=OOM)
    with pytest.raises(OOM):
        iterative(model, base_logprobs=torch.zeros(1, 4), kl_check_prompts=["a"])


@pytest.mark.parametrize("edit", range(6))
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OOM, OOM),
        (RuntimeError, MoEAbliterationError),
        (ValueError, MoEAbliterationError),
    ],
)
def test_failed_moe_edit_is_not_skipped(model, edit, error, expected):
    """Layer 0 is dense. Layer 1 has attention, two experts and a shared expert."""
    model.get_layers()[1].mlp = TinyMoE()

    def run():
        return model.abliterate_moe_targeted(
            DIRECTIONS, PARAMETERS, {1: [0, 1]}, use_mpoa=True
        )

    model._apply_mpoa_projection = MagicMock()
    assert run()["errors_suppressed"] == 0
    assert model._apply_mpoa_projection.call_count == 6
    results = [None] * edit + [error] + [None] * 6
    model._apply_mpoa_projection = MagicMock(side_effect=results)
    with pytest.raises(expected):
        run()
    assert model._apply_mpoa_projection.call_count == edit + 1


def test_out_of_memory_for_the_moe_projector_is_not_skipped(model):
    projector = MagicMock()
    projector.to.side_effect = [projector, OOM]
    with patch("bruno.model.torch.outer", return_value=projector), pytest.raises(OOM):
        model.abliterate_moe_targeted(DIRECTIONS, PARAMETERS, {})
