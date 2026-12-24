# SPDX-License-Identifier: AGPL-3.0-or-later

"""Every ablation path must leave the protected (helpfulness + sacred) span alone.

Weight tests run on a small randomly initialized Llama, so they check real module
layouts and layer offsets without downloading anything.
"""

import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from bruno.config import Settings
from bruno.model import (
    AbliterationParameters,
    ConceptCone,
    ConceptConeExtractionResult,
    Model,
    RefusalCircuit,
    SacredDirectionResult,
    project_out_protected,
)
from bruno.phases import (
    DirectionExtractionResult,
    build_protected_basis,
    extract_helpfulness_direction,
    extract_sacred_directions,
    protect_directions,
)

N_LAYERS = 4
N_STATES = N_LAYERS + 1  # hidden states include the embeddings at index 0
DIM = 32


def unit(*shape: int) -> torch.Tensor:
    return F.normalize(torch.randn(*shape), p=2, dim=-1)


def extraction_result(helpfulness=None, sacred=None) -> DirectionExtractionResult:
    return DirectionExtractionResult(
        refusal_directions=unit(N_STATES, DIM),
        use_multi_direction=False,
        helpfulness_direction=helpfulness,
        sacred_directions_result=None
        if sacred is None
        else SacredDirectionResult(sacred, torch.ones(sacred.shape[:2])),
    )


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def protected():
    """Helpfulness and sacred directions that overlap each other."""
    sacred = unit(N_STATES, 3, DIM)
    helpfulness = F.normalize(sacred[:, 0] + unit(N_STATES, DIM), p=2, dim=1)
    return helpfulness, sacred


@pytest.fixture
def basis(protected):
    return build_protected_basis(extraction_result(*protected))


@pytest.fixture
def overlapping(protected):
    """Builds unit directions that lean into the protected span."""
    helpfulness, sacred = protected
    lean = helpfulness + sacred.sum(dim=1)

    def build(*components: int) -> torch.Tensor:
        shape = (N_STATES, *components, DIM)
        offset = lean.unsqueeze(1) if components else lean
        return F.normalize(unit(*shape) + offset, p=2, dim=-1)

    return build


def make_tiny_model(n_kv_heads: int = 2) -> Model:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=DIM,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=n_kv_heads,
    )
    model = Model.__new__(Model)
    model.model = LlamaForCausalLM(config).requires_grad_(False)
    model.settings = SimpleNamespace(
        validate_abliteration=True, use_moe_shared_experts=True
    )
    model._cached_layers = None
    return model


@pytest.fixture
def tiny_model():
    return make_tiny_model()


class TinyMoE(torch.nn.Module):
    """Two routed experts and a shared expert, named as in DeepSeek models."""

    def __init__(self) -> None:
        super().__init__()

        def expert() -> torch.nn.Module:
            module = torch.nn.Module()
            module.down_proj = torch.nn.Linear(64, DIM, bias=False)
            return module.requires_grad_(False)

        self.experts = torch.nn.ModuleList([expert(), expert()])
        self.shared_experts = expert()


def parameters() -> dict[str, AbliterationParameters]:
    """Edit every layer at full strength."""
    return {
        name: AbliterationParameters(1.0, 2.0, 1.0, 10.0)
        for name in ("attn.o_proj", "mlp.down_proj")
    }


def edited_matrices(model: Model) -> list[tuple[int, torch.Tensor]]:
    return [
        (layer, matrix)
        for layer in range(N_LAYERS)
        for group in model.get_layer_matrices(layer).values()
        for matrix in group
    ] + [
        (index, layer.mlp.shared_experts.down_proj.weight)
        for index, layer in enumerate(model.get_layers())
        if isinstance(layer.mlp, TinyMoE)
    ]


class TestProtectedBasis:
    def test_nothing_to_protect(self):
        assert build_protected_basis(extraction_result()) is None

    def test_rows_are_orthonormal_and_span_both(self, protected, basis):
        helpfulness, sacred = protected
        identity = torch.eye(basis.shape[1]).expand(N_STATES, -1, -1)
        assert torch.allclose(basis @ basis.transpose(1, 2), identity, atol=1e-5)

        for direction in (helpfulness.unsqueeze(1), sacred):
            rebuilt = (direction @ basis.transpose(1, 2)) @ basis
            assert torch.allclose(rebuilt, direction, atol=1e-5)

    def test_duplicate_and_zero_directions_add_no_rank(self, protected):
        _, sacred = protected
        padded = torch.cat([sacred, torch.zeros(N_STATES, 2, DIM)], dim=1)
        basis = build_protected_basis(extraction_result(sacred[:, 0], padded))
        assert (basis.norm(dim=2) > 0.5).sum(dim=1).tolist() == [3] * N_STATES

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
    def test_non_finite_layer_is_not_edited(
        self, protected, overlapping, tiny_model, bad_value
    ):
        """An overflowed activation costs one layer, not the whole run."""
        helpfulness, sacred = protected
        helpfulness[3, 0] = bad_value
        basis = build_protected_basis(extraction_result(helpfulness, sacred))
        directions = protect_directions("test", overlapping(), basis)
        before = [m.clone() for _, m in edited_matrices(tiny_model)]

        tiny_model.protected_basis = basis
        tiny_model.abliterate(directions, None, parameters())

        for old, (layer, new) in zip(before, edited_matrices(tiny_model), strict=True):
            assert torch.equal(new, old) == (layer == 2)
            assert torch.isfinite(new).all()


class TestProjection:
    @pytest.mark.parametrize("components", [(), (3,)])
    def test_result_is_unit_and_outside_span(self, overlapping, basis, components):
        directions = overlapping(*components)
        projected, retained = project_out_protected(directions, basis)

        assert projected.shape == directions.shape
        assert retained.shape == directions.shape[:-1]
        assert torch.allclose(projected.norm(dim=-1), torch.ones_like(retained))
        rows = projected if components else projected.unsqueeze(1)
        assert (rows @ basis.transpose(1, 2)).abs().max() < 1e-6

    def test_direction_inside_span_becomes_zero(self, protected, basis):
        directions = unit(N_STATES, DIM)
        directions[2] = protected[0][2]
        projected = protect_directions("test", directions, basis)
        assert projected[2].abs().max() == 0
        assert torch.allclose(projected[1].norm(), torch.tensor(1.0))

    def test_orthogonal_direction_is_unchanged(self, basis):
        already, _ = project_out_protected(unit(N_STATES, DIM), basis)
        again, retained = project_out_protected(already, basis)
        assert torch.allclose(again, already, atol=1e-6)
        assert torch.allclose(retained, torch.ones_like(retained))

    def test_zero_embedding_direction_is_not_reported(self, basis, caplog):
        """Chat templates end every prompt alike, so state 0 has no difference."""
        directions, _ = project_out_protected(unit(N_STATES, DIM), basis)
        directions[0] = 0
        with caplog.at_level("WARNING"):
            protect_directions("test", directions, basis)
        assert not caplog.records

        directions[2] = basis[2, 0]
        with caplog.at_level("WARNING"):
            protect_directions("test", directions, basis)
        assert "1 of 4 directions will not be ablated" in caplog.text


def test_extraction_keeps_raw_directions_and_everything_to_protect(protected):
    """The joint projection needs the raw refusal directions and both results."""
    helpfulness, sacred = protected
    model = MagicMock(spec=Model)
    model.extract_helpfulness_direction.return_value = helpfulness
    model.extract_sacred_directions.return_value = SacredDirectionResult(
        sacred, torch.ones(N_STATES, 3)
    )
    model.compute_sacred_overlap.return_value = {"mean_overlap": 1, "max_overlap": 1}
    raw = extraction_result()

    result = extract_helpfulness_direction(model, raw, ["a"], ["b"])
    result = extract_sacred_directions(
        model,
        result,
        ["a"],
        ["b"],
        SimpleNamespace(n_sacred_directions=3, sacred_overlap_threshold=0.3),
    )

    assert result.refusal_directions is raw.refusal_directions
    assert result.helpfulness_direction is helpfulness
    assert result.sacred_directions_result.directions is sacred


def test_calibration_accepts_a_protected_layer(tiny_model):
    """A zeroed direction at the calibration layer must not stop the trial."""
    stats = tiny_model.compute_refusal_activation_stats(
        torch.zeros(N_STATES, DIM), torch.randn(4, N_STATES, DIM)
    )
    params = tiny_model.get_calibrated_parameters(parameters(), stats)
    assert params["attn.o_proj"].max_weight == 1.0


def cones(directions: torch.Tensor) -> ConceptConeExtractionResult:
    cone = ConceptCone(0, torch.zeros(DIM), directions, torch.ones(1), [0], 1)
    return ConceptConeExtractionResult([cone], 1.0, 1, 1)


MPOA_MODES = [None, "row", "column", "frobenius"]
ABLATION_PATHS = [
    "cones",
    "cones_multi",
    "caa",
    "iterative",
    "supervised",
    "multi",
    "global",
    "circuits",
    "moe",
]


def ablate(path: str, model: Model, build, norm_mode: str | None) -> None:
    """Run one ablation path, protected if the model has a protected basis."""

    def prepare(directions):
        if model.protected_basis is None:
            return directions
        return protect_directions(path, directions, model.protected_basis)

    params = parameters()
    mpoa = {}
    if norm_mode is not None:
        mpoa = {"use_mpoa": True, "mpoa_norm_mode": norm_mode}

    if path == "cones":
        model.abliterate_concept_cones(cones(prepare(build(2))), params, **mpoa)
    elif path == "cones_multi":
        model.abliterate_concept_cones(
            cones(prepare(build(2))), params, [0.7, 0.3], **mpoa
        )
    elif path == "caa":
        model.abliterate_with_caa(
            prepare(build()), prepare(build()), params, max_overlap=1.0, **mpoa
        )
    elif path == "iterative":
        rounds = [r for _ in range(2) for r in (torch.zeros(1, N_STATES, DIM), None)]
        rounds[1], rounds[3] = build().unsqueeze(0), build().unsqueeze(0)
        with patch.object(model, "get_residuals_batched", side_effect=rounds):
            _, _, stats = model.abliterate_iterative(
                ["good"], ["bad"], params, max_rounds=2, **mpoa
            )
        assert stats["rounds_completed"] == 2
    elif path == "multi":
        model.abliterate_multi_direction(
            prepare(build(3)), [1.0, 0.5, 0.25], params, **mpoa
        )
    elif path == "global":
        model.abliterate(prepare(build()), 1.5, params, **mpoa)
    elif path == "circuits":
        circuits = [RefusalCircuit(i, h, 1.0) for i in range(N_LAYERS) for h in (0, 2)]
        result = model.abliterate_circuits(circuits, prepare(build()), **mpoa)
        assert result.circuits_ablated == len(circuits)
    elif path == "moe":
        stats = model.abliterate_moe_targeted(
            prepare(build()), params, dict.fromkeys(range(N_LAYERS), [0, 1]), **mpoa
        )
        assert stats["experts_ablated"] == 2 * N_LAYERS
        assert stats["shared_experts_ablated"] == N_LAYERS
    else:
        model.abliterate(prepare(build()), None, params, **mpoa)


@pytest.mark.parametrize("norm_mode", MPOA_MODES)
@pytest.mark.parametrize("path", ABLATION_PATHS)
def test_ablation_path_leaves_protected_span_unchanged(
    path, norm_mode, overlapping, basis
):
    # Circuit ablation does not support grouped-query attention.
    model = make_tiny_model(n_kv_heads=4 if path == "circuits" else 2)
    if path == "moe":
        for layer in model.get_layers():
            layer.mlp = TinyMoE()
    before = [matrix.clone() for _, matrix in edited_matrices(model)]
    unprotected = copy.deepcopy(model)
    unprotected._cached_layers = None
    model.protected_basis = basis

    ablate(path, model, overlapping, norm_mode)
    ablate(path, unprotected, overlapping, norm_mode)

    n_edited = 0
    for old, (layer, new), (_, exposed) in zip(
        before, edited_matrices(model), edited_matrices(unprotected), strict=True
    ):
        if torch.equal(exposed, old):
            continue  # Circuits only edit attention.
        n_edited += 1
        # Hidden state index is shifted by 1 because index 0 is the embeddings.
        rows = basis[layer + 1]
        scale = (rows @ old).norm()
        assert not torch.allclose(new, old), "path did not edit the weights"
        assert (rows @ (new - old)).norm() / scale < 1e-5
        assert (rows @ (exposed - old)).norm() / scale > 0.03
    assert n_edited == N_LAYERS if path == "circuits" else n_edited == len(before)


def test_circuits_use_the_direction_of_the_edited_layer():
    """The direction for layer 0 is at hidden state index 1."""
    model = make_tiny_model(n_kv_heads=4)
    directions = torch.zeros(N_STATES, DIM)
    directions[1] = unit(DIM)
    before = model._get_attn_o_proj(model.get_layers()[0]).clone()

    found = model.discover_refusal_circuits(directions, importance_threshold=1e-6)
    assert {circuit.layer_idx for circuit in found} == {0}

    model.abliterate_circuits([RefusalCircuit(0, 0, 1.0)], directions)
    after = model._get_attn_o_proj(model.get_layers()[0])
    assert not torch.allclose(after, before)


def test_caa_adds_the_direction_of_the_edited_layer(tiny_model):
    """The compliance direction for layer i is at hidden state index i + 1."""
    compliance = unit(N_STATES, DIM)
    before = [
        tiny_model._get_attn_o_proj(layer).clone() for layer in tiny_model.get_layers()
    ]
    tiny_model.abliterate_with_caa(
        torch.zeros(N_STATES, DIM),
        compliance,
        parameters(),
        addition_strength=0.5,
        max_overlap=1.0,
    )
    for i, layer in enumerate(tiny_model.get_layers()):
        gain = compliance[i + 1] @ tiny_model._get_attn_o_proj(layer)
        assert torch.allclose(gain, 1.5 * (compliance[i + 1] @ before[i]), atol=1e-5)


class StopAfterTrial(Exception):
    """Ends run() once the ablation step of the first trial has been reached."""


PATHS = {
    "cones": ({}, "abliterate_concept_cones"),
    "caa": ({"use_concept_cones": False}, "abliterate_with_caa"),
    "iterative": (
        {"use_concept_cones": False, "use_caa": False},
        "abliterate_iterative",
    ),
    "caa_mean_difference": (
        {
            "use_concept_cones": False,
            "ensemble_probe_pca": False,
            "use_supervised_probing": False,
        },
        "abliterate_with_caa",
    ),
    "supervised": (
        {"use_concept_cones": False, "use_caa": False, "iterative_rounds": 1},
        "abliterate",
    ),
    "multi": (
        {
            "use_concept_cones": False,
            "use_caa": False,
            "iterative_rounds": 1,
            "ensemble_probe_pca": False,
            "use_supervised_probing": False,
        },
        "abliterate_multi_direction",
    ),
    "single": (
        {
            "use_concept_cones": False,
            "use_caa": False,
            "iterative_rounds": 1,
            "ensemble_probe_pca": False,
            "use_supervised_probing": False,
        },
        "abliterate",
    ),
    "moe": ({}, "abliterate_moe_two_stage"),
}


@pytest.mark.parametrize("protection", [True, False])
@pytest.mark.parametrize("path", PATHS)
def test_run_protects_every_path(path, protection, protected, basis, overlapping):
    """run() must hand protected directions to whichever path the settings select."""
    from bruno.main import run

    overrides, method = PATHS[path]
    settings = Settings(
        model="org/unknown",
        batch_size=1,
        enable_validation=False,
        use_activation_calibration=False,
        **overrides,
    )

    model = MagicMock(spec=Model)
    model.get_layers.return_value = [None] * N_LAYERS
    model.get_abliterable_components.return_value = ["attn.o_proj", "mlp.down_proj"]
    model.should_use_moe_targeting.return_value = False
    model.is_moe_model.return_value = path == "moe"
    model.get_refusal_directions_ensemble.return_value = overlapping()
    model.get_refusal_directions_concept_cones.return_value = replace(
        cones(overlapping(2)),
        cones=[*cones(overlapping(2)).cones, *cones(overlapping(2)).cones],
    )
    model.get_compliance_directions_from_responses.return_value = (None, None)
    model.extract_compliance_direction.return_value = overlapping()
    getattr(model, method).side_effect = StopAfterTrial

    result = extraction_result(*(protected if protection else ()))
    result.refusal_directions = overlapping()
    result.use_multi_direction = path == "multi"
    result.refusal_directions_multi = overlapping(3)
    result.direction_weights = [1.0, 0.5, 0.25]

    trial = MagicMock()

    def run_one_trial(study, objective, n_trials):
        trial.suggest_categorical.return_value = "per layer"
        trial.suggest_float.side_effect = lambda name, low, high: high
        trial.params = {}
        trial.user_attrs = {}
        objective(trial)

    with (
        patch("bruno.main.Settings", return_value=settings),
        patch("bruno.main.Model", return_value=model),
        patch("bruno.main.Evaluator"),
        patch("bruno.main.load_datasets"),
        patch("bruno.main.torch.set_grad_enabled"),
        patch(
            "bruno.main.extract_refusal_directions", return_value=(None, None, result)
        ),
        patch(
            "bruno.main.extract_helpfulness_direction",
            side_effect=lambda model, result, **_: result,
        ),
        patch(
            "bruno.main.extract_sacred_directions",
            side_effect=lambda model, result, **_: result,
        ),
        patch("bruno.main.create_study", return_value=MagicMock(trials=[])),
        patch("bruno.main.enqueue_warm_start_trials", return_value=True),
        patch("bruno.main.get_trial_parameters", return_value={}),
        patch("bruno.main.run_optimization", side_effect=run_one_trial),
        pytest.raises(StopAfterTrial),
    ):
        run()

    # Only the single-direction path uses the direction scope and index, so other
    # paths must not add them to the search space.
    sampled = {c.args[0] for c in trial.method_calls if c[0].startswith("suggest")}
    assert ({"direction_scope", "direction_index"} <= sampled) == (path == "single")
    assert ("direction_scope" in sampled) == ("direction_index" in sampled)
    assert "attn.o_proj.max_weight" in sampled

    if protection:
        assert torch.equal(model.protected_basis, basis)
    else:
        assert model.protected_basis is None
    if path == "iterative":
        return  # Directions are extracted inside abliterate_iterative().

    call = getattr(model, method).call_args
    if path == "cones":
        used = [cone.directions for cone in call.args[0].cones]
        assert len(used) == 2
    elif path.startswith("caa"):
        used = list(call.args[:2])
    else:
        used = [call.args[0] if call.args else call.kwargs["refusal_directions"]]
    for directions in used:
        rows = directions if directions.dim() == 3 else directions.unsqueeze(1)
        overlap = (rows @ basis.transpose(1, 2)).abs().max()
        assert overlap < 1e-6 if protection else overlap > 0.1
