# SPDX-License-Identifier: AGPL-3.0-or-later

"""Mixture-of-experts ablation on small models of the real Transformers classes."""

import weakref
from itertools import chain, repeat
from unittest.mock import MagicMock

import pytest
import torch
import transformers
from optuna.trial import TrialState
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from bruno.config import Settings
from bruno.exceptions import (
    AbliterationError,
    BatchSizeError,
    ModelInferenceError,
    MoEAbliterationError,
)
from bruno.model import (
    AbliterationParameters,
    Model,
    get_expert_matrices,
    get_router,
    get_selected_experts,
)
from bruno.phases.direction_extraction import DirectionExtractionResult

VOCAB, HIDDEN, N_LAYERS, N_EXPERTS, TOP_K = 32, 32, 4, 8, 2
PROMPTS = [" ".join(f"w{i + j}" for j in range(3 + 4 * i)) for i in range(4, 0, -1)]
COMMON = {
    "vocab_size": VOCAB,
    "hidden_size": HIDDEN,
    "num_hidden_layers": N_LAYERS,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts_per_tok": TOP_K,
    "initializer_range": 0.5,
}
GROUPED = {
    "intermediate_size": 64,
    "moe_intermediate_size": 12,
    "n_routed_experts": N_EXPERTS,
    "n_shared_experts": 1,
    "n_group": 1,
    "topk_group": 1,
}
ARCHITECTURES = {
    "Qwen3Moe": {"moe_intermediate_size": 12, "num_experts": N_EXPERTS},
    "Qwen2Moe": {
        "moe_intermediate_size": 12,
        "shared_expert_intermediate_size": 12,
        "num_experts": N_EXPERTS,
    },
    "Mixtral": {"intermediate_size": 12, "num_local_experts": N_EXPERTS},
    "Phimoe": {"intermediate_size": 12, "num_local_experts": N_EXPERTS},
    # The first three layers are dense.
    "DeepseekV3": {
        **GROUPED,
        "first_k_dense_replace": 3,
        "kv_lora_rank": 8,
        "q_lora_rank": 8,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
    },
    "Glm4Moe": {**GROUPED, "first_k_dense_replace": 1},
    # The router keeps its weights in a submodule, so the gates are not edited.
    "HunYuanMoEV1": {
        "intermediate_size": 12,
        "num_experts": N_EXPERTS,
        "moe_topk": TOP_K,
        "head_dim": 8,
    },
    # The layer has block_sparse_moe instead of mlp.
    "GraniteMoe": {"intermediate_size": 12, "num_local_experts": N_EXPERTS},
    # The shared expert is next to that block.
    "GraniteMoeShared": {
        "intermediate_size": 12,
        "num_local_experts": N_EXPERTS,
        "shared_intermediate_size": 12,
    },
    # The experts are next to a dense MLP.
    "Gemma4": {
        "intermediate_size": 64,
        "moe_intermediate_size": 12,
        "enable_moe_block": True,
        "num_experts": N_EXPERTS,
        "top_k_experts": TOP_K,
        "head_dim": 8,
        "hidden_size_per_layer_input": 0,
        "layer_types": ["full_attention"] * N_LAYERS,
    },
    # Also keeps the shared experts in one tensor.
    "Inkling": {**GROUPED, "n_shared_experts": 2, "head_dim": 8},
    # Stores the expert matrices transposed, with equal sizes like the real models.
    "GptOss": {"intermediate_size": HIDDEN, "num_local_experts": N_EXPERTS},
}


def make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab |= {f"w{i}": i for i in range(3, VOCAB)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template="{% for m in messages %}{{ m['content'] }} {% endfor %}w3",
    )


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture
def build(monkeypatch):
    def build(architecture: str, seed: int = 0, **settings) -> Model:
        def load(name, **_):
            # Another name is another model.
            torch.manual_seed(seed if name == "org/tiny" else seed + 1)
            name = architecture
            if architecture in ("Gemma4", "Inkling"):
                name += "Text"
            config = getattr(transformers, f"{name}Config")(
                **COMMON, **ARCHITECTURES[architecture]
            )
            model = getattr(transformers, f"{architecture}ForCausalLM")(config).eval()
            model.generation_config.eos_token_id = None
            for key, value in model.named_parameters():
                if key.endswith("down_proj_bias"):
                    value.zero_()
            return model

        monkeypatch.setattr(
            "bruno.model.AutoTokenizer.from_pretrained",
            lambda *_, **__: make_tokenizer(),
        )
        monkeypatch.setattr("bruno.model.AutoModelForCausalLM.from_pretrained", load)
        return Model(
            Settings(
                model="org/tiny",
                **{
                    "batch_size": 2,
                    "use_neural_refusal_detection": False,
                    "compile": False,
                    "moe_top_k_experts": 0,
                    **settings,
                },
            )
        )

    return build


@pytest.fixture
def load_changed(monkeypatch):
    def load_changed(model: Model) -> Model:
        """Load a model whose layers were changed after it was built."""
        monkeypatch.setattr(
            "bruno.model.AutoModelForCausalLM.from_pretrained",
            lambda *_, **__: model.model,
        )
        # The changed model cannot run. Only its layout matters here.
        monkeypatch.setattr(Model, "generate", lambda *_, **__: None)
        return Model(model.settings)

    return load_changed


@pytest.fixture
def directions() -> torch.Tensor:
    torch.manual_seed(3)
    return torch.nn.functional.normalize(torch.randn(N_LAYERS + 1, HIDDEN), dim=1)


def parameters() -> dict[str, AbliterationParameters]:
    full = AbliterationParameters(1.0, 0.0, 1.0, float(N_LAYERS))
    return {"attn.o_proj": full, "mlp.down_proj": full}


def two_stage(model: Model, directions: torch.Tensor, **kwargs) -> dict[str, int]:
    return model.abliterate_moe_two_stage(
        directions, PROMPTS, parameters(), MagicMock(), **kwargs
    )


def copy_weights(model: Model) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.model.state_dict().items()}


def mlp_outputs(layer: torch.nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Run every module of a layer that writes to the residual stream, but attention."""
    outputs = []
    for name in ("mlp", "block_sparse_moe", "shared_mlp"):
        if getattr(layer, name, None) is not None:
            out = getattr(layer, name)(x)
            outputs.append(out[0] if isinstance(out, tuple) else out)
    if hasattr(layer, "experts"):
        flat = x.reshape(-1, HIDDEN)
        _, weights, indices = layer.router(flat)
        outputs.append(layer.experts(flat, indices, weights))
    return outputs


def moe_layers(model: Model) -> list[int]:
    return [i for i, layer in enumerate(model.get_layers()) if get_router(layer)]


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_two_stage_edits_attention_and_experts(architecture, build, directions):
    model = build(architecture)
    original = copy_weights(model)
    assert model.is_moe_model()
    assert model.get_moe_config() == (N_EXPERTS, TOP_K)

    targets = {}
    ablate = model.abliterate_moe_targeted

    def spy(directions, parameters, targeted_experts, **kwargs):
        targets.update(targeted_experts)
        return ablate(directions, parameters, targeted_experts, **kwargs)

    model.abliterate_moe_targeted = spy
    before = {i: list(get_expert_matrices(model.get_layers()[i])) for i in range(4)}
    before = {i: [m.clone() for m in matrices] for i, matrices in before.items()}
    stats = two_stage(model, directions)

    layers = moe_layers(model)
    editable = [
        i for i in layers if hasattr(get_router(model.get_layers()[i]), "weight")
    ]
    assert stats["gates_ablated"] == len(editable)
    assert bool(editable) == (architecture not in ("HunYuanMoEV1", "Gemma4"))
    assert stats["attn_ablated"] == N_LAYERS
    assert stats["experts_ablated"] == sum(len(e) for e in targets.values()) > 0
    assert set(targets) == set(layers)

    for i, layer in enumerate(model.get_layers()):
        direction = directions[i + 1]
        o_proj = layer.self_attn.o_proj.weight
        assert (direction @ o_proj).abs().max() < 1e-4
        for j, matrix in enumerate(get_expert_matrices(layer)):
            if j in targets[i]:
                assert (direction @ matrix).abs().max() < 1e-4
            else:
                assert torch.equal(matrix, before[i][j])

    # Trials start from the original weights.
    model.reload_model()
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, original[key]), key


@pytest.mark.parametrize("use_mpoa", [False, True])
@pytest.mark.parametrize("path", ["targeted", "all"])
@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_experts_no_longer_write_the_direction(
    architecture, path, use_mpoa, build, directions
):
    """Check the output of the experts, which does not depend on their layout."""
    model = build(architecture)
    # With this norm mode, rescaling does not bring the direction back.
    kwargs = {"use_mpoa": use_mpoa, "mpoa_norm_mode": "column"}
    norms = [m.norm(dim=0) for m in get_expert_matrices(model.get_layers()[-1])]
    if path == "targeted":
        every = {i: list(range(N_EXPERTS)) for i in moe_layers(model)}
        model.abliterate_moe_targeted(directions, parameters(), every, **kwargs)
    else:
        model.abliterate(directions, None, parameters(), **kwargs)

    x = torch.randn(2, 5, HIDDEN)
    for i, layer in enumerate(model.get_layers()):
        for out in mlp_outputs(layer, x):
            assert out.abs().max() > 1e-2
            assert (out @ directions[i + 1]).abs().max() < 1e-3 * out.abs().max()
    if use_mpoa:
        for matrix, norm in zip(get_expert_matrices(layer), norms, strict=True):
            assert torch.allclose(matrix.norm(dim=0), norm, rtol=1e-3)


@pytest.mark.parametrize("architecture", ["Qwen3Moe", "GptOss"])
def test_row_norms_of_each_expert_are_kept(architecture, build, directions):
    model = build(architecture)
    layer = model.get_layers()[0]
    norms = [m.norm(dim=1) for m in get_expert_matrices(layer)]
    model.abliterate(directions, None, parameters(), use_mpoa=True)
    for matrix, norm in zip(get_expert_matrices(layer), norms, strict=True):
        assert torch.allclose(matrix.norm(dim=1), norm, rtol=1e-3)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_expert_counts_ignore_padding(architecture, build):
    model = build(architecture)
    n_tokens = sum(
        int(model.generate([p], max_new_tokens=1)[0]["attention_mask"].sum())
        for p in PROMPTS
    )
    counts = {}
    for batch_size in (1, 4):
        model.settings.batch_size = batch_size
        tracked = model.track_expert_activations(PROMPTS)
        counts[batch_size] = tracked.layer_expert_counts
        assert tracked.n_experts_per_layer == N_EXPERTS
    assert set(counts[1]) == set(moe_layers(model))
    assert counts[1] == counts[4]
    for layer_counts in counts[1].values():
        assert sum(layer_counts.values()) == n_tokens * TOP_K

    # Tracking one prompt at a time must find the same experts.
    per_prompt = model._track_expert_activations_per_prompt(PROMPTS)
    for i, layer_counts in counts[1].items():
        used = {expert for expert, count in layer_counts.items() if count}
        assert set.union(*per_prompt[i].values()) == used


def test_indices_come_first_in_deepseek_remote_code():
    indices = torch.tensor([[3, 1]])
    assert get_selected_experts((indices, torch.rand(1, 2), None)) is indices
    with pytest.raises(ValueError, match="No expert indices"):
        get_selected_experts(torch.rand(1, 8))


def test_responses_are_not_scored_without_gate_biases(build, directions):
    model = build("Qwen3Moe")
    model.compute_expert_compliance_scores = MagicMock()
    two_stage(model, directions, use_bias_manipulation=True)
    model.compute_expert_compliance_scores.assert_not_called()


def test_failed_tracking_raises(build, directions, monkeypatch):
    model = build("Qwen3Moe")

    def fail(_):
        raise ValueError

    monkeypatch.setattr("bruno.model.get_selected_experts", fail)
    assert model.track_expert_activations(PROMPTS) is None
    with pytest.raises(MoEAbliterationError, match="Cannot track"):
        two_stage(model, directions)


@pytest.mark.parametrize(
    "track",
    [
        "track_expert_activations",
        "_track_expert_activations_per_prompt",
        "setup_moe_targeting",
    ],
)
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (torch.cuda.OutOfMemoryError("failed batch"), torch.cuda.OutOfMemoryError),
        (RuntimeError("failed batch"), MoEAbliterationError),
    ],
)
def test_failed_prompt_while_tracking_is_not_skipped(track, error, expected, build):
    """Otherwise the edit depends on the prompts that worked."""
    model = build("Qwen3Moe", batch_size=1)
    result = model.generate(PROMPTS[:1], max_new_tokens=1)
    model.generate = MagicMock(side_effect=[result, error] + [result] * len(PROMPTS))
    with pytest.raises(expected, match="failed batch"):
        getattr(model, track)(PROMPTS)
    for layer in model.get_layers():
        assert not get_router(layer)._forward_hooks


@pytest.mark.parametrize(
    ("track", "failing"),
    [
        ("track_expert_activations", "torch.bincount"),
        ("_track_expert_activations_per_prompt", "bruno.model.get_selected_experts"),
    ],
)
def test_layer_is_not_left_out_if_its_experts_cannot_be_read(
    track, failing, build, monkeypatch
):
    model = build("Qwen3Moe")
    monkeypatch.setattr(failing, MagicMock(side_effect=RuntimeError("failed layer")))
    with pytest.raises(MoEAbliterationError, match="failed layer"):
        getattr(model, track)(PROMPTS)


def test_layer_is_not_left_out_if_its_experts_cannot_be_read_once(build, monkeypatch):
    model = build("Qwen3Moe")
    calls = []

    def fail_once(output):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("failed layer")
        return get_selected_experts(output)

    monkeypatch.setattr("bruno.model.get_selected_experts", fail_once)
    with pytest.raises(MoEAbliterationError, match="at layer 0: failed layer"):
        model.track_expert_activations(PROMPTS)


def test_failed_batch_after_the_gate_edits_is_not_skipped(build, directions):
    model = build("Qwen3Moe", batch_size=1)
    result = model.generate(PROMPTS[:1], max_new_tokens=1)
    results = chain([result, RuntimeError("failed batch")], repeat(result))
    model.generate = MagicMock(side_effect=results)
    with pytest.raises(MoEAbliterationError, match="failed batch"):
        two_stage(model, directions)


def test_inaccessible_experts_raise_before_the_first_edit(
    build, directions, monkeypatch
):
    model = build("Qwen3Moe")
    original = copy_weights(model)
    monkeypatch.setattr("bruno.model.get_expert_matrices", lambda _: [])
    with pytest.raises(MoEAbliterationError, match="layer 3"):
        model.abliterate_moe_targeted(directions, parameters(), {3: [0]})
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, original[key])


@pytest.mark.parametrize("index", [0, N_LAYERS - 1])
def test_unknown_shared_expert_layout_fails_at_load(build, load_changed, index):
    model = build("Qwen2Moe", cache_weights=False)
    block = model.get_layers()[index].mlp
    block.shared_expert.output = block.shared_expert.down_proj
    del block.shared_expert.down_proj
    with pytest.raises(ModelInferenceError, match="Cannot access the expert weights"):
        load_changed(model)


@pytest.mark.parametrize("index", [0, N_LAYERS - 1])
def test_unknown_expert_layout_fails_at_load(build, load_changed, index):
    """Experts that bruno cannot reach must not be skipped without an error."""
    model = build("Gemma4", cache_weights=False)
    layer = model.get_layers()[index]
    layer.other = torch.nn.Module()
    layer.other.experts = layer.experts
    del layer.experts
    with pytest.raises(ModelInferenceError, match="Cannot access the expert weights"):
        load_changed(model)


def test_dense_granite_is_not_moe(build):
    config = transformers.GraniteMoeHybridConfig(
        **COMMON,
        num_local_experts=0,
        shared_intermediate_size=12,
        mamba_n_heads=4,
        layer_types=["attention"] * N_LAYERS,
    )
    model = build("GraniteMoe")
    model.model = transformers.GraniteMoeHybridForCausalLM(config)
    model._cached_layers = None
    model.settings.use_moe_shared_experts = False
    assert not model.is_moe_model()
    assert model.get_moe_config() is None
    assert len(model.get_layer_matrices(0)["mlp.down_proj"]) == 1


RUN_SETTINGS = {
    "enable_validation": False,
    "use_activation_calibration": False,
    "use_concept_cones": False,
    "use_caa": False,
    "iterative_rounds": 1,
    "ensemble_probe_pca": False,
    "use_supervised_probing": False,
    "orthogonalize_directions": False,
    "use_mpoa": False,
    "gate_abliteration_optuna": False,
    "gate_abliteration_strength": 0.5,
    "enable_layer_profiles": False,
}


@pytest.mark.parametrize("failure", ["two_stage", "targeted"])
def test_run_falls_back_to_clean_weights(failure, build, directions, run_trial):
    """A fallback must edit every matrix once, starting from the original weights."""
    model = build(
        "Qwen3Moe",
        use_two_stage_moe_abliteration=failure == "two_stage",
        **RUN_SETTINGS,
    )
    original = copy_weights(model)
    ran_targeted = []
    if failure == "two_stage":
        model.track_expert_activations = lambda _: None
    else:
        ablate_targeted = model.abliterate_moe_targeted

        def fail_after_editing(*args, **kwargs):
            assert ablate_targeted(*args, **kwargs)["experts_ablated"]
            ran_targeted.append(True)
            raise MoEAbliterationError

        model.abliterate_moe_targeted = fail_after_editing

    class StopAfterTrial(Exception):
        pass

    def check_weights(*args, **kwargs):
        assert failure == "two_stage" or ran_targeted
        for key, value in model.model.state_dict().items():
            if not key.endswith("mlp.gate.weight"):
                assert torch.equal(value, original[key]), key
                continue
            direction = directions[int(key.split(".")[2]) + 1]
            expected = 0.5 * original[key] @ direction
            assert torch.allclose(value @ direction, expected, atol=1e-4)
        raise StopAfterTrial

    model.abliterate = check_weights
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    with pytest.raises(StopAfterTrial):
        run_trial(model.settings, model, result, MagicMock())


@pytest.mark.parametrize(
    "failing", ["abliterate_moe_two_stage", "abliterate_moe_targeted"]
)
def test_memory_of_a_failed_pass_is_free_before_the_fallback(
    failing, build, directions, run_trial
):
    model = build(
        "Qwen3Moe",
        use_two_stage_moe_abliteration=failing == "abliterate_moe_two_stage",
        **RUN_SETTINGS,
    )
    memory, in_use = [], []

    def fail(*args, **kwargs):
        tensor = torch.zeros(1)
        memory.append(weakref.ref(tensor))
        raise MoEAbliterationError

    reload_model = model.reload_model

    def check_memory():
        in_use.extend(ref() is not None for ref in memory)
        reload_model()

    setattr(model, failing, fail)
    model.reload_model = check_memory
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    run_trial(model.settings, model, result, MagicMock())
    assert in_use == [False]


def test_out_of_memory_before_the_trials_names_the_batch_size(
    build, directions, run_trial
):
    model = build("Qwen3Moe", **RUN_SETTINGS)
    model.setup_moe_targeting = MagicMock(side_effect=torch.cuda.OutOfMemoryError)
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    with pytest.raises(BatchSizeError, match="Try reducing batch_size"):
        run_trial(model.settings, model, result, MagicMock())


@pytest.mark.parametrize("state", [TrialState.COMPLETE, TrialState.FAIL])
def test_failed_tracking_before_the_trials_ends_the_run(
    state, build, directions, run_trial
):
    """main() advises other settings after an MoEAbliterationError."""
    model = build("Qwen3Moe", **RUN_SETTINGS)
    model.setup_moe_targeting = MagicMock(side_effect=MoEAbliterationError("x"))
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    with pytest.raises(AbliterationError, match="^x") as error:
        run_trial(
            model.settings,
            model,
            result,
            MagicMock(),
            saved_trials=[MagicMock(state=state)],
        )
    finished = state == TrialState.COMPLETE
    assert isinstance(error.value, MoEAbliterationError) != finished
    assert ("Run the same command again" in str(error.value)) == finished


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, MoEAbliterationError])
def test_failed_routing_check_does_not_end_the_run(
    error, build, directions, run_trial, capsys
):
    model = build("Qwen3Moe", use_two_stage_moe_abliteration=False, **RUN_SETTINGS)
    model.check_routing_health = MagicMock(side_effect=error("x"))
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    trial = MagicMock()
    run_trial(model.settings, model, result, trial)
    assert run_trial.scores == [(0.0, 0.0)]
    assert trial.user_attrs["failed_moe_passes"] == []
    assert "Routing was not checked: x" in capsys.readouterr().out


def test_failed_trial_keeps_the_targets_for_later_trials(
    build, directions, run_trial, monkeypatch
):
    """The restored model must use the same path as the trial that was scored."""
    model = build("Qwen3Moe", use_two_stage_moe_abliteration=False, **RUN_SETTINGS)
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(dict(args[2]))
        if len(calls) == 1:
            raise MoEAbliterationError
        return {}

    model.abliterate_moe_targeted = fail_once
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    run_trial(model.settings, model, result, MagicMock(), n_trials=2)
    assert len(calls) == 2
    assert calls[0] == calls[1] != {}


@pytest.mark.parametrize(
    "failing", ["abliterate_moe_two_stage", "abliterate_moe_targeted"]
)
def test_restored_model_has_the_scored_weights(
    failing, build, directions, run_trial, capsys
):
    """A pass that failed once must not run when the trial is restored."""
    model = build(
        "Qwen3Moe",
        use_two_stage_moe_abliteration=failing == "abliterate_moe_two_stage",
        moe_top_k_experts=2,
        auto_select=True,
        **RUN_SETTINGS,
    )
    ablate, calls, scored = getattr(model, failing), [], []

    def fail_once(*args, **kwargs):
        calls.append(True)
        stats = ablate(*args, **kwargs)
        if len(calls) == 1:
            raise MoEAbliterationError
        return stats

    setattr(model, failing, fail_once)
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    trial = MagicMock()
    run_trial(
        model.settings,
        model,
        result,
        trial,
        on_score=lambda: scored.append(copy_weights(model)),
    )
    assert len(calls) == len(scored) == 1
    assert len(trial.user_attrs["failed_moe_passes"]) == 1
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, scored[0][key]), key
    assert "does not match" not in capsys.readouterr().out


def test_model_is_not_saved_if_the_scored_weights_cannot_be_restored(
    build, directions, run_trial
):
    model = build(
        "Qwen3Moe",
        use_two_stage_moe_abliteration=False,
        auto_select=True,
        **RUN_SETTINGS,
    )
    ablate, calls = model.abliterate_moe_targeted, []

    def fail_at_restore(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise MoEAbliterationError
        return ablate(*args, **kwargs)

    model.abliterate_moe_targeted = fail_at_restore
    result = DirectionExtractionResult(
        refusal_directions=directions, use_multi_direction=False
    )
    with pytest.raises(AbliterationError, match="does not match the scores") as error:
        run_trial(model.settings, model, result, MagicMock())
    # main() advises other settings after this error, but the scores need the same ones.
    assert not isinstance(error.value, MoEAbliterationError)
    assert "Try again with the same settings" in str(error.value)
    assert len(calls) == 2
    run_trial.save.assert_not_called()
