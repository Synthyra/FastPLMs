"""Unit tests for ESMFold 2.1 HF checkpoint layout, default kernels, and memory mode."""

from __future__ import annotations

import json
import re
import pytest
import torch

from pathlib import Path
from safetensors.torch import save_file
from tests.unit.synthetic_ccd import install_mini_ccd
from tests.unit.tiny_families import (
    TINY_CONFIDENCE_HEAD,
    TINY_MSA_ENCODER,
    tiny_esmfold2_backbone,
    tiny_esmfold2_config,
)

from fastplms.models.esmfold2 import modeling_esmfold2_common as common
from fastplms.models.esmfold2.configuration_esmfold2 import ESMFold2Config
from fastplms.models.esmfold2.esmfold2_checkpoint_layout import (
    DEFAULT_ESMFOLD2_FAST_MODEL_ID,
    DEFAULT_ESMFOLD2_MODEL_ID,
    UNUSED_RELEASE_CONFIDENCE_KEYS,
    hf_esmfold2_state_dict_to_native,
    is_hf_esmfold2_config_dict,
    is_hf_esmfold2_state_dict,
    load_hf_esmfold2_native_state_dict,
    normalize_hf_esmfold2_config_dict,
)
from fastplms.models.esmfold2.modeling_esmfold2 import ESMFold2Model


def _sample_hf_config(*, msa_conditioning: bool) -> dict[str, object]:
    """Build a minimal Biohub HF ESMFold 2.1 style config payload."""

    return {
        "model_type": "esmfold2",
        "architectures": ["EsmFold2Model"],
        "pairwise_hidden_size": 128,
        "hidden_size": 384,
        "single_inputs_size": 451,
        "sliding_window": 128,
        "folding_trunk_num_hidden_layers": 48 if msa_conditioning else 24,
        "folding_trunk_num_attention_heads": 4,
        "folding_trunk_dropout": 0.0,
        "num_loops": 3,
        "msa_encoder": {
            "enabled": msa_conditioning,
            "num_hidden_layers": 4,
            "hidden_size": 64,
            "num_attention_heads": 8,
        },
        "atom_encoder": {
            "hidden_size": 128,
            "token_hidden_size": 768,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
        },
        "structure_head": {
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "token_hidden_size": 768,
            "sigma_data": 16.0,
            "num_sampling_steps": 50,
        },
        "confidence_head": {
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "plddt_bins": 50,
            "pae_bins": 64,
            "pde_bins": 64,
            "dist_bins": 39,
        },
    }


def test_default_model_ids_point_to_biohub_esmfold2_1() -> None:
    assert DEFAULT_ESMFOLD2_MODEL_ID == "biohub/ESMFold2.1"
    assert DEFAULT_ESMFOLD2_FAST_MODEL_ID == "biohub/ESMFold2.1-Fast"


def test_hf_config_normalization_handles_full_and_fast_layouts() -> None:
    full_hf = _sample_hf_config(msa_conditioning=True)
    fast_hf = _sample_hf_config(msa_conditioning=False)

    assert is_hf_esmfold2_config_dict(full_hf)
    assert is_hf_esmfold2_config_dict(fast_hf)

    full_norm = normalize_hf_esmfold2_config_dict(full_hf)
    fast_norm = normalize_hf_esmfold2_config_dict(fast_hf)

    assert not is_hf_esmfold2_config_dict(full_norm)
    assert full_norm["msa_conditioning"] is True
    assert full_norm["msa_encoder"]["enabled"] is True
    assert full_norm["folding_trunk"]["n_layers"] == 48
    assert fast_norm["msa_conditioning"] is False
    assert fast_norm["msa_encoder"]["enabled"] is False
    assert fast_norm["folding_trunk"]["n_layers"] == 24

    config = ESMFold2Config(**full_hf)
    assert config.d_pair == 128
    assert config.folding_trunk.n_layers == 48
    assert config.msa_conditioning is True
    assert config.msa_encoder.enabled is True
    assert config.confidence_head is not None
    assert config.confidence_head.folding_trunk.n_layers == 4

    fast_config = ESMFold2Config(**fast_hf)
    assert fast_config.folding_trunk.n_layers == 24
    assert fast_config.msa_conditioning is False
    assert fast_config.msa_encoder.enabled is False


def test_hf_state_dict_mapping_combines_qkv_kv_splits_gate_up_and_drops_esmc() -> None:
    q = torch.full((4, 3), 1.0)  # (d, c)
    k = torch.full((4, 3), 2.0)  # (d, c)
    v = torch.full((4, 3), 3.0)  # (d, c)
    dit_k = torch.full((2, 3), 4.0)  # (d_kv, c)
    dit_v = torch.full((2, 3), 5.0)  # (d_kv, c)
    gate_up = torch.arange(18, dtype=torch.float32).reshape(6, 3)  # (2*h, c)

    hf_state = {
        "esmc.embed.weight": torch.zeros(4, 4),
        "esmc.transformer.blocks.0.attn.layernorm_qkv.1.weight": torch.zeros(4, 4),
        "language_model.layer_weights": torch.ones(81),
        "language_model.pair_proj.weight": torch.ones(8, 16),
        "input_embedder.atom_encoder.layers.0.self_attn.q_proj.weight": q,
        "input_embedder.atom_encoder.layers.0.self_attn.k_proj.weight": k,
        "input_embedder.atom_encoder.layers.0.self_attn.v_proj.weight": v,
        "input_embedder.atom_encoder.layers.0.self_attn.o_proj.weight": torch.ones(3, 4),
        "input_embedder.atom_encoder.layers.0.self_attn.gate_proj.weight": torch.ones(4, 3),
        "input_embedder.atom_encoder.layers.0.adaln_linear.weight": torch.ones(12, 3),
        "input_embedder.atom_encoder.layers.0.mlp.gate_up_proj.weight": torch.ones(8, 3),
        "input_embedder.atom_encoder.layers.0.mlp.down_proj.weight": torch.ones(3, 4),
        "folding_trunk.layers.0.tri_mul_out.proj_bundle.weight": torch.ones(8, 4),
        "folding_trunk.layers.0.pair_transition.mlp.gate_up_proj.weight": torch.ones(8, 4),
        "msa_encoder.layers.0.outer_product_mean.input_proj.weight": torch.ones(4, 4),
        "msa_encoder.layers.0.msa_pair_weighted_averaging.bias_norm.weight": torch.ones(4),
        "structure_head.token_transformer.layers.0.self_attn.q_proj.weight": torch.ones(2, 3),
        "structure_head.token_transformer.layers.0.self_attn.k_proj.weight": dit_k,
        "structure_head.token_transformer.layers.0.self_attn.v_proj.weight": dit_v,
        "structure_head.conditioning.single_transition_0.mlp.gate_up_proj.weight": gate_up,
        "confidence_head.input_embedder.pair_norm.weight": torch.ones(4),
        "confidence_head.plddt_layernorm.weight": torch.ones(4),
    }

    assert is_hf_esmfold2_state_dict(hf_state)
    native = hf_esmfold2_state_dict_to_native(hf_state)
    assert not is_hf_esmfold2_state_dict(native)
    assert not any(key.startswith("esmc.") for key in native)

    assert torch.equal(
        native["inputs_embedder.atom_attention_encoder.atom_transformer.blocks.0.attn.Wqkv.weight"],
        torch.cat([q, k, v], dim=0),
    )
    assert torch.equal(
        native["structure_head.diffusion_module.token_transformer.attn_blocks.0.kv_proj.weight"],
        torch.cat([dit_k, dit_v], dim=0),
    )
    assert torch.equal(
        native["structure_head.diffusion_module.conditioning.s_transitions.0.a_proj.weight"],
        gate_up[:3],
    )
    assert torch.equal(
        native["structure_head.diffusion_module.conditioning.s_transitions.0.b_proj.weight"],
        gate_up[3:],
    )
    assert "confidence_head.z_norm.weight" in native
    assert "confidence_head.plddt_ln.weight" in native
    assert "msa_encoder.blocks.0.outer_product_mean.W.weight" in native
    assert "msa_encoder.blocks.0.msa_pair_weighted_averaging.compute_bias.0.weight" in native

    # Native state dicts pass through untouched.
    assert set(hf_esmfold2_state_dict_to_native(native)) == set(native)


def test_hf_state_dict_mapping_rejects_unknown_and_incomplete_groups() -> None:
    with pytest.raises(ValueError, match="Unrecognized"):
        hf_esmfold2_state_dict_to_native(
            {
                "folding_trunk.layers.0.tri_mul_out.proj_bundle.weight": torch.ones(4, 2),
                "unexpected.hf.parameter": torch.zeros(2),
            }
        )

    with pytest.raises(ValueError, match="Incomplete atom QKV"):
        hf_esmfold2_state_dict_to_native(
            {
                "structure_head.atom_encoder.layers.0.self_attn.q_proj.weight": torch.ones(2, 2),
                "structure_head.atom_encoder.layers.0.self_attn.k_proj.weight": torch.ones(2, 2),
            }
        )

    with pytest.raises(ValueError, match="Incomplete DiT KV"):
        hf_esmfold2_state_dict_to_native(
            {
                "structure_head.token_transformer.layers.0.self_attn.k_proj.weight": torch.ones(
                    2, 2
                ),
            }
        )

    with pytest.raises(ValueError, match="even rows"):
        hf_esmfold2_state_dict_to_native(
            {
                "structure_head.conditioning.pair_transition_0.mlp.gate_up_proj.weight": torch.ones(
                    3, 2
                ),
            }
        )


def test_sharded_hf_loader_skips_esmc_only_shards_and_esmc_tensors(tmp_path: Path) -> None:
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    save_file(
        {
            "language_model.layer_weights": torch.tensor([1.0, 2.0]),
            "esmc.transformer.blocks.0.weight": torch.zeros(4, 4),
            "folding_trunk.layers.0.tri_mul_out.proj_bundle.weight": torch.ones(8, 4),
        },
        tmp_path / shard1,
    )
    # Deliberately do not create shard2 on disk: loader must never touch ESMC-only shards.
    index = {
        "metadata": {"total_size": 100},
        "weight_map": {
            "language_model.layer_weights": shard1,
            "esmc.transformer.blocks.0.weight": shard1,
            "folding_trunk.layers.0.tri_mul_out.proj_bundle.weight": shard1,
            "esmc.transformer.blocks.1.weight": shard2,
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    native = load_hf_esmfold2_native_state_dict(str(tmp_path), local_files_only=True)
    assert set(native) == {
        "language_model.base_z_combine",
        "folding_trunk.blocks.0.tri_mul_out._engine.proj_bundle.weight",
    }
    assert torch.equal(native["language_model.base_z_combine"], torch.tensor([1.0, 2.0]))


def test_auto_kernel_backend_falls_back_when_gradients_are_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    class FakeCudaTensor:
        is_cuda = True

    monkeypatch.setattr(common, "TRITON_KERNELS_AVAILABLE", True)
    fake_module = SimpleNamespace(_kernel_backend="auto")
    fake = FakeCudaTensor()

    with torch.no_grad():
        assert common._resolve_kernel_backend(fake_module, fake) == "fast"  # type: ignore[arg-type]
        assert common._fused_active(fake_module, fake) is True  # type: ignore[arg-type]
        assert common._fast_active(fake_module, fake) is True  # type: ignore[arg-type]

    with torch.enable_grad():
        assert common._resolve_kernel_backend(fake_module, fake) is None  # type: ignore[arg-type]
        assert common._fused_active(fake_module, fake) is False  # type: ignore[arg-type]
        assert common._fast_active(fake_module, fake) is False  # type: ignore[arg-type]


def test_apply_torch_compile_switches_auto_to_none_and_rejects_explicit_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ESMFold2Model(tiny_esmfold2_config(msa_encoder=TINY_MSA_ENCODER, msa_conditioning=True))
    assert model._kernel_backend == "auto"
    monkeypatch.setattr(torch, "compile", lambda fn, dynamic=False: fn)

    model.apply_torch_compile()
    assert model._kernel_backend is None

    monkeypatch.setattr(common, "TRITON_KERNELS_AVAILABLE", True)
    for explicit in ("fused", "fast"):
        model.set_kernel_backend(explicit)
        with pytest.raises(RuntimeError, match="does not stack"):
            model.apply_torch_compile()


def test_unused_v2_0_confidence_keys_are_ignored_on_load() -> None:
    patterns = [re.compile(pattern) for pattern in ESMFold2Model._keys_to_ignore_on_load_unexpected]
    for legacy_key in UNUSED_RELEASE_CONFIDENCE_KEYS:
        assert any(pattern.search(legacy_key) for pattern in patterns), legacy_key


def test_big_memory_mode_matches_default_mode_on_tiny_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_mini_ccd(monkeypatch)
    config = tiny_esmfold2_config(
        confidence_head=TINY_CONFIDENCE_HEAD,
        msa_encoder=TINY_MSA_ENCODER,
        msa_conditioning=True,
    )
    model = ESMFold2Model(config).eval()
    model.set_kernel_backend(None)
    model._esmc = tiny_esmfold2_backbone()

    with torch.no_grad():
        model.set_memory_mode(None)
        baseline = model.fold_protein("AC", num_loops=1, num_sampling_steps=2, seed=11)
        model.set_memory_mode("big")
        big_out = model.fold_protein("AC", num_loops=1, num_sampling_steps=2, seed=11)

    assert model.result_to_cif(big_out) == model.result_to_cif(baseline)
    torch.testing.assert_close(big_out.plddt, baseline.plddt, atol=1e-5, rtol=1e-5)
    assert big_out.ptm == pytest.approx(baseline.ptm, abs=1e-5)
