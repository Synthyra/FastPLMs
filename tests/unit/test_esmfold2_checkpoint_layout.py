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
from fastplms.models.esmfold2.modeling_esmfold2_classification import (
    ESMFold2ForSequenceClassification,
    ESMFold2ForTokenClassification,
)


def _sample_hf_config(*, msa_conditioning: bool) -> dict[str, object]:
    """Build a Biohub HF ESMFold 2.1 style config payload using real Biohub keys."""

    return {
        "model_type": "esmfold2",
        "architectures": ["EsmFold2Model"],
        "pairwise_hidden_size": 128,
        "hidden_size": 384,
        "single_inputs_size": 451,
        "sliding_window": 128,
        "folding_trunk_num_hidden_layers": 48 if msa_conditioning else 24,
        "folding_trunk_num_attention_heads": 8,
        "folding_trunk_dropout": 0.25,
        "num_loops": 20,
        "lm_d_model": 2560,
        "lm_num_layers": 80,
        "msa_encoder": {
            "enabled": msa_conditioning,
            "num_hidden_layers": 4,
            "hidden_size": 128,
            "outer_hidden_size": 32,
            "num_attention_heads": 8,
            "head_dim": 16 if msa_conditioning else 32,
        },
        "atom_encoder": {
            "hidden_size": 128,
            "token_hidden_size": 768,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "expansion_ratio": 2,
        },
        "structure_head": {
            "diffusion_module": {
                "hidden_size": 768,
                "token_hidden_size": 768,
                "num_hidden_layers": 12,
                "num_attention_heads": 16,
                "sigma_data": 16.0,
                "fourier_dim": 256,
                "transition_multiplier": 2,
                "atom_encoder": {
                    "hidden_size": 128,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 4,
                },
            },
            "num_distogram_bins": 64,
            "inference_num_steps": 68,
            "inference_sigma_max_ratio": 160.0,
            "inference_sigma_min_ratio": 0.0004,
            "inference_exponent": 7.0,
        },
        "confidence_head": {
            "enabled": True,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "dropout": 0.25,
            "num_plddt_bins": 50,
            "num_pae_bins": 64,
            "num_pde_bins": 64,
            "distogram_bins": 39,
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
    assert full_norm["msa_encoder"]["msa_head_width"] == 16
    assert full_norm["folding_trunk"]["n_layers"] == 48
    assert full_norm["num_loops"] == 20
    assert full_norm["structure_head"]["inference_num_steps"] == 68
    assert full_norm["structure_head"]["diffusion_module"]["token_num_blocks"] == 12
    assert full_norm["esmc_id"] == "biohub/ESMC-6B"
    assert fast_norm["msa_conditioning"] is False
    assert fast_norm["msa_encoder"]["enabled"] is False
    assert fast_norm["msa_encoder"]["msa_head_width"] == 32
    assert fast_norm["folding_trunk"]["n_layers"] == 24
    assert fast_norm["esmc_id"] == "biohub/ESMC-6B"

    config = ESMFold2Config(**full_hf)
    assert config.d_pair == 128
    assert config.folding_trunk.n_layers == 48
    assert config.num_loops == 20
    assert config.structure_head.inference_num_steps == 68
    assert config.msa_conditioning is True
    assert config.msa_encoder.enabled is True
    assert config.confidence_head is not None
    assert config.confidence_head.folding_trunk.n_layers == 4
    assert config.confidence_head.num_plddt_bins == 50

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
        device = torch.device("cuda:0")

    monkeypatch.setattr(common, "TRITON_KERNELS_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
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


def test_triton_kernel_backend_gates_on_sm80_compute_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    class FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda:0")

    monkeypatch.setattr(common, "TRITON_KERNELS_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))
    fake = FakeCudaTensor()

    with torch.no_grad():
        assert (
            common._resolve_kernel_backend(SimpleNamespace(_kernel_backend="auto"), fake) is None  # type: ignore[arg-type]
        )
        for explicit in ("fused", "fast"):
            with pytest.raises(RuntimeError, match="compute capability >= \\(8, 0\\)"):
                common._resolve_kernel_backend(
                    SimpleNamespace(_kernel_backend=explicit), fake  # type: ignore[arg-type]
                )


def test_atom_attention_dispatch_respects_explicit_dense_and_windowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda:0")

    monkeypatch.setattr(common, "TRITON_KERNELS_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    monkeypatch.setattr(common, "_varlen_attn", object())
    fake = FakeCudaTensor()

    attn = common.SWA3DRoPEAttention(d_model=128, n_heads=4)
    attn.set_kernel_backend("auto")
    with torch.no_grad():
        # Unset default under auto/fast activates Triton SWA.
        assert attn._uses_triton_swa(fake) is True  # type: ignore[arg-type]
        # Explicit dense must never silently run windowed Triton SWA.
        attn.set_atom_attention("dense")
        assert attn._uses_triton_swa(fake) is False  # type: ignore[arg-type]
        attn.set_kernel_backend("fast")
        assert attn._uses_triton_swa(fake) is False  # type: ignore[arg-type]
        # Explicit windowed routes to Triton SWA when auto/fast is active.
        attn.set_atom_attention("windowed")
        assert attn._uses_triton_swa(fake) is True  # type: ignore[arg-type]
        attn.set_kernel_backend("fused")
        assert attn._uses_triton_swa(fake) is False  # type: ignore[arg-type]
        attn.set_kernel_backend(None)
        assert attn._uses_triton_swa(fake) is False  # type: ignore[arg-type]


def test_segment_mean_kernel_refuses_deterministic_algorithms() -> None:
    from fastplms.models.esmfold2.esmfold2_kernels_diffusion import (
        DiffusionKernelUnavailable,
        segment_mean_atom_to_token,
    )

    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(DiffusionKernelUnavailable, match="deterministic"):
            segment_mean_atom_to_token(
                torch.zeros(1, 2, 4),
                torch.zeros(1, 2, dtype=torch.long),
                1,
            )
    finally:
        torch.use_deterministic_algorithms(previous)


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
    for model_cls in (
        ESMFold2Model,
        ESMFold2ForSequenceClassification,
        ESMFold2ForTokenClassification,
    ):
        patterns = [re.compile(pattern) for pattern in model_cls._keys_to_ignore_on_load_unexpected]
        for legacy_key in UNUSED_RELEASE_CONFIDENCE_KEYS:
            assert any(pattern.search(legacy_key) for pattern in patterns), (
                model_cls.__name__,
                legacy_key,
            )


def test_esmfold2_bundle_accepts_esmfold2_state_transform() -> None:
    from tests.structure.support import esmfold2_bundle
    from tests.structure.support.state_contract import request_fingerprint

    request: dict[str, object] = {
        "schema_version": esmfold2_bundle.schema_version,
        "model_id": "esmfold2",
        "architecture": "ESMFold2",
        "official": {"repo_id": "biohub/ESMFold2.1", "revision": "a" * 40, "files": []},
        "candidate": {"repo_id": "Synthyra/ESMFold2", "revision": "b" * 40, "files": []},
        "candidate_auto_model": "fastplms.models.esmfold2.modeling_esmfold2.ESMFold2Model",
        "state_transform": "esmfold2_to_fastplms_v1",
        "backbone_model": "esmc_6b",
        "attention_backend": "sdpa",
        "deterministic_algorithms": True,
        "sequence": "MQIFV",
        "seed": 7,
        "sampling_steps": 4,
        "official_backbone": {"repo_id": "biohub/ESMC-6B", "revision": "c" * 40, "files": []},
    }
    request["request_sha256"] = request_fingerprint(request)
    esmfold2_bundle._validate_request(request)

    legacy_request = dict(request)
    legacy_request.pop("request_sha256")
    legacy_request["state_transform"] = "identity"
    legacy_request["request_sha256"] = request_fingerprint(legacy_request)
    with pytest.raises(ValueError, match="esmfold2_to_fastplms_v1"):
        esmfold2_bundle._validate_request(legacy_request)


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


@pytest.mark.gpu
def test_triton_pair_and_swa_kernels_parity_and_no_per_length_recompile() -> None:
    from fastplms.models.esmfold2 import esmfold2_kernels_pair as pair_kernels

    assert torch.cuda.is_available()
    assert pair_kernels.TRITON_KERNELS_AVAILABLE
    assert tuple(torch.cuda.get_device_capability()) >= (8, 0)

    device = torch.device("cuda")
    torch.manual_seed(13)
    block = common.PairUpdateBlock(d_pair=64, expansion_ratio=2).eval().to(device)
    block.set_chunk_size(None)

    # Run three distinct lengths and verify parity plus zero per-length JIT growth
    # in _gated_gemm_residual_fwd_kernel.
    lengths = (17, 29, 43)
    cache_counts: list[int] = []
    with torch.no_grad():
        for seq_len in lengths:
            pair = torch.randn(2, seq_len, seq_len, 64, device=device, dtype=torch.bfloat16)
            mask = torch.ones(2, seq_len, seq_len, device=device, dtype=torch.bool)
            mask[1, seq_len - 3 :, :] = False
            mask[1, :, seq_len - 3 :] = False

            block.set_kernel_backend(None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref = block(pair, pair_attention_mask=mask)

            block.set_kernel_backend("fast")
            fast = block(pair, pair_attention_mask=mask)
            torch.testing.assert_close(fast.float(), ref.float(), atol=5e-2, rtol=5e-2)

            kernel = pair_kernels._pair_triton_kernels()["gated_gemm_residual"]
            device_caches = getattr(kernel, "device_caches", None)
            if isinstance(device_caches, dict) and device_caches:
                total_compiled = sum(
                    len(entry[0]) if isinstance(entry, tuple) and entry else len(entry)
                    for entry in device_caches.values()
                )
            else:
                cache = getattr(kernel, "cache", {})
                total_compiled = sum(
                    len(entry) if isinstance(entry, dict) else 1 for entry in cache.values()
                )
            cache_counts.append(total_compiled)

    assert cache_counts[0] >= 1
    assert cache_counts[1] == cache_counts[0]
    assert cache_counts[2] == cache_counts[0]


@pytest.mark.gpu
def test_triton_swa_explicit_dense_vs_windowed_parity_on_cuda() -> None:
    from fastplms.models.esmfold2 import esmfold2_kernels_diffusion as diff_kernels

    assert torch.cuda.is_available()
    assert diff_kernels.TRITON_KERNELS_AVAILABLE
    assert tuple(torch.cuda.get_device_capability()) >= (8, 0)

    device = torch.device("cuda")
    torch.manual_seed(23)
    transformer = common.SWAAtomTransformer(
        d_atom=128,
        n_blocks=2,
        n_heads=4,
        swa_window_size=8,
        expansion_ratio=2,
    ).eval().to(device)
    with torch.no_grad():
        for blk in transformer.blocks:
            torch.nn.init.normal_(blk.adaln_modulation[1].weight, std=0.2)

    batch_size, n_atoms = 2, 24
    atom_mask = torch.ones(batch_size, n_atoms, device=device, dtype=torch.bool)
    atom_mask[1, 18:] = False
    ref_pos = torch.randn(batch_size, n_atoms, 3, device=device)
    ref_uid = torch.arange(n_atoms, device=device).div(3, rounding_mode="floor").expand(batch_size, -1)
    cos, sin = transformer._build_3d_rope(ref_pos, ref_uid)
    _, indices, cu_seqlens, max_seqlen, _ = common._prepare_atom_encoder_metadata(
        atom_mask, torch.zeros(batch_size, n_atoms, device=device, dtype=torch.long), 1
    )
    params = (cos, sin, indices, cu_seqlens, max_seqlen)
    q_l = torch.randn(batch_size, n_atoms, 128, device=device, dtype=torch.float32)
    c_l = torch.randn(batch_size, n_atoms, 128, device=device, dtype=torch.float32)

    with torch.no_grad():
        transformer.set_kernel_backend(None)
        for blk in transformer.blocks:
            blk.attn.set_atom_attention("dense")
        ref_dense = transformer(q_l, c_l, params)

        for blk in transformer.blocks:
            blk.attn.set_atom_attention("windowed")
        ref_windowed = transformer(q_l, c_l, params)

        transformer.set_kernel_backend("fast")
        # Explicit dense must match PyTorch dense (not Triton windowed).
        for blk in transformer.blocks:
            blk.attn.set_atom_attention("dense")
        fast_dense = transformer(q_l, c_l, params)
        torch.testing.assert_close(fast_dense, ref_dense, atol=1e-4, rtol=1e-4)

        # Explicit windowed routes to Triton SWA and matches PyTorch windowed on real atoms.
        for blk in transformer.blocks:
            blk.attn.set_atom_attention("windowed")
        fast_windowed = transformer(q_l, c_l, params)
        torch.testing.assert_close(
            fast_windowed[atom_mask], ref_windowed[atom_mask], atol=5e-2, rtol=5e-2
        )
        assert (fast_windowed[atom_mask] - ref_dense[atom_mask]).abs().max() > 1e-2
