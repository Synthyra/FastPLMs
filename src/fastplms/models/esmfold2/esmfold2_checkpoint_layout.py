"""Checkpoint layout bridge between Biohub HF ESMFold2.1 and FastPLMs native state.

This module is self-contained and pure: it converts Biohub's Hugging Face
``EsmFold2Model`` configuration and state dictionaries (used by
``biohub/ESMFold2.1`` and ``biohub/ESMFold2.1-Fast``) into the canonical
FastPLMs ``ESMFold2Config`` and ``ESMFold2Model`` schemas, and loads only the
non-ESMC folding tensors from sharded HF safetensors checkpoints so the ESMC
backbone stays managed by FastPLMs' independent ``load_esmc`` path.
"""

from __future__ import annotations

import json
import os
import re
import torch

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from torch import Tensor


DEFAULT_ESMFOLD2_MODEL_ID = "biohub/ESMFold2.1"
DEFAULT_ESMFOLD2_FAST_MODEL_ID = "biohub/ESMFold2.1-Fast"

# Four dead parameters present in ESMFold 2.0 release ConfidenceHead checkpoints
# that were never referenced in forward() and were removed in Biohub ESMFold 2.1.
UNUSED_RELEASE_CONFIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "confidence_head.s_norm.weight",
        "confidence_head.s_norm.bias",
        "confidence_head.s_inputs_to_single.weight",
        "confidence_head.s_input_to_s.weight",
    }
)
UNUSED_RELEASE_CONFIDENCE_KEY_PATTERN: str = (
    r"^confidence_head\.(s_norm\.(weight|bias)|s_inputs_to_single\.weight|s_input_to_s\.weight)$"
)

_HF_STATE_PREFIXES = (
    "input_embedder.",
    "parcae.",
    "folding_trunk.layers.",
    "lm_encoder.layers.",
    "msa_encoder.layers.",
    "structure_head.atom_encoder.",
    "structure_head.atom_decoder.",
    "structure_head.conditioning.",
    "structure_head.token_transformer.layers.",
    "confidence_head.input_embedder.",
)

_PAIR_STACK_RE = re.compile(
    r"^(folding_trunk\.layers|lm_encoder\.layers|parcae\.output_stack\.layers|"
    r"confidence_head\.folding_trunk\.layers)\.(\d+)\.(.+)$"
)
_PAIR_STACK_PREFIX_MAP: dict[str, str] = {
    "folding_trunk.layers": "folding_trunk.blocks",
    "lm_encoder.layers": "lm_encoder.blocks",
    "parcae.output_stack.layers": "parcae_coda.blocks",
    "confidence_head.folding_trunk.layers": "confidence_head.folding_trunk.blocks",
}
_ATOM_LAYER_RE = re.compile(
    r"^(input_embedder\.atom_encoder|structure_head\.atom_encoder|"
    r"structure_head\.atom_decoder)\.layers\.(\d+)\.(.+)$"
)
_ATOM_PREFIX_MAP: dict[str, str] = {
    "input_embedder.atom_encoder": (
        "inputs_embedder.atom_attention_encoder.atom_transformer.blocks"
    ),
    "structure_head.atom_encoder": (
        "structure_head.diffusion_module.atom_encoder.atom_transformer.blocks"
    ),
    "structure_head.atom_decoder": (
        "structure_head.diffusion_module.atom_decoder.atom_transformer.blocks"
    ),
}
_MSA_LAYER_RE = re.compile(r"^msa_encoder\.layers\.(\d+)\.(.+)$")
_DIT_LAYER_RE = re.compile(r"^structure_head\.token_transformer\.layers\.(\d+)\.(.+)$")
_COND_TRANS_RE = re.compile(
    r"^structure_head\.conditioning\.(pair|single)_transition_(\d+)\.(.+)$"
)

_EXACT_KEY_MAP: dict[str, str] = {
    # Input embedder
    "input_embedder.pair_init_1.weight": "z_init_1.weight",
    "input_embedder.pair_init_2.weight": "z_init_2.weight",
    "input_embedder.rel_pos.embed.weight": "rel_pos.embed.weight",
    "input_embedder.token_bonds.weight": "token_bonds.weight",
    "input_embedder.atom_encoder.atom_linear.weight": (
        "inputs_embedder.atom_attention_encoder.atom_linear.weight"
    ),
    "input_embedder.atom_encoder.atom_norm.weight": (
        "inputs_embedder.atom_attention_encoder.atom_norm.weight"
    ),
    "input_embedder.atom_encoder.atom_norm.bias": (
        "inputs_embedder.atom_attention_encoder.atom_norm.bias"
    ),
    "input_embedder.atom_encoder.atom_to_token_linear.weight": (
        "inputs_embedder.atom_attention_encoder.atom_to_token_linear.weight"
    ),
    # Language model shim
    "language_model.layer_weights": "language_model.base_z_combine",
    "language_model.pair_input_norm.weight": "language_model.base_z_linear.0.weight",
    "language_model.pair_input_norm.bias": "language_model.base_z_linear.0.bias",
    "language_model.pair_proj.weight": "language_model.base_z_linear.1.weight",
    "language_model.single_to_pair.downproject.weight": (
        "language_model.base_z_mlp.0.downproject.weight"
    ),
    "language_model.single_to_pair.downproject.bias": (
        "language_model.base_z_mlp.0.downproject.bias"
    ),
    "language_model.single_to_pair.output_fc1.weight": (
        "language_model.base_z_mlp.0.output_mlp.0.weight"
    ),
    "language_model.single_to_pair.output_fc1.bias": (
        "language_model.base_z_mlp.0.output_mlp.0.bias"
    ),
    "language_model.single_to_pair.output_fc2.weight": (
        "language_model.base_z_mlp.0.output_mlp.2.weight"
    ),
    "language_model.single_to_pair.output_fc2.bias": (
        "language_model.base_z_mlp.0.output_mlp.2.bias"
    ),
    "language_model.pair_output_norm.weight": "language_model.base_z_mlp.1.weight",
    "language_model.pair_output_norm.bias": "language_model.base_z_mlp.1.bias",
    # Parcae dynamics
    "parcae.input_norm.weight": "parcae_input_norm.weight",
    "parcae.input_norm.bias": "parcae_input_norm.bias",
    "parcae.log_state_decay": "parcae_log_a",
    "parcae.log_delta": "parcae_log_delta",
    "parcae.input_matrix_continuous": "parcae_b_cont",
    "parcae.out_proj.weight": "parcae_readout.weight",
    # MSA encoder top-level
    "msa_encoder.embed.weight": "msa_encoder.embed.weight",
    "msa_encoder.project_inputs.weight": "msa_encoder.project_inputs.weight",
    # Distogram head
    "distogram_head.weight": "distogram_head.weight",
    "distogram_head.bias": "distogram_head.bias",
    # Structure head top-level and atom encoder/decoder non-layer weights
    "structure_head.coords_linear.weight": (
        "structure_head.diffusion_module.atom_encoder.coords_linear.weight"
    ),
    "structure_head.single_to_token.weight": "structure_head.diffusion_module.s_to_token.weight",
    "structure_head.single_step_norm.weight": (
        "structure_head.diffusion_module.s_step_norm.weight"
    ),
    "structure_head.single_step_norm.bias": "structure_head.diffusion_module.s_step_norm.bias",
    "structure_head.token_norm.weight": "structure_head.diffusion_module.token_norm.weight",
    "structure_head.token_norm.bias": "structure_head.diffusion_module.token_norm.bias",
    "structure_head.atom_encoder.atom_linear.weight": (
        "structure_head.diffusion_module.atom_encoder.atom_linear.weight"
    ),
    "structure_head.atom_encoder.atom_norm.weight": (
        "structure_head.diffusion_module.atom_encoder.atom_norm.weight"
    ),
    "structure_head.atom_encoder.atom_norm.bias": (
        "structure_head.diffusion_module.atom_encoder.atom_norm.bias"
    ),
    "structure_head.atom_encoder.atom_to_token_linear.weight": (
        "structure_head.diffusion_module.atom_encoder.atom_to_token_linear.weight"
    ),
    "structure_head.atom_decoder.token_to_atom_linear.weight": (
        "structure_head.diffusion_module.atom_decoder.token_to_atom_linear.weight"
    ),
    "structure_head.atom_decoder.norm.weight": (
        "structure_head.diffusion_module.atom_decoder.norm.weight"
    ),
    "structure_head.atom_decoder.norm.bias": (
        "structure_head.diffusion_module.atom_decoder.norm.bias"
    ),
    "structure_head.atom_decoder.output_linear.weight": (
        "structure_head.diffusion_module.atom_decoder.output_linear.weight"
    ),
    # Diffusion conditioning
    "structure_head.conditioning.fourier.frequencies": (
        "structure_head.diffusion_module.conditioning.fourier.w"
    ),
    "structure_head.conditioning.fourier.phases": (
        "structure_head.diffusion_module.conditioning.fourier.b"
    ),
    "structure_head.conditioning.noise_norm.weight": (
        "structure_head.diffusion_module.conditioning.noise_norm.weight"
    ),
    "structure_head.conditioning.noise_norm.bias": (
        "structure_head.diffusion_module.conditioning.noise_norm.bias"
    ),
    "structure_head.conditioning.noise_proj.weight": (
        "structure_head.diffusion_module.conditioning.noise_proj.weight"
    ),
    "structure_head.conditioning.pair_input_norm.weight": (
        "structure_head.diffusion_module.conditioning.z_input_norm.weight"
    ),
    "structure_head.conditioning.pair_input_norm.bias": (
        "structure_head.diffusion_module.conditioning.z_input_norm.bias"
    ),
    "structure_head.conditioning.pair_proj.weight": (
        "structure_head.diffusion_module.conditioning.z_proj.weight"
    ),
    "structure_head.conditioning.single_input_norm.weight": (
        "structure_head.diffusion_module.conditioning.s_input_norm.weight"
    ),
    "structure_head.conditioning.single_input_norm.bias": (
        "structure_head.diffusion_module.conditioning.s_input_norm.bias"
    ),
    "structure_head.conditioning.single_proj.weight": (
        "structure_head.diffusion_module.conditioning.s_proj.weight"
    ),
    # Confidence head
    "confidence_head.boundaries": "confidence_head.boundaries",
    "confidence_head.dist_bin_pairwise_embed.weight": (
        "confidence_head.dist_bin_pairwise_embed.weight"
    ),
    "confidence_head.input_embedder.pair_norm.weight": "confidence_head.z_norm.weight",
    "confidence_head.input_embedder.pair_norm.bias": "confidence_head.z_norm.bias",
    "confidence_head.input_embedder.single_inputs_norm.weight": (
        "confidence_head.s_inputs_norm.weight"
    ),
    "confidence_head.input_embedder.single_inputs_norm.bias": (
        "confidence_head.s_inputs_norm.bias"
    ),
    "confidence_head.input_embedder.single_to_pair.weight": "confidence_head.s_to_z.weight",
    "confidence_head.input_embedder.single_to_pair_transpose.weight": (
        "confidence_head.s_to_z_transpose.weight"
    ),
    "confidence_head.input_embedder.single_to_pair_prod_in1.weight": (
        "confidence_head.s_to_z_prod_in1.weight"
    ),
    "confidence_head.input_embedder.single_to_pair_prod_in2.weight": (
        "confidence_head.s_to_z_prod_in2.weight"
    ),
    "confidence_head.input_embedder.single_to_pair_prod_out.weight": (
        "confidence_head.s_to_z_prod_out.weight"
    ),
    "confidence_head.row_attention_pooling.attn_proj.weight": (
        "confidence_head.row_attention_pooling.attn_proj.weight"
    ),
    "confidence_head.row_attention_pooling.out_proj.weight": (
        "confidence_head.row_attention_pooling.out_proj.weight"
    ),
    "confidence_head.plddt_layernorm.weight": "confidence_head.plddt_ln.weight",
    "confidence_head.plddt_layernorm.bias": "confidence_head.plddt_ln.bias",
    "confidence_head.plddt_weight": "confidence_head.plddt_weight",
    "confidence_head.pae_layernorm.weight": "confidence_head.pae_ln.weight",
    "confidence_head.pae_layernorm.bias": "confidence_head.pae_ln.bias",
    "confidence_head.pae_head.weight": "confidence_head.pae_head.weight",
    "confidence_head.pde_layernorm.weight": "confidence_head.pde_ln.weight",
    "confidence_head.pde_layernorm.bias": "confidence_head.pde_ln.bias",
    "confidence_head.pde_head.weight": "confidence_head.pde_head.weight",
    "confidence_head.resolved_layernorm.weight": "confidence_head.resolved_ln.weight",
    "confidence_head.resolved_layernorm.bias": "confidence_head.resolved_ln.bias",
    "confidence_head.resolved_weight": "confidence_head.resolved_weight",
}

_PAIR_BLOCK_SUFFIX_MAP: dict[str, str] = {
    "pair_transition.norm.weight": "pair_transition.norm.weight",
    "pair_transition.norm.bias": "pair_transition.norm.bias",
    "pair_transition.mlp.gate_up_proj.weight": "pair_transition.ffn.w12.weight",
    "pair_transition.mlp.down_proj.weight": "pair_transition.ffn.w3.weight",
    "tri_mul_out.norm_start.weight": "tri_mul_out._engine.norm_start.weight",
    "tri_mul_out.norm_start.bias": "tri_mul_out._engine.norm_start.bias",
    "tri_mul_out.norm_mix.weight": "tri_mul_out._engine.norm_mix.weight",
    "tri_mul_out.norm_mix.bias": "tri_mul_out._engine.norm_mix.bias",
    "tri_mul_out.proj_bundle.weight": "tri_mul_out._engine.proj_bundle.weight",
    "tri_mul_out.proj_emit.weight": "tri_mul_out._engine.proj_emit.weight",
    "tri_mul_out.proj_gate.weight": "tri_mul_out._engine.proj_gate.weight",
    "tri_mul_in.norm_start.weight": "tri_mul_in._engine.norm_start.weight",
    "tri_mul_in.norm_start.bias": "tri_mul_in._engine.norm_start.bias",
    "tri_mul_in.norm_mix.weight": "tri_mul_in._engine.norm_mix.weight",
    "tri_mul_in.norm_mix.bias": "tri_mul_in._engine.norm_mix.bias",
    "tri_mul_in.proj_bundle.weight": "tri_mul_in._engine.proj_bundle.weight",
    "tri_mul_in.proj_emit.weight": "tri_mul_in._engine.proj_emit.weight",
    "tri_mul_in.proj_gate.weight": "tri_mul_in._engine.proj_gate.weight",
}

_MSA_BLOCK_SUFFIX_MAP: dict[str, str] = {
    **_PAIR_BLOCK_SUFFIX_MAP,
    "outer_product_mean.norm.weight": "outer_product_mean.norm.weight",
    "outer_product_mean.norm.bias": "outer_product_mean.norm.bias",
    "outer_product_mean.input_proj.weight": "outer_product_mean.W.weight",
    "outer_product_mean.output_proj.weight": "outer_product_mean.Wout.weight",
    "outer_product_mean.output_proj.bias": "outer_product_mean.Wout.bias",
    "msa_pair_weighted_averaging.norm_single.weight": (
        "msa_pair_weighted_averaging.norm_single.weight"
    ),
    "msa_pair_weighted_averaging.norm_single.bias": (
        "msa_pair_weighted_averaging.norm_single.bias"
    ),
    "msa_pair_weighted_averaging.bias_norm.weight": (
        "msa_pair_weighted_averaging.compute_bias.0.weight"
    ),
    "msa_pair_weighted_averaging.bias_norm.bias": (
        "msa_pair_weighted_averaging.compute_bias.0.bias"
    ),
    "msa_pair_weighted_averaging.bias_proj.weight": (
        "msa_pair_weighted_averaging.compute_bias.1.weight"
    ),
    "msa_pair_weighted_averaging.v_proj.weight": "msa_pair_weighted_averaging.Wv.weight",
    "msa_pair_weighted_averaging.gate_proj.weight": "msa_pair_weighted_averaging.Wgate.weight",
    "msa_pair_weighted_averaging.o_proj.weight": "msa_pair_weighted_averaging.Wout.weight",
    "msa_transition.norm.weight": "msa_transition.norm.weight",
    "msa_transition.norm.bias": "msa_transition.norm.bias",
    "msa_transition.mlp.gate_up_proj.weight": "msa_transition.ffn.w12.weight",
    "msa_transition.mlp.down_proj.weight": "msa_transition.ffn.w3.weight",
}

_ATOM_LAYER_SUFFIX_MAP: dict[str, str] = {
    "adaln_linear.weight": "adaln_modulation.1.weight",
    "mlp.gate_up_proj.weight": "ffn.w_up.weight",
    "mlp.down_proj.weight": "ffn.w_down.weight",
    "self_attn.gate_proj.weight": "attn.gate_proj.weight",
    "self_attn.o_proj.weight": "attn.out_proj.weight",
}

_DIT_ATTN_SUFFIX_MAP: dict[str, str] = {
    "input_layernorm.cond_norm.weight": "adaln.s_scale",
    "input_layernorm.gate_proj.weight": "adaln.s_gate.weight",
    "input_layernorm.gate_proj.bias": "adaln.s_gate.bias",
    "input_layernorm.shift_proj.weight": "adaln.s_shift.weight",
    "attn_gate.weight": "out_gate.weight",
    "attn_gate.bias": "out_gate.bias",
    "pair_norm.weight": "pair_norm.weight",
    "pair_norm.bias": "pair_norm.bias",
    "pair_bias_proj.weight": "pair_bias_proj.weight",
    "self_attn.q_proj.weight": "q_proj.weight",
    "self_attn.q_proj.bias": "q_proj.bias",
    "self_attn.gate_proj.weight": "g_proj.weight",
    "self_attn.o_proj.weight": "out_proj.weight",
}

_DIT_TRANS_SUFFIX_MAP: dict[str, str] = {
    "post_attention_layernorm.cond_norm.weight": "adaln.s_scale",
    "post_attention_layernorm.gate_proj.weight": "adaln.s_gate.weight",
    "post_attention_layernorm.gate_proj.bias": "adaln.s_gate.bias",
    "post_attention_layernorm.shift_proj.weight": "adaln.s_shift.weight",
    "mlp_gate.weight": "output_gate.weight",
    "mlp_gate.bias": "output_gate.bias",
    "mlp.gate_up_proj.weight": "lin_swish.weight",
    "mlp.down_proj.weight": "lin_out.weight",
}


def is_hf_esmfold2_config_dict(raw_config: Mapping[str, Any]) -> bool:
    """Return whether ``raw_config`` uses Biohub's bundled HF ESMFold2 schema."""

    return (
        "pairwise_hidden_size" in raw_config
        or "folding_trunk_num_hidden_layers" in raw_config
    ) and "d_pair" not in raw_config


def normalize_hf_esmfold2_config_dict(raw_config: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a Biohub HF ``EsmFold2Config`` mapping into FastPLMs schema."""

    if not is_hf_esmfold2_config_dict(raw_config):
        return dict(raw_config)

    d_pair = int(raw_config.get("pairwise_hidden_size", 256))
    d_single = int(raw_config.get("hidden_size", 384))
    d_inputs = int(raw_config.get("single_inputs_size", 451))
    sliding_window = int(raw_config.get("sliding_window", 128))

    atom_raw = raw_config.get("atom_encoder")
    atom_cfg = atom_raw if isinstance(atom_raw, Mapping) else {}
    atom_encoder_dict: dict[str, Any] = {
        "d_atom": int(atom_cfg.get("hidden_size", 128)),
        "d_token": int(atom_cfg.get("token_hidden_size", 768)),
        "n_blocks": int(atom_cfg.get("num_hidden_layers", 3)),
        "n_heads": int(atom_cfg.get("num_attention_heads", 4)),
        "swa_window_size": sliding_window,
        "expansion_ratio": int(atom_cfg.get("expansion_ratio", 2)),
        "spatial_rope_base_frequency": float(
            atom_cfg.get("spatial_rope_base_frequency", 20.0)
        ),
        "n_spatial_rope_pairs_per_axis": int(
            atom_cfg.get(
                "n_spatial_rope_pairs_per_axis",
                atom_cfg.get("num_spatial_rope_pairs_per_axis", 2),
            )
        ),
        "n_uid_rope_pairs": int(
            atom_cfg.get("n_uid_rope_pairs", atom_cfg.get("num_uid_rope_pairs", 10))
        ),
        "uid_rope_base_frequency": float(atom_cfg.get("uid_rope_base_frequency", 10000.0)),
    }

    sh_raw = raw_config.get("structure_head")
    sh_cfg = sh_raw if isinstance(sh_raw, Mapping) else {}
    dm_raw = sh_cfg.get("diffusion_module")
    dm_cfg = dm_raw if isinstance(dm_raw, Mapping) else {}
    dm_atom_raw = dm_cfg.get("atom_encoder")
    dm_atom_cfg = dm_atom_raw if isinstance(dm_atom_raw, Mapping) else {}
    diffusion_module_dict: dict[str, Any] = {
        "sigma_data": float(dm_cfg.get("sigma_data", 16.0)),
        "c_atom": int(dm_atom_cfg.get("hidden_size", atom_encoder_dict["d_atom"])),
        "c_token": int(dm_cfg.get("token_hidden_size", dm_cfg.get("hidden_size", 768))),
        "c_z": int(dm_cfg.get("c_z", d_pair)),
        "c_s_inputs": int(dm_cfg.get("c_s_inputs", d_inputs)),
        "fourier_dim": int(dm_cfg.get("fourier_dim", 256)),
        "relpos_r_max": int(dm_cfg.get("relpos_r_max", 32)),
        "relpos_s_max": int(dm_cfg.get("relpos_s_max", 2)),
        "atom_num_blocks": int(
            dm_atom_cfg.get("num_hidden_layers", atom_encoder_dict["n_blocks"])
        ),
        "atom_num_heads": int(
            dm_atom_cfg.get("num_attention_heads", atom_encoder_dict["n_heads"])
        ),
        "token_num_blocks": int(
            dm_cfg.get("token_num_blocks", dm_cfg.get("num_hidden_layers", 12))
        ),
        "token_num_heads": int(
            dm_cfg.get("token_num_heads", dm_cfg.get("num_attention_heads", 16))
        ),
        "transition_multiplier": int(dm_cfg.get("transition_multiplier", 2)),
    }
    structure_head_dict: dict[str, Any] = {
        "diffusion_module": diffusion_module_dict,
        "distogram_bins": int(
            sh_cfg.get("distogram_bins", sh_cfg.get("num_distogram_bins", 64))
        ),
        "train_noise_log_mean": float(sh_cfg.get("train_noise_log_mean", -1.2)),
        "train_noise_log_std": float(sh_cfg.get("train_noise_log_std", 1.5)),
        "gamma_0": float(sh_cfg.get("gamma_0", 0.8)),
        "gamma_min": float(sh_cfg.get("gamma_min", 1.0)),
        "noise_scale": float(sh_cfg.get("noise_scale", 1.003)),
        "step_scale": float(sh_cfg.get("step_scale", 1.5)),
        "inference_s_max": float(
            sh_cfg.get("inference_s_max", sh_cfg.get("inference_sigma_max_ratio", 160.0))
        ),
        "inference_s_min": float(
            sh_cfg.get("inference_s_min", sh_cfg.get("inference_sigma_min_ratio", 4e-4))
        ),
        "inference_p": float(
            sh_cfg.get("inference_p", sh_cfg.get("inference_exponent", 7.0))
        ),
        "inference_num_steps": int(sh_cfg.get("inference_num_steps", 68)),
    }

    ch_raw = raw_config.get("confidence_head")
    ch_cfg = ch_raw if isinstance(ch_raw, Mapping) else {}
    ch_trunk_raw = ch_cfg.get("folding_trunk")
    if isinstance(ch_trunk_raw, Mapping):
        ch_trunk = dict(ch_trunk_raw)
    else:
        ch_trunk = {
            "n_layers": int(ch_cfg.get("num_hidden_layers", 4)),
            "n_heads": int(ch_cfg.get("num_attention_heads", 8)),
            "dropout": float(ch_cfg.get("dropout", 0.25)),
        }
    confidence_head_dict: dict[str, Any] = {
        "enabled": bool(ch_cfg.get("enabled", True)),
        "num_plddt_bins": int(ch_cfg.get("num_plddt_bins", 50)),
        "num_pde_bins": int(ch_cfg.get("num_pde_bins", 64)),
        "num_pae_bins": int(ch_cfg.get("num_pae_bins", 64)),
        "min_dist": float(ch_cfg.get("min_dist", 3.25)),
        "max_dist": float(ch_cfg.get("max_dist", 50.75)),
        "distogram_bins": int(ch_cfg.get("distogram_bins", 39)),
        "folding_trunk": ch_trunk,
    }

    msa_raw = raw_config.get("msa_encoder")
    msa_cfg = msa_raw if isinstance(msa_raw, Mapping) else {}
    msa_enabled = bool(msa_cfg.get("enabled", False))
    msa_encoder_dict: dict[str, Any] = {
        "enabled": msa_enabled,
        "d_msa": int(msa_cfg.get("d_msa", msa_cfg.get("hidden_size", 128))),
        "d_hidden": int(msa_cfg.get("d_hidden", msa_cfg.get("outer_hidden_size", 32))),
        "n_layers": int(msa_cfg.get("n_layers", msa_cfg.get("num_hidden_layers", 4))),
        "n_heads_msa": int(
            msa_cfg.get("n_heads_msa", msa_cfg.get("num_attention_heads", 8))
        ),
        "msa_head_width": int(
            msa_cfg.get(
                "msa_head_width",
                msa_cfg.get("head_width", msa_cfg.get("head_dim", 16)),
            )
        ),
    }

    lm_raw = raw_config.get("lm_encoder")
    lm_cfg = lm_raw if isinstance(lm_raw, Mapping) else {}
    lm_encoder_dict: dict[str, Any] = {
        "enabled": bool(lm_cfg.get("enabled", True)),
        "n_layers": int(lm_cfg.get("n_layers", lm_cfg.get("num_hidden_layers", 4))),
        "lm_dropout": float(lm_cfg.get("lm_dropout", 0.25)),
        "per_loop_lm_dropout": bool(lm_cfg.get("per_loop_lm_dropout", True)),
    }

    parcae_raw = raw_config.get("parcae")
    parcae_cfg = dict(parcae_raw) if isinstance(parcae_raw, Mapping) else {}
    parcae_dict: dict[str, Any] = {
        "enabled": bool(parcae_cfg.get("enabled", True)),
        "poisson_mean": float(parcae_cfg.get("poisson_mean", 3.0)),
        "min_steps": int(parcae_cfg.get("min_steps", 1)),
        "max_steps": parcae_cfg.get("max_steps", 6),
        "coda_n_layers": int(
            parcae_cfg.get("coda_n_layers", raw_config.get("parcae_num_coda_layers", 2))
        ),
    }

    normalized: dict[str, Any] = {
        "model_type": "esmfold2",
        "type": str(raw_config.get("type", "release")),
        "d_single": d_single,
        "d_pair": d_pair,
        "n_relative_residx_bins": int(
            raw_config.get(
                "n_relative_residx_bins",
                raw_config.get("num_relative_residx_bins", 32),
            )
        ),
        "n_relative_chain_bins": int(
            raw_config.get(
                "n_relative_chain_bins",
                raw_config.get("num_relative_chain_bins", 2),
            )
        ),
        "num_loops": int(raw_config.get("num_loops", 3)),
        "num_diffusion_samples": int(
            raw_config.get(
                "num_diffusion_samples",
                sh_cfg.get("num_diffusion_samples", 32),
            )
        ),
        "disable_msa_features": bool(raw_config.get("disable_msa_features", False)),
        "lm_dropout": float(raw_config.get("lm_dropout", 0.0)),
        "force_lm_dropout_during_inference": bool(
            raw_config.get("force_lm_dropout_during_inference", False)
        ),
        "lm_mask_pct": float(raw_config.get("lm_mask_pct", 0.0)),
        "lm_d_model": int(raw_config.get("lm_d_model", 2560)),
        "lm_num_layers": int(raw_config.get("lm_num_layers", 80)),
        "inputs": {"d_inputs": d_inputs, "atom_encoder": atom_encoder_dict},
        "folding_trunk": {
            "n_layers": int(raw_config.get("folding_trunk_num_hidden_layers", 48)),
            "n_heads": int(raw_config.get("folding_trunk_num_attention_heads", 8)),
            "dropout": float(raw_config.get("folding_trunk_dropout", 0.25)),
        },
        "structure_head": structure_head_dict,
        "confidence_head": confidence_head_dict,
        "msa_encoder": msa_encoder_dict,
        "msa_encoder_overwrite": bool(msa_cfg.get("overwrite", True)),
        "msa_conditioning": msa_enabled,
        "lm_encoder": lm_encoder_dict,
        "parcae": parcae_dict,
    }
    for passthrough in (
        "esmc_id",
        "attn_implementation",
        "esmc_attn_backend",
        "esmc_precision",
        "dtype",
    ):
        if passthrough in raw_config and raw_config[passthrough] is not None:
            normalized[passthrough] = raw_config[passthrough]
    if (
        "esmc_id" not in normalized
        and normalized["lm_d_model"] == 2560
        and normalized["lm_num_layers"] == 80
    ):
        normalized["esmc_id"] = "biohub/ESMC-6B"
    return normalized


def is_hf_esmfold2_state_dict(state_keys: Iterable[str]) -> bool:
    """Return whether ``state_keys`` follow Biohub's HF ``EsmFold2Model`` naming."""

    return any(key.startswith(_HF_STATE_PREFIXES) for key in state_keys)


def _store_unique(mapped: dict[str, Tensor], source_key: str, target_key: str, tensor: Tensor) -> None:
    # mapped: (...) keyed parameter dict; tensor: (...) checkpoint-defined parameter shape
    if target_key in mapped:
        raise ValueError(
            f"State-key collision while mapping {source_key!r} to {target_key!r}."
        )
    mapped[target_key] = tensor  # (...)


def hf_esmfold2_state_dict_to_native(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Convert a Biohub HF ESMFold2 state dict into FastPLMs native parameter names.

    Drops bundled ``esmc.*`` tensors (loaded separately via ``load_esmc``),
    re-packs split atom Q/K/V and DiT K/V projections, and splits fused
    conditioning gate-up weights into ``a_proj`` / ``b_proj``. Native FastPLMs
    state dicts are returned as shallow copies without modification.
    """

    # state_dict: (...) one tensor per parameter name, checkpoint-defined shapes
    if not state_dict:
        raise ValueError("ESMFold2 state dictionary cannot be empty.")
    if not is_hf_esmfold2_state_dict(state_dict):
        return {
            key: tensor  # (...)
            for key, tensor in state_dict.items()
            if not key.startswith("esmc.")
        }

    mapped: dict[str, Tensor] = {}
    atom_qkv_groups: dict[str, dict[str, Tensor]] = {}
    dit_kv_groups: dict[str, dict[str, Tensor]] = {}

    for key in sorted(state_dict):
        if key.startswith("esmc."):
            continue
        tensor = state_dict[key]  # (...)

        exact_target = _EXACT_KEY_MAP.get(key)
        if exact_target is not None:
            _store_unique(mapped, key, exact_target, tensor)
            continue

        pair_match = _PAIR_STACK_RE.fullmatch(key)
        if pair_match is not None:
            stack_prefix, layer_idx, suffix = pair_match.groups()
            native_suffix = _PAIR_BLOCK_SUFFIX_MAP.get(suffix)
            if native_suffix is None:
                raise ValueError(f"Unrecognized HF ESMFold2 pair-stack key: {key!r}.")
            target = f"{_PAIR_STACK_PREFIX_MAP[stack_prefix]}.{layer_idx}.{native_suffix}"
            _store_unique(mapped, key, target, tensor)
            continue

        atom_match = _ATOM_LAYER_RE.fullmatch(key)
        if atom_match is not None:
            atom_prefix, layer_idx, suffix = atom_match.groups()
            block_root = f"{_ATOM_PREFIX_MAP[atom_prefix]}.{layer_idx}"
            if suffix in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
            ):
                part = suffix.split(".", maxsplit=2)[1]
                atom_qkv_groups.setdefault(f"{block_root}.attn.Wqkv.weight", {})[part] = tensor
                continue
            native_suffix = _ATOM_LAYER_SUFFIX_MAP.get(suffix)
            if native_suffix is None:
                raise ValueError(f"Unrecognized HF ESMFold2 atom-layer key: {key!r}.")
            _store_unique(mapped, key, f"{block_root}.{native_suffix}", tensor)
            continue

        msa_match = _MSA_LAYER_RE.fullmatch(key)
        if msa_match is not None:
            layer_idx, suffix = msa_match.groups()
            native_suffix = _MSA_BLOCK_SUFFIX_MAP.get(suffix)
            if native_suffix is None:
                raise ValueError(f"Unrecognized HF ESMFold2 MSA-layer key: {key!r}.")
            _store_unique(mapped, key, f"msa_encoder.blocks.{layer_idx}.{native_suffix}", tensor)
            continue

        dit_match = _DIT_LAYER_RE.fullmatch(key)
        if dit_match is not None:
            layer_idx, suffix = dit_match.groups()
            base = "structure_head.diffusion_module.token_transformer"
            if suffix in ("self_attn.k_proj.weight", "self_attn.v_proj.weight"):
                part = suffix.split(".", maxsplit=2)[1]
                dit_kv_groups.setdefault(
                    f"{base}.attn_blocks.{layer_idx}.kv_proj.weight", {}
                )[part] = tensor
                continue
            attn_suffix = _DIT_ATTN_SUFFIX_MAP.get(suffix)
            if attn_suffix is not None:
                _store_unique(
                    mapped, key, f"{base}.attn_blocks.{layer_idx}.{attn_suffix}", tensor
                )
                continue
            trans_suffix = _DIT_TRANS_SUFFIX_MAP.get(suffix)
            if trans_suffix is not None:
                _store_unique(
                    mapped, key, f"{base}.transition_blocks.{layer_idx}.{trans_suffix}", tensor
                )
                continue
            raise ValueError(f"Unrecognized HF ESMFold2 DiT-layer key: {key!r}.")

        cond_match = _COND_TRANS_RE.fullmatch(key)
        if cond_match is not None:
            stream_kind, layer_idx, suffix = cond_match.groups()
            group = "z_transitions" if stream_kind == "pair" else "s_transitions"
            cond_root = f"structure_head.diffusion_module.conditioning.{group}.{layer_idx}"
            if suffix == "norm.weight":
                _store_unique(mapped, key, f"{cond_root}.norm.weight", tensor)
                continue
            if suffix == "norm.bias":
                _store_unique(mapped, key, f"{cond_root}.norm.bias", tensor)
                continue
            if suffix == "mlp.down_proj.weight":
                _store_unique(mapped, key, f"{cond_root}.out_proj.weight", tensor)
                continue
            if suffix == "mlp.gate_up_proj.weight":
                if tensor.shape[0] % 2 != 0:
                    raise ValueError(
                        f"Expected even rows in {key!r} for gate/up split, got {tuple(tensor.shape)}."
                    )
                gate_weight, up_weight = tensor.chunk(2, dim=0)  # each (d_hidden, d_model)
                _store_unique(mapped, key, f"{cond_root}.a_proj.weight", gate_weight.contiguous())
                _store_unique(mapped, key, f"{cond_root}.b_proj.weight", up_weight.contiguous())
                continue
            raise ValueError(f"Unrecognized HF ESMFold2 conditioning key: {key!r}.")

        raise ValueError(f"Unrecognized HF ESMFold2 state key: {key!r}.")

    for target_key, parts in sorted(atom_qkv_groups.items()):
        if set(parts) != {"q_proj", "k_proj", "v_proj"}:
            raise ValueError(
                f"Incomplete atom QKV group for {target_key!r}: found {sorted(parts)}."
            )
        packed_qkv = torch.cat(
            [parts["q_proj"], parts["k_proj"], parts["v_proj"]], dim=0
        ).contiguous()  # (3 * d_atom, d_atom)
        _store_unique(mapped, target_key, target_key, packed_qkv)

    for target_key, parts in sorted(dit_kv_groups.items()):
        if set(parts) != {"k_proj", "v_proj"}:
            raise ValueError(
                f"Incomplete DiT KV group for {target_key!r}: found {sorted(parts)}."
            )
        packed_kv = torch.cat([parts["k_proj"], parts["v_proj"]], dim=0).contiguous()  # (2 * d_model, d_model)
        _store_unique(mapped, target_key, target_key, packed_kv)

    return mapped  # mapping of native keys to tensors of checkpoint-defined shape (...)


def _resolve_checkpoint_file(
    pretrained_model_name_or_path: str | os.PathLike[str],
    filename: str,
    *,
    revision: str | None = None,
    subfolder: str = "",
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> Path | None:
    """Resolve one file from a local directory or Hub repository without failing on absence."""

    local_root = Path(pretrained_model_name_or_path)
    if local_root.is_dir():
        candidate = local_root / subfolder / filename if subfolder else local_root / filename
        return candidate if candidate.is_file() else None

    repo_id = str(pretrained_model_name_or_path)
    if "/" not in repo_id:
        return None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import (
        EntryNotFoundError,
        HfHubHTTPError,
        HFValidationError,
        LocalEntryNotFoundError,
    )

    try:
        resolved = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            subfolder=subfolder or None,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
    except (EntryNotFoundError, LocalEntryNotFoundError, HfHubHTTPError, HFValidationError):
        return None
    return Path(resolved)


def load_hf_esmfold2_native_state_dict(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    revision: str | None = None,
    subfolder: str = "",
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
) -> dict[str, Tensor] | None:
    """Load and convert non-ESMC weights if ``pretrained_model_name_or_path`` is an HF checkpoint.

    Returns ``None`` when the checkpoint already uses FastPLMs' native layout so
    the caller can proceed with standard ``PreTrainedModel.from_pretrained``.
    For sharded HF checkpoints such as ``biohub/ESMFold2.1``, only the shard
    files containing non-``esmc.*`` tensors are downloaded and memory-mapped.
    """

    from safetensors import safe_open

    index_path = _resolve_checkpoint_file(
        pretrained_model_name_or_path,
        "model.safetensors.index.json",
        revision=revision,
        subfolder=subfolder,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    raw_state: dict[str, Tensor] = {}
    if index_path is not None:
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_payload.get("weight_map")
        if not isinstance(weight_map, Mapping):
            return None
        non_esmc_map = {
            str(key): str(shard)
            for key, shard in weight_map.items()
            if not str(key).startswith("esmc.")
        }
        if not is_hf_esmfold2_state_dict(non_esmc_map):
            return None
        shards_to_keys: dict[str, list[str]] = {}
        for key, shard_name in sorted(non_esmc_map.items()):
            shards_to_keys.setdefault(shard_name, []).append(key)
        for shard_name, keys in sorted(shards_to_keys.items()):
            shard_path = _resolve_checkpoint_file(
                pretrained_model_name_or_path,
                shard_name,
                revision=revision,
                subfolder=subfolder,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
            )
            if shard_path is None:
                raise FileNotFoundError(
                    f"Missing ESMFold2 weight shard {shard_name!r} in "
                    f"{pretrained_model_name_or_path!r}."
                )
            with safe_open(shard_path, framework="pt", device="cpu") as handle:
                for key in keys:
                    raw_state[key] = handle.get_tensor(key)  # (...)
        return hf_esmfold2_state_dict_to_native(raw_state)  # mapping of native keys to tensors of shape (...)

    single_path = _resolve_checkpoint_file(
        pretrained_model_name_or_path,
        "model.safetensors",
        revision=revision,
        subfolder=subfolder,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    if single_path is None:
        return None
    with safe_open(single_path, framework="pt", device="cpu") as handle:
        all_keys = tuple(handle.keys())
        if not is_hf_esmfold2_state_dict(all_keys):
            return None
        for key in sorted(all_keys):
            if not key.startswith("esmc."):
                raw_state[key] = handle.get_tensor(key)  # (...)
    return hf_esmfold2_state_dict_to_native(raw_state)  # mapping of native keys to tensors of shape (...)
