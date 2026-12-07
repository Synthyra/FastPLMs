# Copyright 2026 Biohub. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Shared building blocks for ESMFold2 HuggingFace model variants."""

from __future__ import annotations

import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial
from importlib.util import find_spec
from typing import Any, ClassVar, cast
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from .configuration_esmfold2 import ESMFold2Config
from .esmfold2_kernels_diffusion import (
    DiffusionKernelUnavailable as _DiffusionKernelUnavailable,
    attention_shared_bias as _attention_shared_bias,
    bf16_dit_gemm_enabled as _bf16_dit_gemm_enabled,
    dit_adaln as _dit_adaln,
    dit_gate_residual_adaln as _dit_gate_residual_adaln,
    dit_swiglu as _dit_swiglu,
    gated_residual_rms_adaln as _fused_gated_residual_rms_adaln,
    rms_adaln as _fused_rms_adaln,
    segment_mean_atom_to_token as _fused_segment_mean,
    swa_attention as _fused_swa_attention,
    swiglu_ffn as _fused_swiglu_ffn,
)
from .esmfold2_kernels_pair import (
    TRITON_KERNELS_AVAILABLE,
    fused_pair_bias as _fused_pair_bias,
    fused_pair_transition_residual as _fused_pair_transition_residual,
    triangle_multiplicative_update_with_residual as _fused_trimul_with_residual,
)
from .reproducibility import seed_context


_seed_context = seed_context

try:
    if find_spec("cuequivariance_ops_torch") is None:
        raise ImportError("cuequivariance_ops_torch is unavailable")
    cue_module = importlib.import_module("cuequivariance_torch")
    _cue_attn_pair_bias = cue_module.attention_pair_bias
    _cue_tri_mul = cue_module.triangle_multiplicative_update

    CUE_AVAILABLE = True
except (AttributeError, ImportError):
    _cue_attn_pair_bias = None  # type: ignore[assignment]
    _cue_tri_mul = None  # type: ignore[assignment]
    CUE_AVAILABLE = False

# PyTorch ships this variable-length FlashAttention entry point, so windowed
# atom attention needs no extra package and no compilation.
try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except ImportError:
    _varlen_attn = None  # type: ignore[assignment]

# Self-contained Triton kernels live in esmfold2_kernels_pair.py and
# esmfold2_kernels_diffusion.py and are imported lazily on first CUDA use.
_FusedLNLinearSwiGLU = None
_FusedDropoutResidual = None

BACKEND_AUTO = "auto"
BACKEND_FUSED = "fused"
BACKEND_FAST = "fast"
BACKEND_CUEQ = "cuequivariance"
_VALID_BACKENDS = (None, BACKEND_AUTO, BACKEND_FUSED, BACKEND_FAST, BACKEND_CUEQ)
MEMORY_MODE_BIG = "big"
_VALID_MEMORY_MODES = (None, MEMORY_MODE_BIG)
_ROW_BAND_SIZE = 256
ATOM_ATTENTION_DENSE = "dense"
ATOM_ATTENTION_WINDOWED = "windowed"
_VALID_ATOM_ATTENTION = (ATOM_ATTENTION_DENSE, ATOM_ATTENTION_WINDOWED)
# The official sampler starts every fold at this noise level unless a caller overrides it;
# the public forwards and fold() default to it so an omitted argument keeps the cap.
DEFAULT_MAX_INFERENCE_SIGMA = 256.0
MSA_CONDITIONING_INPUT_NAMES = (
    "msa",
    "msa_attention_mask",
    "has_deletion",
    "deletion_value",
    "deletion_mean",
)
PREPARED_AUXILIARY_INPUT_NAMES = (
    "pocket_feature",
    "gt_coords",
    "is_resolved",
    "frames_idx",
    "disto_cond",
    "disto_cond_mask",
)


def validate_kernel_backend(backend: str | None) -> None:
    """Fail before mutating modules when a named kernel cannot execute."""

    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    if backend in (BACKEND_FUSED, BACKEND_FAST) and not TRITON_KERNELS_AVAILABLE:
        raise RuntimeError(
            f"backend={backend!r} requires Triton to be installed in a CUDA environment."
        )
    if backend == BACKEND_CUEQ and not CUE_AVAILABLE:
        raise RuntimeError(
            "backend='cuequivariance' requires cuequivariance_torch and the CUDA 13 "
            "cuequivariance_ops_torch runtime. Install FastPLMs with the "
            "'structure,cueq' extras on a supported Linux CUDA 13 host."
        )


def validate_memory_mode(mode: str | None) -> None:
    """Validate single-GPU ESMFold2 memory mode."""

    if mode not in _VALID_MEMORY_MODES:
        raise ValueError(f"memory mode must be one of {_VALID_MEMORY_MODES}, got {mode!r}")


def row_bands(num_rows: int, band_size: int = _ROW_BAND_SIZE) -> list[tuple[int, int]]:
    """Return half-open row-band slices ``[(lo, hi), ...]`` covering ``[0, num_rows)``."""

    return [(lo, min(lo + band_size, num_rows)) for lo in range(0, num_rows, band_size)]


def validate_atom_attention(mode: str) -> None:
    """Fail before mutating modules when a named atom attention mode cannot execute."""

    if mode not in _VALID_ATOM_ATTENTION:
        raise ValueError(f"atom attention must be one of {_VALID_ATOM_ATTENTION}, got {mode!r}")
    if mode == ATOM_ATTENTION_WINDOWED and _varlen_attn is None:
        raise RuntimeError(
            "atom attention 'windowed' requires torch.nn.attention.varlen, which this "
            "PyTorch build does not provide."
        )


def validate_msa_conditioning_inputs(
    config: ESMFold2Config,
    *,
    msa: Tensor | None,
    msa_attention_mask: Tensor | None,
    has_deletion: Tensor | None,
    deletion_value: Tensor | None,
    deletion_mean: Tensor | None,
) -> None:
    """Reject MSA-derived tensors for checkpoints trained without MSA conditioning."""

    if config.msa_conditioning:
        return
    values = {
        "msa": msa,
        "msa_attention_mask": msa_attention_mask,
        "has_deletion": has_deletion,
        "deletion_value": deletion_value,
        "deletion_mean": deletion_mean,
    }
    provided = sorted(name for name, value in values.items() if value is not None)
    if provided:
        raise ValueError(
            "This ESMFold2 checkpoint was trained without MSA conditioning and rejects "
            f"MSA-derived inputs: {', '.join(provided)}."
        )


def validate_prepared_auxiliary_inputs(
    *,
    pocket_feature: Tensor | None,
    disto_cond: Tensor | None,
    disto_cond_mask: Tensor | None,
) -> None:
    """Accept inert prepared fields and reject unsupported conditioning."""

    if pocket_feature is not None and torch.any(pocket_feature != 0).item():
        raise NotImplementedError(
            "The published ESMFold2 forward does not consume pocket conditioning; "
            "nonzero pocket_feature values are unsupported."
        )
    distogram_is_active = (disto_cond is not None and torch.any(disto_cond != 0).item()) or (
        disto_cond_mask is not None and torch.any(disto_cond_mask).item()
    )
    if distogram_is_active:
        raise NotImplementedError(
            "The published ESMFold2 forward does not consume distogram conditioning; "
            "nonzero disto_cond or disto_cond_mask values are unsupported."
        )


def _cuda_device_capability(tensor: Tensor) -> tuple[int, int] | None:
    """Return CUDA compute capability ``(major, minor)`` for a CUDA tensor."""

    # tensor: (...)
    if not tensor.is_cuda:
        return None
    return tuple(torch.cuda.get_device_capability(tensor.device))


def _resolve_kernel_backend(module: nn.Module, tensor: Tensor) -> str | None:
    """Resolve the effective execution backend for one module call."""

    # tensor: (...)
    requested = getattr(module, "_kernel_backend", None)
    if requested is None:
        return None
    if requested == BACKEND_CUEQ:
        return BACKEND_CUEQ if CUE_AVAILABLE else None
    if not (TRITON_KERNELS_AVAILABLE and tensor.is_cuda and not torch.is_grad_enabled()):
        return None
    capability = _cuda_device_capability(tensor)
    if capability is None or capability < (8, 0):
        if requested == BACKEND_AUTO:
            return None
        raise RuntimeError(
            f"backend={requested!r} requires CUDA compute capability >= (8, 0) "
            f"for BF16 Triton kernels, got {capability}."
        )
    if requested == BACKEND_AUTO:
        return BACKEND_FAST
    return str(requested)


def _fused_active(module: nn.Module, tensor: Tensor) -> bool:
    """Return whether fused Triton pair/bias kernels can execute this call."""

    # tensor: (...)
    return _resolve_kernel_backend(module, tensor) in (BACKEND_FUSED, BACKEND_FAST)


def _fast_active(module: nn.Module, tensor: Tensor) -> bool:
    """Return whether the full fast Triton path (pair + SWA atom + DiT) can execute."""

    # tensor: (...)
    return _resolve_kernel_backend(module, tensor) == BACKEND_FAST


def _cueq_active(module: nn.Module) -> bool:
    return CUE_AVAILABLE and getattr(module, "_kernel_backend", None) == BACKEND_CUEQ


class DropoutResidual(nn.Module):
    """``residual + dropout(delta)`` with row/col-shared dropout.

    Same signature on both paths. ``use_fused_kernels=True`` + ``batch_dim=1``
    routes through ``FusedDropoutResidual`` (single-pass over pair tensor,
    in-place residual add). Falls back to unfused otherwise.
    """

    def __init__(self, r: float, batch_dim: int, use_fused_kernels: bool = False) -> None:
        super().__init__()
        if isinstance(batch_dim, bool) or batch_dim not in (1, 2):
            raise ValueError(f"batch_dim must be 1 or 2, got {batch_dim}")
        self._use_fused_kernels = (
            use_fused_kernels and batch_dim == 1 and _FusedDropoutResidual is not None
        )
        self._batch_dim = batch_dim
        self._r = r
        if self._use_fused_kernels:
            assert _FusedDropoutResidual is not None
            self._impl: nn.Module = _FusedDropoutResidual(r)
        else:
            self._impl = nn.Dropout(r)

    def forward(self, residual: Tensor, delta: Tensor) -> Tensor:
        # residual, delta: same shape; dropout shares delta axis self._batch_dim.
        if self._use_fused_kernels:
            return self._impl(residual, delta)  # delta.shape
        # The unfused mask shares the selected row/column axis and retains the other dimensions.
        if self._r == 0.0 or not self.training:
            return residual + delta  # delta.shape
        shape = list(delta.shape)
        shape[self._batch_dim] = 1
        mask = self._impl(delta.new_ones(shape))  # delta.shape with shared axis set to 1
        return residual + delta * mask  # delta.shape


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHAR_VOCAB_SIZE: int = 64
MAX_CHARS: int = 4
XYZ_DIMS: int = 3
MAX_ATOMIC_NUMBER: int = 128

# Input feature dim = 3 + 1 + 1 + 128 + 64*4 = 389
ATOM_FEATURE_DIM: int = XYZ_DIMS + 1 + 1 + MAX_ATOMIC_NUMBER + CHAR_VOCAB_SIZE * MAX_CHARS  # d_atom_features


NUM_RES_TYPES: int = 33

_EPS = 1e-5

# Default for the quadratic triangle, OPM, and pair-transition operations.
# It caps peak memory so l around 2,000 fits on an 80 GiB GPU. At l=1,438,
# chunk=128 uses roughly 76 GiB, while chunk=64 leaves headroom for the
# largest foldbench targets. Pass None to disable chunking; this is faster for
# short sequences but prone to out-of-memory errors beyond l around 600.
_DEFAULT_CHUNK_SIZE = 64


# ===========================================================================
# MSA inference-time diversity augmentations
# ===========================================================================


def maybe_subsample_msa(
    msa: Tensor,
    msa_attention_mask: Tensor | None,
    has_deletion: Tensor | None,
    deletion_value: Tensor | None,
    *,
    max_depth: int | None,
    enabled: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    # MSA tensors: (b, m, l); k = max_depth for subsampled rows.
    if not enabled or max_depth is None:
        return msa, msa_attention_mask, has_deletion, deletion_value  # MSA tensors retain (b, selected_depth, l); optional tensors remain None

    depth = msa.size(1)
    if depth <= 1 or depth <= max_depth:
        return msa, msa_attention_mask, has_deletion, deletion_value  # MSA tensors retain (b, selected_depth, l); optional tensors remain None

    indices = torch.zeros(max_depth, dtype=torch.long, device=msa.device)  # (k,)
    indices[1:] = torch.randperm(depth - 1, device=msa.device)[: max_depth - 1] + 1  # (k - 1,)
    indices = indices.sort().values  # (k,)

    msa = msa[:, indices]  # (b, k, l)
    if msa_attention_mask is not None:
        msa_attention_mask = msa_attention_mask[:, indices]  # (b, k, l)
    if has_deletion is not None:
        has_deletion = has_deletion[:, indices]  # (b, k, l)
    if deletion_value is not None:
        deletion_value = deletion_value[:, indices]  # (b, k, l)
    return msa, msa_attention_mask, has_deletion, deletion_value  # MSA tensors retain (b, selected_depth, l); optional tensors remain None


def maybe_apply_msa_column_masking(
    msa_attention_mask: Tensor | None,
    rate: float,
) -> Tensor | None:
    # msa_attention_mask: (b, m, l) or None.
    if msa_attention_mask is None or rate <= 0.0 or msa_attention_mask.size(1) <= 1:
        return msa_attention_mask  # (b, m, l) or None

    batch_size, _, length = msa_attention_mask.shape
    col_keep = torch.rand(batch_size, length, device=msa_attention_mask.device) >= rate  # (b, l)
    col_keep = col_keep.unsqueeze(1).expand_as(msa_attention_mask).clone()  # (b, m, l)
    col_keep[:, 0, :] = True  # (b, l)
    return msa_attention_mask.bool() & col_keep  # (b, m, l) or None


# ===========================================================================
# Atom-token utilities
# ===========================================================================


def gather_token_to_atom(token_features: Tensor, atom_to_token_idx: Tensor) -> Tensor:
    """Broadcast per-token features to per-atom features using gather.

    Args:
        token_features: X with shape (b, l, d).
        atom_to_token_idx: I with shape (b, a), int64.

    Returns:
        X with shape (b, a, d).
    """
    idx = atom_to_token_idx.unsqueeze(-1).expand(-1, -1, token_features.size(-1))  # (b, a, d)
    return torch.gather(token_features, 1, idx)  # (b, a, d)


def scatter_atom_to_token(
    atom_features: Tensor,
    atom_to_token_idx: Tensor,
    n_tokens: int,
    atom_mask: Tensor | None = None,
) -> Tensor:
    """Aggregate per-atom features to per-token features (mean).

    Args:
        atom_features: X with shape (b, a, d).
        atom_to_token_idx: I with shape (b, a), int64.
        n_tokens: Token count l.
        atom_mask: M with shape (b, a), Boolean.

    Returns:
        X with shape (b, l, d).
    """
    batch_size, n_atoms, d_model = atom_features.shape
    n_out = n_tokens
    idx = atom_to_token_idx  # (b, a)
    if atom_mask is not None:
        idx = torch.where(atom_mask, atom_to_token_idx, n_tokens)  # (b, a)
        n_out = n_tokens + 1
    idx_expanded = idx.unsqueeze(-1).expand(batch_size, n_atoms, d_model)  # (b, a, d)
    out = torch.zeros(
        batch_size,
        n_out,
        d_model,
        device=atom_features.device,
        dtype=atom_features.dtype,
    )  # (b, n_out, d)
    out.scatter_reduce_(1, idx_expanded, atom_features, reduce="mean", include_self=False)  # (b, n_out, d)
    return out[:, :n_tokens, :]  # (b, l, d)


def gather_rep_atom_coords(coords: Tensor, rep_atom_idx: Tensor) -> Tensor:
    """Gather representative atom coordinates for each token.

    Args:
        coords: X with shape (b, a, 3).
        rep_atom_idx: I with shape (b, l), int64.

    Returns:
        X with shape (b, l, 3).
    """
    idx = rep_atom_idx.unsqueeze(-1).expand(-1, -1, coords.size(-1))  # (b, l, 3)
    return torch.gather(coords, 1, idx)  # (b, l, 3)


def _compute_intra_token_idx(atom_to_token: Tensor) -> Tensor:
    """Compute local atom index within each token (vectorised).

    Atoms belonging to the same token are contiguous, so this computes a
    running count that resets at each token boundary.

    Args:
        atom_to_token: I with shape (b, a), mapping each atom to its token.

    Returns:
        Index tensor I with shape (b, a) and values from zero through
        ``max_atoms_per_token - 1``.
    """
    same_as_prev = F.pad(atom_to_token[:, 1:] == atom_to_token[:, :-1], (1, 0), value=False)  # (b, a)
    ones = torch.ones_like(atom_to_token)  # (b, a)
    cumsum = torch.cumsum(ones, dim=-1)  # (b, a)
    group_start = cumsum.masked_fill(same_as_prev, 0)  # (b, a)
    group_start = torch.cummax(group_start, dim=-1).values  # (b, a)
    return cumsum - group_start  # (b, a)


def _categorical_mean(logits: Tensor, start: float, end: float) -> Tensor:
    """Expected value of a categorical distribution over evenly-spaced bins.

    Equivalent to ``CategoricalMixture(logits, bins=logits.shape[-1], start, end).mean()``.

    Args:
        logits: Logit tensor X with shape (..., n_bins).
        start: left boundary
        end: right boundary

    Returns:
        Expected value tensor Y with shape (...).
    """
    n_bins = logits.shape[-1]
    edges = torch.linspace(start, end, n_bins + 1, device=logits.device, dtype=torch.float32)  # (n_bins + 1,)
    v_bins = (edges[:-1] + edges[1:]) / 2  # V_bin has shape (n_bins,).
    return (logits.float().softmax(-1) @ v_bins.unsqueeze(1)).squeeze(-1)  # logits.shape[:-1]


# ===========================================================================
# Feature preparation and language-model projection
# ===========================================================================


class RowAttentionPooling(nn.Module):
    """Row-wise attention pooling: attn_proj, out_proj."""

    def __init__(self, d_pair: int, d_single: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(d_pair, 1, bias=False)
        self.out_proj = nn.Linear(d_pair, d_single, bias=False)

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        # z: (b, l, l, d_pair); mask: (b, l).
        scores = self.attn_proj(z).squeeze(-1)  # (b, l, l)
        mask_bias = torch.where(
            mask[:, None, :].bool(),
            torch.zeros_like(scores),
            torch.full_like(scores, -1e9),
        )  # (b, l, l)
        scores = scores + mask_bias  # (b, l, l)
        weights = F.softmax(scores, dim=-1)  # (b, l, l)
        pooled = torch.einsum("bnm,bnmd->bnd", weights, z)  # (b, l, d_pair)
        return self.out_proj(pooled)  # (b, l, d_single)


# ===========================================================================
# InputsEmbedder
# ===========================================================================


class InputsEmbedder(nn.Module):
    """Embeds input features including atom-level encoding via SWA attention."""

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__()
        swa_cfg = config.inputs.atom_encoder

        self.atom_attention_encoder = ESMFold2AtomEncoder(
            d_atom=swa_cfg.d_atom,
            d_token=swa_cfg.d_token,
            n_blocks=swa_cfg.n_blocks,
            n_heads=swa_cfg.n_heads,
            swa_window_size=swa_cfg.swa_window_size,
            expansion_ratio=swa_cfg.expansion_ratio,
            structure_prediction=False,  # no coords_linear
            spatial_rope_base_frequency=swa_cfg.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=swa_cfg.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=swa_cfg.n_uid_rope_pairs,
            uid_rope_base_frequency=swa_cfg.uid_rope_base_frequency,
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        self.atom_attention_encoder.set_kernel_backend(backend)

    def forward(
        self,
        aatype: Tensor,
        profile: Tensor,
        deletion_mean: Tensor,
        ref_pos: Tensor,
        atom_attention_mask: Tensor,
        ref_space_uid: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        atom_to_token: Tensor,
    ) -> Tensor:
        """Embed inputs into per-token features.

        Returns:
            X with shape (b, l, d_inputs), concatenating atom encoding,
            aatype, profile, and deletion mean.
        """
        # aatype/profile: (b, l, 33); deletion_mean: (b, l); atom features use a atoms.
        a, _q, _c, _attn_params, _intermediates = self.atom_attention_encoder(
            ref_pos=ref_pos,
            atom_attention_mask=atom_attention_mask,
            ref_space_uid=ref_space_uid,
            ref_charge=ref_charge,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_to_token=atom_to_token,
        )  # a: (b, l, d_token / 2); _q/_c: (b, a, d_atom)
        return torch.cat([a, aatype, profile, deletion_mean.unsqueeze(-1)], dim=-1)  # (b, l, d_token / 2 + 67)


# ===========================================================================
# ResIdxAsymIdSymIdEntityIdEncoding (trunk relative position)
# ===========================================================================


class ResIdxAsymIdSymIdEntityIdEncoding(nn.Module):
    """Embedding weight W has shape (d_pair, n_features).

    Here ``n_features = 2 * (2 * r_bins + 2) + 1 + (2 * c_bins + 2)``.

    For default r_bins=32, c_bins=2: 2*66 + 1 + 6 = 139.
    """

    def __init__(
        self,
        n_relative_residx_bins: int = 32,
        n_relative_chain_bins: int = 2,
        d_pair: int = 256,
    ) -> None:
        super().__init__()
        self.n_relative_residx_bins = n_relative_residx_bins
        self.n_relative_chain_bins = n_relative_chain_bins
        self.d_pair = d_pair

        n_feats_residue = 2 * n_relative_residx_bins + 2
        n_feats_token = 2 * n_relative_residx_bins + 2
        n_feats_chain = 2 * n_relative_chain_bins + 2
        n_feats_same_entity = 1
        total_feats = n_feats_residue + n_feats_token + n_feats_chain + n_feats_same_entity
        self.embed = nn.Linear(total_feats, d_pair, bias=False)

    def forward(
        self,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
    ) -> Tensor:
        # All input IDs: (b, l); r/c are relative residue/chain bin counts.
        bij_same_chain = asym_id.unsqueeze(2) == asym_id.unsqueeze(1)  # (b, l, l)
        bij_same_residue = residue_index.unsqueeze(2) == residue_index.unsqueeze(1)  # (b, l, l)
        bij_same_entity = entity_id.unsqueeze(2) == entity_id.unsqueeze(1)  # (b, l, l)

        dij_residue = residue_index.unsqueeze(2) - residue_index.unsqueeze(1)  # (b, l, l)
        dij_residue = torch.clip(
            dij_residue + self.n_relative_residx_bins,
            0,
            2 * self.n_relative_residx_bins,
        )  # (b, l, l)
        dij_residue = torch.where(bij_same_chain, dij_residue, 2 * self.n_relative_residx_bins + 1)  # (b, l, l)
        aij_rel_pos = F.one_hot(dij_residue, 2 * self.n_relative_residx_bins + 2)  # (b, l, l, 2 * r + 2)

        dij_token = torch.clip(
            token_index.unsqueeze(2) - token_index.unsqueeze(1) + self.n_relative_residx_bins,
            0,
            2 * self.n_relative_residx_bins,
        )  # (b, l, l)
        dij_token = torch.where(
            bij_same_chain & bij_same_residue,
            dij_token,
            2 * self.n_relative_residx_bins + 1,
        )  # (b, l, l)
        aij_rel_token = F.one_hot(dij_token, 2 * self.n_relative_residx_bins + 2)  # (b, l, l, 2 * r + 2)

        dij_chain = torch.clip(
            sym_id.unsqueeze(2) - sym_id.unsqueeze(1) + self.n_relative_chain_bins,
            0,
            2 * self.n_relative_chain_bins,
        )  # (b, l, l)
        dij_chain = torch.where(bij_same_chain, 2 * self.n_relative_chain_bins + 1, dij_chain)  # (b, l, l)
        aij_rel_chain = F.one_hot(dij_chain, 2 * self.n_relative_chain_bins + 2)  # (b, l, l, 2 * c + 2)

        feats = torch.cat(
            [
                aij_rel_pos.float(),
                aij_rel_token.float(),
                bij_same_entity.float().unsqueeze(-1),
                aij_rel_chain.float(),
            ],
            dim=-1,
        )  # (b, l, l, 2 * (2 * r + 2) + 1 + 2 * c + 2)

        return self.embed(feats)  # (b, l, l, d_pair)

    def forward_rows(
        self,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        lo: int,
        hi: int,
    ) -> Tensor:
        """Compute relative position encoding only for query rows ``[lo, hi)``."""

        # Input IDs: (b, l); output row slice has width r_band = hi - lo.
        r_bins = self.n_relative_residx_bins
        c_bins = self.n_relative_chain_bins
        bij_same_chain = asym_id[:, lo:hi].unsqueeze(2) == asym_id.unsqueeze(1)  # (b, r_band, l)
        bij_same_residue = residue_index[:, lo:hi].unsqueeze(2) == residue_index.unsqueeze(1)  # (b, r_band, l)
        bij_same_entity = entity_id[:, lo:hi].unsqueeze(2) == entity_id.unsqueeze(1)  # (b, r_band, l)

        dij_residue = torch.clip(
            residue_index[:, lo:hi].unsqueeze(2) - residue_index.unsqueeze(1) + r_bins,
            0,
            2 * r_bins,
        )  # (b, r_band, l)
        dij_residue = torch.where(bij_same_chain, dij_residue, 2 * r_bins + 1)  # (b, r_band, l)
        aij_rel_pos = F.one_hot(dij_residue, 2 * r_bins + 2)  # (b, r_band, l, 2 * r_bins + 2)

        dij_token = torch.clip(
            token_index[:, lo:hi].unsqueeze(2) - token_index.unsqueeze(1) + r_bins,
            0,
            2 * r_bins,
        )  # (b, r_band, l)
        dij_token = torch.where(
            bij_same_chain & bij_same_residue, dij_token, 2 * r_bins + 1
        )  # (b, r_band, l)
        aij_rel_token = F.one_hot(dij_token, 2 * r_bins + 2)  # (b, r_band, l, 2 * r_bins + 2)

        dij_chain = torch.clip(
            sym_id[:, lo:hi].unsqueeze(2) - sym_id.unsqueeze(1) + c_bins,
            0,
            2 * c_bins,
        )  # (b, r_band, l)
        dij_chain = torch.where(bij_same_chain, 2 * c_bins + 1, dij_chain)  # (b, r_band, l)
        aij_rel_chain = F.one_hot(dij_chain, 2 * c_bins + 2)  # (b, r_band, l, 2 * c_bins + 2)

        feats = torch.cat(
            [
                aij_rel_pos.float(),
                aij_rel_token.float(),
                bij_same_entity.float().unsqueeze(-1),
                aij_rel_chain.float(),
            ],
            dim=-1,
        )  # (b, r_band, l, n_features)
        return self.embed(feats)  # (b, r_band, l, d_pair)


# ===========================================================================
# SingleToPair (for LanguageModelShim)
# ===========================================================================


class SingleToPair(nn.Module):
    """downproject, output_mlp (Sequential of Linear, GELU, Linear)."""

    def __init__(self, input_dim: int, downproject_dim: int, output_dim: int) -> None:
        super().__init__()
        self.downproject = nn.Linear(input_dim, downproject_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(2 * downproject_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (b, l, input_dim); d_down is downproject.out_features.
        x = self.downproject(x)  # (b, l, d_down)
        x = torch.cat(
            [(x.unsqueeze(2) * x.unsqueeze(1)), (x.unsqueeze(2) - x.unsqueeze(1))],
            dim=3,
        )  # (b, l, l, 2 * d_down)
        return self.output_mlp(x)  # (b, l, l, output_dim)


# ===========================================================================
# LanguageModelShim
# ===========================================================================


class LanguageModelShim(nn.Module):
    """Shim holding the trainable projection weights for LM integration.

    Contains:
    - base_z_combine: nn.Parameter with shape ``(n_layers + 1,)``
    - base_z_linear: Sequential(LayerNorm(d_model), Linear(d_model, d_z, bias=False))
    - base_z_mlp: Sequential(SingleToPair(d_z, d_z, d_z), LayerNorm(d_z))
    """

    def __init__(self, d_z: int = 256, d_model: int = 2560, num_layers: int = 80) -> None:
        super().__init__()

        self.base_z_mlp = nn.Sequential(SingleToPair(d_z, d_z, d_z), nn.LayerNorm(d_z))
        self.base_z_linear = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_z, bias=False)
        )
        self.base_z_combine = nn.Parameter(torch.zeros(num_layers + 1))  # (num_layers + 1,)

    def project_sequence(
        self,
        hidden_states: Tensor,
        residue_mask: Tensor | None = None,
    ) -> Tensor:
        """Project all ESMC layer states into the learned sequence summary.

        Args:
            hidden_states: H with shape ``(b, l, n_layers + 1, d_model)``.
            residue_mask: Optional M with shape ``(b, l)``. Non-residue rows
                are set to zero in the returned tensor.

        Returns:
            Z with shape ``(b, l, d_z)``.
        """

        if hidden_states.ndim != 4:
            raise ValueError(
                "H must have shape (b, l, n_layers + 1, d_model), "
                f"got {tuple(hidden_states.shape)}."
            )
        expected_layers = self.base_z_combine.numel()
        if hidden_states.shape[-2] != expected_layers:
            raise ValueError(
                f"H contains {hidden_states.shape[-2]} states; expected "
                f"{expected_layers} in the official ESMC ordering."
            )
        expected_width = cast(nn.LayerNorm, self.base_z_linear[0]).normalized_shape[0]
        if hidden_states.shape[-1] != expected_width:
            raise ValueError(f"H has width {hidden_states.shape[-1]}; expected {expected_width}.")

        # H can be FP32 even when the folding checkpoint is loaded in BF16.
        # Match the learned projection parameters at this explicit boundary;
        # this preserves the official BF16 path and leaves FP32 models exact.
        projection_dtype = cast(nn.LayerNorm, self.base_z_linear[0]).weight.dtype
        hidden_states = hidden_states.to(dtype=projection_dtype)  # (b, l, n_layers + 1, d_model)
        projected_states = self.base_z_linear(hidden_states)  # (b, l, n_layers + 1, d_z)
        layer_weights = self.base_z_combine.softmax(dim=0)  # (n_layers + 1,)
        # Preserve Biohub's matmul path exactly so checkpoint inference does
        # not change through a different reduction order.
        projected = layer_weights @ projected_states  # (b, l, d_z)
        if residue_mask is not None:
            if residue_mask.shape != hidden_states.shape[:2]:
                raise ValueError(
                    "M must have shape (b, l), got "
                    f"{tuple(residue_mask.shape)} for H {tuple(hidden_states.shape)}."
                )
            projected = projected * residue_mask.to(
                device=projected.device, dtype=projected.dtype
            ).unsqueeze(-1)  # (b, l, d_z)
        return projected  # (b, l, d_z)

    def forward(self, hidden_states: Tensor, *, lm_dropout: float = 0.0) -> Tensor:
        """Project pre-computed ESMC hidden states to pair representation.

        Args:
            hidden_states: H with shape ``(b, l, n_layers + 1, d_model)``.
            lm_dropout: Dropout probability applied to the pair
                representation after ``base_z_mlp``.

        Returns:
            Z_pair with shape ``(b, l, l, d_pair)``.
        """
        lm_z = self.project_sequence(hidden_states)  # (b, l, d_z)
        lm_z = self.base_z_mlp(lm_z)  # (b, l, l, d_z)
        if lm_dropout > 0:
            lm_z = F.dropout(lm_z, p=lm_dropout, training=True)  # (b, l, l, d_z)
        return lm_z  # (b, l, l, d_z)


# ===========================================================================
# ESMFold2ExperimentalModel: the top-level PreTrainedModel
# ===========================================================================


def compute_lm_hidden_states(
    esmc: nn.Module,
    input_ids: Tensor,
    asym_id: Tensor,
    residue_index: Tensor,
    mol_type: Tensor,
    token_mask: Tensor,
    pad_to_multiple: int | None = None,
    lm_mask_pct: float = 0.0,
    mask_token_id: int = 32,
) -> Tensor:
    """Run ESMC and return H with shape ``(b, l, n_states, d_model)``.

    Atom-tokenized modified residues (HYP, MSE, ACE, NH2, ...) span multiple
    structure tokens but share a single ``(asym_id, residue_index)`` key:
    collapse them to one LM token per residue before running the LM (the LM
    was trained on per-residue inputs, not per-atom), then scatter the
    hidden states back to the per-token layout.
    """
    # Input IDs/masks: (b, l). Per sample p protein tokens collapse to u residues; t is padded LM length.
    b_size, l_size = input_ids.shape
    device = input_ids.device
    protein_mask = (mol_type == 0) & token_mask  # (b, l)

    lm_input_list = []
    lm_lengths = []
    # Per-batch maps from (original protein-token index) to (LM input position).
    expand_maps: list[Tensor] = []
    for batch_index in range(b_size):
        mask_b = protein_mask[batch_index]  # (l,)
        ids_b = input_ids[batch_index][mask_b]  # (p,)
        asym_b = asym_id[batch_index][mask_b]  # (p,)
        res_b = residue_index[batch_index][mask_b]  # (p,)

        # Collapse: keep first token per (asym_id, residue_index) key, in
        # input order. ``inverse`` maps each original protein-token to its
        # collapsed residue index.
        keys = torch.stack((asym_b, res_b), dim=1)  # (p, 2)
        unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)  # (u, 2), (p,)
        n_unique = unique_keys.size(0)
        token_positions = torch.arange(keys.size(0), device=device, dtype=torch.long)  # (p,)
        first_pos = torch.full((n_unique,), keys.size(0), device=device, dtype=torch.long)  # (u,)
        first_pos.scatter_reduce_(0, inverse, token_positions, reduce="amin", include_self=True)  # (u,)
        ordered = torch.argsort(first_pos)  # (u,)
        first_pos_ordered = first_pos[ordered]  # (u,)
        ids_collapsed = ids_b[first_pos_ordered]  # (u,)
        asym_collapsed = asym_b[first_pos_ordered]  # (u,)
        remap = torch.empty_like(ordered)  # (u,)
        remap[ordered] = torch.arange(n_unique, device=device, dtype=torch.long)  # (u,)
        inverse_ordered = remap[inverse]  # (p,)

        chain_ids = asym_collapsed.unique(sorted=True)  # (n_chains,)
        # [BOS] chain1 [EOS BOS] chain2 ... [EOS]
        parts: list[Tensor] = [torch.tensor([0], device=device, dtype=ids_b.dtype)]  # list of 1D token tensors
        # Per-chain LM positions accumulate; track them for the expand map.
        per_token_lm_pos = torch.empty(n_unique, device=device, dtype=torch.long)  # (u,)
        cursor = 1  # position 0 is the leading BOS
        for i, cid in enumerate(chain_ids):
            in_chain = (asym_collapsed == cid).nonzero(as_tuple=True)[0]  # (u_chain,)
            parts.append(ids_collapsed[in_chain])
            per_token_lm_pos[in_chain] = torch.arange(
                cursor, cursor + in_chain.shape[0], device=device, dtype=torch.long
            )  # (u_chain,)
            cursor += in_chain.shape[0]
            if i < len(chain_ids) - 1:
                parts.append(torch.tensor([2, 0], device=device, dtype=ids_b.dtype))
                cursor += 2  # EOS + BOS
        parts.append(torch.tensor([2], device=device, dtype=ids_b.dtype))
        lm_seq = torch.cat(parts)  # (t_i,)
        lm_input_list.append(lm_seq)
        lm_lengths.append(lm_seq.shape[0])

        # Map each original protein-token position to its LM input position.
        prot_pos_b = mask_b.nonzero(as_tuple=True)[0]  # (p,)
        expand_map = torch.full((l_size,), -1, device=device, dtype=torch.long)  # (l,)
        expand_map[prot_pos_b] = per_token_lm_pos[inverse_ordered]  # (p,)
        expand_maps.append(expand_map)

    # Pad the language-model input to its longest sequence. FP8 callers round
    # l to a multiple of 16 for Transformer Engine kernels.
    max_len = max(lm_lengths)
    if pad_to_multiple is not None and pad_to_multiple > 1:
        max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    lm_input_ids = torch.full(
        (b_size, max_len),
        1,
        device=device,
        dtype=input_ids.dtype,  # PAD=1
    )  # (b, t)
    for batch_index in range(b_size):
        lm_input_ids[batch_index, : lm_lengths[batch_index]] = lm_input_list[batch_index]  # (t_i,)

    # sequence_id for chain-aware attention; PAD tokens get -1 (no attention).
    sequence_id = (lm_input_ids == 0).cumsum(dim=1) - 1  # BOS=0; (b, t)
    sequence_id = sequence_id.masked_fill(lm_input_ids == 1, -1)  # PAD=1; (b, t)

    if lm_mask_pct > 0.0:
        special = (lm_input_ids == 0) | (lm_input_ids == 1) | (lm_input_ids == 2)  # (b, t)
        do_mask = (torch.rand(lm_input_ids.shape, device=device) < lm_mask_pct) & ~special  # (b, t)
        lm_input_ids = lm_input_ids.masked_fill(do_mask, mask_token_id)  # (b, t)

    with torch.inference_mode():
        esmc_out = esmc(input_ids=lm_input_ids, sequence_id=sequence_id, output_hidden_states=True)

    hidden_stack = esmc_out.hidden_states  # (n_states, b, t, d_model)
    n_states, _, _, d_model = hidden_stack.shape
    result = torch.zeros(b_size, l_size, n_states, d_model, device=device, dtype=hidden_stack.dtype)  # (b, l, n_states, d_model)
    for batch_index in range(b_size):
        M_i = protein_mask[batch_index]  # (l,)
        positions = expand_maps[batch_index][M_i]  # (p,)
        gathered = hidden_stack[:, batch_index, positions, :].permute(1, 0, 2)  # (p, n_states, d_model)
        result[batch_index, M_i.nonzero(as_tuple=True)[0]] = gathered  # (p, n_states, d_model)

    return result.detach()  # (b, l, n_states, d_model)


# ===========================================================================
# TriangleMultiplicativeUpdate
# ===========================================================================


class TriangleMultiplicativeBlock(nn.Module):
    """Triangle multiplicative update block with gated signal routing."""

    _FLOW_TO_EINSUM: ClassVar[dict[str, str]] = {
        "outgoing": "bikd,bjkd->bijd",
        "incoming": "bkid,bkjd->bijd",
    }
    _VALID_FLOWS = ("outgoing", "incoming")

    def __init__(self, input_channels: int, latent_channels: int, flow: str) -> None:
        super().__init__()
        if flow not in self._FLOW_TO_EINSUM:
            raise ValueError(f"Invalid flow={flow!r}. Expected one of {self._VALID_FLOWS}.")

        self.input_channels = input_channels
        self.latent_channels = latent_channels
        self.flow = flow
        self._einsum_equation = self._FLOW_TO_EINSUM[flow]
        self.norm_start = nn.LayerNorm(self.input_channels, eps=_EPS)
        self.norm_mix = nn.LayerNorm(self.latent_channels, eps=_EPS)
        self.proj_bundle = nn.Linear(self.input_channels, 4 * self.latent_channels, bias=False)
        self.proj_emit = nn.Linear(self.latent_channels, self.input_channels, bias=False)
        self.proj_gate = nn.Linear(self.input_channels, self.input_channels, bias=False)

        self._use_kernels: bool = False
        # Default chunked for memory on long sequences; tests override with
        # ``set_chunk_size(None)`` for the unchunked path under bit-exact bf16
        # parity checks.
        self._chunk_size: int | None = 64

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self._chunk_size = chunk_size

    def split_kernel_weights(self) -> tuple[Tensor, Tensor]:
        return (
            self.proj_bundle.weight[: 2 * self.latent_channels, :],
            self.proj_bundle.weight[2 * self.latent_channels :, :],
        )

    def _kernel_flow_direction(self) -> str:
        return self.flow

    def _triangular_contract(self, left_stream: Tensor, right_stream: Tensor) -> Tensor:
        # Streams: (b, l, l, d_latent); equation chooses incoming/outgoing contraction.
        return torch.einsum(self._einsum_equation, left_stream, right_stream)  # (b, l, l, d_latent)

    def _triangular_contract_chunked(
        self, left_stream: Tensor, right_stream: Tensor, chunk_size: int
    ) -> Tensor:
        """Compute the triangular einsum in chunks along the output i-dimension.

        ``torch.einsum`` lowers each chunk to one batched matrix product over
        ``(b, d)``, and to do so it copies the whole right stream into that
        layout once per chunk. That copy is made once here. Each chunk then runs
        the same product on the same values, so the result is bitwise identical
        to a per-chunk einsum. ``forward`` has already cast the streams to the
        autocast dtype, which the product would otherwise do once per chunk.
        """
        if self.flow == "outgoing":
            left_rows = left_stream.permute(0, 3, 1, 2)  # (b, i, k, d) -> (b, d, i, k)
            right_columns = right_stream.permute(0, 3, 2, 1)  # (b, j, k, d) -> (b, d, k, j)
        else:
            left_rows = left_stream.permute(0, 3, 2, 1)  # (b, k, i, d) -> (b, d, i, k)
            right_columns = right_stream.permute(0, 3, 1, 2)  # (b, k, j, d) -> (b, d, k, j)
        batch_size, channels, length, inner = left_rows.shape
        right_columns = right_columns.reshape(batch_size * channels, inner, -1)  # (b * d, k, j)
        chunks = []
        for start in range(0, length, chunk_size):
            rows = left_rows[:, :, start : start + chunk_size]  # (b, d, i_c, k)
            product = torch.bmm(rows.reshape(batch_size * channels, -1, inner), right_columns)  # (b * d, i_c, j)
            product = product.view(batch_size, channels, rows.shape[2], -1)  # (b, d, i_c, j)
            chunks.append(product.permute(0, 2, 3, 1))  # (b, i_c, j, d)
        return torch.cat(chunks, dim=1)  # (b, l, l, d)

    def forward(self, pair_grid: Tensor, visibility: Tensor | None = None) -> Tensor:
        # pair_grid: (b, l, l, d_input); visibility: (b, l, l); d = latent_channels.
        if visibility is None:
            visibility = pair_grid.new_ones(pair_grid.shape[:-1])  # (b, l, l)

        if self._use_kernels:
            p_in_weight, g_in_weight = self.split_kernel_weights()  # each (2 * d, d_input)
            return _cue_tri_mul(  # type: ignore[misc]
                pair_grid,
                direction=self._kernel_flow_direction(),
                mask=visibility,
                norm_in_weight=self.norm_start.weight,
                norm_in_bias=self.norm_start.bias,
                p_in_weight=p_in_weight,
                g_in_weight=g_in_weight,
                norm_out_weight=self.norm_mix.weight,
                norm_out_bias=self.norm_mix.bias,
                p_out_weight=self.proj_emit.weight,
                g_out_weight=self.proj_gate.weight,
                eps=_EPS,
            )  # (b, l, l, d_input)

        # Every tensor below is as large as the pair representation or larger, and this
        # block sets the peak memory of a fold. Each name is dropped once it is dead, so
        # the allocator can reuse its buffer. No value changes.
        normalized_grid = self.norm_start(pair_grid)  # (b, l, l, d_input)
        bundled = self.proj_bundle(normalized_grid)  # (b, l, l, 4 * d)
        signal, gate_logits = bundled.split(2 * self.latent_channels, dim=-1)  # each (b, l, l, 2 * d)
        routed = signal * torch.sigmoid(gate_logits)  # (b, l, l, 2 * d)
        # The two views would keep the whole projection alive.
        del bundled, signal, gate_logits
        routed = routed * visibility.unsqueeze(-1)  # (b, l, l, 2 * d)

        left_stream, right_stream = routed.float().chunk(2, dim=-1)  # each (b, l, l, d)
        if torch.is_autocast_enabled(left_stream.device.type):
            # The contraction is an autocast operation. Casting its inputs here, as it
            # would, lets the full-precision product go before the contraction runs.
            autocast_dtype = torch.get_autocast_dtype(left_stream.device.type)
            left_stream = left_stream.to(autocast_dtype)  # (b, l, l, d)
            right_stream = right_stream.to(autocast_dtype)  # (b, l, l, d)
        del routed
        if self._chunk_size is not None:
            contracted = self._triangular_contract_chunked(
                left_stream, right_stream, self._chunk_size
            )  # (b, l, l, d)
        else:
            contracted = self._triangular_contract(left_stream, right_stream)  # (b, l, l, d)
        del left_stream, right_stream
        mixed = self.proj_emit(self.norm_mix(contracted))  # (b, l, l, d_input)
        del contracted
        output_gate = torch.sigmoid(self.proj_gate(normalized_grid))  # (b, l, l, d_input)
        return mixed * output_gate  # (b, l, l, d_input)


class TriangleMultiplicativeUpdate(nn.Module):
    """Thin wrapper exposing the triangular mixer with explicit orientation (v3)."""

    def __init__(self, dim: int = 128, _outgoing: bool = True) -> None:
        super().__init__()
        flow = "outgoing" if _outgoing else "incoming"
        self._engine = TriangleMultiplicativeBlock(
            input_channels=dim, latent_channels=dim, flow=flow
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        # Engine uses cueq when backend=="cuequivariance"; the "fused" backend
        # routes through the parent PairUpdateBlock's fused path (bypassing this).
        validate_kernel_backend(backend)
        self._engine._use_kernels = backend == BACKEND_CUEQ

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self._engine.set_chunk_size(chunk_size)

    def forward(self, z: Tensor, mask: Tensor | None = None) -> Tensor:
        # z: (b, l, l, d_pair); mask: (b, l, l) or None.
        return self._engine(z, visibility=mask)  # (b, l, l, d_pair)


# ===========================================================================
# FoldingTrunk: Transition, PairUpdateBlock, FoldingTrunk
# ===========================================================================


class Transition(nn.Module):
    """LN + SwiGLU FFN with addmm-fused residual; optional Triton LN+w12+SwiGLU kernel."""

    def __init__(self, d_model: int, expansion_ratio: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUMLP(d_model, expansion_ratio=expansion_ratio, bias=False)
        # Default chunked; set_chunk_size(None) disables for bit-exact parity tests.
        self._chunk_size: int | None = 64
        self._fused_swiglu: nn.Module | None = None
        self._kernel_backend: str | None = None

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self._chunk_size = chunk_size

    def set_kernel_backend(self, backend: str | None) -> None:
        """Select the Transition kernel backend (Triton reads live weights without copying)."""

        validate_kernel_backend(backend)
        self._kernel_backend = backend
        self._fused_swiglu = None

    def _can_use_fused_path(self, x: Tensor) -> bool:
        return _fused_active(self, x) and x.dtype == torch.bfloat16

    def _swiglu_pre_w3(self, x_normed: Tensor) -> Tensor:
        """SwiGLU through silu(x1)*x2, before the final w3."""
        # x_normed: (..., d_model); d_inner = ffn.hidden_features.
        ffn = self.ffn
        x12 = ffn.w12(x_normed)  # (..., 2 * d_inner)
        x1, x2 = x12.split(ffn.hidden_features, dim=-1)  # each (..., d_inner)
        return F.silu(x1) * x2  # (..., d_inner)

    def _addmm_residual(self, x: Tensor, hidden: Tensor) -> Tensor:
        """x + w3(hidden) via single cuBLAS addmm: avoids transition-output allocation."""
        # x: (..., d_model); hidden: (..., d_inner).
        ffn = self.ffn
        x_shape = x.shape
        out = torch.addmm(
            x.contiguous().view(-1, x_shape[-1]),
            hidden.view(-1, hidden.shape[-1]),
            ffn.w3.weight.t(),
        )  # (product(x.shape[:-1]), d_model)
        return out.view(x_shape)  # x.shape

    def forward(self, x: Tensor) -> Tensor:
        # Inference-only fast path (fused LN + w12 + SwiGLU + addmm residual):
        # engages only when grad is disabled so binder-design and autograd
        # callers remain on the reference path.
        # x: (b, l, ..., d_model); chunk width l_c <= _chunk_size.
        if not torch.is_grad_enabled() and self._can_use_fused_path(x):
            use_opt_core = _fast_active(self, x)
            if self._chunk_size is None or x.shape[1] <= self._chunk_size:
                return _fused_pair_transition_residual(
                    x,
                    self.ffn.w12.weight,
                    self.ffn.w3.weight,
                    self.norm.weight,
                    self.norm.bias,
                    eps=self.norm.eps,
                    use_opt_core=use_opt_core,
                )  # x.shape
            out = torch.empty_like(x)  # x.shape
            for s in range(0, x.shape[1], self._chunk_size):
                e = min(s + self._chunk_size, x.shape[1])
                sl = x[:, s:e]  # (b, l_c, ..., d_model)
                out[:, s:e] = _fused_pair_transition_residual(
                    sl,
                    self.ffn.w12.weight,
                    self.ffn.w3.weight,
                    self.norm.weight,
                    self.norm.bias,
                    eps=self.norm.eps,
                    use_opt_core=use_opt_core,
                )  # (b, l_c, ..., d_model)
            return out  # x.shape
        # Reference path: bit-exact with main: x + ffn(norm(x)).
        if self._chunk_size is None or x.shape[1] <= self._chunk_size:
            return x + self.ffn(self.norm(x))  # x.shape
        out_list: list[Tensor] = []
        for s in range(0, x.shape[1], self._chunk_size):
            e = min(s + self._chunk_size, x.shape[1])
            sl = x[:, s:e]  # (b, l_c, ..., d_model)
            out_list.append(sl + self.ffn(self.norm(sl)))
        return torch.cat(out_list, dim=1)  # x.shape


class PairUpdateBlock(nn.Module):
    """tri_mul_out, tri_mul_in, pair_transition."""

    def __init__(self, d_pair: int = 256, expansion_ratio: int = 4) -> None:
        super().__init__()
        self.tri_mul_out = TriangleMultiplicativeUpdate(dim=d_pair, _outgoing=True)
        self.tri_mul_in = TriangleMultiplicativeUpdate(dim=d_pair, _outgoing=False)
        self.pair_transition = Transition(d_pair, expansion_ratio=expansion_ratio)
        self._kernel_backend: str | None = None
        # Row-shared dropout-residual; r=0 for inference (HF model is inference-only).
        # backend='fused' swaps in the FusedDropoutResidual Triton kernel.
        self.row_drop = DropoutResidual(0.0, batch_dim=1, use_fused_kernels=False)

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self.tri_mul_out.set_kernel_backend(backend)
        self.tri_mul_in.set_kernel_backend(backend)
        self.pair_transition.set_kernel_backend(backend)
        self._kernel_backend = backend
        self.row_drop = DropoutResidual(
            0.0,
            batch_dim=1,
            use_fused_kernels=(backend in (BACKEND_AUTO, BACKEND_FUSED, BACKEND_FAST)),
        )

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.tri_mul_out.set_chunk_size(chunk_size)
        self.tri_mul_in.set_chunk_size(chunk_size)
        self.pair_transition.set_chunk_size(chunk_size)

    def _can_use_fused_trimul_with_residual(self, pair: Tensor) -> bool:
        return _fused_active(self, pair) and pair.dtype == torch.bfloat16

    def _fused_trimul_with_residual(
        self, pair: Tensor, direction: str, pair_attention_mask: Tensor | None
    ) -> Tensor:
        """Fused TriMul+residual call; weights from the corresponding engine."""
        # pair: (b, l, l, d_pair); pair_attention_mask: (b, l, l) or None.
        tri = self.tri_mul_out if direction == "outgoing" else self.tri_mul_in
        engine: TriangleMultiplicativeBlock = tri._engine  # type: ignore[assignment]
        p_in_weight, g_in_weight = engine.split_kernel_weights()  # each (2 * d_pair, d_pair)

        def _bf16(t: Tensor) -> Tensor:
            return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)  # t.shape

        return _fused_trimul_with_residual(  # type: ignore[misc]
            pair,
            direction,
            residual=pair,
            drop_mask=None,  # inference: no dropout, matches internal's eval path
            norm_in_weight=_bf16(engine.norm_start.weight),
            norm_in_bias=_bf16(engine.norm_start.bias),
            p_in_weight=_bf16(p_in_weight),
            g_in_weight=_bf16(g_in_weight),
            norm_out_weight=_bf16(engine.norm_mix.weight),
            norm_out_bias=_bf16(engine.norm_mix.bias),
            p_out_weight=_bf16(engine.proj_emit.weight),
            g_out_weight=_bf16(engine.proj_gate.weight),
            mask=pair_attention_mask,
            eps=_EPS,
        )  # pair.shape

    def forward(self, pair: Tensor, pair_attention_mask: Tensor | None = None) -> Tensor:
        # pair: (b, l, l, d_pair); pair_attention_mask: (b, l, l) or None.
        if self._can_use_fused_trimul_with_residual(pair):
            pair = self._fused_trimul_with_residual(pair, "outgoing", pair_attention_mask)  # (b, l, l, d_pair)
            pair = self._fused_trimul_with_residual(pair, "incoming", pair_attention_mask)  # (b, l, l, d_pair)
        else:
            pair = self.row_drop(pair, self.tri_mul_out(pair, mask=pair_attention_mask))  # (b, l, l, d_pair)
            pair = self.row_drop(pair, self.tri_mul_in(pair, mask=pair_attention_mask))  # (b, l, l, d_pair)
        pair = self.pair_transition(pair)  # (b, l, l, d_pair)
        return pair  # (b, l, l, d_pair)


class FoldingTrunk(nn.Module):
    """ModuleList of PairUpdateBlocks."""

    def __init__(self, n_layers: int = 24, d_pair: int = 256, expansion_ratio: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                PairUpdateBlock(d_pair=d_pair, expansion_ratio=expansion_ratio)
                for _ in range(n_layers)
            ]
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        for block in self.blocks:
            cast(PairUpdateBlock, block).set_kernel_backend(backend)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        for block in self.blocks:
            cast(PairUpdateBlock, block).set_chunk_size(chunk_size)

    def forward(self, pair: Tensor, pair_attention_mask: Tensor | None = None) -> Tensor:
        # Cast the pair tensor to BF16 when the fused triangle backend is enabled
        # (its bwd kernel requires bf16). Other backends keep the input dtype.
        # pair: (b, l, l, d_pair); pair_attention_mask: (b, l, l) or None.
        orig_dtype = pair.dtype
        fused_on = len(self.blocks) > 0 and _fused_active(self.blocks[0], pair)
        if pair.is_cuda and fused_on and orig_dtype != torch.bfloat16:
            pair = pair.to(torch.bfloat16)  # (b, l, l, d_pair)
        for block in self.blocks:
            fn = partial(block, pair_attention_mask=pair_attention_mask)
            if torch.is_grad_enabled():
                pair = checkpoint(fn, pair, use_reentrant=False)  # pyright: ignore; (b, l, l, d_pair)
            else:
                pair = fn(pair)  # (b, l, l, d_pair)
        if pair.dtype != orig_dtype:
            pair = pair.to(orig_dtype)  # (b, l, l, d_pair)
        return pair  # (b, l, l, d_pair)


# ===========================================================================
# MSA Encoder
# ===========================================================================


class OuterProductMean(nn.Module):
    """Outer-product mean: maps an MSA representation into a pair update.

    The order of the ``/ n_valid`` divide vs. the ``Wout`` projection is
    selectable via ``divide_outer_before_proj`` because different ESMFold2
    checkpoints were trained with different orderings:

    * ``False`` (default): ``Wout(outer) / n_valid``: the projection bias
      is scaled by 1/n_valid alongside the outer product.
    * ``True``: ``Wout(outer / n_valid)``: the projection bias is added
      unscaled, post-divide.
    """

    def __init__(
        self,
        d_msa: int,
        d_hidden: int,
        d_pair: int,
        divide_outer_before_proj: bool = False,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.divide_outer_before_proj = divide_outer_before_proj
        self.norm = nn.LayerNorm(d_msa)
        self.W = nn.Linear(d_msa, 2 * d_hidden, bias=False)
        self.Wout = nn.Linear(d_hidden * d_hidden, d_pair, bias=True)
        # Off for bit-exact bf16; ``set_chunk_size(64)`` for long sequences.
        self._chunk_size: int | None = None

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self._chunk_size = chunk_size

    def forward(self, m: Tensor, msa_attention_mask: Tensor) -> Tensor:
        # m: (b, l, m_depth, d_msa); msa_attention_mask: (b, l, m_depth); d_h = d_hidden.
        m_norm = self.norm(m)  # (b, l, m_depth, d_msa)
        x = self.W(m_norm) * msa_attention_mask.unsqueeze(-1).to(m_norm.dtype)  # (b, l, m_depth, 2 * d_h)
        a, b = x.chunk(2, dim=-1)  # each (batch, l, m_depth, d_h)
        mask_f = msa_attention_mask.to(a.dtype)  # (batch, l, m_depth)
        n_valid = (mask_f @ mask_f.transpose(-1, -2)).unsqueeze(-1).clamp(min=1.0)  # (batch, l, l, 1)
        if self._chunk_size is None:
            outer = torch.einsum("bimc,bjmd->bijcd", a, b).flatten(-2)  # (batch, l, l, d_h * d_h)
            if self.divide_outer_before_proj:
                return self.Wout(outer / n_valid)  # (batch, l, l, d_pair)
            return self.Wout(outer) / n_valid  # (batch, l, l, d_pair)
        # Chunk along the left (i) axis so the peak einsum intermediate is
        # X uses shape (b, chunk, l, c, d) instead of (b, l, l, c, d).
        length = a.shape[1]
        out_chunks: list[Tensor] = []
        for start in range(0, length, self._chunk_size):
            end = min(start + self._chunk_size, length)
            outer_chunk = torch.einsum("bimc,bjmd->bijcd", a[:, start:end], b).flatten(-2)  # (batch, l_c, l, d_h * d_h)
            if self.divide_outer_before_proj:
                out_chunks.append(self.Wout(outer_chunk / n_valid[:, start:end]))
            else:
                out_chunks.append(self.Wout(outer_chunk) / n_valid[:, start:end])
        return torch.cat(out_chunks, dim=1)  # (batch, l, l, d_pair)


class MSAPairWeightedAveraging(nn.Module):
    """Pair-biased MSA row update (AF3 Supplement Algorithm 10)."""

    def __init__(self, d_msa: int, d_pair: int, n_heads: int = 8, head_width: int = 32) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_width = head_width
        self.norm_single = nn.LayerNorm(d_msa)
        self.compute_bias = nn.Sequential(
            nn.LayerNorm(d_pair), nn.Linear(d_pair, n_heads, bias=False)
        )
        self.Wv = nn.Linear(d_msa, n_heads * head_width, bias=False)
        self.Wgate = nn.Linear(d_msa, n_heads * head_width, bias=False)
        self.Wout = nn.Linear(n_heads * head_width, d_msa, bias=False)

    def forward(self, msa_repr: Tensor, pair_repr: Tensor, pair_attention_mask: Tensor) -> Tensor:
        """
        Args:
            msa_repr: X with shape (b, l, m, d_msa).
            pair_repr: Z with shape (b, l, l, d_pair).
            pair_attention_mask: M with shape (b, l, l).
        Returns:
            X with shape (b, l, m, d_msa).
        """
        batch_size, length, depth, _ = msa_repr.shape
        n_heads, head_width = self.n_heads, self.head_width

        msa_normed = self.norm_single(msa_repr)  # (b, l, m, d_msa)
        bias = self.compute_bias(pair_repr)  # A has shape (b, l, l, n_heads).
        bias.masked_fill_(~pair_attention_mask.unsqueeze(-1).bool(), -1e5)  # (b, l, l, n_heads)
        attn = torch.softmax(bias, dim=-2)  # softmax over j; (b, l, l, n_heads)

        v = self.Wv(msa_normed).reshape(batch_size, length, depth, n_heads, head_width)  # (b, l, m, n_heads, head_width)
        gate = torch.sigmoid(self.Wgate(msa_normed)).reshape(
            batch_size, length, depth, n_heads, head_width
        )  # (b, l, m, n_heads, head_width)

        output = torch.einsum("bijh,bjmhd,bimhd->bimhd", attn, v, gate)  # (b, l, m, n_heads, head_width)
        return self.Wout(output.reshape(batch_size, length, depth, n_heads * head_width))  # (b, l, m, d_msa)


# ===========================================================================
# Atom and diffusion stack
# ===========================================================================


class TransitionLayer(nn.Module):
    """SwiGLU transition: norm -> a_proj, b_proj -> silu(a)*b -> out_proj."""

    def __init__(self, d_model: int, n: int, eps: float = 1e-5) -> None:
        super().__init__()
        hidden = n * d_model
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.a_proj = nn.Linear(d_model, hidden, bias=False)
        self.b_proj = nn.Linear(d_model, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., d_model); d_hidden = n * d_model.
        x = self.norm(x)  # (..., d_model)
        a = self.a_proj(x)  # (..., d_hidden)
        b = self.b_proj(x)  # (..., d_hidden)
        return self.out_proj(F.silu(a) * b)  # (..., d_model)


# ===========================================================================
# AdaptiveLayerNorm (used in DiffusionTransformer)
# ===========================================================================


class AdaptiveLayerNorm(nn.Module):
    """Adaptive layer normalization (adaLN-Zero)."""

    def __init__(self, d_model: int, d_cond: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        self.s_scale = nn.Parameter(torch.ones(d_cond))  # (d_cond,)
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor) -> Tensor:
        # a: (..., d_model); s: (..., d_cond) with broadcast-compatible leading axes.
        a_norm = F.layer_norm(a, (self.d_model,), None, None, self.eps)  # a.shape
        s_norm = F.layer_norm(s, (self.d_cond,), self.s_scale, None, self.eps)  # s.shape
        return torch.sigmoid(self.s_gate(s_norm)) * a_norm + self.s_shift(s_norm)  # broadcast leading shape + (d_model,)


# ===========================================================================
# FourierEmbedding
# ===========================================================================


class FourierEmbedding(nn.Module):
    """Fourier embedding: cos(2*pi*(t*w + b))."""

    w: Tensor
    b: Tensor

    def __init__(self, c: int) -> None:
        super().__init__()
        self.c = c
        self.register_buffer("w", torch.randn(c))  # (c,)
        self.register_buffer("b", torch.randn(c))  # (c,)

    def forward(self, t_hat: Tensor) -> Tensor:
        # t_hat: scalar or arbitrary noise-time tensor; n = t_hat.numel().
        t = torch.as_tensor(t_hat, device=self.w.device, dtype=self.w.dtype).reshape(-1)  # (n,)
        return torch.cos(2.0 * torch.pi * (t[:, None] * self.w[None, :] + self.b[None, :]))  # (n, c)


# ===========================================================================
# SwiGLU / SwiGLUMLP
# ===========================================================================


def _compute_swiglu_hidden_size(d_model: int, expansion_ratio: int) -> int:
    return expansion_ratio * d_model


class SwiGLU(nn.Module):
    """SwiGLU with packed w12 and output w3."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.hidden_features = hidden_features

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., in_features); d_hidden = hidden_features.
        x12 = self.w12(x)  # (..., 2 * d_hidden)
        x1, x2 = x12.split(self.hidden_features, dim=-1)  # each (..., d_hidden)
        hidden = F.silu(x1)  # (..., d_hidden)
        # Without autograd the product can reuse the activation's buffer. On a pair tensor
        # that buffer is twice the pair representation. The values are the same either way.
        hidden = hidden * x2 if torch.is_grad_enabled() else hidden.mul_(x2)  # (..., d_hidden)
        del x12, x1, x2
        return self.w3(hidden)  # (..., out_features)


class SwiGLUMLP(SwiGLU):
    """SwiGLU MLP with packed weights, no bias."""

    def __init__(self, d_model: int, expansion_ratio: int = 4, bias: bool = False) -> None:
        hidden = _compute_swiglu_hidden_size(d_model, expansion_ratio)
        super().__init__(
            in_features=d_model, hidden_features=hidden, out_features=d_model, bias=bias
        )


# ===========================================================================
# SWA Atom Attention components
# ===========================================================================


def _rotate_half(x: Tensor) -> Tensor:
    # x: (..., d_rot), with an even final width.
    x1, x2 = x.chunk(2, dim=-1)  # each (..., d_rot / 2)
    return torch.cat((-x2, x1), dim=-1)  # x.shape


def apply_rotary_emb_3d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply RoPE with batch-dependent cos/sin.

    Args:
        x: X with shape (b, l, h, d).
        cos: C with shape (b, l, d / 2).
        sin: S with shape (b, l, d / 2).
    """
    ro_dim = cos.shape[-1] * 2
    cos = cos.unsqueeze(2).repeat(1, 1, 1, 2)  # (b, l, 1, ro_dim)
    sin = sin.unsqueeze(2).repeat(1, 1, 1, 2)  # (b, l, 1, ro_dim)
    return torch.cat(
        [x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim]) * sin, x[..., ro_dim:]],
        dim=-1,
    )  # (b, l, h, d)


@torch.compiler.disable
def build_3d_rope(
    ref_pos: Tensor,
    ref_space_uid: Tensor,
    head_dim: int,
    n_spatial_per_axis: int = 4,
    n_uid_pairs: int = 2,
    spatial_base_freq: float = 10000.0,
    uid_base_freq: float = 10.0,
) -> tuple[Tensor, Tensor]:
    """Build cos/sin for 3D RoPE + UID RoPE."""
    # ref_pos: (b, a, 3); ref_space_uid: (b, a); s/u = spatial/UID pair counts.
    device = ref_pos.device
    batch_size, n_atoms = ref_pos.shape[:2]
    half_dim = head_dim // 2
    n_spatial_total = 3 * n_spatial_per_axis

    spatial_inv_freq = 1.0 / (
        spatial_base_freq
        ** (
            torch.arange(0, n_spatial_per_axis, dtype=torch.float32, device=device)
            / n_spatial_per_axis
        )
    )  # (s,)
    uid_inv_freq = 1.0 / (
        uid_base_freq
        ** (torch.arange(0, n_uid_pairs, dtype=torch.float32, device=device) / n_uid_pairs)
    )  # (u,)

    pos_f32 = ref_pos.float()  # (b, a, 3)
    spatial_freqs = torch.einsum("bna,k->bnak", pos_f32, spatial_inv_freq)  # (b, a, 3, s)
    spatial_freqs = spatial_freqs.reshape(batch_size, n_atoms, n_spatial_total)  # (b, a, 3 * s)

    uid_f32 = ref_space_uid.float()  # (b, a)
    uid_freqs = torch.einsum("bn,k->bnk", uid_f32, uid_inv_freq)  # (b, a, u)

    n_active = n_spatial_total + n_uid_pairs
    freqs = torch.cat([spatial_freqs, uid_freqs], dim=-1)  # (b, a, 3 * s + u)

    if n_active < half_dim:
        padding = torch.zeros(
            batch_size,
            n_atoms,
            half_dim - n_active,
            device=device,
            dtype=torch.float32,
        )  # (b, a, half_dim - n_active)
        freqs = torch.cat([freqs, padding], dim=-1)  # (b, a, half_dim)

    cos = freqs.cos().to(torch.bfloat16)  # freqs.shape
    sin = freqs.sin().to(torch.bfloat16)  # freqs.shape
    return cos, sin  # each (b, a, max(3 * s + u, half_dim))


def qk_norm(x: Tensor) -> Tensor:
    # x: arbitrary leading dimensions and a final head-width axis.
    return F.rms_norm(x, (x.size(-1),)).to(x.dtype)  # x.shape


# ===========================================================================
# SwiGLUFFN (atom transformer blocks)
# ===========================================================================


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN with rounded hidden size for hardware alignment."""

    def __init__(self, d_model: int, expansion_ratio: int = 2) -> None:
        super().__init__()
        hidden_size = ((expansion_ratio * (d_model // 3) * 2) + 255) // 256 * 256
        self.w_up = nn.Linear(d_model, 2 * hidden_size, bias=False)
        self.w_down = nn.Linear(hidden_size, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., d_model); d_hidden = w_down.in_features.
        x = x.to(self.w_up.weight.dtype)  # (..., d_model)
        x1, x2 = self.w_up(x).chunk(2, dim=-1)  # each (..., d_hidden)
        return self.w_down(F.silu(x1) * x2)  # (..., d_model)


# ===========================================================================
# SWA3DRoPEAttention
# ===========================================================================


class SWA3DRoPEAttention(nn.Module):
    """Sliding window attention with 3D RoPE. Has Wqkv, gate_proj, out_proj."""

    def __init__(self, d_model: int, n_heads: int, half_window: int = 64) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.half_window = half_window
        self._atom_attention = ATOM_ATTENTION_DENSE
        self._atom_attention_explicit = False
        self._kernel_backend: str | None = None

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)

    def set_atom_attention(self, mode: str) -> None:
        validate_atom_attention(mode)
        self._atom_attention = mode
        self._atom_attention_explicit = True

    def _uses_triton_swa(self, tensor: Tensor) -> bool:
        """Return whether this attention module should execute the windowed Triton SWA kernel."""

        # tensor: (b, a, d_model)
        if not _fast_active(self, tensor):
            return False
        if self._atom_attention == ATOM_ATTENTION_WINDOWED:
            return True
        return not self._atom_attention_explicit

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self._kernel_backend = backend

    def _windowed_attention(
        self, q: Tensor, k: Tensor, v: Tensor, attention_params: tuple[Any, ...]
    ) -> Tensor:
        """Attend to at most ``half_window`` real atoms on each side.

        This is the attention the official model runs when flash-attn is
        installed. Window offsets count unpadded atoms within one sample, so a
        padded slot is never a key, and its output is zero.
        """
        # q, k, v: (b, n_atoms, h, d_h)
        if not q.is_cuda:
            raise RuntimeError("atom attention 'windowed' requires CUDA tensors.")
        batch_size, n_atoms = q.shape[:2]
        # indices: (t,) flat positions of real atoms; cu_seqlens: (b + 1,) int32 row offsets.
        indices, cu_seqlens, max_seqlen = attention_params[2:5]
        flat_shape = (batch_size * n_atoms, self.n_heads, self.head_dim)
        q, k, v = q.reshape(flat_shape), k.reshape(flat_shape), v.reshape(flat_shape)  # each (b * n_atoms, h, d_h)
        has_padding = indices.shape[0] != batch_size * n_atoms
        if has_padding:
            q, k, v = q[indices], k[indices], v[indices]  # each (t, h, d_h)
        # Without an auxiliary request the call returns the attended values alone.
        attended = cast(
            Tensor,
            _varlen_attn(
                q,
                k,
                v,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                scale=self.scale,
                window_size=(self.half_window, self.half_window),
            ),
        )  # (t, h, d_h)
        if has_padding:
            out = attended.new_zeros(flat_shape)  # (b * n_atoms, h, d_h)
            out[indices] = attended  # (t, h, d_h)
        else:
            out = attended  # (b * n_atoms, h, d_h)
        return out.view(batch_size, n_atoms, self.n_heads, self.head_dim)  # (b, n_atoms, h, d_h)

    def forward(self, x: Tensor, attention_params: tuple) -> Tensor:
        # x: (b, a, d_model); h = n_heads, d_h = head_dim; r is rotary-pair count.
        batch_size, n_atoms = x.shape[:2]
        cos, sin = attention_params[0], attention_params[1]  # each (b, a, r)

        if self._uses_triton_swa(x):
            try:
                seqlen = _prefix_seqlen(x, attention_params, None)  # (b,)
                qkv = self.Wqkv(x)  # (b, a, 3 * d_model)
                gate = self.gate_proj(x)  # (b, a, d_model)
                qkvg = torch.cat([qkv, gate], dim=-1).contiguous()  # (b, a, 4 * d_model)
                attended = _fused_swa_attention(
                    qkvg,
                    cos.contiguous(),
                    sin.contiguous(),
                    seqlen,
                    self.n_heads,
                    self.half_window,
                    self.scale,
                    out_dtype=qkvg.dtype,
                )  # (b, a, d_model)
                return self.out_proj(attended)  # (b, a, d_model)
            except _DiffusionKernelUnavailable:
                pass

        x_input = x  # (b, a, d_model)
        qkv = self.Wqkv(x)  # (b, a, 3 * d_model)
        qkv = qkv.view(batch_size, n_atoms, 3, self.n_heads, self.head_dim).permute(2, 0, 1, 3, 4)  # (3, b, a, h, d_h)
        q, k, v = qkv.unbind(0)  # each (b, a, h, d_h)
        q, k = qk_norm(q), qk_norm(k)  # each (b, a, h, d_h)

        q = apply_rotary_emb_3d(q, cos, sin)  # (b, a, h, d_h)
        k = apply_rotary_emb_3d(k, cos, sin)  # (b, a, h, d_h)

        input_dtype = q.dtype
        if q.dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()  # each (b, a, h, d_h)

        # ESMFold2 does not advertise FlashAttention. Keep this atom path on
        # PyTorch. Models that advertise FlashAttention dispatch through the
        # precompiled Hugging Face kernels interface in fastplms.attention.
        if self._atom_attention == ATOM_ATTENTION_WINDOWED:
            out = self._windowed_attention(q, k, v, attention_params)  # (b, a, h, d_h)
        else:
            q_t = q.transpose(1, 2)  # (b, h, a, d_h)
            k_t = k.transpose(1, 2)  # (b, h, a, d_h)
            v_t = v.transpose(1, 2)  # (b, h, a, d_h)
            attn = torch.matmul(q_t, k_t.transpose(-2, -1)) * self.scale  # (b, h, a, a)
            attn = F.softmax(attn, dim=-1)  # (b, h, a, a)
            out = torch.matmul(attn, v_t).transpose(1, 2)  # (b, a, h, d_h)

        out = out.to(input_dtype).reshape(  # type: ignore[union-attr]
            batch_size, n_atoms, -1
        )  # (b, a, d_model)
        out = out * torch.sigmoid(self.gate_proj(x_input))  # (b, a, d_model)
        return self.out_proj(out)  # (b, a, d_model)


# ===========================================================================
# SWAAtomBlock, SWAAtomTransformer
# ===========================================================================


def _rms_adaln_raw(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    # x, scale, shift: broadcast-compatible arrays; normalize x final axis.
    return F.rms_norm(x, (x.shape[-1],)) * (1 + scale) + shift  # broadcast(x.shape, scale.shape, shift.shape)


def _gated_residual_raw(x: Tensor, gate: Tensor, y: Tensor) -> Tensor:
    # x, gate, y: broadcast-compatible arrays.
    return x + gate * y  # broadcast(x.shape, gate.shape, y.shape)


def _atom_fast_serves(module: nn.Module, x: Tensor) -> bool:
    """Return whether fused FP32 SWA atom kernels can serve ``x``."""

    # x: (b, a, d_atom)
    return (
        _fast_active(module, x)
        and x.dtype is torch.float32
        and not torch.is_autocast_enabled(x.device.type)
    )


def _prefix_seqlen(
    x: Tensor,
    attention_params: tuple[Any, ...],
    inference_cache: dict[str, Any] | None,
) -> Tensor:
    """Return per-row valid atom counts, raising unless each row's valid atoms form a prefix."""

    # x: (b, a, d_atom); returns seqlen: (b,) int32
    batch_size, n_atoms = x.shape[:2]
    if len(attention_params) <= 2:
        return torch.full((batch_size,), n_atoms, dtype=torch.int32, device=x.device)  # (b,)
    indices, cu_seqlens = attention_params[2], attention_params[3]
    slot: dict[str, Any] = (
        {} if inference_cache is None else inference_cache.setdefault("atom_seqlen", {})
    )
    if slot.get("indices") is not indices:
        seqlen = cu_seqlens.diff().to(torch.int32)  # (b,)
        prefix = torch.arange(n_atoms, device=x.device) < seqlen[:, None]  # (b, a)
        is_prefix = torch.equal(prefix.flatten().nonzero().flatten(), indices)
        slot.clear()
        slot["indices"] = indices
        slot["seqlen"] = seqlen if is_prefix else None
    if slot["seqlen"] is None:
        raise _DiffusionKernelUnavailable("Valid atoms are not a per-row prefix.")
    return slot["seqlen"]  # (b,)


class SWAAtomBlock(nn.Module):
    """adaLN-Zero + SWA attention + SwiGLU FFN.

    Creates adaln_modulation = Sequential(SiLU(), Linear) -> keys like adaln_modulation.1.weight
    """

    def __init__(
        self,
        d_atom: int,
        n_heads: int,
        half_window: int = 64,
        expansion_ratio: int = 2,
        use_compile_fusions: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.ffn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)

        adaln_linear = nn.Linear(d_atom, 6 * d_atom, bias=False)
        nn.init.zeros_(adaln_linear.weight)  # (6 * d_atom, d_atom)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), adaln_linear)

        self.attn = SWA3DRoPEAttention(d_atom, n_heads, half_window=half_window)
        self.ffn = SwiGLUFFN(d_atom, expansion_ratio)

        self._rms_adaln = torch.compile(_rms_adaln_raw) if use_compile_fusions else _rms_adaln_raw
        self._gated_residual = (
            torch.compile(_gated_residual_raw) if use_compile_fusions else _gated_residual_raw
        )
        self._kernel_backend: str | None = None

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self._kernel_backend = backend
        self.attn.set_kernel_backend(backend)

    def _adaln_modulation_cached(
        self, c_l: Tensor, inference_cache: dict[str, Any] | None
    ) -> Tensor:
        """Compute ``adaln_modulation(c_l)`` once per fold when ``c_l`` is step-invariant."""

        # c_l: (b, d_atom) or (b, a, d_atom)
        if inference_cache is None or torch.is_grad_enabled() or c_l.requires_grad:
            return self.adaln_modulation(c_l)  # c_l.shape[:-1] + (6 * d_atom,)
        slot: dict[str, Any] = inference_cache.setdefault("atom_adaln", {}).setdefault(self, {})
        if slot.get("c_l") is not c_l:
            slot.clear()
            slot["c_l"] = c_l
            slot["mod"] = self.adaln_modulation(c_l)  # c_l.shape[:-1] + (6 * d_atom,)
        return slot["mod"]  # c_l.shape[:-1] + (6 * d_atom,)

    def _bf16_ffn_weights(
        self, inference_cache: dict[str, Any] | None
    ) -> tuple[Tensor, Tensor]:
        # returns (w_up, w_down) in bfloat16: (2 * d_hidden, d_atom), (d_atom, d_hidden)
        slots: dict[nn.Module, tuple[Tensor, Tensor]] = (
            {} if inference_cache is None else inference_cache.setdefault("atom_ffn_bf16", {})
        )
        if self not in slots:
            slots[self] = (
                self.ffn.w_up.weight.to(torch.bfloat16),
                self.ffn.w_down.weight.to(torch.bfloat16),
            )
        return slots[self]  # (2 * d_hidden, d_atom), (d_atom, d_hidden)

    def _qkvg_weights(
        self, inference_cache: dict[str, Any] | None
    ) -> tuple[Tensor, Tensor]:
        # returns ([Wqkv; gate_proj], out_proj) in GEMM dtype: (4 * d_atom, d_atom), (d_atom, d_atom)
        gemm_dtype = torch.bfloat16 if _bf16_dit_gemm_enabled() else torch.float32
        slots: dict[tuple[nn.Module, torch.dtype], tuple[Tensor, Tensor]] = (
            {} if inference_cache is None else inference_cache.setdefault("atom_qkvg", {})
        )
        if (self, gemm_dtype) not in slots:
            slots[(self, gemm_dtype)] = (
                torch.cat([self.attn.Wqkv.weight, self.attn.gate_proj.weight]).to(gemm_dtype),
                self.attn.out_proj.weight.to(gemm_dtype),
            )
        return slots[(self, gemm_dtype)]  # (4 * d_atom, d_atom), (d_atom, d_atom)

    def forward(
        self,
        x: Tensor,
        c_l: Tensor,
        attention_params: tuple[Any, ...],
        inference_cache: dict[str, Any] | None = None,
    ) -> Tensor:
        # x: (b, a, d_atom); c_l: (b, d_atom) or (b, a, d_atom).
        mod = self._adaln_modulation_cached(c_l, inference_cache)  # c_l.shape[:-1] + (6 * d_atom,)
        if mod.dim() == 2:
            mod = mod.unsqueeze(1)  # (b, 1, 6 * d_atom)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)  # each (b, 1 or a, d_atom)

        attn_input = self._rms_adaln(x, scale_a, shift_a)  # (b, a, d_atom)
        attn_out = self.attn(attn_input, attention_params)  # (b, a, d_atom)
        x = self._gated_residual(x, gate_a, attn_out)  # (b, a, d_atom)

        ffn_input = self._rms_adaln(x, scale_f, shift_f)  # (b, a, d_atom)
        ffn_out = self.ffn(ffn_input)  # (b, a, d_atom)
        x = self._gated_residual(x, gate_f, ffn_out)  # (b, a, d_atom)
        return x  # (b, a, d_atom)


class SWAAtomTransformer(nn.Module):
    """Stack of SWAAtomBlocks."""

    def __init__(
        self,
        d_atom: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.swa_window_size = swa_window_size
        self.head_dim = d_atom // n_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.n_spatial_rope_pairs_per_axis = n_spatial_rope_pairs_per_axis
        self.n_uid_rope_pairs = n_uid_rope_pairs
        self.uid_rope_base_frequency = uid_rope_base_frequency

        self.blocks = nn.ModuleList(
            [
                SWAAtomBlock(
                    d_atom=d_atom,
                    n_heads=n_heads,
                    half_window=swa_window_size // 2,
                    expansion_ratio=expansion_ratio,
                )
                for _ in range(n_blocks)
            ]
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        for block in self.blocks:
            cast(SWAAtomBlock, block).set_kernel_backend(backend)

    def _build_3d_rope(self, ref_pos: Tensor, ref_space_uid: Tensor) -> tuple[Tensor, Tensor]:
        return build_3d_rope(
            ref_pos=ref_pos,
            ref_space_uid=ref_space_uid,
            head_dim=self.head_dim,
            n_spatial_per_axis=self.n_spatial_rope_pairs_per_axis,
            n_uid_pairs=self.n_uid_rope_pairs,
            spatial_base_freq=self.spatial_rope_base_frequency,
            uid_base_freq=self.uid_rope_base_frequency,
        )

    def _fused_forward(
        self,
        x: Tensor,
        c_l: Tensor,
        attention_params: tuple[Any, ...],
        inference_cache: dict[str, Any] | None,
    ) -> Tensor:
        """Execute all atom blocks through fused FP32 Triton kernels."""

        # x: (b, a, d_atom); c_l: (b, a, d_atom)
        seqlen = _prefix_seqlen(x, attention_params, inference_cache)  # (b,)
        cos = attention_params[0].contiguous()  # (b, a, d_head / 2)
        sin = attention_params[1].contiguous()  # (b, a, d_head / 2)
        use_bf16 = _bf16_dit_gemm_enabled()
        act_dtype = torch.bfloat16 if use_bf16 else torch.float32
        pending: tuple[Tensor, Tensor] | None = None
        for block in self.blocks:
            blk = cast(SWAAtomBlock, block)
            mod = blk._adaln_modulation_cached(c_l, inference_cache)  # (b, 1 or a, 6 * d_atom)
            if mod.dim() == 2:
                mod = mod.unsqueeze(1)  # (b, 1, 6 * d_atom)
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)  # each (b, 1 or a, d_atom)
            if pending is None:
                xn = _fused_rms_adaln(x, scale_a, shift_a, out_dtype=act_dtype)  # (b, a, d_atom)
            else:
                x, xn = _fused_gated_residual_rms_adaln(
                    x, pending[0], pending[1], scale_a, shift_a, out_dtype=act_dtype
                )  # each (b, a, d_atom)
            w_qkvg, w_out = blk._qkvg_weights(inference_cache)  # (4 * d_atom, d_atom), (d_atom, d_atom)
            qkvg = F.linear(xn, w_qkvg).contiguous()  # (b, a, 4 * d_atom)
            attended = _fused_swa_attention(
                qkvg,
                cos,
                sin,
                seqlen,
                blk.attn.n_heads,
                blk.attn.half_window,
                blk.attn.scale,
                out_dtype=act_dtype,
            )  # (b, a, d_atom)
            attn_out = F.linear(attended, w_out).float().contiguous()  # (b, a, d_atom)
            x, xn = _fused_gated_residual_rms_adaln(
                x, gate_a, attn_out, scale_f, shift_f, out_dtype=act_dtype
            )  # each (b, a, d_atom)
            w_up, w_down = (
                blk._bf16_ffn_weights(inference_cache)
                if use_bf16
                else (blk.ffn.w_up.weight, blk.ffn.w_down.weight)
            )
            ffn_out = _fused_swiglu_ffn(xn, w_up, w_down).float().contiguous()  # (b, a, d_atom)
            pending = (gate_f, ffn_out)
        assert pending is not None
        return _gated_residual_raw(x, pending[0], pending[1])  # (b, a, d_atom)

    def forward(
        self,
        q_l: Tensor,
        c_l: Tensor,
        attention_params: tuple[Any, ...],
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        # q_l/c_l: (b, a, d_atom); each saved intermediate has the same shape.
        if (
            not return_intermediates
            and len(self.blocks) > 0
            and _atom_fast_serves(self.blocks[0], q_l)
            and cast(SWAAtomBlock, self.blocks[0]).attn._uses_triton_swa(q_l)
        ):
            try:
                return self._fused_forward(q_l, c_l, attention_params, inference_cache)  # (b, a, d_atom)
            except _DiffusionKernelUnavailable:
                pass
        intermediates: list[Tensor] = []
        for block in self.blocks:
            q_l = cast(SWAAtomBlock, block)(
                q_l, c_l, attention_params, inference_cache=inference_cache
            )  # (b, a, d_atom)
            if return_intermediates:
                intermediates.append(q_l)
        if return_intermediates:
            return q_l, intermediates  # q_l: (b, a, d_atom); optional list contains tensors of that shape
        return q_l  # q_l: (b, a, d_atom); optional list contains tensors of that shape


# ===========================================================================
# ESMFold2AtomEncoder (for both inputs_embedder and diffusion_module)
# ===========================================================================


@torch.compiler.disable
def _prepare_atom_encoder_metadata(
    atom_attention_mask: Tensor,
    atom_to_token: Tensor,
    num_diffusion_samples: int,
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Prepare mask-derived atom metadata outside compiled diffusion graphs."""
    # atom_attention_mask/atom_to_token: (b, a); bs = b * num_diffusion_samples.
    mask_exp = atom_attention_mask.repeat_interleave(num_diffusion_samples, 0)  # (bs, a)
    seqlens = mask_exp.sum(dim=-1, dtype=torch.int32)  # (bs,)
    indices = torch.nonzero(mask_exp.flatten(), as_tuple=False).flatten()  # (n_present,)
    max_seqlen = int(seqlens.max().item())
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))  # (bs + 1,)
    n_tokens = int(atom_to_token.max().item()) + 1
    return mask_exp, indices, cu_seqlens, max_seqlen, n_tokens  # (bs, a), (n_present,), (bs + 1,), scalar integers


class ESMFold2AtomEncoder(nn.Module):
    """Encode atom inputs with normalization and sliding-window attention.

    Args:
        d_atom: atom hidden dim
        d_token: token dim for atom_to_token aggregation
        n_blocks, n_heads, swa_window_size, expansion_ratio: transformer params
        structure_prediction: if True, creates coords_linear and uses full d_token
        spatial_rope_base_frequency, n_spatial_rope_pairs_per_axis,
        n_uid_rope_pairs, uid_rope_base_frequency: 3D RoPE config
    """

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        structure_prediction: bool = True,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_atom = d_atom
        self.d_token = d_token
        self.structure_prediction = structure_prediction

        self.atom_linear = nn.Linear(ATOM_FEATURE_DIM, d_atom, bias=False)
        self.atom_norm = nn.LayerNorm(d_atom)

        if structure_prediction:
            self.coords_linear = nn.Linear(6, d_atom, bias=False)

        self.atom_transformer = SWAAtomTransformer(
            d_atom=d_atom,
            n_blocks=n_blocks,
            n_heads=n_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=expansion_ratio,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        # Output aggregation: d_token for structure prediction, d_token//2 for inputs
        out_dim = d_token if structure_prediction else d_token // 2
        self.atom_to_token_linear = nn.Linear(d_atom, out_dim, bias=False)

    def set_kernel_backend(self, backend: str | None) -> None:
        self.atom_transformer.set_kernel_backend(backend)

    def forward(
        self,
        ref_pos: Tensor,
        atom_attention_mask: Tensor,
        ref_space_uid: Tensor,
        ref_charge: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        atom_to_token: Tensor,
        r_l: Tensor | None = None,
        pred_r1: Tensor | None = None,
        s_i: Tensor | None = None,
        z_ij: Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
        inference_cache: dict | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple, list[Tensor]]:
        """Returns (a, q, c, attention_params, intermediates).

        ``inference_cache`` caches step-invariant tensors (c_base, 3D RoPE,
        attention indices, n_tokens) across diffusion steps.
        """
        # ref_pos: (b, a, 3); ref_element: (b, a, 128); chars: (b, a, 4, 64); other atom inputs: (b, a).
        # bs = b * samples; d_out = d_token for structure prediction, otherwise d_token / 2.
        batch_size, n_atoms = ref_pos.shape[:2]

        layer_cache = None
        if inference_cache is not None:
            layer_cache = inference_cache.setdefault("atomencoder", {})

        if layer_cache is None or len(layer_cache) == 0:
            atom_feats = torch.cat(
                [
                    ref_pos,
                    ref_charge.unsqueeze(-1),
                    atom_attention_mask.unsqueeze(-1),
                    ref_element,
                    ref_atom_name_chars.reshape(batch_size, n_atoms, MAX_CHARS * CHAR_VOCAB_SIZE),
                ],
                dim=-1,
            )  # (b, a, d_atom_features)
            c_base = self.atom_norm(self.atom_linear(atom_feats))  # (b, a, d_atom)
            cos, sin = self.atom_transformer._build_3d_rope(ref_pos, ref_space_uid)  # each (b, a, rotary_pairs)
            cos = cos.repeat_interleave(num_diffusion_samples, 0)  # (bs, a, rotary_pairs)
            sin = sin.repeat_interleave(num_diffusion_samples, 0)  # (bs, a, rotary_pairs)
            mask_exp, indices, cu_seqlens, max_seqlen, n_tokens = (
                _prepare_atom_encoder_metadata(
                    atom_attention_mask,
                    atom_to_token,
                    num_diffusion_samples,
                )
            )  # (bs, a), (n_present,), (bs + 1,), integers
            attention_params = (cos, sin, indices, cu_seqlens, max_seqlen)
            if layer_cache is not None:
                layer_cache["c_base"] = c_base  # (b, a, d_atom)
                layer_cache["attention_params"] = attention_params
                layer_cache["mask_exp"] = mask_exp  # (bs, a)
                layer_cache["n_tokens"] = n_tokens
                layer_cache["atom_to_token_exp"] = atom_to_token.repeat_interleave(
                    num_diffusion_samples, 0
                )  # (bs, a)
        else:
            c_base = layer_cache["c_base"]  # (b, a, d_atom)
            attention_params = layer_cache["attention_params"]
            mask_exp = layer_cache["mask_exp"]  # (bs, a)
            n_tokens = layer_cache["n_tokens"]

        c = c_base  # (b, a, d_atom)

        q = c  # (b, a, d_atom)

        if self.structure_prediction and r_l is not None:
            q = q.repeat_interleave(num_diffusion_samples, 0)  # (bs, a, d_atom)
            if pred_r1 is None:
                pred_r1 = torch.zeros_like(r_l)  # r_l.shape = (bs, a, 3)
            r_input = torch.cat([r_l, pred_r1], dim=-1)  # (bs, a, 6)
            r_to_q = self.coords_linear(r_input)  # (bs, a, d_atom)
            q = q + r_to_q  # (bs, a, d_atom)

        if layer_cache is not None:
            c_expanded = layer_cache.get("c_expanded")
            if c_expanded is None:
                c_expanded = c.repeat_interleave(num_diffusion_samples, 0)  # (bs, a, d_atom)
                layer_cache["c_expanded"] = c_expanded
            c = c_expanded  # (bs, a, d_atom)
        else:
            c = c.repeat_interleave(num_diffusion_samples, 0)  # (bs, a, d_atom)

        result = self.atom_transformer(
            q_l=q,
            c_l=c,
            attention_params=attention_params,
            return_intermediates=return_intermediates,
            inference_cache=inference_cache,
        )
        if return_intermediates:
            q, intermediates = result  # q: (bs, a, d_atom); list of same-shaped tensors
        else:
            q = result  # (bs, a, d_atom)
            intermediates = []

        q_to_a = F.relu(self.atom_to_token_linear(q))  # (bs, a, d_out)
        if layer_cache is not None and "atom_to_token_exp" in layer_cache:
            atom_to_token_exp = layer_cache["atom_to_token_exp"]  # (bs, a)
        else:
            atom_to_token_exp = atom_to_token.repeat_interleave(num_diffusion_samples, 0)  # (bs, a)
        atom_mask_bool = mask_exp.bool()  # (bs, a)
        a: Tensor | None = None
        if (
            len(self.atom_transformer.blocks) > 0
            and _atom_fast_serves(self.atom_transformer.blocks[0], q_to_a)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            try:
                a = _fused_segment_mean(
                    q_to_a.contiguous(),
                    atom_to_token_exp.contiguous(),
                    n_tokens,
                    atom_mask_bool.contiguous(),
                )  # (bs, n_tokens, d_out)
            except _DiffusionKernelUnavailable:
                a = None
        if a is None:
            a = scatter_atom_to_token(
                q_to_a, atom_to_token_exp, n_tokens, atom_mask=atom_mask_bool
            )  # (bs, n_tokens, d_out)

        return a, q, c, attention_params, intermediates  # a: (bs, l, d_out); q/c: (bs, a, d_atom); metadata tuple and intermediate list


# ===========================================================================
# ESMFold2AtomDecoder
# ===========================================================================


class ESMFold2AtomDecoder(nn.Module):
    """SWA atom decoder with token_to_atom_linear, atom_transformer, norm, output_linear."""

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.token_to_atom_linear = nn.Linear(d_token, d_atom, bias=False)

        self.atom_transformer = SWAAtomTransformer(
            d_atom=d_atom,
            n_blocks=n_blocks,
            n_heads=n_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=expansion_ratio,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        self.norm = nn.LayerNorm(d_atom)
        self.output_linear = nn.Linear(d_atom, XYZ_DIMS, bias=False)

    def set_kernel_backend(self, backend: str | None) -> None:
        self.atom_transformer.set_kernel_backend(backend)

    def forward(
        self,
        a_i: Tensor,
        q_l: Tensor,
        c_l: Tensor,
        p_lm: tuple,
        atom_to_token: Tensor,
        atom_attention_mask: Tensor,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Returns (r_update, intermediates)."""
        # a_i: (bs, l, d_token); q_l/c_l: (bs, a, d_atom); atom_to_token: (b, a); bs = b * samples.
        atom_to_token_exp = atom_to_token.repeat_interleave(num_diffusion_samples, 0)  # (bs, a)
        a_to_q = self.token_to_atom_linear(a_i)  # (bs, l, d_atom)
        a_to_q = gather_token_to_atom(a_to_q, atom_to_token_exp)  # (bs, a, d_atom)
        q_l = q_l + a_to_q  # (bs, a, d_atom)

        result = self.atom_transformer(
            q_l=q_l,
            c_l=c_l,
            attention_params=p_lm,
            return_intermediates=return_intermediates,
            inference_cache=inference_cache,
        )
        if return_intermediates:
            q_l, intermediates = result  # q_l: (bs, a, d_atom); list of same-shaped tensors
        else:
            q_l = result  # (bs, a, d_atom)
            intermediates = []

        r_l = self.output_linear(self.norm(q_l))  # (bs, a, 3)
        return r_l, intermediates  # r_l: (bs, a, 3); intermediate tensors: (bs, a, d_atom)


# ===========================================================================
# AttentionPairBias (DiffusionTransformer attention block)
# ===========================================================================


class AttentionPairBias(nn.Module):
    """Gated multi-head attention with pair bias conditioning."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        d_cond: int | None = None,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        d_cond = d_cond or d_model

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=1e-5)
            self.out_gate = nn.Linear(d_cond, d_model, bias=True)
            # adaln init: weight=0, bias=-2
            nn.init.zeros_(self.out_gate.weight)  # (d_model, d_cond)
            nn.init.constant_(self.out_gate.bias, -2.0)  # (d_model,)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if d_pair > 0:
            self.pair_norm = nn.LayerNorm(d_pair, eps=1e-5)
            self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)

        self._kernel_backend: str | None = None

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self._kernel_backend = backend

    def _shared_pair_bias(
        self,
        z: Tensor,
        attention_mask: Tensor | None,
        step_cache: dict[str, Tensor] | None,
        *,
        use_bf16: bool,
    ) -> Tensor:
        """Compute and cache per-input ``(b, h, l, l)`` pair bias for sample broadcasting."""

        # z: (b, l, l, d_pair); attention_mask: (b or bs, l) or None
        cache_key = "fast_shared_bf16" if use_bf16 else "fast_shared"
        if step_cache is not None and cache_key in step_cache:
            return step_cache[cache_key]  # (b, h, l, l)
        z_bsz, n_queries = z.shape[0], z.shape[1]
        if attention_mask is None:
            mask = torch.ones(z_bsz, n_queries, device=z.device, dtype=torch.bool)  # (b, l)
        elif attention_mask.shape[0] < z_bsz:
            mask = attention_mask.repeat_interleave(
                z_bsz // attention_mask.shape[0], dim=0
            )  # (b, l)
        elif attention_mask.shape[0] > z_bsz:
            mask = attention_mask[:: attention_mask.shape[0] // z_bsz]  # (b, l)
        else:
            mask = attention_mask  # (b, l)
        pair_norm_w = self.pair_norm.weight  # (d_pair,)
        pair_norm_b = (
            self.pair_norm.bias
            if self.pair_norm.bias is not None
            else torch.zeros_like(pair_norm_w)
        )  # (d_pair,)
        z_bf = z if z.dtype == torch.bfloat16 else z.to(torch.bfloat16)  # (b, l, l, d_pair)
        bias = _fused_pair_bias(
            z_bf,
            mask,
            self.pair_bias_proj.weight,
            num_heads=self.num_heads,
            pair_norm_w=pair_norm_w,
            pair_norm_b=pair_norm_b,
        )  # (b, h, l, l)
        if not use_bf16:
            bias = bias.float()  # (b, h, l, l)
        if step_cache is not None:
            step_cache[cache_key] = bias
        return bias  # (b, h, l, l)

    def _is_zero_beta(self, beta: Tensor | float | None) -> bool:
        if beta is None:
            return True
        if isinstance(beta, (int, float)):
            return beta == 0.0
        return bool((beta == 0).all().item())

    def _can_use_fused_pair_bias(
        self, z: Tensor, n_queries: int, beta: Tensor | float | None
    ) -> bool:
        return (
            _fused_active(self, z)
            and z.dim() == 4
            and self._is_zero_beta(beta)
            and hasattr(self, "pair_bias_proj")
            and hasattr(self, "pair_norm")
        )

    def _can_use_cueq_pair_bias(
        self, z: Tensor, n_queries: int, beta: Tensor | float | None
    ) -> bool:
        return (
            _cueq_active(self)
            and n_queries > 750
            and z.dim() == 4
            and self._is_zero_beta(beta)
            and hasattr(self, "pair_bias_proj")
        )

    def forward(
        self,
        a: Tensor,
        s: Tensor | None,
        z: Tensor,
        beta: Tensor | float = 0.0,
        attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        step_cache: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Attend over tokens with a per-head bias projected from the pair tensor.

        ``step_cache`` belongs to this block for one ``sample`` call. The sampler
        conditions every denoising step on the same ``z``, so the PyTorch path
        projects the bias on the first step and reuses that tensor afterwards.
        """
        # a: (bs, l, d_model); s: (bs, l, d_cond) or None; z: (b, l, l, d_pair) or (bs, l, l); bs = b * samples.
        bsz, n_queries, d_model = a.shape

        x = self.adaln(a, s) if s is not None else self.pre_norm(a)  # (bs, l, d_model)

        n_keys = x.shape[1]
        q = self.q_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim)  # (bs, l, h, d_h)
        kv = self.kv_proj(x)  # (bs, l, 2 * d_model)
        k, v = kv.chunk(2, dim=-1)  # each (bs, l, d_model)
        k = k.view(bsz, n_keys, self.num_heads, self.head_dim)  # (bs, l, h, d_h)
        v = v.view(bsz, n_keys, self.num_heads, self.head_dim)  # (bs, l, h, d_h)

        use_fused_kernel = self._can_use_fused_pair_bias(z, n_queries, beta)
        use_cueq_kernel = not use_fused_kernel and self._can_use_cueq_pair_bias(z, n_queries, beta)
        cached_pair_bias = None  # (bs, l, l, h) or None
        if step_cache is not None and not use_fused_kernel and not use_cueq_kernel:
            cached_pair_bias = step_cache.get("pair_bias")  # (bs, l, l, h) or None

        # Expand z for num_diffusion_samples, unless its projection is already cached.
        if (
            cached_pair_bias is None
            and z.dim() == 4
            and z.shape[0] != bsz
            and num_diffusion_samples > 1
        ):
            z = z.repeat_interleave(num_diffusion_samples, dim=0)  # (b * samples, n, n, d_pair)
        if (
            attention_mask is not None
            and attention_mask.shape[0] != bsz
            and num_diffusion_samples > 1
        ):
            attention_mask = attention_mask.repeat_interleave(num_diffusion_samples, dim=0)  # (bs, l)

        if use_fused_kernel:
            q_bhqd = q.transpose(1, 2)  # (bs, h, l, d_h)
            k_bhqd = k.transpose(1, 2)  # (bs, h, l, d_h)
            v_bhqd = v.transpose(1, 2)  # (bs, h, l, d_h)
            fused_cache_key = f"fused_pair_bias_{q_bhqd.dtype}"
            attn_bias = None if step_cache is None else step_cache.get(fused_cache_key)
            if attn_bias is None:
                kernel_mask = (
                    attention_mask
                    if attention_mask is not None
                    else torch.ones(bsz, n_queries, device=a.device, dtype=torch.bool)
                )  # (bs, l)
                pair_norm_w = self.pair_norm.weight  # (d_pair,)
                pair_norm_b = (
                    self.pair_norm.bias
                    if self.pair_norm.bias is not None
                    else torch.zeros_like(pair_norm_w)
                )  # (d_pair,)
                z_bf = z if z.dtype == torch.bfloat16 else z.to(torch.bfloat16)  # (bs, l, l, d_pair)
                bias = _fused_pair_bias(
                    z_bf,
                    kernel_mask,
                    self.pair_bias_proj.weight,
                    num_heads=self.num_heads,
                    pair_norm_w=pair_norm_w,
                    pair_norm_b=pair_norm_b,
                )  # (bs, h, l, l)
                attn_bias = bias.to(q_bhqd.dtype)  # (bs, h, l, l)
                if step_cache is not None:
                    step_cache[fused_cache_key] = attn_bias
            attn_out = F.scaled_dot_product_attention(
                q_bhqd, k_bhqd, v_bhqd, attn_mask=attn_bias
            )  # (bs, h, l, d_h)
            g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)  # (bs, l, h, d_h)
            ctx = g * attn_out.transpose(1, 2)  # (bs, l, h, d_h)
            out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))  # (bs, l, d_model)
            if s is not None:
                out = torch.sigmoid(self.out_gate(s)) * out  # (bs, l, d_model)
            return out  # (bs, l, d_model)

        if use_cueq_kernel:
            kernel_mask = (
                attention_mask
                if attention_mask is not None
                else torch.ones(bsz, n_queries, device=a.device, dtype=torch.bool)
            )  # (bs, l)
            out, _ = _cue_attn_pair_bias(  # type: ignore[misc]
                s=x,
                q=q.transpose(1, 2),
                k=k.transpose(1, 2),
                v=v.transpose(1, 2),
                z=z,
                mask=kernel_mask,
                num_heads=self.num_heads,
                w_proj_z=self.pair_bias_proj.weight,
                w_proj_g=self.g_proj.weight,
                w_proj_o=self.out_proj.weight,
                w_ln_z=self.pair_norm.weight,
                b_ln_z=self.pair_norm.bias,
                return_z_proj=False,
                is_cached_z_proj=False,
            )  # out: (bs, l, d_model); unused kernel auxiliary
        else:
            # Standard attention with pair bias
            g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)  # (bs, l, h, d_h)

            logits = torch.einsum("... i h d, ... j h d -> ... i j h", q, k) * self.scale  # (bs, l, l, h)

            if cached_pair_bias is not None:
                pair_bias = cached_pair_bias  # (b * samples, n, n, h)
            elif z.dim() == 4:
                pair_bias = self.pair_bias_proj(self.pair_norm(z))  # (b * samples, n, n, h)
                if step_cache is not None:
                    step_cache["pair_bias"] = pair_bias  # (bs, l, l, h)
            else:
                pair_bias = z.unsqueeze(-1)  # (b * samples, n, n, 1), a precomputed bias
            logits = logits + pair_bias.to(dtype=logits.dtype)  # (bs, l, l, h)

            if attention_mask is not None:
                min_val = torch.finfo(logits.dtype).min
                mask_bias = torch.where(attention_mask.bool()[:, None, :, None], 0.0, min_val)  # (bs, 1, l, 1)
                logits = logits + mask_bias.to(dtype=logits.dtype)  # (bs, l, l, h)

            attn = torch.softmax(logits, dim=-2).to(dtype=v.dtype)  # (bs, l, l, h)
            ctx = torch.einsum("... i j h, ... j h d -> ... i h d", attn, v)  # (bs, l, h, d_h)
            ctx = g * ctx  # (bs, l, h, d_h)
            out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))  # (bs, l, d_model)

        if s is not None:
            out = torch.sigmoid(self.out_gate(s)) * out  # (bs, l, d_model)
        return out  # (bs, l, d_model)


# ===========================================================================
# ConditionedTransitionBlock
# ===========================================================================


class ConditionedTransitionBlock(nn.Module):
    """Conditioned SwiGLU transition with adaptive layer norm."""

    def __init__(
        self,
        d_model: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model
        hidden = transition_multiplier * d_model

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=1e-5)
            self.output_gate = nn.Linear(d_cond, d_model, bias=True)
            nn.init.zeros_(self.output_gate.weight)  # (d_model, d_cond)
            nn.init.constant_(self.output_gate.bias, -2.0)  # (d_model,)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.lin_swish = nn.Linear(d_model, 2 * hidden, bias=False)
        self.lin_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor | None) -> Tensor:
        # a: (..., d_model); s: (..., d_cond) or None; d_hidden = lin_out.in_features.
        x = self.adaln(a, s) if s is not None else self.pre_norm(a)  # (..., d_model)

        swish_a, swish_b = self.lin_swish(x).chunk(2, dim=-1)  # each (..., d_hidden)
        b = F.silu(swish_a) * swish_b  # (..., d_hidden)
        out = self.lin_out(b)  # (..., d_model)

        if s is not None:
            out = torch.sigmoid(self.output_gate(s)) * out  # (..., d_model)
        return out  # (..., d_model)


# ===========================================================================
# DiffusionTransformer (token transformer)
# ===========================================================================


class DiffusionTransformer(nn.Module):
    """Diffusion denoising transformer with attention pair bias."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        num_blocks: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model

        self.attn_blocks = nn.ModuleList(
            [
                AttentionPairBias(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    d_cond=d_cond,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )
        self.transition_blocks = nn.ModuleList(
            [
                ConditionedTransitionBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    transition_multiplier=transition_multiplier,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        for attn in self.attn_blocks:
            cast(AttentionPairBias, attn).set_kernel_backend(backend)

    def fast_step_active(self, a: Tensor) -> bool:
        """Return whether the fused FP32 DiT path can serve this denoising step."""

        # a: (bs, l, d_model)
        if not TRITON_KERNELS_AVAILABLE or len(self.attn_blocks) == 0:
            return False
        first = cast(AttentionPairBias, self.attn_blocks[0])
        return (
            _fast_active(first, a)
            and a.dtype is torch.float32
            and not torch.is_autocast_enabled(a.device.type)
            and hasattr(first, "adaln")
        )

    def _packed_weights(
        self, inference_cache: dict[str, Any] | None, *, use_bf16: bool
    ) -> dict[str, Any]:
        """Pack conditioning and QKVG weights once per fold inside ``inference_cache``."""

        cache_key = (self, use_bf16)
        if inference_cache is not None and cache_key in inference_cache.get("dit_packed", {}):
            return cast(dict[str, Any], inference_cache["dit_packed"][cache_key])
        cs_w: list[Tensor] = []
        cs_b: list[Tensor] = []
        og_w: list[Tensor] = []
        og_b: list[Tensor] = []
        qkvg_w: list[Tensor] = []
        qkvg_b: list[Tensor] = []
        for attn_m, trans_m in zip(self.attn_blocks, self.transition_blocks, strict=True):
            attn = cast(AttentionPairBias, attn_m)
            trans = cast(ConditionedTransitionBlock, trans_m)
            for ln in (attn.adaln, trans.adaln):
                scale = ln.s_scale[None, :]  # (1, d_cond)
                cs_w.extend((ln.s_gate.weight * scale, ln.s_shift.weight * scale))
                cs_b.extend((ln.s_gate.bias, torch.zeros_like(ln.s_gate.bias)))
            og_w.extend((attn.out_gate.weight, trans.output_gate.weight))
            og_b.extend((attn.out_gate.bias, trans.output_gate.bias))
            qkvg_w.append(
                torch.cat([attn.q_proj.weight, attn.kv_proj.weight, attn.g_proj.weight], dim=0)
            )
            q_bias = attn.q_proj.bias  # (d_model,)
            qkvg_b.append(torch.cat([q_bias, q_bias.new_zeros(3 * q_bias.shape[0])], dim=0))
        packed: dict[str, Any] = {
            "cs_w": torch.cat(cs_w, dim=0),
            "cs_b": torch.cat(cs_b, dim=0),
            "og_w": torch.cat(og_w, dim=0),
            "og_b": torch.cat(og_b, dim=0),
            "qkvg_w": qkvg_w,
            "qkvg_b": qkvg_b,
        }
        if use_bf16:
            bf = torch.bfloat16
            packed["qkvg_w_b"] = [tensor.to(bf) for tensor in qkvg_w]
            packed["qkvg_b_b"] = [tensor.to(bf) for tensor in qkvg_b]
            packed["out_w_b"] = [
                cast(AttentionPairBias, blk).out_proj.weight.to(bf) for blk in self.attn_blocks
            ]
            packed["swish_w_b"] = [
                cast(ConditionedTransitionBlock, blk).lin_swish.weight.to(bf)
                for blk in self.transition_blocks
            ]
            packed["lin_out_w_b"] = [
                cast(ConditionedTransitionBlock, blk).lin_out.weight.to(bf)
                for blk in self.transition_blocks
            ]
        if inference_cache is not None:
            inference_cache.setdefault("dit_packed", {})[cache_key] = packed
        return packed

    def _forward_fast(
        self,
        a: Tensor,
        s: Tensor,
        z: Tensor,
        attention_mask: Tensor | None,
        block_caches: dict[int, dict[str, Tensor]] | None,
        inference_cache: dict[str, Any] | None,
    ) -> Tensor:
        """Run all DiT blocks through packed GEMMs and fused FP32 Triton kernels."""

        # a: (bs, l, d); s: (b or bs, l, d); z: (b, l, l, d_pair)
        bsz, seq_len, width = a.shape
        first = cast(AttentionPairBias, self.attn_blocks[0])
        eps = first.adaln.eps
        use_bf16 = _bf16_dit_gemm_enabled()
        packed = self._packed_weights(inference_cache, use_bf16=use_bf16)

        s_rows = s.reshape(-1, width)  # (b_cond * l, d)
        cs = F.linear(
            F.layer_norm(s_rows, (width,), None, None, eps), packed["cs_w"], packed["cs_b"]
        )  # (b_cond * l, 4 * n_blocks * d)
        og = F.linear(s_rows, packed["og_w"], packed["og_b"])  # (b_cond * l, 2 * n_blocks * d)

        act_dtype = torch.bfloat16 if use_bf16 else None
        x = a.reshape(bsz * seq_len, width).contiguous().clone()  # (bs * l, d)
        x_in = _dit_adaln(x, cs[:, :width], cs[:, width : 2 * width], seq_len, eps, out_dtype=act_dtype)  # (bs * l, d)
        n_blocks = len(self.attn_blocks)
        for block_idx, (attn_m, trans_m) in enumerate(
            zip(self.attn_blocks, self.transition_blocks, strict=True)
        ):
            attn = cast(AttentionPairBias, attn_m)
            trans = cast(ConditionedTransitionBlock, trans_m)
            c0 = 4 * width * block_idx
            g0 = 2 * width * block_idx
            step_cache = (
                None if block_caches is None else block_caches.setdefault(block_idx, {})
            )
            if use_bf16:
                qkvg = F.linear(x_in, packed["qkvg_w_b"][block_idx], packed["qkvg_b_b"][block_idx])  # (bs * l, 4 * d)
            else:
                qkvg = F.linear(x_in, packed["qkvg_w"][block_idx], packed["qkvg_b"][block_idx])  # (bs * l, 4 * d)
            q, k, v, g = qkvg.view(bsz, seq_len, 4 * width).split(width, dim=-1)  # each (bs, l, d)
            shared_bias = attn._shared_pair_bias(
                z, attention_mask, step_cache, use_bf16=use_bf16
            )  # (b, h, l, l)
            ctx = _attention_shared_bias(q, k, v, shared_bias, attn.num_heads)  # (bs, l, d)
            gated = (torch.sigmoid(g) * ctx).reshape(-1, width)  # (bs * l, d)
            attn_out = (
                F.linear(gated, packed["out_w_b"][block_idx])
                if use_bf16
                else F.linear(gated, attn.out_proj.weight)
            )  # (bs * l, d)
            x, x_in_next = _dit_gate_residual_adaln(
                x,
                attn_out.contiguous(),
                og[:, g0 : g0 + width],
                seq_len,
                eps,
                cs[:, c0 + 2 * width : c0 + 3 * width],
                cs[:, c0 + 3 * width : c0 + 4 * width],
                out_dtype=act_dtype,
            )  # (bs * l, d), (bs * l, d)
            assert x_in_next is not None

            if use_bf16:
                hidden = _dit_swiglu(F.linear(x_in_next, packed["swish_w_b"][block_idx]).contiguous())  # (bs * l, d_hidden)
                trans_out = F.linear(hidden, packed["lin_out_w_b"][block_idx])  # (bs * l, d)
            else:
                hidden = _dit_swiglu(F.linear(x_in_next, trans.lin_swish.weight).contiguous())  # (bs * l, d_hidden)
                trans_out = F.linear(hidden, trans.lin_out.weight)  # (bs * l, d)
            next_c = c0 + 4 * width
            is_last = block_idx + 1 == n_blocks
            x, x_in_opt = _dit_gate_residual_adaln(
                x,
                trans_out.contiguous(),
                og[:, g0 + width : g0 + 2 * width],
                seq_len,
                eps,
                None if is_last else cs[:, next_c : next_c + width],
                None if is_last else cs[:, next_c + width : next_c + 2 * width],
                out_dtype=act_dtype,
            )  # (bs * l, d), (bs * l, d) or None
            if x_in_opt is not None:
                x_in = x_in_opt  # (bs * l, d)
        return x.view(bsz, seq_len, width)  # (bs, l, d)

    def forward(
        self,
        a: Tensor,
        s: Tensor | None,
        z: Tensor,
        beta: Tensor | float = 0.0,
        attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
        inference_cache: dict[str, Any] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run the token blocks.

        ``inference_cache`` must span only calls that share ``z``, as one
        ``sample`` call does; each block then keeps its pair bias across steps.
        """
        # a: (bs, l, d_model); s: (b or bs, l, d_cond) or None; z follows AttentionPairBias contract.
        block_caches: dict[int, dict[str, Tensor]] | None = None
        if inference_cache is not None:
            block_caches = inference_cache.setdefault("token_pair_bias", {})

        if (
            s is not None
            and not return_intermediates
            and self.fast_step_active(a)
            and cast(AttentionPairBias, self.attn_blocks[0])._can_use_fused_pair_bias(
                z, a.shape[1], beta
            )
        ):
            try:
                return (
                    self._forward_fast(a, s, z, attention_mask, block_caches, inference_cache),
                    [],
                )  # (bs, l, d_model), empty list
            except _DiffusionKernelUnavailable:
                pass

        if s is not None and s.shape[0] != a.shape[0]:
            s = s.repeat_interleave(a.shape[0] // s.shape[0], dim=0)  # (bs, l, d_cond)

        intermediates: list[Tensor] = []
        x = a  # (bs, l, d_model)
        for block_index, (attn, transition) in enumerate(
            zip(self.attn_blocks, self.transition_blocks, strict=True)
        ):
            step_cache = None if block_caches is None else block_caches.setdefault(block_index, {})
            x = x + attn(
                x,
                s,
                z,
                beta,
                attention_mask=attention_mask,
                num_diffusion_samples=num_diffusion_samples,
                step_cache=step_cache,
            )  # (bs, l, d_model)
            x = x + transition(x, s)  # (bs, l, d_model)
            if return_intermediates:
                intermediates.append(x)
        return x, intermediates  # x: (bs, l, d_model); list of same-shaped intermediate tensors


# ===========================================================================
# DiffusionConditioning
# ===========================================================================


class DiffusionConditioning(nn.Module):
    """Conditions pair and single representations on noise timestep."""

    def __init__(
        self,
        c_z: int = 256,
        c_s: int = 768,
        c_s_inputs: int = 451,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        transition_multiplier: int = 2,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.c_z = c_z
        self.c_s = c_s
        self.c_s_inputs = c_s_inputs

        self.z_input_norm = nn.LayerNorm(2 * c_z, eps=layer_norm_eps)
        self.z_proj = nn.Linear(2 * c_z, c_z, bias=False)
        self.z_transitions = nn.ModuleList(
            [TransitionLayer(c_z, n=transition_multiplier, eps=layer_norm_eps) for _ in range(2)]
        )

        self.s_input_norm = nn.LayerNorm(c_s_inputs, eps=layer_norm_eps)
        self.s_proj = nn.Linear(c_s_inputs, c_s, bias=False)
        self.fourier = FourierEmbedding(fourier_dim)
        self.noise_norm = nn.LayerNorm(fourier_dim, eps=layer_norm_eps)
        self.noise_proj = nn.Linear(fourier_dim, c_s, bias=False)
        self.s_transitions = nn.ModuleList(
            [TransitionLayer(c_s, n=transition_multiplier, eps=layer_norm_eps) for _ in range(2)]
        )
        self._memory_mode: str | None = None

    def set_memory_mode(self, mode: str | None) -> None:
        validate_memory_mode(mode)
        self._memory_mode = mode

    def _z_band(self, z_trunk: Tensor, z_rel: Tensor) -> Tensor:
        # z_trunk, z_rel: (b, r_band, l, c_z)
        z_cat = torch.cat([z_trunk.to(dtype=torch.float32), z_rel.to(dtype=torch.float32)], dim=-1)  # (b, r_band, l, 2 * c_z)
        z_proj = self.z_proj(self.z_input_norm(z_cat))  # (b, r_band, l, c_z)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=z_proj.is_cuda):
            for block in self.z_transitions:
                z_proj = z_proj + block(z_proj)  # (b, r_band, l, c_z)
        return z_proj  # (b, r_band, l, c_z)

    def _z_conditioning(self, z_trunk: Tensor, relative_position_encoding: Tensor) -> Tensor:
        # z_trunk, relative_position_encoding: (b, l, l, c_z)
        if self._memory_mode != MEMORY_MODE_BIG:
            return self._z_band(z_trunk, relative_position_encoding)  # (b, l, l, c_z)
        out = torch.empty(
            (*z_trunk.shape[:-1], self.c_z), dtype=torch.float32, device=z_trunk.device
        )  # (b, l, l, c_z)
        for lo, hi in row_bands(z_trunk.shape[1]):
            out[:, lo:hi] = self._z_band(
                z_trunk[:, lo:hi], relative_position_encoding[:, lo:hi]
            )  # (b, r_band, l, c_z)
        return out  # (b, l, l, c_z)

    def forward(
        self,
        t_hat: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        sigma_data: float | None = None,
        num_diffusion_samples: int = 1,
        inference_cache: dict[str, Tensor] | None = None,
        share_s_across_samples: bool = False,
    ) -> tuple[Tensor, Tensor]:
        # z_trunk/relative_position_encoding: (b, l, l, c_z); s_inputs: (b or bs, l, c_s_inputs); bs = b * samples.
        sigma = self.sigma_data if sigma_data is None else float(sigma_data)
        base_batch = z_trunk.shape[0]
        target_batch = base_batch if share_s_across_samples else base_batch * num_diffusion_samples

        # z conditioning (cached across diffusion steps: independent of t_hat)
        if inference_cache is not None and "z" in inference_cache:
            z = inference_cache["z"]  # (b, l, l, c_z)
        else:
            z = self._z_conditioning(z_trunk, relative_position_encoding)  # (b, l, l, c_z)
            if inference_cache is not None:
                inference_cache["z"] = z  # (b, l, l, c_z)

        # s conditioning
        s_inputs_eff = s_inputs  # (b or bs, l, c_s_inputs)
        if s_inputs_eff.shape[0] != target_batch:
            if s_inputs_eff.shape[0] < target_batch:
                s_inputs_eff = s_inputs_eff.repeat_interleave(
                    target_batch // s_inputs_eff.shape[0], 0
                )  # (target_batch, l, c_s_inputs)
            else:
                s_inputs_eff = s_inputs_eff[:: s_inputs_eff.shape[0] // target_batch]  # (target_batch, l, c_s_inputs)

        s = self.s_proj(self.s_input_norm(s_inputs_eff.to(dtype=torch.float32)))  # (target_batch, l, c_s)

        # Noise embedding
        t = torch.as_tensor(t_hat, dtype=torch.float32, device=s.device).reshape(-1)  # (t_hat.numel(),)
        if t.numel() == 1:
            t = t.expand(target_batch)  # (target_batch,)
        elif t.shape[0] < target_batch:
            t = t.repeat_interleave(target_batch // t.shape[0], 0)  # (target_batch,)
        elif t.shape[0] > target_batch:
            t = t[:: t.shape[0] // target_batch]  # (target_batch,)
        t_noise = 0.25 * torch.log((t / sigma).clamp(min=1e-20))  # (target_batch,)
        n = self.fourier(t_noise)  # (target_batch, fourier_dim)
        n = self.noise_proj(self.noise_norm(n))  # (target_batch, c_s)
        s = s + n.unsqueeze(1)  # (target_batch, l, c_s)

        for block in self.s_transitions:
            s = s + block(s)  # (target_batch, l, c_s)

        return s, z  # s: (target_batch, l, c_s); z: (b, l, l, c_z)


# ===========================================================================
# DiffusionModule
# ===========================================================================


class DiffusionModule(nn.Module):
    """Diffusion denoising module for structure prediction."""

    def __init__(
        self,
        c_atom: int = 128,
        c_token: int = 768,
        c_z: int = 256,
        c_s_inputs: int = 451,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        atom_num_blocks: int = 3,
        atom_num_heads: int = 4,
        token_num_blocks: int = 12,
        token_num_heads: int = 16,
        transition_multiplier: int = 2,
        swa_window_size: int = 128,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)

        self.conditioning = DiffusionConditioning(
            c_z=c_z,
            c_s=c_token,  # conditioning s output is c_token
            c_s_inputs=c_s_inputs,
            sigma_data=sigma_data,
            fourier_dim=fourier_dim,
            transition_multiplier=transition_multiplier,
        )

        # Atom encoder (structure_prediction=True, with coords_linear)
        self.atom_encoder = ESMFold2AtomEncoder(
            d_atom=c_atom,
            d_token=c_token,
            n_blocks=atom_num_blocks,
            n_heads=atom_num_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=2,
            structure_prediction=True,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        # Atom decoder
        self.atom_decoder = ESMFold2AtomDecoder(
            d_atom=c_atom,
            d_token=c_token,
            n_blocks=atom_num_blocks,
            n_heads=atom_num_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=2,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        self.s_to_token = nn.Linear(c_token, c_token, bias=False)
        nn.init.zeros_(self.s_to_token.weight)  # (c_token, c_token)

        # Token transformer (DiffusionTransformer with pair bias)
        self.token_transformer = DiffusionTransformer(
            d_model=c_token,
            d_pair=c_z,
            num_heads=token_num_heads,
            num_blocks=token_num_blocks,
            d_cond=c_token,
            transition_multiplier=transition_multiplier,
            use_conditioning=True,
        )

        self.s_step_norm = nn.LayerNorm(c_token)
        self.token_norm = nn.LayerNorm(c_token)

    def set_kernel_backend(self, backend: str | None) -> None:
        self.atom_encoder.set_kernel_backend(backend)
        self.atom_decoder.set_kernel_backend(backend)
        self.token_transformer.set_kernel_backend(backend)

    def set_memory_mode(self, mode: str | None) -> None:
        self.conditioning.set_memory_mode(mode)

    def forward(
        self,
        x_noisy: Tensor,
        t_hat: Tensor,
        ref_pos: Tensor,
        ref_charge: Tensor,
        ref_mask: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        tok_idx: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        sym_id: Tensor,
        sigma_data: float | None = None,
        token_attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_token_repr: bool = False,
        return_atom_repr: bool = False,
        inference_cache: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor | None]:
        # x_noisy: (bs, a, 3); ref/ID tensors retain base batch b; bs = b * samples; l tokens.
        bsz = x_noisy.shape[0]
        sigma = self.sigma_data if sigma_data is None else float(sigma_data)
        t = torch.as_tensor(t_hat, dtype=torch.float32, device=x_noisy.device).reshape(-1)  # (t_hat.numel(),)
        if t.numel() == 1:
            t = t.expand(bsz)  # (bs,)

        # Within one diffusion step, every sample of an input shares one noise
        # level t when t is uniform per input; share conditioning across samples
        # on the fast DiT path to avoid repeating s GEMMs per sample.
        base_batch = z_trunk.shape[0]
        uniform_t_per_input = num_diffusion_samples == 1 or bool(
            (t.view(base_batch, num_diffusion_samples) == t.view(base_batch, num_diffusion_samples)[:, :1]).all().item()
        )
        share_s = (
            num_diffusion_samples > 1
            and uniform_t_per_input
            and self.token_transformer.fast_step_active(x_noisy)
        )

        # Step 1: conditioning (pair z is cached across diffusion steps)
        s, z = self.conditioning(
            t_hat=t,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=relative_position_encoding,
            sigma_data=sigma,
            num_diffusion_samples=num_diffusion_samples,
            inference_cache=inference_cache,
            share_s_across_samples=share_s,
        )  # (b or bs, l, c_token), (b, l, l, c_z)

        # Step 2: normalize noisy coords
        denom = torch.sqrt(t * t + sigma * sigma)  # (bs,)
        r_noisy = x_noisy / denom[:, None, None]  # (bs, a, 3)

        # Step 3: atom encoder
        a, q_skip, c_skip, p_skip, enc_intermediates = self.atom_encoder(
            ref_pos=ref_pos,
            atom_attention_mask=ref_mask,
            ref_space_uid=ref_space_uid,
            ref_charge=ref_charge,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_to_token=tok_idx,
            r_l=r_noisy,
            s_i=s_trunk,
            num_diffusion_samples=num_diffusion_samples,
            return_intermediates=return_atom_repr,
            inference_cache=inference_cache,
        )  # a: (bs, l, c_token); q/c: (bs, a, c_atom); metadata and atom intermediate list

        # Step 4: add conditioned s
        s_step = self.s_to_token(self.s_step_norm(s))  # (b or bs, l, c_token)
        if s_step.shape[0] != a.shape[0]:
            s_step = s_step.repeat_interleave(num_diffusion_samples, dim=0)  # (bs, l, c_token)
        a = a + s_step  # (bs, l, c_token)

        # Step 5: token transformer
        a, _ = self.token_transformer(
            a,
            s,
            z,
            beta=0.0,
            attention_mask=token_attention_mask,
            num_diffusion_samples=num_diffusion_samples,
            inference_cache=inference_cache,
        )  # a: (bs, l, c_token); unused intermediate list

        # Step 6: token norm
        a = self.token_norm(a)  # (bs, l, c_token)

        # Step 7: atom decoder
        r_update, dec_intermediates = self.atom_decoder(
            a_i=a,
            q_l=q_skip,
            c_l=c_skip,
            p_lm=p_skip,
            atom_to_token=tok_idx,
            atom_attention_mask=ref_mask,
            num_diffusion_samples=num_diffusion_samples,
            return_intermediates=return_atom_repr,
            inference_cache=inference_cache,
        )  # r_update: (bs, a, 3); atom intermediate list

        # Step 8: compute denoised output
        sigma2 = sigma * sigma
        t2 = t * t  # (bs,)
        out = (sigma2 / (sigma2 + t2))[:, None, None] * x_noisy  # (bs, a, 3)
        out = out + ((sigma * t) / torch.sqrt(sigma2 + t2))[:, None, None] * r_update  # (bs, a, 3)

        # Collect atom intermediates from encoder + decoder
        atom_intermediates: Tensor | None = None  # (bs, a, n_atom_blocks, c_atom) or None
        if return_atom_repr:
            all_ints = enc_intermediates + dec_intermediates
            if all_ints:
                atom_intermediates = torch.stack(all_ints, dim=2)  # (bs, a, n_atom_blocks, c_atom) or None

        return {
            "x_denoised": out,
            "token_repr": a if return_token_repr else None,
            "atom_intermediates": atom_intermediates,
        }  # mapping: x_denoised (bs, a, 3); token_repr (bs, l, c_token) or None; atom intermediates as above


# ===========================================================================
# DiffusionStructureHead
# ===========================================================================


class DiffusionStructureHead(nn.Module):
    """Wrapper around DiffusionModule with diffusion sampling."""

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__()
        dm = config.structure_head.diffusion_module
        swa_cfg = config.inputs.atom_encoder
        sh = config.structure_head

        self.diffusion_module = DiffusionModule(
            c_atom=dm.c_atom,
            c_token=dm.c_token,
            c_z=dm.c_z,
            c_s_inputs=dm.c_s_inputs,
            sigma_data=dm.sigma_data,
            fourier_dim=dm.fourier_dim,
            atom_num_blocks=dm.atom_num_blocks,
            atom_num_heads=dm.atom_num_heads,
            token_num_blocks=dm.token_num_blocks,
            token_num_heads=dm.token_num_heads,
            transition_multiplier=dm.transition_multiplier,
            swa_window_size=swa_cfg.swa_window_size,
            spatial_rope_base_frequency=swa_cfg.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=swa_cfg.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=swa_cfg.n_uid_rope_pairs,
            uid_rope_base_frequency=swa_cfg.uid_rope_base_frequency,
        )

        # Sampling hyperparameters
        self.sigma_data = dm.sigma_data
        self.gamma_0 = sh.gamma_0
        self.gamma_min = sh.gamma_min
        self.noise_scale = sh.noise_scale
        self.step_scale = sh.step_scale
        self.inference_s_max = sh.inference_s_max
        self.inference_s_min = sh.inference_s_min
        self.inference_p = sh.inference_p
        self.inference_num_steps = sh.inference_num_steps

    def set_kernel_backend(self, backend: str | None) -> None:
        self.diffusion_module.set_kernel_backend(backend)

    def set_memory_mode(self, mode: str | None) -> None:
        self.diffusion_module.set_memory_mode(mode)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def inference_noise_schedule(
        self, num_steps: int | None = None, device: torch.device | None = None
    ) -> Tensor:
        """Karras power-law noise schedule."""
        steps = self.inference_num_steps if num_steps is None else int(num_steps)
        if steps == 1:
            return torch.tensor(
                [self.inference_s_max * self.sigma_data, 0.0],
                device=device,
                dtype=torch.float32,
            )  # (steps + 1,)
        p = float(self.inference_p)
        inv_p = 1.0 / p
        k = torch.arange(steps, device=device, dtype=torch.float32)  # (steps,)
        base = self.inference_s_max**inv_p + (k / (steps - 1)) * (
            self.inference_s_min**inv_p - self.inference_s_max**inv_p
        )  # (steps,)
        schedule = self.sigma_data * base.pow(p)  # (steps,)
        return F.pad(schedule, (0, 1), value=0.0)  # (steps + 1,)

    @staticmethod
    def _random_rotations(n: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        q = torch.randn((n, 4), dtype=dtype, device=device)  # (n, 4)
        scale = torch.sqrt((q * q).sum(dim=1))  # (n,)
        signs = torch.where(q[:, 0] < 0, -scale, scale)  # (n,)
        q = q / signs[:, None]  # (n, 4)
        r, i, j, k = torch.unbind(q, dim=-1)  # each (n,)
        two_s = 2.0 / (q * q).sum(dim=-1)  # (n,)
        return torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
                two_s * (i * j + k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1 - two_s * (i * i + j * j),
            ),
            dim=-1,
        ).reshape(n, 3, 3)  # (n, 3, 3)

    def _center_random_augmentation(
        self, x: Tensor, atom_mask: Tensor, second_coords: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Algorithm 19: center + random rotation + translation."""
        # x/second_coords: (b, a, 3); atom_mask: (b, a).
        bsz = x.shape[0]
        mask = atom_mask.unsqueeze(-1)  # M has shape (b, a, 1).
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (b, 1, 1)
        mean = (x * mask).sum(dim=1, keepdim=True) / denom  # (b, 1, 3)
        x = x - mean  # (b, a, 3)
        if second_coords is not None:
            second_coords = second_coords - mean  # (b, a, 3)

        r = self._random_rotations(bsz, x.dtype, x.device)  # (b, 3, 3)
        x = torch.einsum("bmd,bds->bms", x, r)  # (b, a, 3)
        if second_coords is not None:
            second_coords = torch.einsum("bmd,bds->bms", second_coords, r)  # (b, a, 3)

        t = torch.randn_like(x[:, 0:1, :])  # (b, 1, 3)
        x = x + t  # (b, a, 3)
        if second_coords is not None:
            second_coords = second_coords + t  # (b, a, 3)
        return x, second_coords  # each (b, a, 3), or second_coords None

    @staticmethod
    def _weighted_rigid_align(x: Tensor, x_gt: Tensor, w: Tensor, mask: Tensor) -> Tensor:
        """Kabsch alignment: align x to x_gt with weights w."""
        # x/x_gt: (b, n, 3); w/mask: (b, n).
        w = (mask * w).unsqueeze(-1)  # W has shape (b, n, 1).
        denom = w.sum(dim=-2, keepdim=True).clamp(min=1e-8)  # (b, 1, 1)
        mu = (x * w).sum(dim=-2, keepdim=True) / denom  # (b, 1, 3)
        mu_gt = (x_gt * w).sum(dim=-2, keepdim=True) / denom  # (b, 1, 3)
        x_c = x - mu  # (b, n, 3)
        xgt_c = x_gt - mu_gt  # (b, n, 3)
        covariance = torch.einsum("bni,bnj->bij", w * xgt_c, x_c)  # (b, 3, 3)
        covariance_f32 = covariance.float()  # (b, 3, 3)
        u, _, vh = torch.linalg.svd(
            covariance_f32, driver="gesvd" if covariance_f32.is_cuda else None
        )  # (b, 3, 3), (b, 3), (b, 3, 3)
        det = torch.linalg.det(u @ vh)  # (b,)
        ones = torch.ones_like(det)  # (b,)
        rotation = (u @ torch.diag_embed(torch.stack([ones, ones, det], dim=-1)) @ vh).to(
            covariance.dtype
        )  # (b, 3, 3)
        return x_c @ rotation.transpose(-1, -2) + mu_gt  # (b, n, 3)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def sample(
        self,
        z_trunk: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        relative_position_encoding: Tensor,
        ref_pos: Tensor,
        ref_charge: Tensor,
        ref_mask: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        tok_idx: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        sym_id: Tensor,
        token_attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        num_sampling_steps: int | None = None,
        max_inference_sigma: float | None = DEFAULT_MAX_INFERENCE_SIGMA,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        return_atom_repr: bool = False,
        use_inference_cache: bool = True,
        denoising_early_exit_rmsd: float | None = None,
        verbose: bool = False,
    ) -> dict[str, Tensor | None]:
        """Diffusion sampling (Algorithm 18).

        ``num_sampling_steps`` is the number of denoising steps actually run.
        When ``max_inference_sigma`` is set, the Karras schedule built with
        ``num_sampling_steps`` entries would lose its high-sigma tail to the cap,
        so we inflate the underlying schedule length here to land back at the
        requested step count post-truncation.
        """
        # z_trunk: (b, l, l, c_z); s_inputs: (b, l, c_s_inputs); atom features: b by a; bs = b * samples.
        n_atoms = tok_idx.shape[1]
        device = s_inputs.device
        target_batch = s_inputs.shape[0] * num_diffusion_samples

        inference_cache: dict[str, Tensor] | None = {} if use_inference_cache else None

        steps = self.inference_num_steps if num_sampling_steps is None else int(num_sampling_steps)

        schedule = self.inference_noise_schedule(steps, device)  # (steps + 1,)
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]  # (n_below_cap,)
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))  # (n_below_cap + 1,)

        lam = self.noise_scale if noise_scale is None else float(noise_scale)
        eta = self.step_scale if step_scale is None else float(step_scale)

        x = schedule[0] * torch.randn(target_batch, n_atoms, 3, device=device, dtype=torch.float32)  # (bs, a, 3)
        atom_mask = ref_mask.repeat_interleave(num_diffusion_samples, 0).float()  # (bs, a)

        gammas = torch.where(
            schedule > self.gamma_min,
            torch.full_like(schedule, self.gamma_0),
            torch.zeros_like(schedule),
        )  # schedule.shape

        x_denoised_prev: Tensor | None = None  # (bs, a, 3) or None
        token_repr: Tensor | None = None  # (bs, l, c_token) or None
        diff_atom_intermediates: Tensor | None = None  # (bs, a, n_blocks, c_atom) or None

        step_pairs = list(zip(schedule[:-1], schedule[1:], gammas[1:], strict=True))
        num_steps = len(step_pairs)

        step_iterator = step_pairs
        if verbose:
            step_iterator = tqdm(
                step_pairs,
                total=num_steps if denoising_early_exit_rmsd is None else None,
                desc="ESMFold2 diffusion",
                unit="step",
            )

        for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(step_iterator):
            x, x_denoised_prev = self._center_random_augmentation(
                x, atom_mask, second_coords=x_denoised_prev
            )  # each (bs, a, 3), second may be None

            sigma_tm_val = float(sigma_tm.item())
            t_hat_val = sigma_tm_val * (1.0 + float(gamma.item()))
            eps_std = lam * max(t_hat_val**2 - sigma_tm_val**2, 0.0) ** 0.5
            x_noisy = x + eps_std * torch.randn_like(x)  # (bs, a, 3)

            is_last_step = step_idx == num_steps - 1
            request_atom_repr = return_atom_repr and (
                is_last_step or denoising_early_exit_rmsd is not None
            )

            dm_out = self.diffusion_module(
                x_noisy=x_noisy,
                t_hat=torch.full((target_batch,), t_hat_val, device=device, dtype=torch.float32),
                ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_mask=ref_mask,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                ref_space_uid=ref_space_uid,
                tok_idx=tok_idx,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                relative_position_encoding=relative_position_encoding,
                asym_id=asym_id,
                residue_index=residue_index,
                entity_id=entity_id,
                token_index=token_index,
                sym_id=sym_id,
                token_attention_mask=token_attention_mask,
                num_diffusion_samples=num_diffusion_samples,
                return_token_repr=True,
                return_atom_repr=request_atom_repr,
                inference_cache=inference_cache,
            )  # tensor mapping follows the called head's shape contract

            x_denoised = dm_out["x_denoised"]  # (bs, a, 3)
            token_repr = dm_out["token_repr"]  # (bs, l, c_token) or None
            if request_atom_repr:
                diff_atom_intermediates = dm_out.get("atom_intermediates")  # (bs, a, n_blocks, c_atom) or None

            # Reverse diffusion alignment (Kabsch)
            with torch.autocast(device_type="cuda", enabled=False):
                x_noisy = self._weighted_rigid_align(
                    x_noisy.float(), x_denoised.float(), atom_mask, atom_mask
                )  # (bs, a, 3)
            x_noisy = x_noisy.to(dtype=x_denoised.dtype)  # (bs, a, 3)

            # ODE/SDE step
            sigma_t_val = float(sigma_t.item())
            denoised_over_sigma = (x_noisy - x_denoised) / t_hat_val  # (bs, a, 3)
            x = x_noisy + eta * (sigma_t_val - t_hat_val) * denoised_over_sigma  # (bs, a, 3)

            # Denoising early-exit: stop when consecutive predictions converge
            if (
                denoising_early_exit_rmsd is not None
                and x_denoised_prev is not None
                and step_idx >= 1
            ):
                with torch.autocast(device_type="cuda", enabled=False):
                    aligned = self._weighted_rigid_align(
                        x_denoised_prev.float(),
                        x_denoised.float(),
                        atom_mask,
                        atom_mask,
                    )  # (bs, a, 3)
                diff = (x_denoised.float() - aligned) * atom_mask.unsqueeze(-1)  # (bs, a, 3)
                per_sample_rmsd = (
                    diff.pow(2).sum(dim=(-1, -2)) / atom_mask.sum(dim=-1).clamp(min=1)
                ).sqrt()  # (bs,)
                if per_sample_rmsd.max().item() < denoising_early_exit_rmsd:
                    x = x_denoised  # (bs, a, 3)
                    x_denoised_prev = x_denoised  # (bs, a, 3) or None
                    break

            x_denoised_prev = x_denoised  # (bs, a, 3) or None

        result: dict[str, Tensor | None] = {
            "sample_atom_coords": x,
            "diff_token_repr": token_repr,
        }
        if return_atom_repr:
            result["diff_atom_intermediates"] = diff_atom_intermediates
        return result  # coordinate/token/optional atom-intermediate mapping with the shapes above
