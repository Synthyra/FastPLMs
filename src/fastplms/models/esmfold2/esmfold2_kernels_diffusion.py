"""Self-contained Triton inference kernels for ESMFold2 SWA atom and token DiT blocks.

Implements inference-only FP32-accumulated Triton kernels (with optional
``ESMFOLD2_BF16_DIT_GEMM=1`` BF16 GEMM operand mode) for:
- SWA atom transformer blocks: ``rms_adaln``, ``gated_residual_rms_adaln``,
  ``swiglu_ffn``, ``segment_mean_atom_to_token``, and fused sliding-window
  attention (``swa_attention``) with inline QK-RMSNorm, 3D RoPE, and sigmoid
  output gating in ``O(a * w)`` memory and time.
- Token DiT blocks: ``dit_adaln``, ``dit_gate_residual_adaln``, ``dit_swiglu``,
  and sample-broadcasting ``attention_shared_bias``.

Triton is detected lazily via ``importlib.util.find_spec`` so importing this
module has zero CUDA or compiler side effects.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from functools import lru_cache
from importlib.util import find_spec
from typing import Any
from torch import Tensor


TRITON_KERNELS_AVAILABLE: bool = find_spec("triton") is not None

# F.rms_norm(x, (d,)) with eps=None uses torch.finfo(torch.float32).eps.
RMS_NORM_EPS_FP32: float = 1.1920928955078125e-07

_ELEM_BLOCK_M = 16
_ELEM_NUM_WARPS = 8
_ELEM_NUM_STAGES = 2
_FFN_BLOCK_M = 64
_FFN_NUM_WARPS = 8
_FFN_NUM_STAGES = 2
_SEG_BLOCK_A = 32
_SEG_NUM_WARPS = 8
_SEG_DIV_BLOCK_R = 32
_SEG_DIV_NUM_WARPS = 4
_SWA_BLOCK_M = 64
_SWA_BLOCK_K = 64
_SWA_NUM_WARPS = 4


class DiffusionKernelUnavailable(RuntimeError):
    """Raised when inputs or host runtime cannot run fused atom/DiT kernels."""


def bf16_dit_gemm_enabled() -> bool:
    """Return whether ``ESMFOLD2_BF16_DIT_GEMM=1`` opts into BF16 DiT/atom GEMMs."""

    return os.environ.get("ESMFOLD2_BF16_DIT_GEMM") == "1"


def _next_power_of_two(value: int) -> int:
    power = 1
    while power < value:
        power <<= 1
    return power


def _grad_tracked(tensor: Tensor) -> bool:
    # tensor: (...)
    return bool(tensor.requires_grad and torch.is_grad_enabled())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiffusionKernelUnavailable(message)


def _check_fp32_cuda_3d(name: str, tensor: Tensor) -> None:
    # tensor: (b, a, d)
    _require(TRITON_KERNELS_AVAILABLE, "Triton is not installed.")
    _require(tensor.is_cuda, f"{name}: expected CUDA tensor, got {tensor.device}.")
    _require(tensor.dtype is torch.float32, f"{name}: expected float32, got {tensor.dtype}.")
    _require(tensor.ndim == 3, f"{name}: expected 3D tensor, got {tuple(tensor.shape)}.")
    _require(tensor.is_contiguous(), f"{name}: expected contiguous tensor.")
    _require(not _grad_tracked(tensor), f"{name}: inference-only while grad is enabled.")


def _check_mod_3d(name: str, tensor: Tensor, batch_size: int, n_atoms: int, width: int) -> tuple[int, int]:
    # tensor: (b, 1 or a, d); returns (stride_batch, stride_atom) with stride_atom=0 on broadcast
    _require(tensor.is_cuda, f"{name}: expected CUDA tensor, got {tensor.device}.")
    _require(tensor.dtype is torch.float32, f"{name}: expected float32, got {tensor.dtype}.")
    _require(tensor.ndim == 3, f"{name}: expected 3D modulation, got {tuple(tensor.shape)}.")
    _require(
        tensor.shape[0] == batch_size
        and tensor.shape[1] in (1, n_atoms)
        and tensor.shape[2] == width,
        f"{name}: expected ({batch_size}, 1|{n_atoms}, {width}), got {tuple(tensor.shape)}.",
    )
    _require(tensor.stride(2) == 1, f"{name}: last dimension must be stride-1.")
    _require(not _grad_tracked(tensor), f"{name}: inference-only while grad is enabled.")
    stride_atom = 0 if tensor.shape[1] == 1 else tensor.stride(1)
    return tensor.stride(0), stride_atom


def _check_dit_stream(name: str, tensor: Tensor, *, allow_bf16: bool = False) -> None:
    # tensor: (rows, d)
    _require(TRITON_KERNELS_AVAILABLE, "Triton is not installed.")
    _require(tensor.is_cuda, f"{name}: expected CUDA tensor, got {tensor.device}.")
    allowed = (torch.float32, torch.bfloat16) if allow_bf16 else (torch.float32,)
    _require(tensor.dtype in allowed, f"{name}: unsupported dtype {tensor.dtype}.")
    _require(tensor.ndim == 2, f"{name}: expected 2D tensor, got {tuple(tensor.shape)}.")
    _require(tensor.is_contiguous(), f"{name}: expected contiguous tensor.")
    _require(not _grad_tracked(tensor), f"{name}: inference-only while grad is enabled.")


def _check_dit_cond(name: str, tensor: Tensor, cond_rows: int, width: int) -> None:
    # tensor: (cond_rows, d)
    _require(tensor.is_cuda, f"{name}: expected CUDA tensor, got {tensor.device}.")
    _require(tensor.dtype is torch.float32, f"{name}: expected float32, got {tensor.dtype}.")
    _require(
        tensor.ndim == 2 and tensor.shape == (cond_rows, width),
        f"{name}: expected ({cond_rows}, {width}), got {tuple(tensor.shape)}.",
    )
    _require(tensor.stride(1) == 1, f"{name}: last dimension must be stride-1.")
    _require(not _grad_tracked(tensor), f"{name}: inference-only while grad is enabled.")


def _dit_samples(stream_rows: int, cond_rows: int) -> int:
    _require(
        cond_rows > 0 and stream_rows % cond_rows == 0,
        f"{stream_rows} stream rows are not a multiple of {cond_rows} conditioning rows.",
    )
    return stream_rows // cond_rows


@lru_cache(maxsize=1)
def _diffusion_triton_kernels() -> dict[str, Any]:
    """Compile-on-demand Triton kernels for SWA atom blocks and token DiT."""

    import triton
    import triton.language as tl

    # Triton 3.8 parses parameter annotations as MLIR types, so @triton.jit
    # signatures keep only tl.constexpr annotations.
    @triton.jit  # type: ignore[untyped-decorator]
    def _rms_adaln_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        total_rows,
        n_atoms,
        s_sb,
        s_sa,
        h_sb,
        h_sa,
        width: tl.constexpr,
        block_d: tl.constexpr,
        block_m: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * block_m + tl.arange(0, block_m).to(tl.int64)
        offs_d = tl.arange(0, block_d).to(tl.int64)
        mask_m = offs_m < total_rows
        mask_d = offs_d < width
        mask = mask_m[:, None] & mask_d[None, :]

        x_vals = tl.load(x_ptr + offs_m[:, None] * width + offs_d[None, :], mask=mask, other=0.0)
        batch_idx = offs_m // n_atoms
        atom_idx = offs_m % n_atoms
        scale = tl.load(
            scale_ptr + batch_idx[:, None] * s_sb + atom_idx[:, None] * s_sa + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        shift = tl.load(
            shift_ptr + batch_idx[:, None] * h_sb + atom_idx[:, None] * h_sa + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        mean_sq = tl.sum(x_vals * x_vals, axis=1) / width
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        out_vals = (x_vals * rstd[:, None]) * (1.0 + scale) + shift
        tl.store(
            y_ptr + offs_m[:, None] * width + offs_d[None, :],
            out_vals.to(y_ptr.type.element_ty),
            mask=mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _gated_residual_rms_adaln_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        y_ptr,
        gate_ptr,
        scale_ptr,
        shift_ptr,
        xnew_ptr,
        ynorm_ptr,
        total_rows,
        n_atoms,
        g_sb,
        g_sa,
        s_sb,
        s_sa,
        h_sb,
        h_sa,
        width: tl.constexpr,
        block_d: tl.constexpr,
        block_m: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * block_m + tl.arange(0, block_m).to(tl.int64)
        offs_d = tl.arange(0, block_d).to(tl.int64)
        mask = (offs_m < total_rows)[:, None] & (offs_d < width)[None, :]

        linear_off = offs_m[:, None] * width + offs_d[None, :]
        x_vals = tl.load(x_ptr + linear_off, mask=mask, other=0.0)
        y_vals = tl.load(y_ptr + linear_off, mask=mask, other=0.0)
        batch_idx = offs_m // n_atoms
        atom_idx = offs_m % n_atoms
        gate = tl.load(
            gate_ptr + batch_idx[:, None] * g_sb + atom_idx[:, None] * g_sa + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        scale = tl.load(
            scale_ptr + batch_idx[:, None] * s_sb + atom_idx[:, None] * s_sa + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        shift = tl.load(
            shift_ptr + batch_idx[:, None] * h_sb + atom_idx[:, None] * h_sa + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        x_new = x_vals + gate * y_vals
        tl.store(xnew_ptr + linear_off, x_new, mask=mask)

        mean_sq = tl.sum(x_new * x_new, axis=1) / width
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y_norm = (x_new * rstd[:, None]) * (1.0 + scale) + shift
        tl.store(ynorm_ptr + linear_off, y_norm.to(ynorm_ptr.type.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _swiglu_act_kernel(  # type: ignore[no-untyped-def]
        lin_ptr,
        out_ptr,
        total_rows,
        hidden: tl.constexpr,
        block_h: tl.constexpr,
        block_m: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * block_m + tl.arange(0, block_m).to(tl.int64)
        offs_h = tl.arange(0, block_h).to(tl.int64)
        mask = (offs_m < total_rows)[:, None] & (offs_h < hidden)[None, :]

        base = lin_ptr + offs_m[:, None] * (2 * hidden)
        a_vals = tl.load(base + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
        b_vals = tl.load(base + hidden + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
        out_vals = (a_vals * tl.sigmoid(a_vals)) * b_vals
        tl.store(
            out_ptr + offs_m[:, None] * hidden + offs_h[None, :],
            out_vals.to(out_ptr.type.element_ty),
            mask=mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _segment_accum_kernel(  # type: ignore[no-untyped-def]
        feat_ptr,
        tok_ptr,
        mask_ptr,
        sum_ptr,
        cnt_ptr,
        n_atoms,
        n_tokens,
        has_mask: tl.constexpr,
        width: tl.constexpr,
        block_d: tl.constexpr,
        block_a: tl.constexpr,
    ):
        batch_idx = tl.program_id(1).to(tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        offs_a = pid * block_a + tl.arange(0, block_a).to(tl.int64)
        in_range = offs_a < n_atoms

        tok = tl.load(tok_ptr + batch_idx * n_atoms + offs_a, mask=in_range, other=0).to(tl.int64)
        valid = in_range & (tok >= 0) & (tok < n_tokens)
        if has_mask:
            atom_mask = tl.load(mask_ptr + batch_idx * n_atoms + offs_a, mask=in_range, other=0)
            valid = valid & (atom_mask != 0)
        tok = tl.where(valid, tok, 0)

        offs_d = tl.arange(0, block_d).to(tl.int64)
        mask_2d = valid[:, None] & (offs_d < width)[None, :]
        feats = tl.load(
            feat_ptr + (batch_idx * n_atoms + offs_a)[:, None] * width + offs_d[None, :],
            mask=mask_2d,
            other=0.0,
        )
        tl.atomic_add(
            sum_ptr + (batch_idx * n_tokens + tok)[:, None] * width + offs_d[None, :],
            feats,
            mask=mask_2d,
        )
        tl.atomic_add(
            cnt_ptr + batch_idx * n_tokens + tok,
            tl.full((block_a,), 1.0, tl.float32),
            mask=valid,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _segment_divide_kernel(  # type: ignore[no-untyped-def]
        sum_ptr,
        cnt_ptr,
        total_rows,
        width: tl.constexpr,
        block_d: tl.constexpr,
        block_r: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * block_r + tl.arange(0, block_r).to(tl.int64)
        offs_d = tl.arange(0, block_d).to(tl.int64)
        mask = (offs_r < total_rows)[:, None] & (offs_d < width)[None, :]

        cnt = tl.load(cnt_ptr + offs_r, mask=offs_r < total_rows, other=0.0)
        denom = tl.where(cnt > 0.0, cnt, 1.0)
        ptrs = sum_ptr + offs_r[:, None] * width + offs_d[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0)
        tl.store(ptrs, vals / denom[:, None], mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _rms_rope_halves(a1, a2, cs, sn, head_dim: tl.constexpr, eps: tl.constexpr):  # type: ignore[no-untyped-def]
        rstd = 1.0 / tl.sqrt(
            (tl.sum(a1 * a1, axis=1) + tl.sum(a2 * a2, axis=1)) / head_dim + eps
        )
        a1_norm = a1 * rstd[:, None]
        a2_norm = a2 * rstd[:, None]
        return (
            (a1_norm * cs - a2_norm * sn).to(tl.bfloat16),
            (a2_norm * cs + a1_norm * sn).to(tl.bfloat16),
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _swa_attention_kernel(  # type: ignore[no-untyped-def]
        qkvg_ptr,
        cos_ptr,
        sin_ptr,
        seqlen_ptr,
        out_ptr,
        n_atoms,
        n_tiles,
        scale,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        half_window: tl.constexpr,
        block_m: tl.constexpr,
        block_k: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0)
        head_idx = tl.program_id(1)
        batch_idx = pid // n_tiles
        tile_start = (pid % n_tiles) * block_m

        model_dim: tl.constexpr = num_heads * head_dim
        half_dim: tl.constexpr = head_dim // 2
        prow = tile_start + tl.arange(0, block_m)
        in_row = prow < n_atoms
        rows = (batch_idx * n_atoms + prow).to(tl.int64)
        n_valid = tl.load(seqlen_ptr + batch_idx)
        c_offs = tl.arange(0, half_dim)
        d_offs = tl.arange(0, head_dim)

        q_base = qkvg_ptr + rows[:, None] * (4 * model_dim) + head_idx * head_dim
        cs_q = tl.load(
            cos_ptr + rows[:, None] * half_dim + c_offs[None, :],
            mask=in_row[:, None],
            other=0.0,
        ).to(tl.float32)
        sn_q = tl.load(
            sin_ptr + rows[:, None] * half_dim + c_offs[None, :],
            mask=in_row[:, None],
            other=0.0,
        ).to(tl.float32)
        q1, q2 = _rms_rope_halves(
            tl.load(q_base + c_offs[None, :], mask=in_row[:, None], other=0.0).to(tl.float32),
            tl.load(q_base + half_dim + c_offs[None, :], mask=in_row[:, None], other=0.0).to(
                tl.float32
            ),
            cs_q,
            sn_q,
            head_dim,
            eps,
        )

        m_i = tl.full((block_m,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((block_m,), dtype=tl.float32)
        acc = tl.zeros((block_m, head_dim), dtype=tl.float32)
        valid_limit = tl.minimum(n_valid, n_atoms)
        hi = tl.minimum(tile_start + block_m + half_window, valid_limit)
        for j0 in range(tl.maximum(tile_start - half_window, 0), hi, block_k):
            kpos = j0 + tl.arange(0, block_k)
            k_in = kpos < hi
            krows = (batch_idx * n_atoms + kpos).to(tl.int64)
            k_base = qkvg_ptr + krows[:, None] * (4 * model_dim) + model_dim + head_idx * head_dim
            cs_k = tl.load(
                cos_ptr + krows[:, None] * half_dim + c_offs[None, :],
                mask=k_in[:, None],
                other=0.0,
            ).to(tl.float32)
            sn_k = tl.load(
                sin_ptr + krows[:, None] * half_dim + c_offs[None, :],
                mask=k_in[:, None],
                other=0.0,
            ).to(tl.float32)
            k1, k2 = _rms_rope_halves(
                tl.load(k_base + c_offs[None, :], mask=k_in[:, None], other=0.0).to(tl.float32),
                tl.load(k_base + half_dim + c_offs[None, :], mask=k_in[:, None], other=0.0).to(
                    tl.float32
                ),
                cs_k,
                sn_k,
                head_dim,
                eps,
            )
            v_tile = tl.load(k_base + model_dim + d_offs[None, :], mask=k_in[:, None], other=0.0).to(
                tl.bfloat16
            )
            scores = (tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))) * scale
            diff = kpos[None, :] - prow[:, None]
            allowed = k_in[None, :] & (diff <= half_window) & (diff >= -half_window)
            scores = tl.where(allowed, scores, -1e30)
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.exp(m_i - m_new)
            probs = tl.where(allowed, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=1)
            acc = acc * alpha[:, None] + tl.dot(probs.to(tl.bfloat16), v_tile)
            m_i = m_new

        gate = tl.load(
            q_base + 3 * model_dim + d_offs[None, :], mask=in_row[:, None], other=0.0
        ).to(tl.float32)
        attended = acc / tl.maximum(l_i, 1e-30)[:, None] * tl.sigmoid(gate)
        attended = tl.where((prow < valid_limit)[:, None], attended, 0.0)
        tl.store(
            out_ptr + rows[:, None] * model_dim + head_idx * head_dim + d_offs[None, :],
            attended.to(out_ptr.type.element_ty),
            mask=in_row[:, None],
        )

    @triton.jit
    def _cond_row(row, seq_len, samples):  # type: ignore[no-untyped-def]
        return (row // (samples * seq_len)) * seq_len + row % seq_len

    @triton.jit  # type: ignore[untyped-decorator]
    def _dit_adaln_row(x_vals, cs_ptr, ch_ptr, crow, stride_c, offs, d_mask, width: tl.constexpr, eps):  # type: ignore[no-untyped-def]
        mean = tl.sum(x_vals, axis=0) / width
        centered = tl.where(d_mask, x_vals - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / width
        x_hat = centered * (1.0 / tl.sqrt(var + eps))
        cs = tl.load(cs_ptr + crow * stride_c + offs, mask=d_mask, other=0.0)
        ch = tl.load(ch_ptr + crow * stride_c + offs, mask=d_mask, other=0.0)
        return tl.sigmoid(cs) * x_hat + ch

    @triton.jit  # type: ignore[untyped-decorator]
    def _dit_adaln_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        cs_ptr,
        ch_ptr,
        out_ptr,
        seq_len,
        samples,
        stride_c,
        eps,
        width: tl.constexpr,
        block_d: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        crow = _cond_row(row, seq_len, samples)
        offs = tl.arange(0, block_d)
        d_mask = offs < width
        x_vals = tl.load(x_ptr + row * width + offs, mask=d_mask, other=0.0)
        y_vals = _dit_adaln_row(x_vals, cs_ptr, ch_ptr, crow, stride_c, offs, d_mask, width, eps)
        tl.store(out_ptr + row * width + offs, y_vals.to(out_ptr.type.element_ty), mask=d_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _dit_gate_residual_adaln_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        y_ptr,
        og_ptr,
        cs_ptr,
        ch_ptr,
        x_out_ptr,
        a_out_ptr,
        seq_len,
        samples,
        stride_og,
        stride_c,
        eps,
        width: tl.constexpr,
        block_d: tl.constexpr,
        has_adaln: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        crow = _cond_row(row, seq_len, samples)
        offs = tl.arange(0, block_d)
        d_mask = offs < width
        x_vals = tl.load(x_ptr + row * width + offs, mask=d_mask, other=0.0)
        y_vals = tl.load(y_ptr + row * width + offs, mask=d_mask, other=0.0).to(tl.float32)
        og_vals = tl.load(og_ptr + crow * stride_og + offs, mask=d_mask, other=0.0)
        x_next = x_vals + tl.sigmoid(og_vals) * y_vals
        tl.store(x_out_ptr + row * width + offs, x_next, mask=d_mask)
        if has_adaln:
            a_next = _dit_adaln_row(
                x_next, cs_ptr, ch_ptr, crow, stride_c, offs, d_mask, width, eps
            )
            tl.store(
                a_out_ptr + row * width + offs,
                a_next.to(a_out_ptr.type.element_ty),
                mask=d_mask,
            )

    @triton.jit  # type: ignore[untyped-decorator]
    def _dit_swiglu_kernel(ab_ptr, out_ptr, hidden: tl.constexpr, block_h: tl.constexpr):  # type: ignore[no-untyped-def]
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, block_h)
        h_mask = offs < hidden
        a_vals = tl.load(ab_ptr + row * 2 * hidden + offs, mask=h_mask, other=0.0).to(tl.float32)
        b_vals = tl.load(
            ab_ptr + row * 2 * hidden + hidden + offs, mask=h_mask, other=0.0
        ).to(tl.float32)
        y_vals = (a_vals * tl.sigmoid(a_vals)) * b_vals
        tl.store(out_ptr + row * hidden + offs, y_vals.to(out_ptr.type.element_ty), mask=h_mask)

    return {
        "cdiv": triton.cdiv,
        "rms_adaln": _rms_adaln_kernel,
        "gated_residual_rms_adaln": _gated_residual_rms_adaln_kernel,
        "swiglu_act": _swiglu_act_kernel,
        "segment_accum": _segment_accum_kernel,
        "segment_divide": _segment_divide_kernel,
        "swa_attention": _swa_attention_kernel,
        "dit_adaln": _dit_adaln_kernel,
        "dit_gate_residual_adaln": _dit_gate_residual_adaln_kernel,
        "dit_swiglu": _dit_swiglu_kernel,
    }


def rms_adaln(
    atoms: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Compute ``F.rms_norm(atoms) * (1 + scale) + shift`` in one FP32 Triton kernel."""

    # atoms: (b, a, d); scale, shift: (b, 1 or a, d)
    _check_fp32_cuda_3d("atoms", atoms)
    batch_size, n_atoms, width = atoms.shape
    s_sb, s_sa = _check_mod_3d("scale", scale, batch_size, n_atoms, width)
    h_sb, h_sa = _check_mod_3d("shift", shift, batch_size, n_atoms, width)
    target_dtype = atoms.dtype if out_dtype is None else out_dtype
    _require(
        target_dtype in (torch.float32, torch.bfloat16),
        f"rms_adaln: unsupported out_dtype {target_dtype}.",
    )

    out = torch.empty((batch_size, n_atoms, width), device=atoms.device, dtype=target_dtype)  # (b, a, d)
    total_rows = batch_size * n_atoms
    kernels = _diffusion_triton_kernels()
    grid = (kernels["cdiv"](total_rows, _ELEM_BLOCK_M),)
    kernels["rms_adaln"][grid](
        atoms,
        scale,
        shift,
        out,
        total_rows,
        n_atoms,
        s_sb,
        s_sa,
        h_sb,
        h_sa,
        width=width,
        block_d=_next_power_of_two(width),
        block_m=_ELEM_BLOCK_M,
        eps=RMS_NORM_EPS_FP32,
        num_warps=_ELEM_NUM_WARPS,
        num_stages=_ELEM_NUM_STAGES,
    )
    return out  # (b, a, d)


def gated_residual_rms_adaln(
    atoms: Tensor,
    gate: Tensor,
    sublayer_out: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute ``x_new = atoms + gate * sublayer_out`` and ``rms_adaln(x_new, scale, shift)``."""

    # atoms, sublayer_out: (b, a, d); gate, scale, shift: (b, 1 or a, d)
    _check_fp32_cuda_3d("atoms", atoms)
    _check_fp32_cuda_3d("sublayer_out", sublayer_out)
    _require(
        sublayer_out.shape == atoms.shape,
        f"sublayer_out shape {tuple(sublayer_out.shape)} != atoms {tuple(atoms.shape)}.",
    )
    batch_size, n_atoms, width = atoms.shape
    g_sb, g_sa = _check_mod_3d("gate", gate, batch_size, n_atoms, width)
    s_sb, s_sa = _check_mod_3d("scale", scale, batch_size, n_atoms, width)
    h_sb, h_sa = _check_mod_3d("shift", shift, batch_size, n_atoms, width)
    target_dtype = atoms.dtype if out_dtype is None else out_dtype
    _require(
        target_dtype in (torch.float32, torch.bfloat16),
        f"gated_residual_rms_adaln: unsupported out_dtype {target_dtype}.",
    )

    x_new = torch.empty_like(atoms)  # (b, a, d)
    y_norm = torch.empty((batch_size, n_atoms, width), device=atoms.device, dtype=target_dtype)  # (b, a, d)
    total_rows = batch_size * n_atoms
    kernels = _diffusion_triton_kernels()
    grid = (kernels["cdiv"](total_rows, _ELEM_BLOCK_M),)
    kernels["gated_residual_rms_adaln"][grid](
        atoms,
        sublayer_out,
        gate,
        scale,
        shift,
        x_new,
        y_norm,
        total_rows,
        n_atoms,
        g_sb,
        g_sa,
        s_sb,
        s_sa,
        h_sb,
        h_sa,
        width=width,
        block_d=_next_power_of_two(width),
        block_m=_ELEM_BLOCK_M,
        eps=RMS_NORM_EPS_FP32,
        num_warps=_ELEM_NUM_WARPS,
        num_stages=_ELEM_NUM_STAGES,
    )
    return x_new, y_norm  # each (b, a, d)


def swiglu_ffn(atoms: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor:
    """Fused SwiGLU activation between cuBLAS up/down projections for atom blocks."""

    # atoms: (b, a, d_model); w_up: (2 * d_hidden, d_model); w_down: (d_model, d_hidden)
    _require(TRITON_KERNELS_AVAILABLE, "Triton is not installed.")
    _require(atoms.is_cuda, f"atoms: expected CUDA tensor, got {atoms.device}.")
    _require(
        atoms.dtype in (torch.float32, torch.bfloat16),
        f"atoms: expected float32 or bfloat16, got {atoms.dtype}.",
    )
    _require(atoms.ndim == 3 and atoms.is_contiguous(), "atoms must be contiguous 3D.")
    _require(not _grad_tracked(atoms), "swiglu_ffn is inference-only while grad is enabled.")
    _require(
        w_up.dtype == atoms.dtype and w_down.dtype == atoms.dtype,
        "swiglu_ffn weights must match activation dtype.",
    )

    batch_size, n_atoms, _ = atoms.shape
    hidden = w_down.shape[1]
    _require(
        w_up.shape[0] == 2 * hidden,
        f"w_up rows {w_up.shape[0]} != 2 * hidden ({2 * hidden}).",
    )

    up_proj = F.linear(atoms, w_up).contiguous()  # (b, a, 2 * d_hidden)
    total_rows = batch_size * n_atoms
    act = torch.empty((total_rows, hidden), device=atoms.device, dtype=atoms.dtype)  # (b * a, d_hidden)
    kernels = _diffusion_triton_kernels()
    grid = (kernels["cdiv"](total_rows, _FFN_BLOCK_M),)
    kernels["swiglu_act"][grid](
        up_proj,
        act,
        total_rows,
        hidden=hidden,
        block_h=_next_power_of_two(hidden),
        block_m=_FFN_BLOCK_M,
        num_warps=_FFN_NUM_WARPS,
        num_stages=_FFN_NUM_STAGES,
    )
    return F.linear(act.view(batch_size, n_atoms, hidden), w_down)  # (b, a, d_model)


def segment_mean_atom_to_token(
    atom_features: Tensor,
    atom_to_token_idx: Tensor,
    n_tokens: int,
    atom_mask: Tensor | None = None,
) -> Tensor:
    """Segmented atom-to-token mean replacing expanded-index ``scatter_reduce_``."""

    # atom_features: (b, a, d); atom_to_token_idx: (b, a); atom_mask: (b, a) or None
    _require(
        not torch.are_deterministic_algorithms_enabled(),
        "segment_mean_atom_to_token uses non-deterministic FP32 atomic_add.",
    )
    _check_fp32_cuda_3d("atom_features", atom_features)
    batch_size, n_atoms, width = atom_features.shape
    _require(
        atom_to_token_idx.is_cuda
        and atom_to_token_idx.dtype in (torch.int32, torch.int64)
        and atom_to_token_idx.is_contiguous()
        and atom_to_token_idx.shape == (batch_size, n_atoms),
        f"atom_to_token_idx must be contiguous CUDA int32/int64 ({batch_size}, {n_atoms}).",
    )
    if atom_mask is not None:
        _require(
            atom_mask.is_cuda
            and atom_mask.is_contiguous()
            and atom_mask.shape == (batch_size, n_atoms),
            f"atom_mask must be contiguous CUDA ({batch_size}, {n_atoms}).",
        )

    token_sum = torch.zeros(
        (batch_size, n_tokens, width), device=atom_features.device, dtype=torch.float32
    )  # (b, l, d)
    token_count = torch.zeros(
        (batch_size, n_tokens), device=atom_features.device, dtype=torch.float32
    )  # (b, l)
    kernels = _diffusion_triton_kernels()
    block_d = _next_power_of_two(width)

    kernels["segment_accum"][(kernels["cdiv"](n_atoms, _SEG_BLOCK_A), batch_size)](
        atom_features,
        atom_to_token_idx,
        atom_mask if atom_mask is not None else atom_to_token_idx,
        token_sum,
        token_count,
        n_atoms,
        n_tokens,
        has_mask=atom_mask is not None,
        width=width,
        block_d=block_d,
        block_a=_SEG_BLOCK_A,
        num_warps=_SEG_NUM_WARPS,
    )
    total_token_rows = batch_size * n_tokens
    kernels["segment_divide"][(kernels["cdiv"](total_token_rows, _SEG_DIV_BLOCK_R),)](
        token_sum,
        token_count,
        total_token_rows,
        width=width,
        block_d=block_d,
        block_r=_SEG_DIV_BLOCK_R,
        num_warps=_SEG_DIV_NUM_WARPS,
    )
    return token_sum  # (b, l, d)


def swa_attention(
    qkvg: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen: Tensor,
    n_heads: int,
    half_window: int,
    scale: float,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Fused QK-RMSNorm + 3D RoPE + O(a * w) sliding-window attention + sigmoid gate."""

    # qkvg: (b, a, 4 * d); cos, sin: (b, a, head_dim / 2); seqlen: (b,) int32
    _require(TRITON_KERNELS_AVAILABLE, "Triton is not installed.")
    for name, tensor in (("qkvg", qkvg), ("cos", cos), ("sin", sin)):
        _require(
            tensor.is_cuda
            and tensor.dtype in (torch.float32, torch.bfloat16)
            and tensor.is_contiguous()
            and not _grad_tracked(tensor),
            f"{name}: expected contiguous CUDA fp32/bf16 inference tensor.",
        )
    _require(qkvg.ndim == 3, f"qkvg must be 3D (b, a, 4 * d), got {tuple(qkvg.shape)}.")
    batch_size, n_atoms, four_d = qkvg.shape
    _require(four_d % (4 * n_heads) == 0, f"qkvg width {four_d} is not divisible by 4 * {n_heads}.")
    head_dim = four_d // (4 * n_heads)
    _require(
        head_dim >= 32 and (head_dim & (head_dim - 1)) == 0,
        f"head_dim {head_dim} must be a power of 2 >= 32.",
    )
    _require(
        cos.shape == (batch_size, n_atoms, head_dim // 2) and sin.shape == cos.shape,
        f"cos/sin expected {(batch_size, n_atoms, head_dim // 2)}, got {tuple(cos.shape)}.",
    )
    _require(
        seqlen.is_cuda and seqlen.dtype is torch.int32 and seqlen.shape == (batch_size,),
        f"seqlen expected CUDA int32 ({batch_size},).",
    )
    _require(out_dtype in (torch.float32, torch.bfloat16), f"Unsupported out_dtype {out_dtype}.")

    out = torch.empty((batch_size, n_atoms, four_d // 4), dtype=out_dtype, device=qkvg.device)  # (b, a, d)
    kernels = _diffusion_triton_kernels()
    n_tiles = kernels["cdiv"](n_atoms, _SWA_BLOCK_M)
    kernels["swa_attention"][(batch_size * n_tiles, n_heads)](
        qkvg,
        cos,
        sin,
        seqlen,
        out,
        n_atoms,
        n_tiles,
        scale,
        num_heads=n_heads,
        head_dim=head_dim,
        half_window=half_window,
        block_m=_SWA_BLOCK_M,
        block_k=_SWA_BLOCK_K,
        eps=RMS_NORM_EPS_FP32,
        num_warps=_SWA_NUM_WARPS,
    )
    return out  # (b, a, d)


def dit_adaln(
    stream: Tensor,
    cond_gate: Tensor,
    cond_shift: Tensor,
    seq_len: int,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Compute ``sigmoid(cond_gate) * LayerNorm(stream) + cond_shift`` across shared samples."""

    # stream: (bs * l, d); cond_gate, cond_shift: (b_cond * l, d)
    _check_dit_stream("stream", stream)
    stream_rows, width = stream.shape
    cond_rows = cond_gate.shape[0]
    _check_dit_cond("cond_gate", cond_gate, cond_rows, width)
    _check_dit_cond("cond_shift", cond_shift, cond_rows, width)
    _require(
        cond_gate.stride(0) == cond_shift.stride(0),
        "cond_gate and cond_shift must share row stride.",
    )
    samples = _dit_samples(stream_rows, cond_rows)
    target_dtype = stream.dtype if out_dtype is None else out_dtype
    _require(
        target_dtype in (torch.float32, torch.bfloat16),
        f"dit_adaln: unsupported out_dtype {target_dtype}.",
    )

    out = torch.empty((stream_rows, width), device=stream.device, dtype=target_dtype)  # (bs * l, d)
    kernels = _diffusion_triton_kernels()
    num_warps = 4 if width <= 1024 else 8
    kernels["dit_adaln"][(stream_rows,)](
        stream,
        cond_gate,
        cond_shift,
        out,
        seq_len,
        samples,
        cond_gate.stride(0),
        eps,
        width=width,
        block_d=_next_power_of_two(width),
        num_warps=num_warps,
    )
    return out  # (bs * l, d)


def dit_gate_residual_adaln(
    stream: Tensor,
    sublayer_out: Tensor,
    out_gate: Tensor,
    seq_len: int,
    eps: float,
    next_cond_gate: Tensor | None = None,
    next_cond_shift: Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Update ``stream += sigmoid(out_gate) * sublayer_out`` and optionally run next adaLN."""

    # stream: (bs * l, d) fp32; sublayer_out: (bs * l, d) fp32/bf16
    # out_gate: (b_cond * l, d) fp32; next_cond_gate: (b_cond * l, d) or None; next_cond_shift: (b_cond * l, d) or None
    _check_dit_stream("stream", stream)
    _check_dit_stream("sublayer_out", sublayer_out, allow_bf16=True)
    _require(
        sublayer_out.shape == stream.shape,
        f"sublayer_out shape {tuple(sublayer_out.shape)} != stream {tuple(stream.shape)}.",
    )
    stream_rows, width = stream.shape
    cond_rows = out_gate.shape[0]
    _check_dit_cond("out_gate", out_gate, cond_rows, width)
    samples = _dit_samples(stream_rows, cond_rows)

    has_adaln = next_cond_gate is not None or next_cond_shift is not None
    if has_adaln:
        _require(
            next_cond_gate is not None and next_cond_shift is not None,
            "next_cond_gate and next_cond_shift must both be provided or both be None.",
        )
        assert next_cond_gate is not None and next_cond_shift is not None
        _check_dit_cond("next_cond_gate", next_cond_gate, cond_rows, width)
        _check_dit_cond("next_cond_shift", next_cond_shift, cond_rows, width)
        _require(
            next_cond_gate.stride(0) == next_cond_shift.stride(0),
            "next_cond_gate and next_cond_shift must share row stride.",
        )
        stride_c = next_cond_gate.stride(0)
        target_dtype = stream.dtype if out_dtype is None else out_dtype
        _require(
            target_dtype in (torch.float32, torch.bfloat16),
            f"dit_gate_residual_adaln: unsupported out_dtype {target_dtype}.",
        )
        a_out: Tensor | None = torch.empty(
            (stream_rows, width), device=stream.device, dtype=target_dtype
        )  # (bs * l, d)
    else:
        stride_c = 0
        a_out = None

    kernels = _diffusion_triton_kernels()
    num_warps = 4 if width <= 1024 else 8
    kernels["dit_gate_residual_adaln"][(stream_rows,)](
        stream,
        sublayer_out,
        out_gate,
        next_cond_gate if next_cond_gate is not None else out_gate,
        next_cond_shift if next_cond_shift is not None else out_gate,
        stream,
        a_out if a_out is not None else stream,
        seq_len,
        samples,
        out_gate.stride(0),
        stride_c,
        eps,
        width=width,
        block_d=_next_power_of_two(width),
        has_adaln=has_adaln,
        num_warps=num_warps,
    )
    return stream, a_out  # (bs * l, d), (bs * l, d) or None


def dit_swiglu(packed_ab: Tensor) -> Tensor:
    """Compute ``silu(a) * b`` over packed ``(rows, 2 * hidden)`` activations."""

    # packed_ab: (rows, 2 * hidden) fp32 or bf16
    _check_dit_stream("packed_ab", packed_ab, allow_bf16=True)
    num_rows, two_hidden = packed_ab.shape
    _require(two_hidden % 2 == 0, f"packed_ab width {two_hidden} must be even.")
    hidden = two_hidden // 2

    out = torch.empty((num_rows, hidden), device=packed_ab.device, dtype=packed_ab.dtype)  # (rows, hidden)
    kernels = _diffusion_triton_kernels()
    num_warps = 4 if hidden <= 1024 else 8
    kernels["dit_swiglu"][(num_rows,)](
        packed_ab,
        out,
        hidden=hidden,
        block_h=_next_power_of_two(hidden),
        num_warps=num_warps,
    )
    return out  # (rows, hidden)


def attention_shared_bias(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor,
    num_heads: int,
) -> Tensor:
    """Run SDPA while stride-0 broadcasting per-input ``(b, h, l, l)`` bias across samples."""

    # query, key, value: (b * s, l, d); bias: (b, h, l, l)
    bsz, seq_len, width = query.shape
    bias_batch = bias.shape[0]
    _require(
        bias_batch > 0 and bsz % bias_batch == 0,
        f"query batch {bsz} is not divisible by bias batch {bias_batch}.",
    )
    samples = bsz // bias_batch

    def _split_heads(proj: Tensor) -> Tensor:
        # proj: (s, l, d)
        return proj.unflatten(-1, (num_heads, -1)).transpose(1, 2)  # (s, h, l, d / h)

    chunks: list[Tensor] = []
    for batch_idx in range(bias_batch):
        row_slice = slice(batch_idx * samples, (batch_idx + 1) * samples)
        expanded_bias = bias[batch_idx : batch_idx + 1].expand(samples, -1, -1, -1)  # (s, h, l, l)
        chunks.append(
            F.scaled_dot_product_attention(
                _split_heads(query[row_slice]),
                _split_heads(key[row_slice]),
                _split_heads(value[row_slice]),
                attn_mask=expanded_bias,
            )
        )
    attended = chunks[0] if bias_batch == 1 else torch.cat(chunks, dim=0)  # (bs, h, l, d / h)
    return attended.transpose(1, 2).reshape(bsz, seq_len, width)  # (bs, l, d)
