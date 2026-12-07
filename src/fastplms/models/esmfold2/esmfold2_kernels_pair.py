"""Self-contained Triton inference kernels for the ESMFold2 pair stack.

Implements fused CUDA forward kernels for:
- LayerNorm with optional layout transpose (``bijd->bijd`` and ``dbij->bijd``).
- Sigmoid-gated dual GEMM with row-shared mask and transposed output.
- Triangle multiplicative update with output residual fused into the final GEMM.
- LayerNorm + Linear(d, 2 * d_inner) + SwiGLU(silu(x1) * x2).
- Pair-bias projection (``LayerNorm(z) @ w_proj_z.T + mask``) for attention.

Triton is detected lazily via ``importlib.util.find_spec`` so importing this
module never initializes CUDA or compiles kernels. Optional ``opt_core`` Hopper
accelerators are used only when installed on ``sm_90`` devices and fall back
silently to the self-contained Triton path otherwise.
"""

from __future__ import annotations

import importlib
import torch

from contextlib import suppress
from functools import lru_cache
from importlib.util import find_spec
from typing import Any
from torch import Tensor


TRITON_KERNELS_AVAILABLE: bool = find_spec("triton") is not None
OPT_CORE_AVAILABLE: bool = find_spec("opt_core") is not None

_LAYOUT_BND_BND = 0
_LAYOUT_DBN_BND = 1
_LN_TILE_M = 64
_LN_NUM_WARPS = 8
_LN_NUM_STAGES = 2


class PairKernelUnavailable(RuntimeError):
    """Raised when inputs or host runtime cannot execute a fused pair kernel."""


def _next_power_of_two(value: int) -> int:
    power = 1
    while power < value:
        power <<= 1
    return power


def _is_hopper_cuda(tensor: Tensor) -> bool:
    # tensor: (...)
    return bool(tensor.is_cuda and torch.cuda.get_device_capability(tensor.device) == (9, 0))


def _require_cuda_inference(name: str, tensor: Tensor) -> None:
    # tensor: (...)
    if not TRITON_KERNELS_AVAILABLE:
        raise PairKernelUnavailable("Triton is not installed.")
    if not tensor.is_cuda:
        raise PairKernelUnavailable(f"{name} must be on CUDA, got {tensor.device}.")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise PairKernelUnavailable(f"{name} requires grad; fused pair kernels are inference-only.")


@lru_cache(maxsize=1)
def _load_opt_core_pair_ops() -> tuple[Any | None, Any | None]:
    """Lazily import optional Hopper ``opt_core`` accelerators when installed."""

    if not OPT_CORE_AVAILABLE:
        return None, None
    trimul_mod = None
    transition_fn = None
    try:
        trimul_mod = importlib.import_module("opt_core.kernels.trimul.native")
    except ImportError:
        trimul_mod = None
    try:
        trans_mod = importlib.import_module("opt_core.kernels.transition.esm")
        transition_fn = getattr(trans_mod, "ef2_t16_transition", None)
    except ImportError:
        transition_fn = None
    return trimul_mod, transition_fn


@lru_cache(maxsize=1)
def _pair_triton_kernels() -> dict[str, Any]:
    """Compile-on-demand Triton pair-stack kernels (imported only on first CUDA use)."""

    import triton
    import triton.language as tl

    # Triton 3.8 parses parameter annotations as MLIR types, so @triton.jit
    # signatures keep only tl.constexpr annotations.
    @triton.jit  # type: ignore[untyped-decorator]
    def _ln_transpose_fwd_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        num_rows,
        width: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
        layout: tl.constexpr,
        tile_m: tl.constexpr,
    ):
        pid = tl.program_id(axis=0).to(tl.int64)
        rows_i64 = tl.cast(num_rows, tl.int64)
        offs_m = pid * tile_m + tl.arange(0, tile_m).to(tl.int64)
        offs_d = tl.arange(0, block_d).to(tl.int64)
        mask_m = offs_m < rows_i64
        mask_d = offs_d < width
        mask_2d = mask_m[:, None] & mask_d[None, :]

        if layout == 0:
            x_ptrs = x_ptr + offs_m[:, None] * width + offs_d[None, :]
        else:
            x_ptrs = x_ptr + offs_d[None, :] * rows_i64 + offs_m[:, None]
        x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

        mean = tl.sum(x_vals, axis=1) / width
        centered = tl.where(mask_d[None, :], x_vals - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / width
        rstd = 1.0 / tl.sqrt(var + eps)
        x_hat = centered * rstd[:, None]

        weight = tl.load(w_ptr + offs_d, mask=mask_d, other=1.0).to(tl.float32)
        bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y_vals = x_hat * weight[None, :] + bias[None, :]

        out_ptrs = out_ptr + offs_m[:, None] * width + offs_d[None, :]
        tl.store(out_ptrs, y_vals.to(out_ptr.type.element_ty), mask=mask_2d)

    @triton.jit  # type: ignore[untyped-decorator]
    def _gated_dual_gemm_fwd_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_gate_ptr,
        w_proj_ptr,
        mask_ptr,
        out_ptr,
        num_rows,
        out_width,
        in_width,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
        group_m: tl.constexpr,
        has_mask: tl.constexpr,
        transpose_out: tl.constexpr,
    ):
        pid_m_raw = tl.program_id(axis=0)
        pid_n_raw = tl.program_id(axis=1)
        num_pid_m = tl.cdiv(num_rows, tile_m)
        num_pid_n = tl.cdiv(out_width, tile_n)
        pid = pid_n_raw * num_pid_m + pid_m_raw
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        pid_m = tl.cast(first_pid_m + ((pid % num_pid_in_group) % group_size_m), tl.int64)
        pid_n = tl.cast((pid % num_pid_in_group) // group_size_m, tl.int64)

        m_i64 = tl.cast(num_rows, tl.int64)
        n_i64 = tl.cast(out_width, tl.int64)
        k_i64 = tl.cast(in_width, tl.int64)

        offs_m = pid_m * tile_m + tl.arange(0, tile_m).to(tl.int64)
        offs_n = pid_n * tile_n + tl.arange(0, tile_n).to(tl.int64)
        offs_k = tl.arange(0, tile_k).to(tl.int64)
        mask_m = offs_m < m_i64
        mask_n = offs_n < n_i64

        gate_acc = tl.zeros((tile_m, tile_n), dtype=tl.float32)
        val_acc = tl.zeros((tile_m, tile_n), dtype=tl.float32)

        for k_step in range(0, tl.cdiv(in_width, tile_k)):
            k_start = tl.cast(k_step * tile_k, tl.int64)
            k_offs = k_start + offs_k
            mask_k = k_offs < k_i64

            x_tile = tl.load(
                x_ptr + offs_m[:, None] * k_i64 + k_offs[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(w_gate_ptr.type.element_ty)
            w_gate_tile = tl.load(
                w_gate_ptr + offs_n[None, :] * k_i64 + k_offs[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            w_proj_tile = tl.load(
                w_proj_ptr + offs_n[None, :] * k_i64 + k_offs[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            gate_acc = tl.dot(x_tile, w_gate_tile, gate_acc)
            val_acc = tl.dot(x_tile, w_proj_tile, val_acc)

        delta = tl.sigmoid(gate_acc) * val_acc
        if has_mask:
            row_mask = tl.load(mask_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            delta = delta * row_mask[:, None]

        if transpose_out:
            out_ptrs = out_ptr + offs_n[:, None] * m_i64 + offs_m[None, :]
            out_mask = mask_n[:, None] & mask_m[None, :]
            tl.store(out_ptrs, tl.trans(delta).to(out_ptr.type.element_ty), mask=out_mask)
        else:
            out_ptrs = out_ptr + offs_m[:, None] * n_i64 + offs_n[None, :]
            out_mask = mask_m[:, None] & mask_n[None, :]
            tl.store(out_ptrs, delta.to(out_ptr.type.element_ty), mask=out_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _gated_gemm_residual_fwd_kernel(  # type: ignore[no-untyped-def]
        x_gate_ptr,
        x_val_ptr,
        w_gate_ptr,
        w_proj_ptr,
        residual_ptr,
        drop_mask_ptr,
        out_ptr,
        num_rows,
        out_width,
        in_width,
        stride_b,
        num_cols,
        tile_m: tl.constexpr,
        tile_n: tl.constexpr,
        tile_k: tl.constexpr,
        group_m: tl.constexpr,
        has_drop_mask: tl.constexpr,
    ):
        pid_m_raw = tl.program_id(axis=0)
        pid_n_raw = tl.program_id(axis=1)
        num_pid_m = tl.cdiv(num_rows, tile_m)
        num_pid_n = tl.cdiv(out_width, tile_n)
        pid = pid_n_raw * num_pid_m + pid_m_raw
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        pid_m = tl.cast(first_pid_m + ((pid % num_pid_in_group) % group_size_m), tl.int64)
        pid_n = tl.cast((pid % num_pid_in_group) // group_size_m, tl.int64)

        m_i64 = tl.cast(num_rows, tl.int64)
        n_i64 = tl.cast(out_width, tl.int64)
        k_i64 = tl.cast(in_width, tl.int64)

        offs_m = pid_m * tile_m + tl.arange(0, tile_m).to(tl.int64)
        offs_n = pid_n * tile_n + tl.arange(0, tile_n).to(tl.int64)
        offs_k = tl.arange(0, tile_k).to(tl.int64)
        mask_m = offs_m < m_i64
        mask_n = offs_n < n_i64
        mask_mn = mask_m[:, None] & mask_n[None, :]

        acc_gate = tl.zeros((tile_m, tile_n), dtype=tl.float32)
        acc_val = tl.zeros((tile_m, tile_n), dtype=tl.float32)

        for k_step in range(0, tl.cdiv(in_width, tile_k)):
            k_offs = tl.cast(k_step * tile_k, tl.int64) + offs_k
            mask_k = k_offs < k_i64
            x_tile = tl.load(
                x_gate_ptr + offs_m[:, None] * k_i64 + k_offs[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(w_gate_ptr.type.element_ty)
            w_tile = tl.load(
                w_gate_ptr + offs_n[None, :] * k_i64 + k_offs[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc_gate = tl.dot(x_tile, w_tile, acc_gate)

        for k_step in range(0, tl.cdiv(in_width, tile_k)):
            k_offs = tl.cast(k_step * tile_k, tl.int64) + offs_k
            mask_k = k_offs < k_i64
            x_tile = tl.load(
                x_val_ptr + offs_m[:, None] * k_i64 + k_offs[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(w_proj_ptr.type.element_ty)
            w_tile = tl.load(
                w_proj_ptr + offs_n[None, :] * k_i64 + k_offs[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc_val = tl.dot(x_tile, w_tile, acc_val)

        delta = tl.sigmoid(acc_gate) * acc_val
        if has_drop_mask:
            stride_b_i64 = tl.cast(stride_b, tl.int64)
            num_cols_i64 = tl.cast(num_cols, tl.int64)
            batch_idx = offs_m // stride_b_i64
            col_idx = offs_m % num_cols_i64
            mask_row = batch_idx * num_cols_i64 + col_idx
            drop_tile = tl.load(
                drop_mask_ptr + mask_row[:, None] * n_i64 + offs_n[None, :],
                mask=mask_mn,
                other=0.0,
            ).to(tl.float32)
            delta = delta * drop_tile

        resid = tl.load(
            residual_ptr + offs_m[:, None] * n_i64 + offs_n[None, :],
            mask=mask_mn,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * n_i64 + offs_n[None, :],
            (delta + resid).to(out_ptr.type.element_ty),
            mask=mask_mn,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _ln_stats_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        x_row_stride,
        mean_ptr,
        rstd_ptr,
        width,
        eps,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < width
        x_vals = tl.load(
            x_ptr + row * x_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        mean = tl.sum(x_vals, axis=0) / width
        centered = tl.where(mask, x_vals - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / width
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit  # type: ignore[untyped-decorator]
    def _lnlin_swiglu_fwd_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        w_ptr,
        ln_w_ptr,
        ln_b_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        num_rows,
        out_width,
        in_width,
        stride_xm,
        stride_xk,
        stride_wk,
        stride_wn,
        stride_out_m,
        stride_out_n,
        has_ln_bias: tl.constexpr,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
        block_k: tl.constexpr,
        group_m: tl.constexpr,
    ):
        pid = tl.program_id(axis=0).to(tl.int64)
        num_pid_m = tl.cdiv(num_rows, block_m)
        num_pid_n = tl.cdiv(out_width, block_n)
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * block_m + tl.arange(0, block_m).to(tl.int64)
        offs_n = pid_n * block_n + tl.arange(0, block_n).to(tl.int64)
        offs_k = tl.arange(0, block_k).to(tl.int64)
        mask_m = offs_m < num_rows
        mask_n = offs_n < out_width

        mean = tl.load(mean_ptr + offs_m, mask=mask_m, other=0.0)
        rstd = tl.load(rstd_ptr + offs_m, mask=mask_m, other=0.0)

        a_acc = tl.zeros((block_m, block_n), dtype=tl.float32)
        b_acc = tl.zeros((block_m, block_n), dtype=tl.float32)

        for k_step in tl.range(0, tl.cdiv(in_width, block_k)):
            k_start = tl.cast(k_step * block_k, tl.int64)
            k_offs = k_start + offs_k
            mask_k = k_offs < in_width

            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            ln_w = tl.load(ln_w_ptr + k_offs, mask=mask_k, other=0.0).to(tl.float32)
            x_norm = ((x_tile.to(tl.float32) - mean[:, None]) * rstd[:, None]) * ln_w[None, :]
            if has_ln_bias:
                ln_b = tl.load(ln_b_ptr + k_offs, mask=mask_k, other=0.0).to(tl.float32)
                x_norm = x_norm + ln_b[None, :]
            x_hat = x_norm.to(x_tile.dtype)

            w_a = tl.load(
                w_ptr + k_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            w_b = tl.load(
                w_ptr
                + k_offs[:, None] * stride_wk
                + (out_width + offs_n[None, :]) * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            a_acc = tl.dot(x_hat, w_a, a_acc)
            b_acc = tl.dot(x_hat, w_b, b_acc)

        swiglu = (a_acc * tl.sigmoid(a_acc)) * b_acc
        out_ptrs = out_ptr + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
        tl.store(
            out_ptrs,
            swiglu.to(out_ptr.type.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _pair_bias_fwd_kernel(  # type: ignore[no-untyped-def]
        z_ptr,
        mask_ptr,
        w_proj_z_ptr,
        w_ln_ptr,
        b_ln_ptr,
        out_ptr,
        num_queries,
        num_keys,
        neg_inf: tl.constexpr,
        eps: tl.constexpr,
        dim_z: tl.constexpr,
        dim_z_pad: tl.constexpr,
        num_heads: tl.constexpr,
        heads_per_blk: tl.constexpr,
        tile_k: tl.constexpr,
        tile_c: tl.constexpr,
        has_mask: tl.constexpr,
        affine: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_q = tl.program_id(1)
        pid_bh = tl.program_id(2)
        num_head_blks: tl.constexpr = (num_heads + heads_per_blk - 1) // heads_per_blk
        pid_b = pid_bh // num_head_blks
        pid_hblk = pid_bh % num_head_blks

        offs_k = pid_k * tile_k + tl.arange(0, tile_k)
        offs_z_full = tl.arange(0, dim_z_pad)
        offs_h = pid_hblk * heads_per_blk + tl.arange(0, heads_per_blk)
        mask_k = offs_k < num_keys
        mask_h = offs_h < num_heads
        mask_z_full = offs_z_full < dim_z

        # Promote to int64 before multiplying by Q/K/DIM_Z so large sequence
        # lengths (>2,897 tokens) and multi-sample batches never overflow int32.
        row_base = (pid_b.to(tl.int64) * num_queries + pid_q) * num_keys * dim_z
        z_full = tl.load(
            z_ptr + row_base + offs_k[:, None].to(tl.int64) * dim_z + offs_z_full[None, :],
            mask=mask_k[:, None] & mask_z_full[None, :],
            other=0.0,
        ).to(tl.float32)

        mean = tl.sum(z_full, axis=1) / dim_z
        z_centered = tl.where(mask_z_full[None, :], z_full - mean[:, None], 0.0)
        var = tl.sum(z_centered * z_centered, axis=1) / dim_z
        rstd = 1.0 / tl.sqrt(var + eps)

        acc = tl.zeros([tile_k, heads_per_blk], dtype=tl.float32)
        for tc in range(0, tl.cdiv(dim_z, tile_c)):
            offs_c = tc * tile_c + tl.arange(0, tile_c)
            mask_c = offs_c < dim_z
            z_slice = tl.load(
                z_ptr + row_base + offs_k[:, None].to(tl.int64) * dim_z + offs_c[None, :],
                mask=mask_k[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            z_norm = (z_slice - mean[:, None]) * rstd[:, None]
            if affine:
                gamma = tl.load(w_ln_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
                beta = tl.load(b_ln_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                z_norm = z_norm * gamma[None, :] + beta[None, :]
            z_norm = tl.where(mask_c[None, :], z_norm, 0.0)
            w_tile = tl.load(
                w_proj_z_ptr + offs_h[None, :] * dim_z + offs_c[:, None],
                mask=mask_h[None, :] & mask_c[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(z_norm, w_tile, acc, input_precision="tf32x3")

        if has_mask:
            m_tile = tl.load(
                mask_ptr + pid_b.to(tl.int64) * num_keys + offs_k,
                mask=mask_k,
                other=0,
            ).to(tl.int32)
            acc = tl.where((m_tile == 0)[:, None], neg_inf, acc)
        acc = tl.where(mask_k[:, None], acc, neg_inf)

        out_ptrs = (
            out_ptr
            + ((pid_b.to(tl.int64) * num_heads + offs_h[None, :]) * num_queries + pid_q)
            * num_keys
            + offs_k[:, None]
        )
        tl.store(
            out_ptrs,
            acc.to(out_ptr.type.element_ty),
            mask=mask_k[:, None] & mask_h[None, :],
        )

    return {
        "cdiv": triton.cdiv,
        "ln_transpose": _ln_transpose_fwd_kernel,
        "gated_dual_gemm": _gated_dual_gemm_fwd_kernel,
        "gated_gemm_residual": _gated_gemm_residual_fwd_kernel,
        "ln_stats": _ln_stats_kernel,
        "lnlin_swiglu": _lnlin_swiglu_fwd_kernel,
        "pair_bias": _pair_bias_fwd_kernel,
    }


def fused_ln_transpose(
    pair_tensor: Tensor,
    weight: Tensor,
    bias: Tensor,
    *,
    eps: float = 1e-5,
    layout: str = "bijd->bijd",
) -> Tensor:
    """LayerNorm (FP32 stats) with optional ``dbij->bijd`` transpose in one Triton pass."""

    # pair_tensor: (b, i, j, d) for bijd->bijd or (d, b, i, j) for dbij->bijd; weight: (d,); bias: (d,)
    _require_cuda_inference("pair_tensor", pair_tensor)
    if layout == "bijd->bijd":
        batch_size, rows, cols, width = pair_tensor.shape
        num_rows = batch_size * rows * cols
        layout_id = _LAYOUT_BND_BND
        x_view = pair_tensor.contiguous().view(num_rows, width)  # (b * i * j, d)
        out_shape = (batch_size, rows, cols, width)
    elif layout == "dbij->bijd":
        width, batch_size, rows, cols = pair_tensor.shape
        num_rows = batch_size * rows * cols
        layout_id = _LAYOUT_DBN_BND
        x_view = pair_tensor.contiguous().view(width, num_rows)  # (d, b * i * j)
        out_shape = (batch_size, rows, cols, width)
    else:
        raise ValueError(f"Unsupported fused_ln_transpose layout {layout!r}.")

    kernels = _pair_triton_kernels()
    out_flat = torch.empty((num_rows, width), device=pair_tensor.device, dtype=pair_tensor.dtype)  # (b * i * j, d)
    grid = (kernels["cdiv"](num_rows, _LN_TILE_M),)
    kernels["ln_transpose"][grid](
        x_view,
        weight.contiguous(),
        bias.contiguous(),
        out_flat,
        num_rows,
        width=width,
        block_d=_next_power_of_two(width),
        eps=eps,
        layout=layout_id,
        tile_m=_LN_TILE_M,
        num_warps=_LN_NUM_WARPS,
        num_stages=_LN_NUM_STAGES,
    )
    return out_flat.view(*out_shape)  # (b, i, j, d)


def fused_gated_dual_gemm(
    x_in: Tensor,
    w_gate: Tensor,
    w_proj: Tensor,
    *,
    mask: Tensor | None = None,
    transpose_out: bool = False,
) -> Tensor:
    """Compute ``sigmoid(x_in @ w_gate.T) * (x_in @ w_proj.T) * mask`` in one Triton pass."""

    # x_in: (..., k); w_gate, w_proj: (n, k); mask: (...) matching x_in[:-1] or None
    _require_cuda_inference("x_in", x_in)
    in_width = x_in.shape[-1]
    out_width = w_gate.shape[0]
    x_2d = x_in.contiguous().view(-1, in_width)  # (m, k)
    num_rows = x_2d.shape[0]

    mask_flat: Tensor | None = None  # (m,) or None
    if mask is not None:
        mask_flat = mask.to(device=x_in.device, dtype=x_in.dtype).contiguous().view(num_rows)  # (m,)

    tile_m = 128
    tile_n = max(16, min(64, _next_power_of_two(out_width)))
    tile_k = max(16, min(32, _next_power_of_two(in_width)))
    out_shape = (out_width, num_rows) if transpose_out else (num_rows, out_width)
    out = torch.empty(out_shape, device=x_in.device, dtype=x_in.dtype)  # (n, m) or (m, n)

    kernels = _pair_triton_kernels()
    grid = (kernels["cdiv"](num_rows, tile_m), kernels["cdiv"](out_width, tile_n))
    kernels["gated_dual_gemm"][grid](
        x_2d,
        w_gate.contiguous(),
        w_proj.contiguous(),
        mask_flat if mask_flat is not None else x_2d,
        out,
        num_rows,
        out_width,
        in_width,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        group_m=8,
        has_mask=mask_flat is not None,
        transpose_out=transpose_out,
        num_stages=4,
        num_warps=4,
    )
    return out  # (n, m) if transpose_out else (m, n)


def fused_gated_gemm_with_residual(
    x_gate: Tensor,
    x_val: Tensor,
    w_gate: Tensor,
    w_proj: Tensor,
    residual: Tensor,
    *,
    drop_mask: Tensor | None = None,
) -> Tensor:
    """Compute ``residual + [drop_mask *] sigmoid(x_gate @ w_gate.T) * (x_val @ w_proj.T)``."""

    # x_gate, x_val: (b, i, j, k); w_gate, w_proj: (n, k); residual: (b, i, j, n); drop_mask: (b, 1, j, n) or None
    _require_cuda_inference("x_gate", x_gate)
    batch_size, num_rows_l, num_cols_l, in_width = x_gate.shape
    if x_val.shape != (batch_size, num_rows_l, num_cols_l, in_width):
        raise PairKernelUnavailable(
            f"x_val shape {tuple(x_val.shape)} must match x_gate {tuple(x_gate.shape)}."
        )
    out_width = w_gate.shape[0]
    total_rows = batch_size * num_rows_l * num_cols_l

    x_gate_2d = x_gate.contiguous().view(total_rows, in_width)  # (b * i * j, k)
    x_val_2d = x_val.contiguous().view(total_rows, in_width)  # (b * i * j, k)
    resid_2d = residual.contiguous().view(total_rows, out_width)  # (b * i * j, n)
    drop_2d: Tensor | None = None  # (b * j, n) or None
    if drop_mask is not None:
        drop_2d = drop_mask.to(device=x_gate.device, dtype=x_gate.dtype).contiguous().view(
            batch_size * num_cols_l, out_width
        )  # (b * j, n)

    tile_m = 64
    tile_n = max(16, min(64, _next_power_of_two(out_width)))
    tile_k = max(16, min(64, _next_power_of_two(in_width)))
    out_2d = torch.empty((total_rows, out_width), device=x_gate.device, dtype=x_gate.dtype)  # (b * i * j, n)

    kernels = _pair_triton_kernels()
    grid = (kernels["cdiv"](total_rows, tile_m), kernels["cdiv"](out_width, tile_n))
    kernels["gated_gemm_residual"][grid](
        x_gate_2d,
        x_val_2d,
        w_gate.contiguous(),
        w_proj.contiguous(),
        resid_2d,
        drop_2d if drop_2d is not None else resid_2d,
        out_2d,
        total_rows,
        out_width,
        in_width,
        stride_b=num_rows_l * num_cols_l,
        num_cols=num_cols_l,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        group_m=8,
        has_drop_mask=drop_2d is not None,
        num_stages=3,
        num_warps=4,
    )
    return out_2d.view(batch_size, num_rows_l, num_cols_l, out_width)  # (b, i, j, n)


def triangle_multiplicative_update_with_residual(
    pair_tensor: Tensor,
    direction: str,
    *,
    residual: Tensor,
    norm_in_weight: Tensor,
    norm_in_bias: Tensor,
    p_in_weight: Tensor,
    g_in_weight: Tensor,
    norm_out_weight: Tensor,
    norm_out_bias: Tensor,
    p_out_weight: Tensor,
    g_out_weight: Tensor,
    mask: Tensor | None = None,
    drop_mask: Tensor | None = None,
    eps: float = 1e-5,
    use_opt_core: bool = False,
) -> Tensor:
    """Fused 5-stage TriMul with residual add folded into the final gated GEMM.

    Eliminates the full ``delta = TriMul(pair)`` pair-tensor HBM round-trip.
    Stage 3 uses batched cuBLAS GEMMs (``torch.bmm``) over ``(d_latent * b, l, l)``.
    """

    # pair_tensor, residual: (b, l, l, d_pair); mask: (b, l, l) or None; drop_mask: (b, 1, l, d_pair) or None
    # norm_in_weight, norm_in_bias: (d_pair,); p_in_weight, g_in_weight: (2 * d_latent, d_pair)
    # norm_out_weight, norm_out_bias: (d_latent,); p_out_weight: (d_pair, d_latent); g_out_weight: (d_pair, d_pair)
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"direction must be 'outgoing' or 'incoming', got {direction!r}.")
    _require_cuda_inference("pair_tensor", pair_tensor)

    if use_opt_core and drop_mask is None and _is_hopper_cuda(pair_tensor):
        trimul_mod, _ = _load_opt_core_pair_ops()
        opt_fn = getattr(trimul_mod, "triangle_multiplicative_update_with_residual", None)
        if opt_fn is not None:
            with suppress(RuntimeError):
                return opt_fn(
                    pair_tensor,
                    direction,
                    residual=residual,
                    norm_in_weight=norm_in_weight,
                    norm_in_bias=norm_in_bias,
                    p_in_weight=p_in_weight,
                    g_in_weight=g_in_weight,
                    norm_out_weight=norm_out_weight,
                    norm_out_bias=norm_out_bias,
                    p_out_weight=p_out_weight,
                    g_out_weight=g_out_weight,
                    mask=mask,
                    eps=eps,
                )  # (b, l, l, d_pair)

    batch_size, rows, cols, _ = pair_tensor.shape
    latent_dim = p_in_weight.shape[0] // 2

    # Stage 1: input LayerNorm (bijd -> bijd).
    x_in = fused_ln_transpose(
        pair_tensor, norm_in_weight, norm_in_bias, eps=eps, layout="bijd->bijd"
    )  # (b, l, l, d_pair)

    # Stage 2: fused gated dual GEMM producing transposed (2 * d_latent, b * l * l).
    ab_transposed = fused_gated_dual_gemm(
        x_in, g_in_weight, p_in_weight, mask=mask, transpose_out=True
    )  # (2 * d_latent, b * l * l)
    left_stream, right_stream = ab_transposed.view(2, latent_dim * batch_size, rows, cols).unbind(
        0
    )  # each (d_latent * b, l, l)
    del ab_transposed

    # Stage 3: triangular contraction via cuBLAS batched GEMM.
    if direction == "outgoing":
        contracted = torch.bmm(left_stream, right_stream.transpose(-1, -2))  # (d_latent * b, l, l)
    else:
        contracted = torch.bmm(left_stream.transpose(-1, -2), right_stream)  # (d_latent * b, l, l)
    del left_stream, right_stream
    contracted_4d = contracted.view(latent_dim, batch_size, rows, cols)  # (d_latent, b, l, l)

    # Stage 4: output LayerNorm with layout transpose (dbij -> bijd).
    x_out = fused_ln_transpose(
        contracted_4d, norm_out_weight, norm_out_bias, eps=eps, layout="dbij->bijd"
    )  # (b, l, l, d_latent)
    del contracted, contracted_4d

    # Stage 5: fused output gated GEMM + residual add.
    return fused_gated_gemm_with_residual(
        x_in,
        x_out,
        g_out_weight,
        p_out_weight,
        residual,
        drop_mask=drop_mask,
    )  # (b, l, l, d_pair)


def fused_ln_linear_swiglu(
    pair_tensor: Tensor,
    w12_weight: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor | None,
    *,
    eps: float = 1e-5,
) -> Tensor:
    """Compute ``silu(x1) * x2`` where ``(x1, x2) = chunk(LN(x) @ w12.T, 2)``.

    Consumes ``w12_weight`` directly in PyTorch ``(2 * d_inner, d_model)``
    layout via a zero-copy transposed view so no duplicate weight copies are
    stored on the owning module.
    """

    # pair_tensor: (..., d_model); w12_weight: (2 * d_inner, d_model); ln_weight: (d_model,); ln_bias: (d_model,) or None
    _require_cuda_inference("pair_tensor", pair_tensor)
    in_width = pair_tensor.shape[-1]
    two_out_width, weight_in = w12_weight.shape
    if weight_in != in_width or two_out_width % 2 != 0:
        raise PairKernelUnavailable(
            f"w12_weight shape {tuple(w12_weight.shape)} is incompatible with d_model={in_width}."
        )
    out_width = two_out_width // 2

    leading_shape = pair_tensor.shape[:-1]
    x_2d = pair_tensor.contiguous().view(-1, in_width)  # (m, d_model)
    num_rows = x_2d.shape[0]

    w12_t = w12_weight.to(dtype=pair_tensor.dtype).contiguous().t()  # (d_model, 2 * d_inner)
    ln_w = ln_weight.to(dtype=pair_tensor.dtype).contiguous()  # (d_model,)
    ln_b = (
        ln_bias.to(dtype=pair_tensor.dtype).contiguous()
        if ln_bias is not None
        else None
    )  # (d_model,) or None

    out_2d = torch.empty((num_rows, out_width), device=pair_tensor.device, dtype=pair_tensor.dtype)  # (m, d_inner)
    mean_buf = torch.empty((num_rows,), device=pair_tensor.device, dtype=torch.float32)  # (m,)
    rstd_buf = torch.empty((num_rows,), device=pair_tensor.device, dtype=torch.float32)  # (m,)

    kernels = _pair_triton_kernels()
    stats_block = _next_power_of_two(in_width)
    stats_warps = 4 if stats_block <= 256 else (8 if stats_block <= 1024 else 16)
    kernels["ln_stats"][(num_rows,)](
        x_2d,
        x_2d.stride(0),
        mean_buf,
        rstd_buf,
        in_width,
        eps,
        block_size=stats_block,
        num_warps=stats_warps,
    )

    if in_width == 128 and out_width >= 128:
        block_m, block_n, block_k, num_stages, num_warps = 128, 128, 32, 4, 8
    else:
        block_m = 64
        block_n = max(16, min(64, _next_power_of_two(out_width)))
        block_k = max(16, min(64, _next_power_of_two(in_width)))
        num_stages, num_warps = 3, 4

    grid = (kernels["cdiv"](num_rows, block_m) * kernels["cdiv"](out_width, block_n),)
    kernels["lnlin_swiglu"][grid](
        x_2d,
        w12_t,
        ln_w,
        ln_b if ln_b is not None else ln_w,
        out_2d,
        mean_buf,
        rstd_buf,
        num_rows,
        out_width,
        in_width,
        x_2d.stride(0),
        x_2d.stride(1),
        w12_t.stride(0),
        w12_t.stride(1),
        out_2d.stride(0),
        out_2d.stride(1),
        has_ln_bias=ln_b is not None,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=8,
        num_stages=num_stages,
        num_warps=num_warps,
    )
    return out_2d.view(*leading_shape, out_width)  # (..., d_inner)


def fused_pair_transition_residual(
    pair_tensor: Tensor,
    w12_weight: Tensor,
    w3_weight: Tensor,
    ln_weight: Tensor,
    ln_bias: Tensor | None,
    *,
    eps: float = 1e-5,
    use_opt_core: bool = False,
) -> Tensor:
    """Compute ``pair_tensor + w3(SwiGLU(LN(pair_tensor) @ w12.T))`` with addmm residual."""

    # pair_tensor: (..., d_model); w12_weight: (2 * d_inner, d_model); w3_weight: (d_model, d_inner)
    # ln_weight: (d_model,); ln_bias: (d_model,) or None
    _require_cuda_inference("pair_tensor", pair_tensor)
    if use_opt_core and _is_hopper_cuda(pair_tensor):
        _, transition_fn = _load_opt_core_pair_ops()
        if transition_fn is not None:
            with suppress(RuntimeError):
                return transition_fn(
                    pair_tensor,
                    ln_weight.to(dtype=pair_tensor.dtype),
                    ln_bias.to(dtype=pair_tensor.dtype) if ln_bias is not None else None,
                    w12_weight.to(dtype=pair_tensor.dtype),
                    w3_weight.to(dtype=pair_tensor.dtype),
                    eps=eps,
                )  # (..., d_model)

    hidden = fused_ln_linear_swiglu(
        pair_tensor, w12_weight, ln_weight, ln_bias, eps=eps
    )  # (..., d_inner)
    x_shape = pair_tensor.shape
    w3_t = w3_weight.to(dtype=pair_tensor.dtype).t()  # (d_inner, d_model)
    out = torch.addmm(
        pair_tensor.contiguous().view(-1, x_shape[-1]),
        hidden.view(-1, hidden.shape[-1]),
        w3_t,
    )  # (product(x_shape[:-1]), d_model)
    return out.view(x_shape)  # (..., d_model)


def fused_pair_bias(
    pair_tensor: Tensor,
    key_mask: Tensor | None,
    w_proj_z: Tensor,
    *,
    num_heads: int,
    pair_norm_w: Tensor | None = None,
    pair_norm_b: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    """Fused ``LayerNorm(pair_tensor) @ w_proj_z.T + key_mask`` emitting ``(b, h, q, k)``."""

    # pair_tensor: (b, q, k, d_pair); key_mask: (b, k) or None; w_proj_z: (h, d_pair)
    # pair_norm_w: (d_pair,) or None; pair_norm_b: (d_pair,) or None
    _require_cuda_inference("pair_tensor", pair_tensor)
    if pair_tensor.ndim != 4:
        raise PairKernelUnavailable(
            f"pair_tensor must be 4D (b, q, k, d_pair), got {tuple(pair_tensor.shape)}."
        )
    batch_size, num_queries, num_keys, dim_z = pair_tensor.shape
    z_contig = pair_tensor.contiguous()  # (b, q, k, d_pair)
    w_proj = w_proj_z.to(device=z_contig.device, dtype=z_contig.dtype).contiguous()  # (h, d_pair)
    affine = pair_norm_w is not None and pair_norm_b is not None
    w_ln = (
        pair_norm_w.to(device=z_contig.device, dtype=z_contig.dtype).contiguous()
        if pair_norm_w is not None
        else z_contig
    )  # (d_pair,) or dummy
    b_ln = (
        pair_norm_b.to(device=z_contig.device, dtype=z_contig.dtype).contiguous()
        if pair_norm_b is not None
        else z_contig
    )  # (d_pair,) or dummy
    mask_buf = (
        key_mask.to(device=z_contig.device).contiguous() if key_mask is not None else z_contig
    )  # (b, k) or dummy

    out = torch.empty(
        (batch_size, num_heads, num_queries, num_keys),
        device=z_contig.device,
        dtype=z_contig.dtype,
    )  # (b, h, q, k)

    tile_k = 64
    tile_c = max(16, min(64, _next_power_of_two(dim_z)))
    heads_per_blk = max(16, min(16, _next_power_of_two(num_heads)))
    dim_z_pad = max(16, _next_power_of_two(dim_z))
    neg_inf = float(torch.finfo(z_contig.dtype).min)

    kernels = _pair_triton_kernels()
    num_head_blks = kernels["cdiv"](num_heads, heads_per_blk)
    grid = (kernels["cdiv"](num_keys, tile_k), num_queries, batch_size * num_head_blks)
    kernels["pair_bias"][grid](
        z_contig,
        mask_buf,
        w_proj,
        w_ln,
        b_ln,
        out,
        num_queries,
        num_keys,
        neg_inf=neg_inf,
        eps=eps,
        dim_z=dim_z,
        dim_z_pad=dim_z_pad,
        num_heads=num_heads,
        heads_per_blk=heads_per_blk,
        tile_k=tile_k,
        tile_c=tile_c,
        has_mask=key_mask is not None,
        affine=affine,
        num_stages=3,
        num_warps=4,
    )
    return out  # (b, h, q, k)
