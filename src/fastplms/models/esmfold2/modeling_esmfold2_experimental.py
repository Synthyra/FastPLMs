"""FastPLMs ESMFold2 experimental architecture.

This module supports Biohub's experimental binder-design checkpoints. The
released ESMFold2 architecture in ``modeling_esmfold2.py`` intentionally
rejects those configs because the experimental trunk uses explicit pair-loop
re-injection and a different confidence/MSA stack.
"""

from __future__ import annotations

import gc
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, cast
from torch import Tensor
from tqdm.auto import tqdm
from transformers.modeling_utils import PreTrainedModel

from .attention import ESMFold2AttentionMixin
from .confidence_checkpoint import install_confidence_checkpoint
from .configuration_esmfold2 import ESMFold2Config
from .embedding import ESMFold2EmbeddingMixin
from .modeling_esmfold2 import (
    ESMCPrecision,
    ESMCPrecisionStatus,
    ESMFold2Output,
    _drop_transient_esmc_state,
    _finalize_structure_output,
    _install_esmc_backbone,
    _lm_precision_context,
    _reload_esmc_bf16_for_gradients,
    _resolve_structure_output_controls,
    _transformer_engine_version,
)
from .modeling_esmfold2_common import (
    BACKEND_AUTO,
    BACKEND_FAST,
    BACKEND_FUSED,
    CHAR_VOCAB_SIZE,
    DEFAULT_MAX_INFERENCE_SIGMA,
    MAX_ATOMIC_NUMBER,
    MEMORY_MODE_BIG,
    MSA_CONDITIONING_INPUT_NAMES,
    NUM_RES_TYPES,
    DiffusionModule,
    DiffusionStructureHead,
    DiffusionTransformer,
    FoldingTrunk,
    InputsEmbedder,
    LanguageModelShim,
    MSAPairWeightedAveraging,
    OuterProductMean,
    PairUpdateBlock,
    ResIdxAsymIdSymIdEntityIdEncoding,
    RowAttentionPooling,
    SWA3DRoPEAttention,
    SwiGLUMLP,
    TriangleMultiplicativeUpdate,
    _categorical_mean,
    _compute_intra_token_idx,
    _seed_context,
    compute_lm_hidden_states,
    gather_rep_atom_coords,
    gather_token_to_atom,
    row_bands,
    validate_atom_attention,
    validate_kernel_backend,
    validate_memory_mode,
    validate_msa_conditioning_inputs,
    validate_prepared_auxiliary_inputs,
)


_EPS = 1e-5
_NONPOLYMER_ID = 3
_ESMC_OFFLOAD_MIN_TOKENS = 1500


class ConfidenceHead(nn.Module):
    """Experimental confidence head predicting pLDDT, PAE, pTM, and ipTM."""

    boundaries: Tensor

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__()
        ch = config.confidence_head
        d_single = config.d_single
        d_pair = config.d_pair
        d_inputs = config.inputs.d_inputs

        boundaries = torch.linspace(ch.min_dist, ch.max_dist, ch.distogram_bins - 1)  # (distogram_bins - 1,)
        self.register_buffer("boundaries", boundaries)  # (distogram_bins - 1,)
        self.dist_bin_pairwise_embed = nn.Embedding(ch.distogram_bins, d_pair)

        self.s_norm = nn.LayerNorm(d_single)
        self.s_inputs_to_single = nn.Linear(d_inputs, d_single, bias=False)
        self.s_to_z = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_transpose = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_in1 = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_in2 = nn.Linear(d_inputs, d_pair, bias=False)
        self.s_to_z_prod_out = nn.Linear(d_pair, d_pair, bias=False)
        self.s_input_to_s = nn.Linear(d_inputs, d_single, bias=False)
        self.s_inputs_norm = nn.LayerNorm(d_inputs)
        self.z_norm = nn.LayerNorm(d_pair)
        self.row_attention_pooling = RowAttentionPooling(d_pair=d_pair, d_single=d_single)

        pf = ch.folding_trunk
        self.folding_trunk = FoldingTrunk(n_layers=pf.n_layers, d_pair=d_pair, expansion_ratio=4)

        self.plddt_ln = nn.LayerNorm(d_single)
        max_atoms_per_token = 23
        self.plddt_weight = nn.Parameter(
            torch.zeros(max_atoms_per_token, d_single, ch.num_plddt_bins)
        )  # (23, d_single, n_plddt_bins)
        self.pae_head = nn.Linear(d_pair, ch.num_pae_bins, bias=False)

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self.folding_trunk.set_kernel_backend(backend)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.folding_trunk.set_chunk_size(chunk_size)

    @staticmethod
    def _repeat_batch(x: Tensor, num_diffusion_samples: int) -> Tensor:
        # x: (b, ...); output repeats the batch axis by samples.
        if num_diffusion_samples == 1:
            return x  # (b * samples, ...), including samples = 1
        return x.repeat_interleave(num_diffusion_samples, 0)  # (b * samples, ...), including samples = 1

    @staticmethod
    def _flatten_sample_axis(x: Tensor) -> Tensor:
        # x: (b, samples, n, c) or an already flattened tensor.
        if x.ndim == 4:
            b, mult, n, c = x.shape
            return x.reshape(b * mult, n, c)  # (b * samples, n, c) for 4D input; otherwise x.shape
        return x  # (b * samples, n, c) for 4D input; otherwise x.shape

    def forward(
        self,
        s_inputs: Tensor,
        z: Tensor,
        x_pred: Tensor,
        distogram_atom_idx: Tensor,
        token_attention_mask: Tensor,
        atom_to_token: Tensor,
        atom_attention_mask: Tensor,
        asym_id: Tensor,
        mol_type: Tensor,
        num_diffusion_samples: int = 1,
        relative_position_encoding: Tensor | None = None,
        token_bonds_encoding: Tensor | None = None,
    ) -> dict[str, Tensor]:
        # s_inputs: (b, l, d_inputs); z: (b, l, l, d_pair); x_pred: (bs, a, 3) or (b, samples, a, 3). bs = b * samples.
        s_inputs_normed = self.s_inputs_norm(s_inputs)  # (b, l, d_inputs)
        z_base = self.z_norm(z)  # (b, l, l, d_pair)
        if relative_position_encoding is not None:
            z_base = z_base + relative_position_encoding  # (b, l, l, d_pair)
        if token_bonds_encoding is not None:
            z_base = z_base + token_bonds_encoding  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z(s_inputs_normed).unsqueeze(2)  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z_transpose(s_inputs_normed).unsqueeze(1)  # (b, l, l, d_pair)
        z_base = z_base + self.s_to_z_prod_out(
            self.s_to_z_prod_in1(s_inputs_normed)[:, :, None, :]
            * self.s_to_z_prod_in2(s_inputs_normed)[:, None, :, :]
        )  # (b, l, l, d_pair)

        pair = self._repeat_batch(z_base, num_diffusion_samples)  # (bs, l, l, d_pair)
        x_pred_flat = self._flatten_sample_axis(x_pred)  # (bs, a, 3)
        atom_to_token_m = self._repeat_batch(atom_to_token, num_diffusion_samples)  # (bs, a)
        atom_mask_m = self._repeat_batch(atom_attention_mask, num_diffusion_samples)  # (bs, a)
        rep_idx_m = self._repeat_batch(distogram_atom_idx, num_diffusion_samples).long()  # (bs, l)
        mask = self._repeat_batch(token_attention_mask, num_diffusion_samples)  # (bs, l)
        batch_mult = pair.shape[0]

        rep_coords = gather_rep_atom_coords(x_pred_flat, rep_idx_m)  # (bs, l, 3)
        rep_distances = torch.cdist(
            rep_coords, rep_coords, compute_mode="donot_use_mm_for_euclid_dist"
        )  # (bs, l, l)
        distogram_bins = (rep_distances.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()  # (bs, l, l)
        pair = pair + self.dist_bin_pairwise_embed(distogram_bins)  # (bs, l, l, d_pair)

        pair_mask = mask[:, :, None].float() * mask[:, None, :].float()  # (bs, l, l)
        pair = pair + self.folding_trunk(pair, pair_attention_mask=pair_mask)  # (bs, l, l, d_pair)
        single = self.row_attention_pooling(pair, mask)  # (bs, l, d_single)

        atom_mask_f = atom_mask_m.float()  # (bs, a)
        s_at_atoms = gather_token_to_atom(single, atom_to_token_m)  # (bs, a, d_single)
        s_at_atoms = self.plddt_ln(s_at_atoms)  # (bs, a, d_single)
        intra_idx = _compute_intra_token_idx(atom_to_token_m)  # (bs, a)
        intra_idx = intra_idx.clamp(max=self.plddt_weight.shape[0] - 1)  # (bs, a)
        plddt_weight = self.plddt_weight[intra_idx]  # (bs, a, d_single, n_plddt_bins)
        plddt_logits = torch.einsum("...c,...cb->...b", s_at_atoms, plddt_weight)  # (bs, a, n_plddt_bins)
        plddt_per_atom = _categorical_mean(plddt_logits, start=0.0, end=1.0)  # (bs, a)

        length = single.shape[1]
        plddt_sum = torch.zeros(
            batch_mult, length, device=single.device, dtype=plddt_per_atom.dtype
        )  # (bs, l)
        atom_count = torch.zeros(
            batch_mult, length, device=single.device, dtype=plddt_per_atom.dtype
        )  # (bs, l)
        atom_mask_t = atom_mask_f.to(plddt_per_atom.dtype)  # (bs, a)
        plddt_sum.scatter_add_(1, atom_to_token_m, plddt_per_atom * atom_mask_t)  # (bs, l)
        atom_count.scatter_add_(1, atom_to_token_m, atom_mask_t)  # (bs, l)
        plddt = plddt_sum / atom_count.clamp(min=1e-6)  # (bs, l)

        complex_plddt = (plddt_per_atom * atom_mask_f).sum(dim=-1) / (
            atom_mask_f.sum(dim=-1) + _EPS
        )  # (bs,)

        expanded_type = self._repeat_batch(mol_type, num_diffusion_samples)  # (bs, l)
        expanded_asym = self._repeat_batch(asym_id, num_diffusion_samples)  # (bs, l)
        is_ligand = (expanded_type == _NONPOLYMER_ID).float()  # (bs, l)
        inter_chain = (expanded_asym.unsqueeze(-1) != expanded_asym.unsqueeze(-2)).float()  # (bs, l, l)
        near_contact = (rep_distances < 8).float()  # (bs, l, l)
        interface_per_token = (near_contact * inter_chain * (1.0 - is_ligand).unsqueeze(-1)).amax(
            dim=-1
        )  # (bs, l)
        iplddt_weight = torch.where(
            is_ligand.bool(),
            torch.full_like(interface_per_token, 2.0),
            interface_per_token,
        )  # (bs, l)
        iplddt_weight_atoms = gather_token_to_atom(
            iplddt_weight.unsqueeze(-1), atom_to_token_m
        ).squeeze(-1)  # (bs, a)
        atom_iplddt_w = atom_mask_f * iplddt_weight_atoms  # (bs, a)
        complex_iplddt = (plddt_per_atom * atom_iplddt_w).sum(dim=-1) / (
            atom_iplddt_w.sum(dim=-1) + _EPS
        )  # (bs,)
        plddt_ca = plddt_per_atom.gather(1, rep_idx_m)  # (bs, l)

        pae_logits = self.pae_head(pair)  # (bs, l, l, n_pae_bins)
        pae = _categorical_mean(pae_logits, start=0.0, end=32.0).detach()  # (bs, l, l)

        n_bins = pae_logits.shape[-1]
        bin_width = 32.0 / n_bins
        bin_centers = torch.arange(0.5 * bin_width, 32.0, bin_width, device=pae_logits.device)  # (n_pae_bins,)
        mask_f = mask.float()  # (bs, l)
        n_res = mask_f.sum(dim=-1, keepdim=True)  # (bs, 1)
        d0 = 1.24 * (n_res.clamp(min=19) - 15) ** (1 / 3) - 1.8  # (bs, 1)
        tm_per_bin = 1 / (1 + (bin_centers / d0) ** 2)  # (bs, n_pae_bins)
        pae_probs = F.softmax(pae_logits, dim=-1)  # (bs, l, l, n_pae_bins)
        tm_expected = (pae_probs * tm_per_bin[:, None, None, :]).sum(dim=-1)  # (bs, l, l)

        pair_mask_2d = mask_f.unsqueeze(-1) * mask_f.unsqueeze(-2)  # (bs, l, l)
        ptm_per_row = (tm_expected * pair_mask_2d).sum(dim=-1) / (pair_mask_2d.sum(dim=-1) + _EPS)  # (bs, l)
        ptm = ptm_per_row.max(dim=-1).values  # (bs,)

        inter_chain_mask = (
            expanded_asym.unsqueeze(-1) != expanded_asym.unsqueeze(-2)
        ).float() * pair_mask_2d  # (bs, l, l)
        iptm_per_row = (tm_expected * inter_chain_mask).sum(dim=-1) / (
            inter_chain_mask.sum(dim=-1) + _EPS
        )  # (bs, l)
        iptm = iptm_per_row.max(dim=-1).values  # (bs,)

        max_chain_id = int(expanded_asym.max().item()) if batch_mult > 0 else 0
        n_chains = max_chain_id + 1
        pair_chains_iptm = torch.zeros(
            batch_mult,
            n_chains,
            n_chains,
            device=tm_expected.device,
            dtype=tm_expected.dtype,
        )  # (bs, n_chains, n_chains)
        for c1 in range(n_chains):
            chain_c1 = (expanded_asym == c1).float() * mask_f  # (bs, l)
            if chain_c1.sum() == 0:
                continue
            for c2 in range(n_chains):
                chain_c2 = (expanded_asym == c2).float() * mask_f  # (bs, l)
                pair_m = chain_c1.unsqueeze(-1) * chain_c2.unsqueeze(-2)  # (bs, l, l)
                denom = pair_m.sum(dim=(-1, -2)) + _EPS  # (bs,)
                pair_chains_iptm[:, c1, c2] = (tm_expected * pair_m).sum(dim=(-1, -2)) / denom  # (bs,)

        return {
            "plddt_logits": plddt_logits,
            "plddt": plddt.detach(),
            "plddt_per_atom": plddt_per_atom.detach(),
            "plddt_ca": plddt_ca.detach(),
            "complex_plddt": complex_plddt.detach(),
            "complex_iplddt": complex_iplddt.detach(),
            "pae_logits": pae_logits,
            "pae": pae,
            "ptm": ptm.detach(),
            "iptm": iptm.detach(),
            "pair_chains_iptm": pair_chains_iptm.detach(),
        }  # mapping of confidence tensors with shapes traced above


class _TransitionFFN(nn.Module):
    def __init__(self, d_model: int, expansion_ratio: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUMLP(d_model, expansion_ratio=expansion_ratio, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., d_model).
        return self.ffn(self.norm(x))  # x.shape


class MSAEncoderBlock(nn.Module):
    """One experimental MSA update block."""

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int = 32,
        n_heads_msa: int = 8,
        msa_head_width: int = 32,
    ) -> None:
        super().__init__()
        self.outer_product_mean = OuterProductMean(
            d_msa, d_hidden, d_pair, divide_outer_before_proj=True
        )
        self.msa_pair_weighted_averaging = MSAPairWeightedAveraging(
            d_msa, d_pair, n_heads_msa, msa_head_width
        )
        self.msa_transition = _TransitionFFN(d_msa, expansion_ratio=4)
        self.tri_mul_out = TriangleMultiplicativeUpdate(dim=d_pair, _outgoing=True)
        self.tri_mul_in = TriangleMultiplicativeUpdate(dim=d_pair, _outgoing=False)
        self.pair_transition = _TransitionFFN(d_pair, expansion_ratio=4)

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        self.tri_mul_out.set_kernel_backend(backend)
        self.tri_mul_in.set_kernel_backend(backend)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.outer_product_mean.set_chunk_size(chunk_size)
        self.tri_mul_out.set_chunk_size(chunk_size)
        self.tri_mul_in.set_chunk_size(chunk_size)

    def forward(
        self,
        msa_repr: Tensor,
        pair_repr: Tensor,
        msa_attention_mask: Tensor,
        pair_attention_mask: Tensor,
        msa_track_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # msa_repr: (b, l, m, d_msa); pair_repr: (b, l, l, d_pair); msa_track_mask: (b,) or None.
        mask4d = (
            msa_track_mask[:, None, None, None].to(dtype=msa_repr.dtype)
            if msa_track_mask is not None
            else None
        )  # (b, 1, 1, 1) or None

        pair_mask4d = mask4d[:, :, :1] if mask4d is not None else None  # (b, 1, 1, 1) or None

        msa_update = self.msa_pair_weighted_averaging(msa_repr, pair_repr, pair_attention_mask)  # (b, l, m, d_msa)
        if mask4d is not None:
            msa_update = msa_update * mask4d  # (b, l, m, d_msa)
        msa_repr = msa_repr + msa_update  # (b, l, m, d_msa)

        msa_transition = self.msa_transition(msa_repr)  # (b, l, m, d_msa)
        if mask4d is not None:
            msa_transition = msa_transition * mask4d  # (b, l, m, d_msa)
        msa_repr = msa_repr + msa_transition  # (b, l, m, d_msa)

        pair_opm = self.outer_product_mean(msa_repr, msa_attention_mask)  # (b, l, l, d_pair)
        if pair_mask4d is not None:
            pair_opm = pair_opm * pair_mask4d  # (b, l, l, d_pair)
        pair_repr = pair_repr + pair_opm  # (b, l, l, d_pair)

        pair_out = self.tri_mul_out(pair_repr, mask=pair_attention_mask)  # (b, l, l, d_pair)
        if pair_mask4d is not None:
            pair_out = pair_out * pair_mask4d  # (b, l, l, d_pair)
        pair_repr = pair_repr + pair_out  # (b, l, l, d_pair)

        pair_in = self.tri_mul_in(pair_repr, mask=pair_attention_mask)  # (b, l, l, d_pair)
        if pair_mask4d is not None:
            pair_in = pair_in * pair_mask4d  # (b, l, l, d_pair)
        pair_repr = pair_repr + pair_in  # (b, l, l, d_pair)

        pair_transition = self.pair_transition(pair_repr)  # (b, l, l, d_pair)
        if pair_mask4d is not None:
            pair_transition = pair_transition * pair_mask4d  # (b, l, l, d_pair)
        pair_repr = pair_repr + pair_transition  # (b, l, l, d_pair)
        return msa_repr, pair_repr  # (b, l, m, d_msa), (b, l, l, d_pair)


class MSAEncoder(nn.Module):
    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_inputs: int,
        d_hidden: int = 32,
        n_layers: int = 4,
        n_heads_msa: int = 8,
        msa_head_width: int = 32,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(35, d_msa, bias=False)
        self.project_inputs = nn.Linear(d_inputs, d_msa, bias=False)
        self.blocks = nn.ModuleList(
            [
                MSAEncoderBlock(
                    d_msa=d_msa,
                    d_pair=d_pair,
                    d_hidden=d_hidden,
                    n_heads_msa=n_heads_msa,
                    msa_head_width=msa_head_width,
                )
                for _ in range(n_layers)
            ]
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        for block in self.blocks:
            cast(MSAEncoderBlock, block).set_kernel_backend(backend)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        for block in self.blocks:
            cast(MSAEncoderBlock, block).set_chunk_size(chunk_size)

    def forward(
        self,
        x_pair: Tensor,
        x_inputs: Tensor,
        msa_oh: Tensor,
        has_deletion: Tensor,
        deletion_value: Tensor,
        msa_attention_mask: Tensor,
    ) -> Tensor:
        # x_pair: (b, l, l, d_pair); x_inputs: (b, l, d_inputs); MSA features: (b, l, m, 33), deletion/mask: (b, l, m).
        batch_size, _, depth = msa_attention_mask.shape
        m_feat = torch.cat(
            [msa_oh, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)],
            dim=-1,
        )  # (b, l, m, 35)
        m = self.embed(m_feat) + self.project_inputs(x_inputs).unsqueeze(2)  # (b, l, m, d_msa)
        if depth > 1:
            msa_track_mask = msa_attention_mask[:, :, 1:].any(dim=(1, 2))  # (b,)
        else:
            msa_track_mask = torch.zeros(batch_size, dtype=torch.bool, device=x_pair.device)  # (b,)
        tok_mask = msa_attention_mask[:, :, 0]  # (b, l)
        pair_attention_mask = tok_mask.unsqueeze(2) * tok_mask.unsqueeze(1)  # (b, l, l)
        for block in self.blocks:
            m, x_pair = cast(MSAEncoderBlock, block)(
                m,
                x_pair,
                msa_attention_mask,
                pair_attention_mask,
                msa_track_mask,
            )  # (b, l, m, d_msa), (b, l, l, d_pair)
        return x_pair * msa_track_mask[:, None, None, None].to(dtype=x_pair.dtype)  # (b, l, l, d_pair)


class ESMFold2ExperimentalModel(ESMFold2EmbeddingMixin, ESMFold2AttentionMixin, PreTrainedModel):
    """Experimental ESMFold2 architecture used by binder-design checkpoints."""

    config_class = ESMFold2Config
    _keys_to_ignore_on_load_unexpected: ClassVar[list[str]] = [r"\._extra_state$"]

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__(config)
        d_inputs = config.inputs.d_inputs
        d_pair = config.d_pair

        self.inputs_embedder = InputsEmbedder(config)
        self.z_init_1 = nn.Linear(d_inputs, d_pair, bias=False)
        self.z_init_2 = nn.Linear(d_inputs, d_pair, bias=False)
        self.rel_pos = ResIdxAsymIdSymIdEntityIdEncoding(
            n_relative_residx_bins=config.n_relative_residx_bins,
            n_relative_chain_bins=config.n_relative_chain_bins,
            d_pair=d_pair,
        )
        self.token_bonds = nn.Linear(1, d_pair, bias=False)
        self.language_model = LanguageModelShim(
            d_z=d_pair, d_model=config.lm_d_model, num_layers=config.lm_num_layers
        )
        self._esmc: nn.Module | None = None
        self._esmc_fp8 = False
        self._esmc_fp8_module_paths: tuple[str, ...] = ()
        self._esmc_source: str = config.esmc_id
        self._esmc_source_revision: str | None = None
        self._esmc_source_files: dict[str, str] = {}
        self._esmc_local_files_only = False
        self._esmc_precision_policy: str = str(getattr(config, "esmc_precision", "auto"))
        self._esmc_precision_status = ESMCPrecisionStatus(
            requested=self._esmc_precision_policy,
            resolved="unloaded",
            reason="ESMC has not been loaded.",
            device=str(self.device),
            transformer_engine_version=_transformer_engine_version(),
        )
        self._ttt_lm_head: nn.Module | None = None
        self._esmfold2_input_builder: Any | None = None
        self._kernel_backend: str | None = BACKEND_AUTO
        self._memory_mode: str | None = None

        pf = config.folding_trunk
        self.folding_trunk = FoldingTrunk(n_layers=pf.n_layers, d_pair=d_pair, expansion_ratio=4)
        self.pair_loop_proj = nn.Sequential(
            nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair, bias=False)
        )
        nn.init.zeros_(cast(nn.Linear, self.pair_loop_proj[1]).weight)  # (d_pair, d_pair)

        self.structure_head = DiffusionStructureHead(config)
        self.distogram_head = nn.Linear(d_pair, config.structure_head.distogram_bins, bias=True)
        self.confidence_head: ConfidenceHead | None = (
            ConfidenceHead(config) if config.confidence_head.enabled else None
        )

        msa_cfg = config.msa_encoder
        self.msa_encoder: MSAEncoder | None = None
        if msa_cfg.enabled:
            self.msa_encoder = MSAEncoder(
                d_msa=msa_cfg.d_msa,
                d_pair=d_pair,
                d_inputs=d_inputs,
                d_hidden=msa_cfg.d_hidden,
                n_layers=msa_cfg.n_layers,
                n_heads_msa=msa_cfg.n_heads_msa,
                msa_head_width=msa_cfg.msa_head_width,
            )

        self.post_init()
        self.set_kernel_backend(BACKEND_AUTO)
        self._register_state_dict_hook(_drop_transient_esmc_state)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def set_kernel_backend(self, backend: str | None) -> None:
        validate_kernel_backend(backend)
        inputs_embedder = getattr(self, "inputs_embedder", None)
        if inputs_embedder is not None:
            inputs_embedder.set_kernel_backend(backend)
        self.folding_trunk.set_kernel_backend(backend)
        if self.confidence_head is not None:
            self.confidence_head.set_kernel_backend(backend)
        self.structure_head.set_kernel_backend(backend)
        msa_encoder = getattr(self, "msa_encoder", None)
        if msa_encoder is not None:
            msa_encoder.set_kernel_backend(backend)
        self._kernel_backend = backend

    def set_memory_mode(self, mode: str | None) -> None:
        """Select single-GPU memory mode (``None`` or ``"big"``)."""

        validate_memory_mode(mode)
        self._memory_mode = mode
        self.structure_head.set_memory_mode(mode)

    def set_atom_attention(self, mode: str) -> None:
        """Select how atoms attend to each other in the atom encoders and decoder.

        Args:
            mode: ``"dense"`` forces every atom to attend to every atom slot
                (disabling windowed Triton SWA even under ``"auto"`` or
                ``"fast"``). ``"windowed"`` restricts each atom to 64 real
                neighbors on each side, using the fused Triton SWA kernel when
                ``"auto"`` or ``"fast"`` is active and PyTorch's
                variable-length FlashAttention otherwise. Before this method is
                called, ``"auto"`` and ``"fast"`` default to Triton SWA on
                Ampere+ CUDA inference while PyTorch paths use dense attention.
        """
        validate_atom_attention(mode)
        for module in self.modules():
            if isinstance(module, SWA3DRoPEAttention):
                module.set_atom_attention(mode)

    def set_chunk_size(self, chunk_size: int | None) -> None:
        self.folding_trunk.set_chunk_size(chunk_size)
        if self.confidence_head is not None:
            self.confidence_head.set_chunk_size(chunk_size)
        if self.msa_encoder is not None:
            self.msa_encoder.set_chunk_size(chunk_size)

    def configure_lm_dropout(
        self,
        lm_dropout: float,
        *,
        force_lm_dropout_during_inference: bool = True,
    ) -> None:
        self.config.lm_dropout = lm_dropout
        self.config.force_lm_dropout_during_inference = force_lm_dropout_during_inference

    @property
    def esmc_precision_status(self) -> ESMCPrecisionStatus:
        return self._esmc_precision_status

    def load_esmc(
        self,
        esmc_model_path: str,
        precision: ESMCPrecision = "auto",
        device: str | torch.device | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Load ESMC with the same precision policy as released checkpoints."""

        _install_esmc_backbone(
            self,
            esmc_model_path,
            precision=precision,
            device=device,
            local_files_only=local_files_only,
        )

    def reload_esmc(
        self,
        precision: ESMCPrecision = "auto",
        device: str | torch.device | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        """Reload canonical ESMC weights and discard runtime quantization."""

        source = self._esmc_source or self.config.esmc_id
        old_esmc = self._esmc
        self._esmc = None
        self._esmc_fp8 = False
        self._esmc_fp8_module_paths = ()
        self._ttt_lm_head = None
        del old_esmc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.load_esmc(
            source,
            precision=precision,
            device=device,
            local_files_only=(
                self._esmc_local_files_only if local_files_only is None else local_files_only
            ),
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        load_esmc: bool = True,
        load_confidence_head: bool = True,
        **kwargs,
    ):
        if "config" not in kwargs:
            kwargs["config"] = ESMFold2Config.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        esmc_precision = kwargs.pop("esmc_precision", None)
        local_files_only = bool(kwargs.get("local_files_only", False))
        output_loading_info = bool(kwargs.get("output_loading_info", False))
        loaded = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        if output_loading_info:
            model, loading_info = loaded
        else:
            model = loaded
        if load_confidence_head and model.config.confidence_head_source is not None:
            install_confidence_checkpoint(model, download_options=kwargs)
        if load_esmc:
            model.load_esmc(
                model.config.esmc_id,
                precision=esmc_precision or model.config.esmc_precision,
                local_files_only=local_files_only,
            )
        return (model, loading_info) if output_loading_info else model

    def apply_torch_compile(self, mode: str = "fixed_seqlen", dynamic: bool | None = None) -> None:
        if self._kernel_backend == BACKEND_AUTO:
            self.set_kernel_backend(None)
        elif self._kernel_backend in (BACKEND_FUSED, BACKEND_FAST):
            raise RuntimeError(
                f"apply_torch_compile does not stack with backend={self._kernel_backend!r}; "
                "call set_kernel_backend(None) before compiling."
            )
        if dynamic is None:
            dynamic = mode == "dynamic_seqlen"
        compile_targets = (
            PairUpdateBlock,
            DiffusionTransformer,
            DiffusionModule,
            MSAEncoderBlock,
        )

        def _maybe_compile(module: nn.Module) -> None:
            if isinstance(module, compile_targets):
                module.forward = torch.compile(  # type: ignore[assignment]
                    module.forward, dynamic=dynamic
                )

        self.apply(_maybe_compile)

    def _compute_lm_hidden_states(
        self,
        input_ids: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        mol_type: Tensor,
        tok_mask: Tensor,
        verbose: bool = False,
    ) -> Tensor:
        # Input tensors: (b, l); n_states and d_lm come from the loaded backbone.
        if self._esmc_fp8 and torch.is_grad_enabled():
            _reload_esmc_bf16_for_gradients(
                self,
                reason=(
                    "Gradient-enabled ESMC execution requires BF16; the persisted "
                    "serving policy is unchanged."
                ),
            )
        if self._esmc is None:
            raise RuntimeError("ESMFold2 language-model features require load_esmc=True.")
        if self.device.type == "cuda" and next(self._esmc.parameters()).device != self.device:
            self._esmc.to(self.device)
        pad_to = 16 if self._esmc_fp8 else None
        with _lm_precision_context(self._esmc_precision_status.resolved, self.device):
            if verbose:
                with tqdm(total=1, desc="ESMFold2 backbone", unit="stage") as progress:
                    result = compute_lm_hidden_states(
                        self._esmc,
                        input_ids,
                        asym_id,
                        residue_index,
                        mol_type,
                        tok_mask,
                        pad_to_multiple=pad_to,
                    )  # (b, l, n_states, d_lm)
                    progress.update()
                return result  # (b, l, n_states, d_lm)
            return compute_lm_hidden_states(
                self._esmc,
                input_ids,
                asym_id,
                residue_index,
                mol_type,
                tok_mask,
                pad_to_multiple=pad_to,
            )  # (b, l, n_states, d_lm)

    def forward(
        self,
        token_index: Tensor,
        residue_index: Tensor,
        asym_id: Tensor,
        sym_id: Tensor,
        entity_id: Tensor,
        mol_type: Tensor,
        res_type: Tensor,
        token_bonds: Tensor,
        token_attention_mask: Tensor,
        ref_pos: Tensor,
        ref_element: Tensor,
        ref_charge: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        atom_attention_mask: Tensor,
        atom_to_token: Tensor,
        distogram_atom_idx: Tensor,
        deletion_mean: Tensor | None = None,
        msa: Tensor | None = None,
        has_deletion: Tensor | None = None,
        deletion_value: Tensor | None = None,
        msa_attention_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        lm_hidden_states: Tensor | None = None,
        res_type_soft: Tensor | None = None,
        num_loops: int | None = None,
        num_diffusion_samples: int | None = None,
        num_sampling_steps: int | None = None,
        early_exit: bool = False,
        seed: int | None = None,
        calculate_confidence: bool = True,
        provide_soft_sequence_to_msa_and_profile: bool = True,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        max_inference_sigma: float | None = DEFAULT_MAX_INFERENCE_SIGMA,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        pocket_feature: Tensor | None = None,
        gt_coords: Tensor | None = None,
        is_resolved: Tensor | None = None,
        frames_idx: Tensor | None = None,
        disto_cond: Tensor | None = None,
        disto_cond_mask: Tensor | None = None,
        verbose: bool = False,
    ) -> ESMFold2Output | tuple[Any, ...]:
        # Token IDs/masks: (b, l); atom IDs/masks: (b, a); ref_pos: (b, a, 3); chars: (b, a, 4); MSA: (b, m, l); bs = b * samples.
        output_hidden_states, return_dict = _resolve_structure_output_controls(
            self.config,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        validate_msa_conditioning_inputs(
            self.config,
            msa=msa,
            msa_attention_mask=msa_attention_mask,
            has_deletion=has_deletion,
            deletion_value=deletion_value,
            deletion_mean=deletion_mean,
        )
        validate_prepared_auxiliary_inputs(
            pocket_feature=pocket_feature,
            disto_cond=disto_cond,
            disto_cond_mask=disto_cond_mask,
        )
        del gt_coords, is_resolved, frames_idx
        tok_mask = token_attention_mask  # (b, l)
        atm_mask = atom_attention_mask  # (b, a)
        n_loops = num_loops if num_loops is not None else self.config.num_loops
        n_samples = (
            num_diffusion_samples
            if num_diffusion_samples is not None
            else self.config.num_diffusion_samples
        )

        if res_type.dim() == 2:
            res_type_oh = F.one_hot(res_type.long(), num_classes=NUM_RES_TYPES).float()  # (b, l, 33)
            res_type_oh = res_type_oh * tok_mask.unsqueeze(-1).float()  # (b, l, 33)
        else:
            res_type_oh = res_type.float()  # (b, l, 33)

        if msa is not None:
            msa_oh_profile = F.one_hot(msa.long(), num_classes=NUM_RES_TYPES).float()  # (b, m, l, 33)
            if msa_attention_mask is not None:
                mask_f = msa_attention_mask.float().unsqueeze(-1)  # (b, m, l, 1)
                msa_oh_profile = msa_oh_profile * mask_f  # (b, m, l, 33)
                valid_seq_count = msa_attention_mask.float().sum(dim=1).clamp(min=1)  # (b, l)
                profile = msa_oh_profile.sum(dim=1) / valid_seq_count.unsqueeze(-1)  # (b, l, 33)
            else:
                profile = msa_oh_profile.mean(dim=1)  # (b, l, 33)
        else:
            profile = res_type_oh  # (b, l, 33)

        if res_type_soft is not None:
            res_type_oh = res_type_soft.float()  # (b, l, 33)
            if not self.config.disable_msa_features and provide_soft_sequence_to_msa_and_profile:
                profile = res_type_oh  # (b, l, 33)
                msa = res_type_oh.unsqueeze(1)  # (b, 1, l, 33)
                msa_attention_mask = tok_mask.unsqueeze(1)  # (b, 1, l)

        if deletion_mean is None:
            deletion_mean = torch.zeros(
                res_type.shape[0], res_type.shape[1], device=res_type.device
            )  # (b, l)
        if self.config.disable_msa_features:
            profile = torch.zeros_like(profile)  # (b, l, 33)
            deletion_mean = torch.zeros_like(deletion_mean)  # (b, l)

        ref_element_oh = F.one_hot(ref_element.long(), num_classes=MAX_ATOMIC_NUMBER).float()  # (b, a, 128)
        ref_atom_name_chars_oh = F.one_hot(
            ref_atom_name_chars.long(), num_classes=CHAR_VOCAB_SIZE
        ).float()  # (b, a, 4, 64)
        atm_mask_f = atm_mask.float()  # (b, a)
        ref_element_oh = ref_element_oh * atm_mask_f.unsqueeze(-1)  # (b, a, 128)
        ref_atom_name_chars_oh = ref_atom_name_chars_oh * atm_mask_f.unsqueeze(-1).unsqueeze(-1)  # (b, a, 4, 64)
        atom_to_token = atom_to_token * atm_mask.long()  # (b, a)

        use_amp = ref_pos.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            x_inputs = self.inputs_embedder(
                aatype=res_type_oh,
                profile=profile.float(),
                deletion_mean=deletion_mean.float(),
                ref_pos=ref_pos,
                atom_attention_mask=atm_mask,
                ref_space_uid=ref_space_uid,
                ref_charge=ref_charge,
                ref_element=ref_element_oh,
                ref_atom_name_chars=ref_atom_name_chars_oh,
                atom_to_token=atom_to_token,
            )  # (b, l, d_inputs)

            if self._memory_mode == MEMORY_MODE_BIG:
                z1 = self.z_init_1(x_inputs)  # (b, l, d_pair)
                z2 = self.z_init_2(x_inputs)  # (b, l, d_pair)
                batch_sz, seq_len_l, d_pair_val = z1.shape
                relative_position_encoding = torch.empty(
                    (batch_sz, seq_len_l, seq_len_l, d_pair_val),
                    device=z1.device,
                    dtype=z1.dtype,
                )  # (b, l, l, d_pair)
                token_bonds_encoding = torch.empty_like(relative_position_encoding)  # (b, l, l, d_pair)
                z_init = torch.empty_like(relative_position_encoding)  # (b, l, l, d_pair)
                for lo, hi in row_bands(seq_len_l):
                    rel_band = self.rel_pos.forward_rows(
                        residue_index=residue_index,
                        asym_id=asym_id,
                        sym_id=sym_id,
                        entity_id=entity_id,
                        token_index=token_index,
                        lo=lo,
                        hi=hi,
                    )  # (b, r_band, l, d_pair)
                    relative_position_encoding[:, lo:hi] = rel_band  # (b, r_band, l, d_pair)
                    bonds_band = self.token_bonds(token_bonds[:, lo:hi].float())  # (b, r_band, l, d_pair)
                    token_bonds_encoding[:, lo:hi] = bonds_band  # (b, r_band, l, d_pair)
                    z_init[:, lo:hi] = (
                        z1[:, lo:hi].unsqueeze(2) + z2.unsqueeze(1) + rel_band + bonds_band
                    )  # (b, r_band, l, d_pair)
                del z1, z2
            else:
                z_init = self.z_init_1(x_inputs).unsqueeze(2) + self.z_init_2(x_inputs).unsqueeze(1)  # (b, l, l, d_pair)
                relative_position_encoding = self.rel_pos(
                    residue_index=residue_index,
                    asym_id=asym_id,
                    sym_id=sym_id,
                    entity_id=entity_id,
                    token_index=token_index,
                )  # (b, l, l, d_pair)
                token_bonds_encoding = self.token_bonds(token_bonds.float())  # (b, l, l, d_pair)
                z_init = z_init + relative_position_encoding + token_bonds_encoding  # (b, l, l, d_pair)

            if lm_hidden_states is None and input_ids is not None and self._esmc is not None:
                lm_hidden_states = self._compute_lm_hidden_states(
                    input_ids, asym_id, residue_index, mol_type, tok_mask, verbose=verbose
                )  # (b, l, n_states, d_lm)
                if (
                    self._memory_mode == MEMORY_MODE_BIG
                    and tok_mask.shape[1] >= _ESMC_OFFLOAD_MIN_TOKENS
                    and not self._esmc_fp8
                    and self.device.type == "cuda"
                ):
                    self._esmc.to("cpu")
                    torch.cuda.empty_cache()
            if lm_hidden_states is not None:
                lm_dropout = (
                    self.config.lm_dropout
                    if self.config.force_lm_dropout_during_inference or self.training
                    else 0.0
                )
                lm_z = self.language_model(lm_hidden_states.detach(), lm_dropout=lm_dropout)  # (b, l, l, d_pair) or None
                z_init = z_init + lm_z.to(z_init.dtype)  # (b, l, l, d_pair)

            msa_kwargs: dict[str, Tensor] | None = None
            if self.msa_encoder is not None and msa is not None:
                if msa.dim() == 4:
                    batch_msa, depth, length_msa, _ = msa.shape
                    msa_oh = msa.permute(0, 2, 1, 3).float()  # (b, l, m, 33)
                else:
                    batch_msa, depth, length_msa = msa.shape
                    msa_oh = F.one_hot(
                        msa.permute(0, 2, 1).long(), num_classes=NUM_RES_TYPES
                    ).float()  # (b, l, m, 33)
                msa_attn = (
                    msa_attention_mask.permute(0, 2, 1).float()
                    if msa_attention_mask is not None
                    else tok_mask[:, :, None].expand(-1, -1, depth).float()
                )  # (b, l, m)
                msa_oh = msa_oh * msa_attn.unsqueeze(-1)  # (b, l, m, 33)
                hd = (
                    has_deletion.permute(0, 2, 1).float()
                    if has_deletion is not None
                    else torch.zeros(batch_msa, length_msa, depth, device=msa.device)
                )  # (b, l, m)
                dv = (
                    deletion_value.permute(0, 2, 1).float()
                    if deletion_value is not None
                    else torch.zeros(batch_msa, length_msa, depth, device=msa.device)
                )  # (b, l, m)
                msa_kwargs = {
                    "x_inputs": x_inputs,
                    "msa_oh": msa_oh,
                    "has_deletion": hd,
                    "deletion_value": dv,
                    "msa_attention_mask": msa_attn,
                }

            pair_mask = tok_mask[:, :, None].float() * tok_mask[:, None, :].float()  # (b, l, l)
            z = torch.zeros_like(z_init)  # (b, l, l, d_pair)
            prev_pair: Tensor | None = None  # (b, l, l, d_pair) or None
            prev_disto_probs: Tensor | None = None  # (b, l, l, n_distogram_bins) or None
            loop_iterator = range(n_loops + 1)
            if verbose:
                loop_iterator = tqdm(
                    loop_iterator,
                    total=n_loops + 1 if not early_exit else None,
                    desc="ESMFold2 recycling",
                    unit="loop",
                )

            for loop_num in loop_iterator:
                z = z_init + self.pair_loop_proj(z)  # (b, l, l, d_pair)
                if msa_kwargs is not None and self.msa_encoder is not None:
                    z = z + self.msa_encoder(x_pair=z, **msa_kwargs).to(z.dtype)  # (b, l, l, d_pair)
                z = self.folding_trunk(z, pair_attention_mask=pair_mask)  # (b, l, l, d_pair)

                if early_exit and loop_num < n_loops:
                    l2_converged = False
                    if prev_pair is not None and loop_num > 0:
                        rel_l2 = (
                            z.float() - prev_pair.float()
                        ).norm() / prev_pair.float().norm().clamp(min=1e-8)  # ()
                        l2_converged = rel_l2.item() < 0.25
                    prev_pair = z.detach().clone()  # (b, l, l, d_pair) or None
                    sym_z = z.float() + z.float().transpose(-2, -3)  # (b, l, l, d_pair)
                    cur_probs = F.softmax(self.distogram_head(sym_z).float(), dim=-1)  # (b, l, l, n_distogram_bins)
                    if prev_disto_probs is not None and loop_num > 0:
                        kl_per_pair = (
                            cur_probs
                            * (cur_probs.clamp(min=1e-8) / prev_disto_probs.clamp(min=1e-8)).log()
                        ).sum(-1)  # (b, l, l)
                        kl = (kl_per_pair + kl_per_pair.transpose(-1, -2)).mean() / 2  # ()
                        if l2_converged or kl.item() < 0.05:
                            break
                    prev_disto_probs = cur_probs.detach()  # (b, l, l, n_distogram_bins) or None

            if self._memory_mode == MEMORY_MODE_BIG:
                batch_d, seq_d = z.shape[0], z.shape[1]
                n_disto_bins = self.distogram_head.out_features
                distogram_logits = torch.empty(
                    (batch_d, seq_d, seq_d, n_disto_bins), device=z.device, dtype=z.dtype
                )  # (b, l, l, n_distogram_bins)
                for lo, hi in row_bands(seq_d):
                    sym_band = z[:, lo:hi] + z[:, :, lo:hi].transpose(-2, -3)  # (b, r_band, l, d_pair)
                    distogram_logits[:, lo:hi] = self.distogram_head(sym_band)  # (b, r_band, l, n_distogram_bins)
            else:
                distogram_logits = self.distogram_head(z + z.transpose(-2, -3))  # (b, l, l, n_distogram_bins)

        with torch.no_grad(), _seed_context(seed):
            structure_output = self.structure_head.sample(
                z_trunk=z.float(),
                s_inputs=x_inputs,
                s_trunk=None,
                relative_position_encoding=relative_position_encoding,
                ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_mask=atm_mask,
                ref_element=ref_element_oh,
                ref_atom_name_chars=ref_atom_name_chars_oh,
                ref_space_uid=ref_space_uid,
                tok_idx=atom_to_token,
                asym_id=asym_id,
                residue_index=residue_index,
                entity_id=entity_id,
                token_index=token_index,
                sym_id=sym_id,
                token_attention_mask=tok_mask,
                num_diffusion_samples=n_samples,
                num_sampling_steps=num_sampling_steps,
                max_inference_sigma=max_inference_sigma,
                noise_scale=noise_scale,
                step_scale=step_scale,
                return_atom_repr=False,
                denoising_early_exit_rmsd=(0.10 if early_exit else None),
                verbose=verbose,
            )  # tensor mapping follows the called head's shape contract
        sample_coords = structure_output["sample_atom_coords"]  # (bs, a, 3), or explicit (b, samples, a, 3)
        if sample_coords is None:
            raise RuntimeError("ESMFold2 structure sampling did not return coordinates.")
        if sample_coords.ndim == 4:
            batch, sample_count, atom_count, coord_dim = sample_coords.shape
            sample_coords_for_gather = sample_coords.reshape(
                batch * sample_count,
                atom_count,
                coord_dim,
            )  # (bs, a, 3)
            rep_idx = distogram_atom_idx.repeat_interleave(sample_count, 0).long()  # (bs, l) for explicit sample axis, otherwise distogram_atom_idx.shape
        else:
            sample_coords_for_gather = sample_coords  # (bs, a, 3)
            rep_idx = distogram_atom_idx.long()  # (bs, l) for explicit sample axis, otherwise distogram_atom_idx.shape
        representative_atom_coords = gather_rep_atom_coords(
            sample_coords_for_gather,
            rep_idx,
        )  # (*rep_idx.shape, 3); gather retains the index batch size

        output: dict[str, Tensor] = {
            "distogram_logits": distogram_logits,
            "sample_atom_coords": sample_coords,
            "representative_atom_coords": representative_atom_coords,
        }
        confidence_config = self.config.confidence_head
        confidence_enabled = (
            confidence_config.get("enabled", True)
            if isinstance(confidence_config, Mapping)
            else getattr(confidence_config, "enabled", True)
        )
        if calculate_confidence and confidence_enabled and self.confidence_head is not None:
            if verbose:
                with tqdm(total=1, desc="ESMFold2 confidence", unit="stage") as progress:
                    confidence_output = self.confidence_head(
                        s_inputs=x_inputs.detach(),
                        z=z.detach().float(),
                        x_pred=sample_coords.detach(),
                        distogram_atom_idx=distogram_atom_idx,
                        token_attention_mask=tok_mask,
                        atom_to_token=atom_to_token,
                        atom_attention_mask=atm_mask,
                        asym_id=asym_id,
                        mol_type=mol_type,
                        num_diffusion_samples=n_samples,
                        relative_position_encoding=relative_position_encoding.detach(),
                        token_bonds_encoding=token_bonds_encoding.detach(),
                    )  # tensor mapping follows the called head's shape contract
                    progress.update()
            else:
                confidence_output = self.confidence_head(
                    s_inputs=x_inputs.detach(),
                    z=z.detach().float(),
                    x_pred=sample_coords.detach(),
                    distogram_atom_idx=distogram_atom_idx,
                    token_attention_mask=tok_mask,
                    atom_to_token=atom_to_token,
                    atom_attention_mask=atm_mask,
                    asym_id=asym_id,
                    mol_type=mol_type,
                    num_diffusion_samples=n_samples,
                    relative_position_encoding=relative_position_encoding.detach(),
                    token_bonds_encoding=token_bonds_encoding.detach(),
                )  # tensor mapping follows the called head's shape contract
            output.update(confidence_output)
        output["atom_pad_mask"] = atm_mask.unsqueeze(0) if atm_mask.dim() == 1 else atm_mask  # (b, a)
        output["residue_index"] = residue_index  # (b, l)
        output["entity_id"] = entity_id  # (b, l)
        return _finalize_structure_output(
            output,
            token_input_state=x_inputs,
            pair_state=z,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )  # ESMFold2Output/tuple retaining the traced tensor shapes

    @property
    def input_builder(self):
        if self._esmfold2_input_builder is None:
            from .esmfold2_processor import ESMFold2InputBuilder

            self._esmfold2_input_builder = ESMFold2InputBuilder()
        return self._esmfold2_input_builder

    @property
    def input_types(self):
        from . import esmfold2_types

        return esmfold2_types

    def prepare_structure_input(self, input, seed: int | None = None):
        return self.input_builder.prepare_model_input(
            self,
            input,
            seed=seed,
            device=self.device,
        )

    @torch.no_grad()
    def infer_protein(self, seq: str, **forward_kwargs) -> ESMFold2Output:
        from .protein_utils import prepare_protein_features

        if forward_kwargs.pop("return_dict", True) is not True:
            raise ValueError(
                "infer_protein always returns a mapping; return_dict=False is invalid."
            )
        if forward_kwargs.get("verbose", False):
            with tqdm(total=1, desc="ESMFold2 features", unit="stage") as progress:
                features = prepare_protein_features(seq)
                progress.update()
        else:
            features = prepare_protein_features(seq)
        if not self.config.msa_conditioning:
            for name in MSA_CONDITIONING_INPUT_NAMES:
                features.pop(name, None)
        features = {name: tensor.to(self.device) for name, tensor in features.items()}  # every feature retains its shape
        output = self(**features, **forward_kwargs, return_dict=True)
        for name in (
            "res_type",
            "atom_to_token",
            "ref_atom_name_chars",
            "atom_attention_mask",
            "token_attention_mask",
            "residue_index",
        ):
            output[name] = features[name]
        return output

    def fold(
        self,
        input,
        *,
        num_loops: int = 3,
        num_sampling_steps: int = 50,
        num_diffusion_samples: int = 1,
        seed: int | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        max_inference_sigma: float | None = DEFAULT_MAX_INFERENCE_SIGMA,
        early_exit: bool = False,
        complex_id: str = "pred",
        verbose: bool = False,
    ):
        return self.input_builder.fold(
            self,
            input,
            num_loops=num_loops,
            num_sampling_steps=num_sampling_steps,
            num_diffusion_samples=num_diffusion_samples,
            seed=seed,
            noise_scale=noise_scale,
            step_scale=step_scale,
            max_inference_sigma=max_inference_sigma,
            early_exit=early_exit,
            complex_id=complex_id,
            verbose=verbose,
        )

    def fold_protein(
        self,
        sequence: str,
        *,
        chain_id: str = "A",
        num_loops: int = 3,
        num_sampling_steps: int = 50,
        num_diffusion_samples: int = 1,
        seed: int | None = None,
        complex_id: str = "pred",
        verbose: bool = False,
    ):
        from .esmfold2_types import ProteinInput, StructurePredictionInput

        input = StructurePredictionInput(sequences=[ProteinInput(id=chain_id, sequence=sequence)])
        return self.fold(
            input,
            num_loops=num_loops,
            num_sampling_steps=num_sampling_steps,
            num_diffusion_samples=num_diffusion_samples,
            seed=seed,
            complex_id=complex_id,
            verbose=verbose,
        )

    @staticmethod
    def result_to_cif(result) -> str:
        if isinstance(result, list):
            raise TypeError("Pass one MolecularComplexResult at a time.")
        return result.complex.to_mmcif()

    @staticmethod
    def result_to_pdb(result) -> str:
        if isinstance(result, list):
            raise TypeError("Pass one MolecularComplexResult at a time.")
        return result.complex.to_protein_complex().to_pdb_string()

    def save_as_cif(self, result, output_path: str | Path) -> None:
        Path(output_path).write_text(self.result_to_cif(result))

    def save_as_pdb(self, result, output_path: str | Path) -> None:
        Path(output_path).write_text(self.result_to_pdb(result))

    def infer_protein_as_cif(self, seq: str, **forward_kwargs) -> str:
        return self.result_to_cif(self.fold_protein(seq, **forward_kwargs))

    def infer_protein_as_pdb(self, seq: str, **forward_kwargs) -> str:
        return self.result_to_pdb(self.fold_protein(seq, **forward_kwargs))


__all__ = [
    "ConfidenceHead",
    "ESMFold2ExperimentalModel",
    "ESMFold2Output",
    "MSAEncoder",
    "MSAEncoderBlock",
]
