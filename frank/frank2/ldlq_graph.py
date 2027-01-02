"""Frank2 (`FRK2`) Rung-6 Zero-Data Curvature LDLQ (`R3-5`) & Cross-Projection Absorption (`R4-6`/`R3-4`).

Strictly zero-data, zero hardcoded model names, Law 1–10 compliant:
  1. `R3-5` Exact Conditional Batched Block-`B` `H_rot` LDLQ (`0 bpw` runtime, Law-2 stateless decode):
     - Computes `H_blk = H_{bR}^T diag(d_eff^2) H_{bR} + damp * mean(d_eff^2) * I` per `bR`-wide
       right-Hadamard block (with Law-10 Ruiz composition `d_eff = d_in * c_fp16`).
     - Exact upper-triangular Cholesky `U = chol(H_inv, upper=True)` (#399 Guard #1 + #400) so
       conditional feedback `F_t = solve_triangular(U_tt, U_{t,>t}, upper=True)` is exact for ALL
       `t = 0 .. (bR // B - 1)` (`4` steps for `GS-BW16` in `H_64`, `8` for `GS-E8`).
     - Clean dyadic-tail RTN fallback for `K_orig % bR != 0` (#399 Guard #2).
  2. Universal Graph Introspection (`extract_model_graph_context`):
     - Discovers preceding RMSNorm `gamma_eff` (handling Gemma `(1+w)` unit-offset!),
       attention `(v_proj, o_proj)` pairs, and FFN `(gate_proj, up_proj, down_proj)` pairs
       purely from module structure & shapes.
  3. `R4-6` Zero-Data Cross-Projection Residual Absorption (`0 bpw` runtime, Law-7 Guard #6):
     - `W_v -> W_o`: per-KV-head `[hd, hd]` ridge absorption (with `v_proj.bias` augmentation
       when `o_proj.bias is None`; skipped if `o_norm`/`v_sconv`/`gate_attn` exists).
     - Stein `W_gate/W_up -> W_down`: unclamped zero-bias SwiGLU/GeGLU MMSE neuron gain.
  4. `R3-4` Stein `W_down` Mean-Drift Cancel (`enable_stein_drift_cancel`, Guard #6 honest `ByteLedger`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .gs_bw16 import (
    GSBW16Tier,
    fit_gs_bw16_s_table,
    pack_uint62_bits,
    quantize_bw16_vectors,
)
from .gs_e8 import (
    GSE8Tier,
    _fit_gs_e8_s_table,
    _get_q_powers,
    _get_tau,
    e8_coords_from_point,
    e8_voronoi_mod,
    pack_uint_bits,
    round_e8,
)
from .transforms import get_hadamard_matrix, parse_rotation_spec

_BLOCK_PATH_RE = re.compile(r"^(.*?(?:^|\.)(?:layers|blocks|h|layer)\.\d+)(?:\.|$)")

_ATTN_V_BLOCKER_SUBSTRINGS = (
    "o_norm",
    "v_sconv",
    "sconv",
    "gate_attn",
    "o_gate",
    "g_proj",
    "q_l2_clip",
)


def compute_h_rot_block_ldlq_feedback(
    d_eff: torch.Tensor,
    *,
    b_r: int,
    block_b: int,
    damp: float = 0.01,
    device: torch.device,
) -> Optional[List[torch.Tensor]]:
    """Compute exact conditional Cholesky Block-LDLQ feedback matrices `[F_0, ..., F_{S-2}]`.

    Args:
        d_eff: `[K_full]` positive column salience (already including Ruiz `c_fp16` per Law 10),
            where `K_full = G * b_r` and `b_r % block_b == 0`.
    Returns:
        List of `S - 1` FP32 tensors on `device`, where `F_t` has shape `[G, block_b, b_r - (t+1)*block_b]`,
        or `None` if Cholesky fails (clean fallback to RTN).
    """
    k_full = int(d_eff.numel())
    if b_r <= 0 or (b_r % block_b != 0) or k_full == 0 or (k_full % b_r != 0):
        return None
    n_steps = b_r // block_b
    if n_steps <= 1:
        return None

    g_cnt = k_full // b_r
    # Compute tiny [G, b_r, b_r] Cholesky in CPU FP64 -> 100% Intel Arc B70 XPU safe & rock-solid precision!
    d2 = d_eff.detach().to(device="cpu", dtype=torch.float64).clamp(min=1e-4).pow(2)
    d2_blk = d2.reshape(g_cnt, b_r)  # [G, b_r]
    mean_d2 = d2_blk.mean(dim=-1, keepdim=True).clamp(min=1e-12)  # [G, 1]

    # Skip LDLQ when d_eff is essentially uniform across all blocks (H_blk ~ c * I => F_t == 0)
    rel_var = float((d2_blk / mean_d2 - 1.0).abs().amax().item())
    if rel_var < 1e-4:
        return None

    h_mat = get_hadamard_matrix(b_r, torch.device("cpu")).to(torch.float64)  # [b_r, b_r], symmetric
    # H_blk[g] = H_mat @ diag(d2_blk[g]) @ H_mat
    h_blk = torch.einsum("ij,gj,jk->gik", h_mat, d2_blk, h_mat)
    eye_br = torch.eye(b_r, dtype=torch.float64).unsqueeze(0)

    u_upper = None
    for mult in (1.0, 10.0, 100.0):
        try:
            h_damped = h_blk + (float(damp) * mult * mean_d2).unsqueeze(-1) * eye_br
            l_chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(l_chol)
            u_upper = torch.linalg.cholesky(h_inv, upper=True)
            break
        except RuntimeError:
            continue
    if u_upper is None:
        return None

    f_list: List[torch.Tensor] = []
    for t in range(n_steps - 1):
        c0 = t * block_b
        c1 = c0 + block_b
        # Exact conditional Schur feedback via upper Cholesky factor U (#399 Guard #1 + #400):
        #   F_t = U_{tt}^{-1} U_{t, >t}
        f_t = torch.linalg.solve_triangular(
            u_upper[:, c0:c1, c0:c1],
            u_upper[:, c0:c1, c1:],
            upper=True,
        )
        if not torch.isfinite(f_t).all():
            return None
        f_list.append(f_t.to(device=device, dtype=torch.float32).contiguous())
    return f_list


def _quantize_e8_vectors(
    v_chunk: torch.Tensor,
    s_table_f32: torch.Tensor,
    q: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[cn, 8]` FP32 vectors against `s_table_f32 [K_s]` -> `(codes_i64 [cn], v_hat [cn, 8])`."""
    dev = v_chunk.device
    cn = int(v_chunk.shape[0])
    k_s = int(s_table_f32.shape[0])
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    if float(s_table_f32.amax().item()) <= 0.0:
        return torch.zeros((cn,), device=dev, dtype=torch.int64), torch.zeros_like(v_chunk)

    tau = _get_tau(dev)
    q8 = int(q) ** 8
    q_pows = _get_q_powers(q, dev)

    best_err = torch.full((cn,), float("inf"), device=dev, dtype=torch.float32)
    best_k = torch.zeros((cn,), device=dev, dtype=torch.int64)
    best_pm = torch.zeros_like(v_chunk)
    best_hat = torch.zeros_like(v_chunk)

    for ki in range(k_s):
        sk = s_table_f32[ki]
        sk_val = float(sk.item())
        safe_sk = sk if sk_val > 0.0 else torch.tensor(fp16_tiny, device=dev, dtype=torch.float32)
        p = round_e8(v_chunk / safe_sk)
        pm = e8_voronoi_mod(p, q, tau)
        hat = pm * sk
        err = (v_chunk - hat).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_k = torch.where(better, torch.full_like(best_k, ki), best_k)
        best_pm = torch.where(better.unsqueeze(-1), pm, best_pm)
        best_hat = torch.where(better.unsqueeze(-1), hat, best_hat)

    coords = e8_coords_from_point(best_pm, q)
    codes = best_k * q8 + (coords * q_pows).sum(dim=-1)
    return codes, best_hat


def encode_gs_bw16_ldlq(
    w3_rot: torch.Tensor,
    *,
    tier: GSBW16Tier,
    k_orig: int,
    rotation: str,
    d_in: torch.Tensor,
    c_ruiz: Optional[torch.Tensor] = None,
    ldlq_damp: float = 0.01,
    unit_row_scaled: bool = False,
    chunk_vecs: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """`R3-5` Batched Block-16 `H_rot` LDLQ encoder for `GS-BW16` (0 bpw runtime, Law-2 stateless decode)."""
    e_cnt, n, k_pad = int(w3_rot.shape[0]), int(w3_rot.shape[1]), int(w3_rot.shape[2])
    dev = w3_rot.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    wf = w3_rot.to(dtype=torch.float32)
    row_scales_fp16: Optional[torch.Tensor] = None
    if not unit_row_scaled:
        row_rms = wf.pow(2).mean(dim=-1).sqrt()
        nz_row = row_rms > 0.0
        rs_eval = row_rms.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
        rs_eval = torch.where(nz_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
        row_scales_fp16 = torch.where(nz_row, rs_eval, torch.zeros_like(rs_eval)).to(torch.float16).contiguous()
        safe_rs = torch.where(nz_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
        v_norm = torch.where(nz_row.unsqueeze(-1), wf / safe_rs, torch.zeros_like(wf))
    else:
        v_norm = wf

    n_blk_per_e = n * (k_pad // 16)
    s_table_fp16 = fit_gs_bw16_s_table(v_norm.reshape(-1, 16), tier)
    s_table_f32 = s_table_fp16.to(torch.float32)

    if float(s_table_f32.amax().item()) <= 0.0:
        codes_all = torch.zeros((e_cnt, n_blk_per_e), device=dev, dtype=torch.int64)
        return pack_uint62_bits(codes_all, tier.bits_per_16w), s_table_fp16, row_scales_fp16

    _, b_r = parse_rotation_spec(rotation)
    # Guard #2: run Block-16 LDLQ strictly on full H_{bR} prefix 0..k_full (b_r % 16 == 0)
    k_full = (k_orig // b_r) * b_r if (b_r >= 32 and (b_r % 16 == 0)) else 0
    g_cnt = k_full // b_r if k_full > 0 else 0
    n_steps = b_r // 16 if k_full > 0 else 0
    n_b_row = k_pad // 16
    codes_grid = torch.empty((e_cnt, n, n_b_row), device=dev, dtype=torch.int64)

    d_in_f32 = d_in.detach().to(device=dev, dtype=torch.float32)[:k_orig]
    shared_f_list: Optional[List[torch.Tensor]] = None
    if k_full > 0 and c_ruiz is None:
        shared_f_list = compute_h_rot_block_ldlq_feedback(
            d_in_f32[:k_full], b_r=b_r, block_b=16, damp=ldlq_damp, device=dev
        )

    for e in range(e_cnt):
        if k_full > 0:
            if c_ruiz is not None:
                d_eff = (d_in_f32 * c_ruiz[e].to(device=dev, dtype=torch.float32)).clamp(min=1e-4)
                f_list = compute_h_rot_block_ldlq_feedback(
                    d_eff[:k_full], b_r=b_r, block_b=16, damp=ldlq_damp, device=dev
                )
            else:
                f_list = shared_f_list
        else:
            f_list = None

        if f_list is not None and k_full > 0:
            w_work = v_norm[e, :, :k_full].reshape(n, g_cnt, b_r).clone()
            for t in range(n_steps):
                c0 = t * 16
                c1 = c0 + 16
                vt = w_work[:, :, c0:c1].reshape(-1, 16)
                cn_tot = int(vt.shape[0])
                codes_t = torch.empty((cn_tot,), device=dev, dtype=torch.int64)
                q_t = torch.empty_like(vt)
                for s0 in range(0, cn_tot, chunk_vecs):
                    s1 = min(cn_tot, s0 + chunk_vecs)
                    c_sub, q_sub, _ = quantize_bw16_vectors(vt[s0:s1], s_table_f32, tier.q)
                    codes_t[s0:s1] = c_sub
                    q_t[s0:s1] = q_sub
                codes_grid[e, :, t : (g_cnt * n_steps) : n_steps] = codes_t.reshape(n, g_cnt)
                if t + 1 < n_steps:
                    err_t = (vt - q_t).reshape(n, g_cnt, 16)
                    # Batched conditional Schur update across all N rows & G blocks in 1 einsum!
                    w_work[:, :, c1:] -= torch.einsum("ngb,gbr->ngr", err_t, f_list[t])

            # Dyadic remainder tail [k_full : k_pad] -> clean RTN fallback (Guard #2)
            if k_pad > k_full:
                v_tail = v_norm[e, :, k_full:k_pad].reshape(-1, 16)
                t_tot = int(v_tail.shape[0])
                c_tail = torch.empty((t_tot,), device=dev, dtype=torch.int64)
                for s0 in range(0, t_tot, chunk_vecs):
                    s1 = min(t_tot, s0 + chunk_vecs)
                    c_sub, _, _ = quantize_bw16_vectors(v_tail[s0:s1], s_table_f32, tier.q)
                    c_tail[s0:s1] = c_sub
                codes_grid[e, :, (k_full // 16) :] = c_tail.reshape(n, (k_pad - k_full) // 16)
        else:
            # Fallback to RTN for this expert
            v_e = v_norm[e].reshape(-1, 16)
            e_tot = int(v_e.shape[0])
            c_e = torch.empty((e_tot,), device=dev, dtype=torch.int64)
            for s0 in range(0, e_tot, chunk_vecs):
                s1 = min(e_tot, s0 + chunk_vecs)
                c_sub, _, _ = quantize_bw16_vectors(v_e[s0:s1], s_table_f32, tier.q)
                c_e[s0:s1] = c_sub
            codes_grid[e] = c_e.reshape(n, n_b_row)

    payload_u8 = pack_uint62_bits(codes_grid.reshape(e_cnt, n_blk_per_e), tier.bits_per_16w)
    return payload_u8, s_table_fp16, row_scales_fp16


def encode_gs_e8_ldlq(
    w3_rot: torch.Tensor,
    *,
    tier: GSE8Tier,
    k_orig: int,
    rotation: str,
    d_in: torch.Tensor,
    c_ruiz: Optional[torch.Tensor] = None,
    ldlq_damp: float = 0.01,
    unit_row_scaled: bool = False,
    chunk_vecs: int = 262144,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """`R3-5` Batched Block-8 `H_rot` LDLQ encoder for `GS-E8` (0 bpw runtime, Law-2 stateless decode)."""
    e_cnt, n, k_pad = int(w3_rot.shape[0]), int(w3_rot.shape[1]), int(w3_rot.shape[2])
    dev = w3_rot.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    wf = w3_rot.to(dtype=torch.float32)
    row_scales_fp16: Optional[torch.Tensor] = None
    if not unit_row_scaled:
        row_rms = wf.pow(2).mean(dim=-1).sqrt()
        nz_row = row_rms > 0.0
        rs_eval = row_rms.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
        rs_eval = torch.where(nz_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
        row_scales_fp16 = torch.where(nz_row, rs_eval, torch.zeros_like(rs_eval)).to(torch.float16).contiguous()
        safe_rs = torch.where(nz_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
        v_norm = torch.where(nz_row.unsqueeze(-1), wf / safe_rs, torch.zeros_like(wf))
    else:
        v_norm = wf

    n_blk_per_e = n * (k_pad // 8)
    s_table_fp16 = _fit_gs_e8_s_table(v_norm.reshape(-1, 8), tier.q, tier.k_s)
    s_table_f32 = s_table_fp16.to(torch.float32)

    if float(s_table_f32.amax().item()) <= 0.0:
        codes_all = torch.zeros((e_cnt, n_blk_per_e), device=dev, dtype=torch.int64)
        return pack_uint_bits(codes_all, tier.bits_per_8w), s_table_fp16, row_scales_fp16

    _, b_r = parse_rotation_spec(rotation)
    k_full = (k_orig // b_r) * b_r if (b_r >= 16 and (b_r % 8 == 0)) else 0
    g_cnt = k_full // b_r if k_full > 0 else 0
    n_steps = b_r // 8 if k_full > 0 else 0
    n_b_row = k_pad // 8
    codes_grid = torch.empty((e_cnt, n, n_b_row), device=dev, dtype=torch.int64)

    d_in_f32 = d_in.detach().to(device=dev, dtype=torch.float32)[:k_orig]
    shared_f_list: Optional[List[torch.Tensor]] = None
    if k_full > 0 and c_ruiz is None:
        shared_f_list = compute_h_rot_block_ldlq_feedback(
            d_in_f32[:k_full], b_r=b_r, block_b=8, damp=ldlq_damp, device=dev
        )

    for e in range(e_cnt):
        if k_full > 0:
            if c_ruiz is not None:
                d_eff = (d_in_f32 * c_ruiz[e].to(device=dev, dtype=torch.float32)).clamp(min=1e-4)
                f_list = compute_h_rot_block_ldlq_feedback(
                    d_eff[:k_full], b_r=b_r, block_b=8, damp=ldlq_damp, device=dev
                )
            else:
                f_list = shared_f_list
        else:
            f_list = None

        if f_list is not None and k_full > 0:
            w_work = v_norm[e, :, :k_full].reshape(n, g_cnt, b_r).clone()
            for t in range(n_steps):
                c0 = t * 8
                c1 = c0 + 8
                vt = w_work[:, :, c0:c1].reshape(-1, 8)
                cn_tot = int(vt.shape[0])
                codes_t = torch.empty((cn_tot,), device=dev, dtype=torch.int64)
                q_t = torch.empty_like(vt)
                for s0 in range(0, cn_tot, chunk_vecs):
                    s1 = min(cn_tot, s0 + chunk_vecs)
                    c_sub, q_sub = _quantize_e8_vectors(vt[s0:s1], s_table_f32, tier.q)
                    codes_t[s0:s1] = c_sub
                    q_t[s0:s1] = q_sub
                codes_grid[e, :, t : (g_cnt * n_steps) : n_steps] = codes_t.reshape(n, g_cnt)
                if t + 1 < n_steps:
                    err_t = (vt - q_t).reshape(n, g_cnt, 8)
                    w_work[:, :, c1:] -= torch.einsum("ngb,gbr->ngr", err_t, f_list[t])

            if k_pad > k_full:
                v_tail = v_norm[e, :, k_full:k_pad].reshape(-1, 8)
                t_tot = int(v_tail.shape[0])
                c_tail = torch.empty((t_tot,), device=dev, dtype=torch.int64)
                for s0 in range(0, t_tot, chunk_vecs):
                    s1 = min(t_tot, s0 + chunk_vecs)
                    c_sub, _ = _quantize_e8_vectors(v_tail[s0:s1], s_table_f32, tier.q)
                    c_tail[s0:s1] = c_sub
                codes_grid[e, :, (k_full // 8) :] = c_tail.reshape(n, (k_pad - k_full) // 8)
        else:
            v_e = v_norm[e].reshape(-1, 8)
            e_tot = int(v_e.shape[0])
            c_e = torch.empty((e_tot,), device=dev, dtype=torch.int64)
            for s0 in range(0, e_tot, chunk_vecs):
                s1 = min(e_tot, s0 + chunk_vecs)
                c_sub, _ = _quantize_e8_vectors(v_e[s0:s1], s_table_f32, tier.q)
                c_e[s0:s1] = c_sub
            codes_grid[e] = c_e.reshape(n, n_b_row)

    payload_u8 = pack_uint_bits(codes_grid.reshape(e_cnt, n_blk_per_e), tier.bits_per_8w)
    return payload_u8, s_table_fp16, row_scales_fp16


# =============================================================================
# Universal Zero-Data Graph Context (RMSNorm gamma_eff, W_v->W_o, SwiGLU FFN)
# =============================================================================


@dataclass
class AttnPairSpec:
    """Verified Law-7 safe `(v_proj, o_proj)` pair inside one attention module."""

    v_name: str
    o_name: str
    v_module: nn.Linear
    o_module: nn.Linear
    head_dim: int
    n_kv_heads: int
    n_q_heads: int
    gamma_in: Optional[torch.Tensor] = None


@dataclass
class FFNPairSpec:
    """Verified Law-7 safe unclamped SwiGLU/GeGLU `(gate_proj, up_proj, down_proj)` triple."""

    gate_name: str
    up_name: str
    down_name: str
    gate_module: nn.Linear
    up_module: nn.Linear
    down_module: nn.Linear
    gamma_in: Optional[torch.Tensor] = None


@dataclass
class ModelGraphContext:
    """Zero-data structural graph context extracted universally (zero hardcoded model names)."""

    d_in_by_name: Dict[str, torch.Tensor] = field(default_factory=dict)
    attn_pairs_by_o: Dict[str, AttnPairSpec] = field(default_factory=dict)
    ffn_pairs_by_down: Dict[str, FFNPairSpec] = field(default_factory=dict)
    upstream_of: Dict[str, List[str]] = field(default_factory=dict)
    producers: set[str] = field(default_factory=set)


def _norm_effective_gamma(norm_mod: nn.Module, detect_unit_offset_fn: Any) -> Optional[torch.Tensor]:
    w = getattr(norm_mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() == 0:
        return None
    wf = w.detach().to(dtype=torch.float32)
    if detect_unit_offset_fn(norm_mod):
        return (1.0 + wf).abs().clamp(min=1e-4)
    return wf.abs().clamp(min=1e-4)


def _find_block_norms(block_mod: nn.Module, detect_unit_offset_fn: Any) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return `(mixer_input_gamma, ffn_input_gamma)` from direct children of a decoder block."""
    norms: List[Tuple[str, torch.Tensor]] = []
    for cname, child in block_mod.named_children():
        if isinstance(child, (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d)):
            continue
        cls_l = type(child).__name__.lower()
        if "norm" in cls_l or "norm" in cname.lower():
            g = _norm_effective_gamma(child, detect_unit_offset_fn)
            if g is not None:
                norms.append((cname.lower(), g))
    if not norms:
        return None, None
    mixer_g: Optional[torch.Tensor] = None
    ffn_g: Optional[torch.Tensor] = None
    ffn_fallback_g: Optional[torch.Tensor] = None
    for cname, g in norms:
        # Gemma2/3 sandwich-norm priority (#403): prefer explicit pre_feedforward/ffn/mlp over post_attention!
        if any(k in cname for k in ("pre_feedforward", "ffn_norm", "mlp_norm", "ffn", "mlp")):
            if ffn_g is None:
                ffn_g = g
        elif "post_attention" in cname:
            if ffn_fallback_g is None:
                ffn_fallback_g = g
        elif any(k in cname for k in ("input", "operator", "attn", "pre_attention")):
            if mixer_g is None:
                mixer_g = g
    if ffn_g is None:
        ffn_g = ffn_fallback_g
    if mixer_g is None:
        mixer_g = norms[0][1]
    if ffn_g is None and len(norms) >= 2:
        ffn_g = norms[1][1]
    return mixer_g, ffn_g


def _has_model_softcap_or_clamp(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    for attr in ("gate_softcap", "up_softcap", "squared_relu_tanh_clamp_scale", "ffn_softcap"):
        val = getattr(cfg, attr, None)
        if val is not None and float(val) != 0.0:
            return True
    return False


def _infer_attn_head_dim(model: nn.Module, attn_mod: nn.Module, v_out: int, o_in: int) -> Optional[int]:
    for obj in (attn_mod, getattr(model, "config", None)):
        if obj is None:
            continue
        hd = getattr(obj, "head_dim", None)
        if isinstance(hd, int) and hd > 0 and (v_out % hd == 0) and (o_in % hd == 0):
            return hd
        nh = getattr(obj, "num_heads", None) or getattr(obj, "num_attention_heads", None)
        if isinstance(nh, int) and nh > 0 and (o_in % nh == 0):
            hd_cand = o_in // nh
            if hd_cand > 0 and (v_out % hd_cand == 0):
                return hd_cand
    return None


def _attn_module_blocks_vo_absorption(attn_mod: nn.Module) -> bool:
    for cname, child in attn_mod.named_children():
        if isinstance(child, (nn.Conv1d, nn.Conv2d)):
            return True
        cl = cname.lower()
        if any(tok in cl for tok in _ATTN_V_BLOCKER_SUBSTRINGS):
            return True
    return False


def extract_model_graph_context(
    model: nn.Module,
    targets: Sequence[Any],
    detect_unit_offset_fn: Any,
) -> ModelGraphContext:
    """Universally extract zero-data `d_in`, `W_v->W_o`, and `W_gate/W_up->W_down` relationships."""
    ctx = ModelGraphContext()
    by_name: Dict[str, Any] = {t.name: t for t in targets}
    has_softcap = _has_model_softcap_or_clamp(model)

    # Group targets by decoder block prefix
    block_targets: Dict[str, List[Any]] = {}
    for tgt in targets:
        m = _BLOCK_PATH_RE.match(tgt.name)
        blk_path = m.group(1) if m else ""
        block_targets.setdefault(blk_path, []).append(tgt)

    # Group linear targets by direct parent module (e.g., self_attn, mlp, feed_forward, conv)
    parent_linears: Dict[str, Dict[str, Any]] = {}
    for tgt in targets:
        if tgt.kind != "linear_2d" or not isinstance(tgt.module, nn.Linear):
            continue
        parts = tgt.name.split(".")
        if len(parts) < 2:
            continue
        parent_path = ".".join(parts[:-2]) if len(parts) >= 3 else ""
        child_name = parts[-2]
        parent_linears.setdefault(parent_path, {})[child_name] = tgt

    # 1. Extract block-level norm gammas & assign to input linears
    block_norms: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
    for blk_path in block_targets:
        if not blk_path:
            continue
        try:
            blk_mod = model.get_submodule(blk_path)
        except AttributeError:
            continue
        block_norms[blk_path] = _find_block_norms(blk_mod, detect_unit_offset_fn)

    for parent_path, children in parent_linears.items():
        m = _BLOCK_PATH_RE.match(parent_path + ".")
        blk_path = m.group(1) if m else ""
        mixer_g, ffn_g = block_norms.get(blk_path, (None, None))
        try:
            parent_mod = model.get_submodule(parent_path) if parent_path else model
        except AttributeError:
            continue

        # Identify attention `(v_proj, o_proj)` pair structurally
        v_tgt = children.get("v_proj") or children.get("wv")
        o_tgt = children.get("o_proj") or children.get("out_proj") or children.get("wo")
        is_conv_parent = any(isinstance(c, nn.Conv1d) for c in parent_mod.children())

        if v_tgt is not None and o_tgt is not None and not is_conv_parent:
            v_mod: nn.Linear = v_tgt.module
            o_mod: nn.Linear = o_tgt.module
            v_out, o_in = int(v_mod.out_features), int(o_mod.in_features)
            if (o_in % v_out == 0) and not _attn_module_blocks_vo_absorption(parent_mod):
                hd = _infer_attn_head_dim(model, parent_mod, v_out, o_in)
                if hd is not None:
                    n_kv = v_out // hd
                    n_q = o_in // hd
                    rep = n_q // n_kv
                    g_in = mixer_g if (mixer_g is not None and mixer_g.numel() == v_mod.in_features) else None
                    # d_in for o_proj: GQA-expanded ||W_v[j,:]||_2
                    v_rn = v_mod.weight.detach().to(torch.float32).norm(dim=-1).reshape(n_kv, hd)
                    o_din = v_rn.unsqueeze(1).expand(n_kv, rep, hd).reshape(o_in).clamp(min=1e-4)
                    ctx.d_in_by_name[o_tgt.name] = o_din
                    ctx.attn_pairs_by_o[o_tgt.name] = AttnPairSpec(
                        v_name=v_tgt.name,
                        o_name=o_tgt.name,
                        v_module=v_mod,
                        o_module=o_mod,
                        head_dim=hd,
                        n_kv_heads=n_kv,
                        n_q_heads=n_q,
                        gamma_in=g_in,
                    )
                    ctx.upstream_of.setdefault(o_tgt.name, []).append(v_tgt.name)
                    ctx.producers.add(v_tgt.name)
            # Assign mixer_g to q/k/v input linears
            if mixer_g is not None:
                for cname, ctgt in children.items():
                    if ctgt.name == o_tgt.name:
                        continue
                    if ctgt.shape[-1] == mixer_g.numel():
                        ctx.d_in_by_name[ctgt.name] = mixer_g

        # Identify FFN `(gate_proj, up_proj, down_proj)` or `(w1, w3, w2)` pair structurally
        gate_tgt = children.get("gate_proj") or children.get("w1")
        up_tgt = children.get("up_proj") or children.get("w3")
        down_tgt = children.get("down_proj") or children.get("w2")
        if down_tgt is not None and not is_conv_parent:
            down_mod: nn.Linear = down_tgt.module
            if (
                gate_tgt is not None
                and up_tgt is not None
                and gate_tgt.shape == up_tgt.shape
                and gate_tgt.shape[0] == down_mod.in_features
            ):
                g_mod: nn.Linear = gate_tgt.module
                u_mod: nn.Linear = up_tgt.module
                g_in = ffn_g if (ffn_g is not None and ffn_g.numel() == g_mod.in_features) else None
                if g_in is not None:
                    ctx.d_in_by_name[gate_tgt.name] = g_in
                    ctx.d_in_by_name[up_tgt.name] = g_in
                # d_in for down_proj: sqrt(||W_up[j,:]||_2 * ||W_gate[j,:]||_2)
                w_u_n = u_mod.weight.detach().to(torch.float32).norm(dim=-1)
                w_g_n = g_mod.weight.detach().to(torch.float32).norm(dim=-1)
                ctx.d_in_by_name[down_tgt.name] = (w_u_n * w_g_n).sqrt().clamp(min=1e-4)

                # Strict Law-7 gate for Stein absorption & drift cancel: zero gate/up bias & no softcap
                if (not has_softcap) and (g_mod.bias is None) and (u_mod.bias is None):
                    ctx.ffn_pairs_by_down[down_tgt.name] = FFNPairSpec(
                        gate_name=gate_tgt.name,
                        up_name=up_tgt.name,
                        down_name=down_tgt.name,
                        gate_module=g_mod,
                        up_module=u_mod,
                        down_module=down_mod,
                        gamma_in=g_in,
                    )
                    ctx.upstream_of.setdefault(down_tgt.name, []).extend((gate_tgt.name, up_tgt.name))
                    ctx.producers.add(gate_tgt.name)
                    ctx.producers.add(up_tgt.name)
            elif up_tgt is not None and up_tgt.shape[0] == down_mod.in_features:
                u_mod = up_tgt.module
                if ffn_g is not None and ffn_g.numel() == u_mod.in_features:
                    ctx.d_in_by_name[up_tgt.name] = ffn_g
                ctx.d_in_by_name[down_tgt.name] = u_mod.weight.detach().to(torch.float32).norm(dim=-1).clamp(min=1e-4)

        # Hybrid gated-conv input projection: assign mixer_g if dims match
        if is_conv_parent and mixer_g is not None:
            for cname, ctgt in children.items():
                if cname in ("in_proj", "proj_in") and ctgt.shape[-1] == mixer_g.numel():
                    ctx.d_in_by_name[ctgt.name] = mixer_g

    return ctx


@torch.no_grad()
def apply_vo_residual_absorption(
    spec: AttnPairSpec,
    w_v_orig: torch.Tensor,
    w_v_hat: torch.Tensor,
    w_o_orig: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """`R4-6` Per-KV-head ridge absorption `W_v -> W_o` (`0 bpw` runtime, Law-7 Guard #6).

    Returns `(w_o_updated_f32, optional_o_bias_delta_f32)`.
    """
    dev = w_o_orig.device
    hd = spec.head_dim
    n_kv = spec.n_kv_heads
    rep = spec.n_q_heads // n_kv

    wv = w_v_orig.detach().to(device="cpu", dtype=torch.float64)
    wh = w_v_hat.detach().to(device="cpu", dtype=torch.float64)
    wo = w_o_orig.detach().to(device="cpu", dtype=torch.float64).clone()

    if spec.gamma_in is not None and spec.gamma_in.numel() == wv.shape[1]:
        g_in = spec.gamma_in.detach().to(device="cpu", dtype=torch.float64).unsqueeze(0)
        wv_g = wv * g_in
        wh_g = wh * g_in
    else:
        wv_g = wv
        wh_g = wh

    v_bias = spec.v_module.bias.detach().to(device="cpu", dtype=torch.float64) if spec.v_module.bias is not None else None
    has_o_bias = spec.o_module.bias is not None
    o_bias_delta = torch.zeros((wo.shape[0],), dtype=torch.float64) if (v_bias is not None and has_o_bias) else None

    eye_hd = torch.eye(hd, dtype=torch.float64)
    max_dev = 2.0 * math.sqrt(float(hd))

    for h in range(n_kv):
        r0 = h * hd
        r1 = r0 + hd
        wv_h = wv_g[r0:r1]
        wh_h = wh_g[r0:r1]
        # Guard #6: when v_proj has bias and o_proj has NO bias, augment solve with b_v_h so M_h b_v_h ~ b_v_h
        if v_bias is not None and not has_o_bias:
            bv_col = v_bias[r0:r1].unsqueeze(1)
            wv_h = torch.cat((wv_h, bv_col), dim=1)
            wh_h = torch.cat((wh_h, bv_col), dim=1)

        a_mat = wh_h @ wh_h.T
        b_mat = wv_h @ wh_h.T
        tr = float(a_mat.diagonal().sum().item())
        if tr <= 1e-12:
            continue
        lam = 1e-3 * (tr / float(hd))
        try:
            m_h = torch.linalg.solve(a_mat + lam * eye_hd, b_mat.T).T
        except RuntimeError:
            continue
        if (not torch.isfinite(m_h).all()) or float((m_h - eye_hd).norm().item()) > max_dev:
            continue

        for r in range(rep):
            q_h = h * rep + r
            c0 = q_h * hd
            c1 = c0 + hd
            wo_slice = wo[:, c0:c1]
            if o_bias_delta is not None and v_bias is not None:
                bv_h = v_bias[r0:r1]
                o_bias_delta += wo_slice @ (bv_h - m_h @ bv_h)
            wo[:, c0:c1] = wo_slice @ m_h

    return wo.to(device=dev, dtype=torch.float32), (
        o_bias_delta.to(device=dev, dtype=torch.float32) if o_bias_delta is not None else None
    )


@torch.no_grad()
def apply_stein_ffn_absorption(
    spec: FFNPairSpec,
    w_gate_orig: torch.Tensor,
    w_gate_hat: torch.Tensor,
    w_up_orig: torch.Tensor,
    w_up_hat: torch.Tensor,
    w_down_orig: torch.Tensor,
) -> torch.Tensor:
    """`R4-6` Zero-data Stein MMSE neuron-gain absorption `W_gate/W_up -> W_down` (`0 bpw` runtime)."""
    dev = w_down_orig.device
    wg = w_gate_orig.detach().to(device=dev, dtype=torch.float32)
    wgh = w_gate_hat.detach().to(device=dev, dtype=torch.float32)
    wu = w_up_orig.detach().to(device=dev, dtype=torch.float32)
    wuh = w_up_hat.detach().to(device=dev, dtype=torch.float32)

    if spec.gamma_in is not None and spec.gamma_in.numel() == wg.shape[1]:
        g2 = spec.gamma_in.detach().to(device=dev, dtype=torch.float32).pow(2).unsqueeze(0)
    else:
        g2 = torch.ones((1, wg.shape[1]), device=dev, dtype=torch.float32)

    a_u = ((wu * g2) * wuh).sum(dim=-1) / ((wuh * g2) * wuh).sum(dim=-1).clamp(min=1e-8)
    a_g = ((wg * g2) * wgh).sum(dim=-1) / ((wgh * g2) * wgh).sum(dim=-1).clamp(min=1e-8)
    alpha = (a_u * a_g).clamp(0.70, 1.35)
    alpha = torch.where(torch.isfinite(alpha), alpha, torch.ones_like(alpha))
    return w_down_orig.detach().to(device=dev, dtype=torch.float32) * alpha.unsqueeze(0)


@torch.no_grad()
def compute_stein_down_drift_bias(
    spec: FFNPairSpec,
    w_gate_orig: torch.Tensor,
    w_up_orig: torch.Tensor,
    w_down_orig: torch.Tensor,
    w_down_hat: torch.Tensor,
    *,
    w_gate_hat: Optional[torch.Tensor] = None,
    w_up_hat: Optional[torch.Tensor] = None,
    stein_alpha: float = 0.5,
) -> torch.Tensor:
    """`R3-4` Stein's-Lemma exact SwiGLU/GeGLU mean-drift cancel (`#403` R6b+R6c exact composition).

    Computes `alpha * (W_down @ mu_h_orig - Wh_down @ mu_h_hat)` so when `R4-6` Stein absorption
    already scaled `Wh_down` to match `Wh_gate/Wh_up`, `R3-4` cancels only true residual mean drift!
    """
    dev = w_down_orig.device
    wg = w_gate_orig.detach().to(device=dev, dtype=torch.float32)
    wu = w_up_orig.detach().to(device=dev, dtype=torch.float32)
    if spec.gamma_in is not None and spec.gamma_in.numel() == wg.shape[1]:
        g2 = spec.gamma_in.detach().to(device=dev, dtype=torch.float32).pow(2).unsqueeze(0)
    else:
        g2 = torch.ones((1, wg.shape[1]), device=dev, dtype=torch.float32)
    mu_h_orig = 0.5 * ((wg * g2) * wu).sum(dim=-1)  # [I]
    if w_gate_hat is not None and w_up_hat is not None:
        wgh = w_gate_hat.detach().to(device=dev, dtype=torch.float32)
        wuh = w_up_hat.detach().to(device=dev, dtype=torch.float32)
        mu_h_hat = 0.5 * ((wgh * g2) * wuh).sum(dim=-1)
    else:
        mu_h_hat = mu_h_orig
    mean_orig = torch.matmul(w_down_orig.detach().to(device=dev, dtype=torch.float32), mu_h_orig)
    mean_hat = torch.matmul(w_down_hat.detach().to(device=dev, dtype=torch.float32), mu_h_hat)
    delta_b = float(stein_alpha) * (mean_orig - mean_hat)
    return torch.where(torch.isfinite(delta_b), delta_b, torch.zeros_like(delta_b))
