"""Frank2 (`FRK2`) Modular Zero-Data Quantization Pipeline & Universal HF Adapter.

Canonical Law-10 Orthogonal Pipeline Order:
  1. Rung 1 (`transforms.py`): B1 (auto-gated MoE shared-mean) -> A2 (damped Ruiz)
     -> B5 (row DC centering) -> pre_row_scales (if left-rotated) -> A3 (1-sided/2-sided
     exact dyadic block-local Hadamard).
  2. Rung 2 (`gs_e8.py` or Mode-C v2 scalar):
     - `gs_e8`: Gain-Shape Nested Voronoi `E_8 / q E_8` stateless lattice codec with
       Conway-Sloane `TAU` tie-breaker & exact matched-bpw Pareto row-splitting.
     - `mode_c_v2`: H_32/dyadic + Lloyd-Max with either `ue4m3` or `D2+D3` `u4_affine`
       (4-bit centered affine micro-scales + ±1 ULP nibble MSE polish).
  3. Rung 3 (`D4` + `allocate.py`):
     - `D4`: Row-L2 variance restoration (`norm_preserve_beta`, 0 extra bytes, snapped to FP16).
     - `E1 + E2`: Universal zero-data topology convex MCKP (`enable_zero_data_allocation=True`)
       with exact boundary-tensor byte reconciliation (`±0.001 bpw`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..laws import (
    assert_finite_weight,
    classify_law5_spine_role,
)
from ..mode_c import (
    MODE_C_V2_SPECS,
    pad_to_4kib,
)
from ..mode_n import (
    UE4M3_MAX_VAL,
    decode_ue4m3,
    encode_ue4m3,
)
from .accounting import (
    ByteLedger,
    QuantMetrics,
    evaluate_quantization,
)
from .allocate import (
    compute_continuous_waterfill_bpw,
    compute_zero_data_allocation,
)
from .config import Frank2Config
from .gs_bw16 import (
    GS_BW16_PARETO_TIERS,
    GSBW16Tier,
    decode_gs_bw16_core,
    encode_gs_bw16_core,
    select_gs_bw16_matched_bpw_split,
)
from .gs_e8 import (
    GS_E8_PARETO_TIERS,
    GSE8Tier,
    decode_gs_e8_core,
    encode_gs_e8_core,
    select_gs_e8_matched_bpw_split,
)
from .invariances import (
    apply_model_chain_balance,
    apply_model_norm_fold_ruiz,
    apply_model_qres_conjugation,
    apply_model_vo_head_rotation,
    apply_softmax_temp_restore_to_qt,
    discover_softmax_temp_pairs,
    is_selective_d4_boost_target,
)
from .ldlq_graph import (
    apply_stein_ffn_absorption,
    apply_vo_residual_absorption,
    compute_stein_down_drift_bias,
    encode_gs_bw16_ldlq,
    encode_gs_e8_ldlq,
    extract_model_graph_context,
)
from .transforms import (
    apply_inverse_rotation,
    apply_row_norm_and_rotation,
    apply_rung1_precondition,
    apply_rung1_stage_pre_row,
    apply_subband_klt_inverse,
    invert_rung1_post_row,
    invert_rung1_precondition,
    parse_rotation_spec,
)
from .vr_bw16 import (
    decode_vr_bw16_core,
    encode_vr_bw16_core,
)

# Optimal N(0, 1) Lloyd-Max centroids for 1.58-bit (ternary), 2-bit, 3-bit, 4-bit.
LLOYD_MAX_GAUSSIAN_LEVELS: Dict[float, Tuple[float, ...]] = {
    1.58: (-1.2240, 0.0, 1.2240),
    2.0: (-1.5104, -0.4528, 0.4528, 1.5104),
    3.0: (-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520),
    4.0: (
        -2.7326, -2.0690, -1.6180, -1.2562,
        -0.9424, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9424,
        1.2562, 1.6180, 2.0690, 2.7326,
    ),
}

# 4-byte uint32 scalar header when a tensor stores a split_row index for matched-bpw.
SPLIT_ROW_HEADER_BYTES = 4

_GS_E8_TIER_BY_NAME: Dict[str, GSE8Tier] = {t.name: t for t in GS_E8_PARETO_TIERS}
_GS_BW16_TIER_BY_NAME: Dict[str, GSBW16Tier] = {t.name: t for t in GS_BW16_PARETO_TIERS}


def _pack_row_tier_mask(mask_bool: torch.Tensor) -> torch.Tensor:
    """Pack `[E, N]` bool mask into `[E, ceil(N/8)]` uint8 (Law 8 & Law 9 exact)."""
    e_cnt, n = int(mask_bool.shape[0]), int(mask_bool.shape[1])
    pad_n = (-n) % 8
    m = F.pad(mask_bool.to(torch.uint8), (0, pad_n), mode="constant", value=0) if pad_n else mask_bool.to(torch.uint8)
    m8 = m.reshape(e_cnt, -1, 8)
    out = m8[..., 0]
    for b in range(1, 8):
        out = out | (m8[..., b] << b)
    return out.contiguous()


def _unpack_row_tier_mask(mask_u8: torch.Tensor, n: int) -> torch.Tensor:
    """Unpack `[E, ceil(N/8)]` uint8 back into `[E, N]` bool mask."""
    e_cnt = int(mask_u8.shape[0])
    bits = torch.stack([((mask_u8 >> b) & 1).to(torch.bool) for b in range(8)], dim=-1)
    return bits.reshape(e_cnt, -1)[:, :n]


def _split_rows_by_energy(
    w_centered: torch.Tensor,
    n_hi: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """R2-12: Gather top-`n_hi` rows by `||W_row||_2^2` preserving ascending row order within each band."""
    e_cnt, n, k = int(w_centered.shape[0]), int(w_centered.shape[1]), int(w_centered.shape[2])
    dev = w_centered.device
    row_e = w_centered.pow(2).sum(dim=-1)  # [E, N]
    top_idx = torch.topk(row_e, k=int(n_hi), dim=-1, largest=True, sorted=False).indices
    mask = torch.zeros((e_cnt, n), device=dev, dtype=torch.bool).scatter_(1, top_idx, True)
    ar = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(0).expand(e_cnt, n)
    hi_idx = ar[mask].reshape(e_cnt, int(n_hi))
    lo_idx = ar[~mask].reshape(e_cnt, n - int(n_hi))
    w_hi = torch.gather(w_centered, 1, hi_idx.unsqueeze(-1).expand(e_cnt, int(n_hi), k))
    w_lo = torch.gather(w_centered, 1, lo_idx.unsqueeze(-1).expand(e_cnt, n - int(n_hi), k))
    return w_hi, w_lo, _pack_row_tier_mask(mask)


def _scatter_rows_from_mask(
    w_hi: torch.Tensor,
    w_lo: torch.Tensor,
    mask_u8: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Stateless scatter of `(w_hi, w_lo)` back to `[E, N, K]` using unpacked `row_tier_mask`."""
    e_cnt, n_hi, k = int(w_hi.shape[0]), int(w_hi.shape[1]), int(w_hi.shape[2])
    n_lo = n - n_hi
    dev = w_hi.device
    mask = _unpack_row_tier_mask(mask_u8.to(device=dev), n)
    ar = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(0).expand(e_cnt, n)
    hi_idx = ar[mask].reshape(e_cnt, n_hi)
    lo_idx = ar[~mask].reshape(e_cnt, n_lo)
    out = torch.empty((e_cnt, n, k), device=dev, dtype=torch.float32)
    out.scatter_(1, hi_idx.unsqueeze(-1).expand(e_cnt, n_hi, k), w_hi.to(torch.float32))
    out.scatter_(1, lo_idx.unsqueeze(-1).expand(e_cnt, n_lo, k), w_lo.to(torch.float32))
    return out


def _payload_bytes_per_group(bits: float, group_size: int) -> int:
    if bits == 1.58:
        full_5 = group_size // 5
        rem = group_size % 5
        return full_5 + (1 if rem > 0 else 0)
    if bits == 2.0:
        if group_size % 4 != 0:
            raise ValueError(f"2-bit packing requires group_size % 4 == 0, got {group_size}")
        return group_size // 4
    if bits == 3.0:
        if group_size % 8 != 0:
            raise ValueError(f"3-bit packing requires group_size % 8 == 0, got {group_size}")
        return 3 * (group_size // 8)
    if bits == 4.0:
        if group_size % 2 != 0:
            raise ValueError(f"4-bit packing requires group_size % 2 == 0, got {group_size}")
        return group_size // 2
    raise ValueError(f"Unsupported scalar bits={bits}; supported: 1.58, 2.0, 3.0, 4.0")


def _tier_exact_bytes(
    *,
    e_cnt: int,
    n_rows: int,
    k_pad: int,
    bits: float,
    group_size: int,
    scale_format: str,
    unit_row_scaled: bool,
) -> int:
    """Exact core bytes for `n_rows` in scalar Mode-C v2 (`ue4m3` or `u4_affine`)."""
    n_grp = k_pad // group_size
    pay_b = e_cnt * n_rows * n_grp * _payload_bytes_per_group(bits, group_size)
    if scale_format == "u4_affine":
        gsc_b = e_cnt * n_rows * ((n_grp + 1) // 2)
        rsc_b = (4 * e_cnt) if unit_row_scaled else (4 * e_cnt * n_rows)  # s_lo + s_hi FP16
    else:
        gsc_b = e_cnt * n_rows * n_grp  # 1B UE4M3 per group
        rsc_b = (2 * e_cnt) if unit_row_scaled else (2 * e_cnt * n_rows)
    return pay_b + gsc_b + rsc_b


def _pack_scalar_codes(codes: torch.Tensor, bits: float, group_size: int) -> torch.Tensor:
    """Pack `[..., G]` integer codes into `[..., payload_bytes_per_group]` uint8."""
    lead = codes.shape[:-1]
    dev = codes.device
    if bits == 2.0:
        c4 = codes.reshape(*lead, group_size // 4, 4).to(torch.uint8)
        return c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)
    if bits == 3.0:
        c8 = codes.reshape(*lead, group_size // 8, 8).to(torch.int32)
        w24 = (
            c8[..., 0]
            | (c8[..., 1] << 3)
            | (c8[..., 2] << 6)
            | (c8[..., 3] << 9)
            | (c8[..., 4] << 12)
            | (c8[..., 5] << 15)
            | (c8[..., 6] << 18)
            | (c8[..., 7] << 21)
        )
        p = torch.stack(
            (
                (w24 & 0xFF).to(torch.uint8),
                ((w24 >> 8) & 0xFF).to(torch.uint8),
                ((w24 >> 16) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        )
        return p.reshape(*lead, 3 * (group_size // 8))
    if bits == 4.0:
        c2 = codes.reshape(*lead, group_size // 2, 2).to(torch.uint8)
        return c2[..., 0] | (c2[..., 1] << 4)
    if bits == 1.58:
        full_5 = group_size // 5
        rem = group_size % 5
        pbytes = full_5 + (1 if rem > 0 else 0)
        out = torch.empty((*lead, pbytes), device=dev, dtype=torch.uint8)
        if full_5 > 0:
            c5 = codes[..., : full_5 * 5].reshape(*lead, full_5, 5).to(torch.int32)
            out[..., :full_5] = (
                c5[..., 0]
                + 3 * c5[..., 1]
                + 9 * c5[..., 2]
                + 27 * c5[..., 3]
                + 81 * c5[..., 4]
            ).to(torch.uint8)
        if rem > 0:
            tail = codes[..., full_5 * 5 :].to(torch.int32)
            acc = torch.zeros(lead, device=dev, dtype=torch.int32)
            mult = 1
            for j in range(rem):
                acc = acc + mult * tail[..., j]
                mult *= 3
            out[..., full_5] = acc.to(torch.uint8)
        return out
    raise ValueError(f"Unsupported scalar bits={bits}")


def _unpack_scalar_codes(pay: torch.Tensor, bits: float, group_size: int) -> torch.Tensor:
    """Unpack `[..., payload_bytes_per_group]` uint8 into `[..., G]` int64 codes."""
    lead = pay.shape[:-1]
    if bits == 2.0:
        p = pay.to(torch.int64)
        return torch.stack((p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3), dim=-1).reshape(*lead, group_size)
    if bits == 3.0:
        p3 = pay.reshape(*lead, group_size // 8, 3).to(torch.int64)
        w24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
        return torch.stack([(w24 >> (3 * j)) & 7 for j in range(8)], dim=-1).reshape(*lead, group_size)
    if bits == 4.0:
        p = pay.to(torch.int64)
        return torch.stack((p & 0xF, (p >> 4) & 0xF), dim=-1).reshape(*lead, group_size)
    if bits == 1.58:
        full_5 = group_size // 5
        rem = group_size % 5
        parts = []
        if full_5 > 0:
            bm = pay[..., :full_5].to(torch.int64)
            c0 = bm % 3
            r1 = bm // 3
            c1 = r1 % 3
            r2 = r1 // 3
            c2 = r2 % 3
            r3 = r2 // 3
            c3 = r3 % 3
            c4 = (r3 // 3) % 3
            parts.append(torch.stack((c0, c1, c2, c3, c4), dim=-1).reshape(*lead, full_5 * 5))
        if rem > 0:
            bt = pay[..., full_5].to(torch.int64)
            t_list = []
            r = bt
            for _ in range(rem):
                t_list.append(r % 3)
                r = r // 3
            parts.append(torch.stack(t_list, dim=-1))
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    raise ValueError(f"Unsupported scalar bits={bits}")


def _pack_u4_nibbles(u4: torch.Tensor) -> torch.Tensor:
    """Pack `[E, N, n_grp]` values in `0..15` into `[E, N, ceil(n_grp / 2)]` uint8 (Guard #5)."""
    n_grp = int(u4.shape[-1])
    if n_grp % 2 == 1:
        u4_pad = F.pad(u4.to(torch.uint8), (0, 1), mode="constant", value=0)
    else:
        u4_pad = u4.to(torch.uint8)
    pairs = u4_pad.reshape(u4.shape[0], u4.shape[1], -1, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()


def _unpack_u4_nibbles(packed: torch.Tensor, n_grp: int) -> torch.Tensor:
    """Unpack `[E, N, ceil(n_grp / 2)]` uint8 back into `[E, N, n_grp]` float32 in `0..15`."""
    p = packed.to(torch.int32)
    lo = p & 0xF
    hi = (p >> 4) & 0xF
    out = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], packed.shape[1], -1)
    return out[..., :n_grp].to(torch.float32)


def _encode_scalar_core(
    w3_rot: torch.Tensor,
    *,
    bits: float,
    group_size: int,
    scale_format: str = "ue4m3",
    scale_opt_iters: int = 2,
    align_4kib: bool = False,
    unit_row_scaled: bool = False,
) -> Tuple[Dict[str, torch.Tensor], int, int, int, int]:
    """Vectorized GPU/CPU scalar Lloyd-Max encoder on ALREADY-ROTATED `[E, N, K_pad]`.

    Supports `scale_format="ue4m3"` (Mode-C v2) and `scale_format="u4_affine"` (D2+D3).
    Returns `(tensors_dict, payload_bytes, group_scale_bytes, row_scale_bytes, pad_bytes)`.
    """
    e_cnt, n, k = int(w3_rot.shape[0]), int(w3_rot.shape[1]), int(w3_rot.shape[2])
    if k % group_size != 0:
        raise ValueError(f"k_pad={k} must be divisible by group_size={group_size}")
    if align_4kib and scale_format != "ue4m3":
        raise ValueError("align_4kib inline slab layout is only defined for scale_format='ue4m3'")

    n_grp = k // group_size
    pbytes = _payload_bytes_per_group(bits, group_size)
    dev = w3_rot.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    levels = torch.tensor(LLOYD_MAX_GAUSSIAN_LEVELS[bits], device=dev, dtype=torch.float32)
    mids = 0.5 * (levels[:-1] + levels[1:])
    zero_code = 1 if bits == 1.58 else 0

    if scale_format == "u4_affine":
        # D2 + D3: 4-bit centered affine micro-scales + FP16 (s_lo, s_hi) + ±1 ULP nibble search
        # When unit_row_scaled=True (post-H_bL), rows already share unit RMS -> [E, 1] avoids duplicate row scales!
        if unit_row_scaled:
            s_lo_fp16 = torch.empty((e_cnt, 1), device=dev, dtype=torch.float16)
            s_hi_fp16 = torch.empty((e_cnt, 1), device=dev, dtype=torch.float16)
        else:
            s_lo_fp16 = torch.empty((e_cnt, n), device=dev, dtype=torch.float16)
            s_hi_fp16 = torch.empty((e_cnt, n), device=dev, dtype=torch.float16)
        u4_packed = torch.empty((e_cnt, n, (n_grp + 1) // 2), device=dev, dtype=torch.uint8)
        payload_out = torch.empty((e_cnt, n, n_grp, pbytes), device=dev, dtype=torch.uint8)

        max_elems = 33_554_432
        e_chunk = max(1, min(e_cnt, max(1, max_elems // max(1, n * k))))
        r_chunk = max(1, min(n, max(1, max_elems // max(1, e_chunk * k))))

        for e0 in range(0, e_cnt, e_chunk):
            e1 = min(e_cnt, e0 + e_chunk)
            ce = e1 - e0

            if unit_row_scaled:
                # Tight [1%, 99.5%] quantile per expert for unit-RMS post-H_bL group scales
                exp_lo = torch.full((ce,), float("inf"), device=dev, dtype=torch.float32)
                exp_hi = torch.zeros((ce,), device=dev, dtype=torch.float32)
                for r0 in range(0, n, r_chunk):
                    r1 = min(n, r0 + r_chunk)
                    g_tmp = w3_rot[e0:e1, r0:r1, :].to(torch.float32).reshape(ce, r1 - r0, n_grp, group_size)
                    s_tmp = g_tmp.pow(2).mean(dim=-1).sqrt()
                    exp_lo = torch.minimum(exp_lo, s_tmp.amin(dim=(-1, -2)))
                    exp_hi = torch.maximum(exp_hi, s_tmp.amax(dim=(-1, -2)))
                nz_e = exp_hi > 0.0
                lo_e = exp_lo.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                hi_e = exp_hi.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                hi_e = torch.where(nz_e & (hi_e == 0.0), torch.full_like(hi_e, fp16_tiny), hi_e)
                lo_e = torch.minimum(lo_e, hi_e)
                s_lo_fp16[e0:e1, 0] = torch.where(nz_e, lo_e, torch.zeros_like(lo_e)).to(torch.float16)
                s_hi_fp16[e0:e1, 0] = torch.where(nz_e, hi_e, torch.zeros_like(hi_e)).to(torch.float16)

            for r0 in range(0, n, r_chunk):
                r1 = min(n, r0 + r_chunk)
                rn = r1 - r0
                g = w3_rot[e0:e1, r0:r1, :].to(torch.float32).reshape(ce, rn, n_grp, group_size)

                sig = g.pow(2).mean(dim=-1, keepdim=True).sqrt()
                nz_g = sig > 0.0
                for _ in range(max(1, int(scale_opt_iters))):
                    d_cur = torch.bucketize(g / torch.where(nz_g, sig, torch.ones_like(sig)), mids, right=False)
                    qc = levels[d_cur]
                    denom = qc.pow(2).sum(dim=-1, keepdim=True)
                    sig = torch.where(
                        nz_g & (denom > 0.0),
                        (g * qc).sum(dim=-1, keepdim=True) / denom.clamp(min=1e-12),
                        torch.zeros_like(sig),
                    ).clamp(min=0.0)
                    nz_g = sig > 0.0

                sig_2d = sig.squeeze(-1)  # [ce, rn, n_grp]
                if unit_row_scaled:
                    lo_b = s_lo_fp16[e0:e1, 0].to(torch.float32).unsqueeze(-1).unsqueeze(-1)  # [ce, 1, 1]
                    hi_b = s_hi_fp16[e0:e1, 0].to(torch.float32).unsqueeze(-1).unsqueeze(-1)
                else:
                    lo_raw = sig_2d.amin(dim=-1).clamp(min=0.0, max=fp16_max)
                    hi_raw = sig_2d.amax(dim=-1).clamp(min=0.0, max=fp16_max)
                    nz_row = hi_raw > 0.0
                    lo_eval = lo_raw.to(torch.float16).to(torch.float32)
                    hi_eval = hi_raw.to(torch.float16).to(torch.float32)
                    hi_eval = torch.where(nz_row & (hi_eval == 0.0), torch.full_like(hi_eval, fp16_tiny), hi_eval)
                    lo_eval = torch.minimum(lo_eval, hi_eval)
                    lo_f16 = torch.where(nz_row, lo_eval, torch.zeros_like(lo_eval)).to(torch.float16)
                    hi_f16 = torch.where(nz_row, hi_eval, torch.zeros_like(hi_eval)).to(torch.float16)
                    s_lo_fp16[e0:e1, r0:r1] = lo_f16
                    s_hi_fp16[e0:e1, r0:r1] = hi_f16
                    lo_b = lo_f16.to(torch.float32).unsqueeze(-1)  # [ce, rn, 1]
                    hi_b = hi_f16.to(torch.float32).unsqueeze(-1)

                span = (hi_b - lo_b).clamp(min=0.0)
                has_span = span > 1e-12
                safe_span = torch.where(has_span, span, torch.ones_like(span))
                u4_init = torch.where(
                    has_span,
                    torch.round(((sig_2d - lo_b) / safe_span) * 15.0).clamp(0.0, 15.0),
                    torch.zeros_like(sig_2d),
                ).to(torch.int64)

                # D3: ±1 ULP nibble MSE search (vectorized across 3 candidates)
                best_err = torch.full((ce, rn, n_grp), float("inf"), device=dev, dtype=torch.float32)
                best_u4 = u4_init
                best_codes = torch.full((ce, rn, n_grp, group_size), zero_code, device=dev, dtype=torch.int64)
                for delta in (-1, 0, 1):
                    cand_u4 = (u4_init + delta).clamp(0, 15)
                    cand_s = lo_b + (cand_u4.to(torch.float32) / 15.0) * span  # [ce, rn, n_grp]
                    nz_cs = cand_s > 0.0
                    safe_cs = torch.where(nz_cs, cand_s, torch.ones_like(cand_s)).unsqueeze(-1)
                    cand_codes = torch.bucketize(g / safe_cs, mids, right=False)
                    cand_codes = torch.where(nz_cs.unsqueeze(-1), cand_codes, torch.full_like(cand_codes, zero_code))
                    recon = levels[cand_codes] * cand_s.unsqueeze(-1)
                    err = (g - recon).pow(2).sum(dim=-1)
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_u4 = torch.where(better, cand_u4, best_u4)
                    best_codes = torch.where(better.unsqueeze(-1), cand_codes, best_codes)

                u4_packed[e0:e1, r0:r1, :] = _pack_u4_nibbles(best_u4)
                payload_out[e0:e1, r0:r1, :, :] = _pack_scalar_codes(best_codes, bits=bits, group_size=group_size)

        t_dict = {
            "payload": payload_out.contiguous(),
            "group_scales": u4_packed.contiguous(),
            "row_scales_lo": s_lo_fp16.contiguous(),
            "row_scales_hi": s_hi_fp16.contiguous(),
        }
        pay_b = int(payload_out.numel())
        gsc_b = int(u4_packed.numel())
        rsc_b = int(s_lo_fp16.numel()) * 2 + int(s_hi_fp16.numel()) * 2
        return t_dict, pay_b, gsc_b, rsc_b, 0

    # Default: scale_format == "ue4m3"
    if unit_row_scaled:
        # Left-rotated rows are already ~unit RMS: store 1 FP16 global scale per expert [E, 1]!
        row_scales_fp16 = torch.empty((e_cnt, 1), device=dev, dtype=torch.float16)
    else:
        row_scales_fp16 = torch.empty((e_cnt, n), device=dev, dtype=torch.float16)

    u8_scales_all = torch.empty((e_cnt, n, n_grp), device=dev, dtype=torch.uint8)
    unpadded_pay_per_e = n * n_grp * pbytes
    if align_4kib:
        bbytes = 1 + pbytes
        unpadded_slab_per_e = n * n_grp * bbytes
        stride_bytes = pad_to_4kib(unpadded_slab_per_e)
        payload_out = torch.zeros((e_cnt, stride_bytes), device=dev, dtype=torch.uint8)
    else:
        payload_out = torch.empty((e_cnt, n, n_grp, pbytes), device=dev, dtype=torch.uint8)

    max_elems = 33_554_432
    e_chunk = max(1, min(e_cnt, max(1, max_elems // max(1, n * k))))
    r_chunk = max(1, min(n, max(1, max_elems // max(1, e_chunk * k))))

    for e0 in range(0, e_cnt, e_chunk):
        e1 = min(e_cnt, e0 + e_chunk)
        ce = e1 - e0

        # If unit_row_scaled, compute per-expert max sig first across rows
        if unit_row_scaled:
            exp_max = torch.zeros((ce,), device=dev, dtype=torch.float32)
            for r0 in range(0, n, r_chunk):
                r1 = min(n, r0 + r_chunk)
                g_tmp = w3_rot[e0:e1, r0:r1, :].to(torch.float32).reshape(ce, r1 - r0, n_grp, group_size)
                s_tmp = g_tmp.pow(2).mean(dim=-1).sqrt().amax(dim=(-1, -2))
                exp_max = torch.maximum(exp_max, s_tmp * 1.15)
            nz_e = exp_max > 0.0
            rs_e_eval = exp_max.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
            rs_e_eval = torch.where(nz_e & (rs_e_eval == 0.0), torch.full_like(rs_e_eval, fp16_tiny), rs_e_eval)
            row_scales_fp16[e0:e1, 0] = torch.where(nz_e, rs_e_eval, torch.zeros_like(rs_e_eval)).to(torch.float16)

        for r0 in range(0, n, r_chunk):
            r1 = min(n, r0 + r_chunk)
            rn = r1 - r0
            g = w3_rot[e0:e1, r0:r1, :].to(torch.float32).reshape(ce, rn, n_grp, group_size)

            sig = g.pow(2).mean(dim=-1, keepdim=True).sqrt()
            nz_g = sig > 0.0
            for _ in range(max(1, int(scale_opt_iters))):
                d_cur = torch.bucketize(g / torch.where(nz_g, sig, torch.ones_like(sig)), mids, right=False)
                qc = levels[d_cur]
                denom = qc.pow(2).sum(dim=-1, keepdim=True)
                sig = torch.where(
                    nz_g & (denom > 0.0),
                    (g * qc).sum(dim=-1, keepdim=True) / denom.clamp(min=1e-12),
                    torch.zeros_like(sig),
                ).clamp(min=0.0)
                nz_g = sig > 0.0

            sig_2d = sig.squeeze(-1)  # [ce, rn, n_grp]
            if unit_row_scaled:
                rs_f32 = row_scales_fp16[e0:e1, 0].to(torch.float32)  # [ce]
                nz_row = (rs_f32 > 0.0).unsqueeze(-1).expand(ce, rn)
                safe_rs = torch.where(rs_f32 > 0.0, rs_f32, torch.ones_like(rs_f32)).unsqueeze(-1).unsqueeze(-1)
            else:
                row_max = sig_2d.amax(dim=-1)  # [ce, rn]
                nz_row = row_max > 0.0
                rs_eval = row_max.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                rs_eval = torch.where(nz_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
                rs_fp16 = torch.where(nz_row, rs_eval, torch.zeros_like(rs_eval)).to(torch.float16)
                row_scales_fp16[e0:e1, r0:r1] = rs_fp16
                safe_rs = torch.where(nz_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)

            u8_sc = encode_ue4m3((sig_2d / safe_rs) * UE4M3_MAX_VAL)
            u8_sc = torch.where(nz_row.unsqueeze(-1), u8_sc, torch.zeros_like(u8_sc))
            sig_q = decode_ue4m3(u8_sc) * (safe_rs / UE4M3_MAX_VAL)
            nz_sq = sig_q > 0.0
            safe_sq = torch.where(nz_sq, sig_q, torch.ones_like(sig_q)).unsqueeze(-1)

            codes = torch.bucketize(g / safe_sq, mids, right=False)
            codes = torch.where(nz_sq.unsqueeze(-1), codes, torch.full_like(codes, zero_code))
            packed_pay = _pack_scalar_codes(codes, bits=bits, group_size=group_size)

            if align_4kib:
                bbytes = 1 + pbytes
                blk = torch.cat((u8_sc.unsqueeze(-1), packed_pay), dim=-1).reshape(ce, rn * n_grp * bbytes)
                off0 = r0 * n_grp * bbytes
                off1 = r1 * n_grp * bbytes
                payload_out[e0:e1, off0:off1] = blk
            else:
                u8_scales_all[e0:e1, r0:r1, :] = u8_sc
                payload_out[e0:e1, r0:r1, :, :] = packed_pay

    rsc_b = int(row_scales_fp16.numel()) * int(row_scales_fp16.element_size())
    if align_4kib:
        bbytes = 1 + pbytes
        unpadded_slab_per_e = n * n_grp * bbytes
        stride_bytes = int(payload_out.shape[-1])
        pay_total = e_cnt * unpadded_pay_per_e
        gsc_total = e_cnt * n * n_grp
        pad_total = e_cnt * (stride_bytes - unpadded_slab_per_e)
        return {"payload": payload_out.contiguous(), "row_scales": row_scales_fp16.contiguous()}, pay_total, gsc_total, rsc_b, pad_total

    t_dict = {
        "payload": payload_out.contiguous(),
        "group_scales": u8_scales_all.contiguous(),
        "row_scales": row_scales_fp16.contiguous(),
    }
    return t_dict, int(payload_out.numel()), int(u8_scales_all.numel()), rsc_b, 0


def _decode_scalar_core(
    tensors: Dict[str, torch.Tensor],
    *,
    key_suffix: str,
    e_cnt: int,
    n: int,
    k_pad: int,
    bits: float,
    group_size: int,
    scale_format: str = "ue4m3",
    align_4kib: bool = False,
) -> torch.Tensor:
    """Stateless vectorized scalar decoder returning `[E, N, K_pad]` FP32 in rotated domain."""
    n_grp = k_pad // group_size
    pbytes = _payload_bytes_per_group(bits, group_size)
    pay_t = tensors[f"payload{key_suffix}"]
    dev = pay_t.device
    levels = torch.tensor(LLOYD_MAX_GAUSSIAN_LEVELS[bits], device=dev, dtype=torch.float32)

    if scale_format == "u4_affine":
        codes = _unpack_scalar_codes(pay_t, bits=bits, group_size=group_size)
        u4_f = _unpack_u4_nibbles(tensors[f"group_scales{key_suffix}"], n_grp)
        s_lo = tensors[f"row_scales_lo{key_suffix}"].to(device=dev, dtype=torch.float32).unsqueeze(-1)
        s_hi = tensors[f"row_scales_hi{key_suffix}"].to(device=dev, dtype=torch.float32).unsqueeze(-1)
        sig_q = s_lo + (u4_f / 15.0) * (s_hi - s_lo)
        return (levels[codes] * sig_q.unsqueeze(-1)).reshape(e_cnt, n, k_pad)

    if align_4kib:
        bbytes = 1 + pbytes
        unpadded = n * n_grp * bbytes
        blk = pay_t[:, :unpadded].reshape(e_cnt, n, n_grp, bbytes)
        u8_sc = blk[..., 0]
        pay = blk[..., 1:]
    else:
        u8_sc = tensors[f"group_scales{key_suffix}"]
        pay = pay_t
    codes = _unpack_scalar_codes(pay, bits=bits, group_size=group_size)
    row_s = tensors[f"row_scales{key_suffix}"].to(device=dev, dtype=torch.float32).unsqueeze(-1)  # [E, N or 1, 1]
    sig_q = decode_ue4m3(u8_sc) * (row_s / UE4M3_MAX_VAL)
    return (levels[codes] * sig_q.unsqueeze(-1)).reshape(e_cnt, n, k_pad)


def _select_scalar_matched_bpw_split(
    *,
    e_cnt: int,
    n: int,
    k_orig: int,
    k_pad: int,
    target_bpw: float,
    group_size: int,
    scale_format: str,
    pre_overhead_bytes: int,
    unit_row_scaled: bool,
    split_meta_bytes: int = SPLIT_ROW_HEADER_BYTES,
) -> Tuple[Tuple[float, int], Tuple[float, int], int]:
    """Solve exact `(hi_tier, lo_tier, n_hi)` row-split for scalar Mode-C v2 matching `target_bpw`."""
    tiers = [(bits, group_size) for bits in (1.58, 2.0, 3.0, 4.0)]
    num_params = e_cnt * n * k_orig
    target_core_bytes = (target_bpw * float(num_params)) / 8.0 - float(pre_overhead_bytes)

    full_bytes = [
        _tier_exact_bytes(
            e_cnt=e_cnt, n_rows=n, k_pad=k_pad, bits=b, group_size=gs,
            scale_format=scale_format, unit_row_scaled=unit_row_scaled,
        )
        for b, gs in tiers
    ]
    if target_core_bytes <= full_bytes[0]:
        return tiers[0], tiers[0], n
    if target_core_bytes >= full_bytes[-1]:
        return tiers[-1], tiers[-1], n

    lo_idx = 0
    for i in range(len(tiers) - 1):
        if full_bytes[i] <= target_core_bytes <= full_bytes[i + 1]:
            lo_idx = i
            break
    hi_idx = lo_idx + 1
    hi_b, hi_gs = tiers[hi_idx]
    lo_b, lo_gs = tiers[lo_idx]

    # Linear estimate + exact integer search
    b_lo_row = full_bytes[lo_idx] / float(max(1, n))
    b_hi_row = full_bytes[hi_idx] / float(max(1, n))
    n_hi_est = (target_core_bytes - split_meta_bytes - n * b_lo_row) / max(1e-6, b_hi_row - b_lo_row)
    cands = {0, n}
    base_i = int(round(n_hi_est))
    for delta in (-2, -1, 0, 1, 2):
        cands.add(max(0, min(n, base_i + delta)))

    best_n_hi = 0
    best_err = float("inf")
    for cand in sorted(cands):
        if cand == 0:
            tot = full_bytes[lo_idx]
        elif cand == n:
            tot = full_bytes[hi_idx]
        else:
            tot = (
                _tier_exact_bytes(
                    e_cnt=e_cnt, n_rows=cand, k_pad=k_pad, bits=hi_b, group_size=hi_gs,
                    scale_format=scale_format, unit_row_scaled=unit_row_scaled,
                )
                + _tier_exact_bytes(
                    e_cnt=e_cnt, n_rows=n - cand, k_pad=k_pad, bits=lo_b, group_size=lo_gs,
                    scale_format=scale_format, unit_row_scaled=unit_row_scaled,
                )
                + split_meta_bytes
            )
        err = abs(float(tot) - target_core_bytes)
        if err < best_err:
            best_err = err
            best_n_hi = cand
    return tiers[hi_idx], tiers[lo_idx], best_n_hi


@dataclass
class Frank2QuantizedTensor:
    """Self-contained quantized 2D `[N, K]` or 3D `[E, N, K]` tensor with exact Law-8 accounting."""

    orig_shape: Tuple[int, ...]
    padded_shape: Tuple[int, ...]
    codec: str
    config: Frank2Config
    ledger: ByteLedger
    tensors: Dict[str, torch.Tensor]
    meta: Dict[str, Any] = field(default_factory=dict)
    extra_scalar_bytes: int = 0

    def __post_init__(self) -> None:
        self.ledger.assert_matches_tensors(self.tensors.values(), extra_scalar_bytes=self.extra_scalar_bytes)

    @property
    def num_params(self) -> int:
        p = 1
        for d in self.orig_shape:
            p *= int(d)
        return p

    @property
    def total_bytes(self) -> int:
        return self.ledger.total_bytes

    @property
    def effective_bpw(self) -> float:
        return self.ledger.effective_bpw(self.num_params)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_tensor(self, dtype=dtype)

    def dequantize_expert(self, expert_idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Law-9 stateless single-expert decode for 3D `[E, N, K]` tensors."""
        if len(self.orig_shape) != 3:
            raise ValueError(f"dequantize_expert requires 3D [E, N, K] tensor, got shape {self.orig_shape}")
        e_cnt = self.orig_shape[0]
        if not (0 <= expert_idx < e_cnt):
            raise IndexError(f"expert_idx={expert_idx} out of range [0, {e_cnt})")
        per_expert_keys = self.meta.get("per_expert_keys")
        sliced_tensors = {}
        for k, v in self.tensors.items():
            if self.codec == "vr_bw16" and k == "bitstream":
                offs = self.tensors["expert_byte_offsets"]
                o0 = int(offs[expert_idx].item())
                o1 = int(offs[expert_idx + 1].item())
                sliced_tensors[k] = v[o0:o1]
                continue
            if self.codec == "vr_bw16" and k == "expert_byte_offsets":
                offs = self.tensors["expert_byte_offsets"]
                elen = int(offs[expert_idx + 1].item()) - int(offs[expert_idx].item())
                sliced_tensors[k] = torch.tensor([0, elen], device=v.device, dtype=v.dtype)
                continue
            if per_expert_keys is not None:
                is_per_expert = k in per_expert_keys
            else:
                is_per_expert = (
                    v.ndim >= 1
                    and v.shape[0] == e_cnt
                    and not k.startswith("shared_")
                )
            if is_per_expert:
                sliced_tensors[k] = v[expert_idx : expert_idx + 1]
            else:
                sliced_tensors[k] = v
        e_qt = Frank2QuantizedTensor.__new__(Frank2QuantizedTensor)
        e_qt.orig_shape = (1, self.orig_shape[1], self.orig_shape[2])
        e_qt.padded_shape = (1, self.padded_shape[1], self.padded_shape[2])
        e_qt.codec = self.codec
        e_qt.config = self.config
        e_qt.ledger = self.ledger
        e_qt.tensors = sliced_tensors
        e_qt.meta = self.meta
        e_qt.extra_scalar_bytes = self.extra_scalar_bytes
        return dequantize_tensor(e_qt, dtype=dtype)[0]


def _pad_last_dim_to_multiple(w3: torch.Tensor, mult: int) -> Tuple[torch.Tensor, int]:
    k = int(w3.shape[-1])
    rem = k % mult
    if rem == 0:
        return w3, 0
    pad_k = mult - rem
    return F.pad(w3, (0, pad_k), mode="constant", value=0.0), pad_k


def _apply_d4_norm_preserve(
    qt: Frank2QuantizedTensor,
    w_pre_rot: torch.Tensor,
    beta: float,
    *,
    w_pre_rot_hi: Optional[torch.Tensor] = None,
    w_pre_rot_lo: Optional[torch.Tensor] = None,
) -> None:
    """D4: In-place row-L2 variance restoration (`0` extra bytes, snapped to stored FP16; Guard #4)."""
    if beta <= 0.0:
        return
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    def _compute_mult(ref_t: torch.Tensor, hat_t: torch.Tensor) -> torch.Tensor:
        ref_norm = ref_t.to(torch.float32).norm(dim=-1)
        hat_norm = hat_t.to(torch.float32).norm(dim=-1)
        valid = (ref_norm > 0.0) & (hat_norm > 1e-8)
        eta = torch.where(valid, ref_norm / hat_norm.clamp(min=1e-8), torch.ones_like(ref_norm)).clamp(0.5, 2.0)
        return eta.pow(float(beta))

    def _scale_fp16_inplace(t: torch.Tensor, factor: torch.Tensor) -> None:
        nz = t != 0
        scaled = (t.to(torch.float32) * factor).clamp(min=0.0, max=fp16_max)
        snapped = scaled.to(torch.float16)
        snapped = torch.where(nz & (snapped == 0), torch.full_like(snapped, fp16_tiny), snapped)
        t.copy_(snapped)

    # Band-split R2-12 case: each band has its own inverse rotation & pre_row_scales_{hi,lo}
    if qt.meta.get("energy_row_split", False) and w_pre_rot_hi is not None and w_pre_rot_lo is not None:
        w_rot_hi, w_rot_lo = _decode_split_core_halves(qt)
        m_hi = apply_inverse_rotation(w_rot_hi, str(qt.meta["rotation"]), int(qt.meta["rotation_seed"]))
        m_lo = apply_inverse_rotation(w_rot_lo, str(qt.meta["rotation"]), int(qt.meta["rotation_seed"]))
        mult_hi = _compute_mult(w_pre_rot_hi, m_hi)
        mult_lo = _compute_mult(w_pre_rot_lo, m_lo)
        if qt.meta.get("has_pre_row_scales", False):
            _scale_fp16_inplace(qt.tensors["pre_row_scales_hi"], mult_hi)
            _scale_fp16_inplace(qt.tensors["pre_row_scales_lo"], mult_lo)
        elif "row_scales_hi" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales_hi"], mult_hi)
            _scale_fp16_inplace(qt.tensors["row_scales_lo"], mult_lo)
        elif "row_scales_lo_hi" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales_lo_hi"], mult_hi)
            _scale_fp16_inplace(qt.tensors["row_scales_hi_hi"], mult_hi)
            _scale_fp16_inplace(qt.tensors["row_scales_lo_lo"], mult_lo)
            _scale_fp16_inplace(qt.tensors["row_scales_hi_lo"], mult_lo)
        return

    w_rot_hat = _decode_core_only(qt)
    if qt.meta.get("subband_klt_applied", False):
        b_l, _ = parse_rotation_spec(str(qt.meta["rotation"]))
        m_hat = apply_subband_klt_inverse(
            w_rot_hat,
            qt.tensors["shared_q_sub"],
            b_l=b_l,
            rotation_seed=int(qt.meta["rotation_seed"]),
        )
    else:
        m_hat = apply_inverse_rotation(
            w_rot_hat,
            rotation=str(qt.meta["rotation"]),
            rotation_seed=int(qt.meta["rotation_seed"]),
        )
    mult = _compute_mult(w_pre_rot, m_hat)

    if qt.meta.get("has_pre_row_scales", False):
        _scale_fp16_inplace(qt.tensors["pre_row_scales"], mult)
        return

    if qt.codec in ("mode_c_v2_single", "gs_e8_single", "gs_bw16_single", "vr_bw16"):
        if "row_scales" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales"], mult)
        elif "row_scales_lo" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales_lo"], mult)
            _scale_fp16_inplace(qt.tensors["row_scales_hi"], mult)
    elif qt.codec in ("mode_c_v2_split", "gs_e8_split", "gs_bw16_split"):
        n_hi = int(qt.meta["split_row"])
        if "row_scales_hi" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales_hi"], mult[:, :n_hi])
            _scale_fp16_inplace(qt.tensors["row_scales_lo"], mult[:, n_hi:])
        elif "row_scales_lo_hi" in qt.tensors:
            _scale_fp16_inplace(qt.tensors["row_scales_lo_hi"], mult[:, :n_hi])
            _scale_fp16_inplace(qt.tensors["row_scales_hi_hi"], mult[:, :n_hi])
            _scale_fp16_inplace(qt.tensors["row_scales_lo_lo"], mult[:, n_hi:])
            _scale_fp16_inplace(qt.tensors["row_scales_hi_lo"], mult[:, n_hi:])


def _apply_affine_row_polish(
    qt: Frank2QuantizedTensor,
    w_centered: torch.Tensor,
    beta: float,
) -> bool:
    """`R9-2 + R9-4` Exact `0`-extra-byte post-quant `(r_fp16*, mu_fp16*)` zero-DC affine polish (Law 11!).

    Replaces standard `_apply_d4_norm_preserve` when enabled (single-source variance restoration!).
    Guard #1 (#445): runs ONLY when `has_pre_row_scales=True` and not `energy_row_split` / `lowrank_applied`,
    never adds `row_mean` when `centering_applied=False`, and snaps `r_fp16*` FIRST then computes `mu_fp16*`
    for exact zero row-mean DC error to FP16!
    """
    if (
        (not qt.meta.get("has_pre_row_scales", False))
        or qt.meta.get("energy_row_split", False)
        or qt.meta.get("lowrank_applied", False)
        or ("pre_row_scales" not in qt.tensors)
    ):
        return False

    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    w_rot_hat = _decode_core_only(qt)
    if qt.meta.get("subband_klt_applied", False):
        b_l, _ = parse_rotation_spec(str(qt.meta["rotation"]))
        m_hat = apply_subband_klt_inverse(
            w_rot_hat,
            qt.tensors["shared_q_sub"],
            b_l=b_l,
            rotation_seed=int(qt.meta["rotation_seed"]),
        )
    else:
        m_hat = apply_inverse_rotation(
            w_rot_hat,
            rotation=str(qt.meta["rotation"]),
            rotation_seed=int(qt.meta["rotation_seed"]),
        )

    centering_applied = bool(qt.meta.get("centering_applied", False))
    if centering_applied and "row_mean" in qt.tensors:
        mu_old = qt.tensors["row_mean"].to(device=m_hat.device, dtype=torch.float32)
        w_col = w_centered.to(device=m_hat.device, dtype=torch.float32) + mu_old.unsqueeze(-1)
        w_bar = w_col.mean(dim=-1)
        m_bar = m_hat.mean(dim=-1)
        dw = w_col - w_bar.unsqueeze(-1)
        dm = m_hat - m_bar.unsqueeze(-1)
        den = dm.pow(2).sum(dim=-1)
        r_ls = torch.where(den > 1e-12, (dw * dm).sum(dim=-1) / den.clamp(min=1e-12), torch.zeros_like(den)).clamp(min=0.0)
        if beta > 0.0:
            dw_rms = dw.pow(2).mean(dim=-1).sqrt()
            dm_rms = dm.pow(2).mean(dim=-1).sqrt()
            eta = (dw_rms / (r_ls * dm_rms).clamp(min=1e-8)).clamp(min=0.5, max=2.0)
            eta = torch.where((r_ls > 0.0) & (dw_rms > 0.0), eta, torch.ones_like(eta))
            r_new_f = r_ls * eta.pow(float(beta))
        else:
            r_new_f = r_ls
        r_new = r_new_f.clamp(min=0.0, max=fp16_max).to(torch.float16)
        r_new = torch.where((r_new_f > 0.0) & (r_new == 0), torch.full_like(r_new, fp16_tiny), r_new)
        mu_new = (w_bar - r_new.to(torch.float32) * m_bar).clamp(min=-fp16_max, max=fp16_max).to(torch.float16)
        qt.tensors["pre_row_scales"].copy_(r_new.to(device=qt.tensors["pre_row_scales"].device))
        qt.tensors["row_mean"].copy_(mu_new.to(device=qt.tensors["row_mean"].device))
    else:
        w_col = w_centered.to(device=m_hat.device, dtype=torch.float32)
        den = m_hat.pow(2).sum(dim=-1)
        r_ls = torch.where(den > 1e-12, (w_col * m_hat).sum(dim=-1) / den.clamp(min=1e-12), torch.zeros_like(den)).clamp(min=0.0)
        if beta > 0.0:
            w_rms = w_col.pow(2).mean(dim=-1).sqrt()
            m_rms = m_hat.pow(2).mean(dim=-1).sqrt()
            eta = (w_rms / (r_ls * m_rms).clamp(min=1e-8)).clamp(min=0.5, max=2.0)
            eta = torch.where((r_ls > 0.0) & (w_rms > 0.0), eta, torch.ones_like(eta))
            r_new_f = r_ls * eta.pow(float(beta))
        else:
            r_new_f = r_ls
        r_new = r_new_f.clamp(min=0.0, max=fp16_max).to(torch.float16)
        r_new = torch.where((r_new_f > 0.0) & (r_new == 0), torch.full_like(r_new, fp16_tiny), r_new)
        qt.tensors["pre_row_scales"].copy_(r_new.to(device=qt.tensors["pre_row_scales"].device))
    return True


def quantize_tensor(
    weight: torch.Tensor,
    cfg: Frank2Config,
    *,
    d_in: Optional[torch.Tensor] = None,
) -> Frank2QuantizedTensor:
    """Zero-data encode a 2D `[N, K]` or 3D `[E, N, K]` weight tensor with exact Law-8 accounting.

    Optional `d_in` (`[K]`) supplies zero-data column salience for `R3-5` Block-16/8 `H_rot` LDLQ
    (`enable_proxy_ldlq=True`, 0 bpw runtime, Law-2 stateless decode).
    """
    assert_finite_weight(weight, "weight")
    if weight.ndim not in (2, 3):
        raise ValueError(f"Frank2 expects 2D [N, K] or 3D [E, N, K] tensor, got shape {tuple(weight.shape)}")

    orig_shape = tuple(int(d) for d in weight.shape)
    w3 = weight.unsqueeze(0) if weight.ndim == 2 else weight
    e_cnt, n, k_orig = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])

    rotation = "h32" if cfg.base_codec == "mode_c_v2_preset" else cfg.rotation
    b_l, _ = parse_rotation_spec(rotation)
    unit_row_scaled = b_l > 0

    use_vr_bw16 = (cfg.base_codec == "vr_bw16") or (cfg.quantizer == "vr_bw16")
    use_gs_bw16 = (not use_vr_bw16) and ((cfg.base_codec == "gs_bw16") or (cfg.quantizer == "gs_bw16"))
    use_gs_e8 = (not use_vr_bw16) and (not use_gs_bw16) and ((cfg.base_codec == "gs_e8") or (cfg.quantizer == "gs_e8"))

    if use_vr_bw16:
        codec_floor_bpw = 1.15
    elif use_gs_bw16:
        codec_floor_bpw = 1.84
    elif use_gs_e8:
        codec_floor_bpw = 2.02
    else:
        codec_floor_bpw = 1.78
    max_moe_mean_bpw = max(0.0, float(cfg.target_bpw) - codec_floor_bpw) if cfg.match_target_bpw else None

    # --- Rung 1 Stage 1 (pre-row): B1 -> R2-4 (MoE subspace) -> R6-5 (RD-gated low-rank) -> A2 -> B5 ---
    (
        w_centered,
        pre_tensors,
        pre_expert_keys,
        shared_mean_bytes,
        lowrank_svd_bytes,
        pre_tmeta_bytes,
        moe_mean_applied,
        moe_subspace_applied,
        lowrank_applied,
        ruiz_applied,
        centering_applied,
    ) = apply_rung1_stage_pre_row(
        w3,
        orig_ndim=weight.ndim,
        enable_moe_shared_mean=cfg.enable_moe_shared_mean,
        moe_shared_mean_dtype=cfg.moe_shared_mean_dtype,
        max_moe_mean_bpw=max_moe_mean_bpw,
        enable_moe_aligned_subspace=cfg.enable_moe_aligned_subspace,
        moe_subspace_rank=cfg.moe_subspace_rank,
        enable_lowrank_residual=cfg.enable_lowrank_residual,
        lowrank_rank=cfg.lowrank_rank,
        enable_ruiz_equilibration=cfg.enable_ruiz_equilibration,
        ruiz_iters=cfg.ruiz_iters,
        ruiz_p=cfg.ruiz_p,
        ruiz_scale_dtype=cfg.ruiz_scale_dtype,
        enable_channel_centering=cfg.enable_channel_centering,
        auto_gate_precond=cfg.auto_gate_precond,
        auto_gate_centering=cfg.auto_gate_centering,
    )
    pre_row_scale_bytes = (2 * e_cnt * n) if unit_row_scaled else 0
    pre_overhead_bytes = shared_mean_bytes + lowrank_svd_bytes + pre_tmeta_bytes + pre_row_scale_bytes
    mask_bytes = e_cnt * ((n + 7) // 8)
    split_meta_bytes = mask_bytes if cfg.enable_energy_row_split else SPLIT_ROW_HEADER_BYTES

    # R3-5 / R6-1 LDLQ salience vector (R6-1 ruiz_only passes d_in=None from quantize_model -> d_eff = c_fp16 ONLY!)
    if d_in is not None:
        use_ldlq = bool(cfg.enable_proxy_ldlq)
        d_in_eff = d_in
    else:
        use_ldlq = bool(cfg.enable_proxy_ldlq) and ruiz_applied
        d_in_eff = torch.ones((k_orig,), device=w3.device, dtype=torch.float32)
    c_ruiz_t = pre_tensors.get("ruiz_col_scales") if ruiz_applied else None

    def _encode_bw16_dispatch(w_pad_in: torch.Tensor, tier_in: GSBW16Tier) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if use_ldlq:
            return encode_gs_bw16_ldlq(
                w_pad_in,
                tier=tier_in,
                k_orig=k_orig,
                rotation=rotation,
                d_in=d_in_eff,
                c_ruiz=c_ruiz_t,
                ldlq_damp=cfg.ldlq_damp,
                unit_row_scaled=unit_row_scaled,
            )
        return encode_gs_bw16_core(w_pad_in, tier=tier_in, unit_row_scaled=unit_row_scaled)

    def _encode_e8_dispatch(w_pad_in: torch.Tensor, tier_in: GSE8Tier) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if use_ldlq:
            return encode_gs_e8_ldlq(
                w_pad_in,
                tier=tier_in,
                k_orig=k_orig,
                rotation=rotation,
                d_in=d_in_eff,
                c_ruiz=c_ruiz_t,
                ldlq_damp=cfg.ldlq_damp,
                unit_row_scaled=unit_row_scaled,
            )
        return encode_gs_e8_core(w_pad_in, tier=tier_in, unit_row_scaled=unit_row_scaled)

    def _finish_single_rotation() -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[str], int, int, bool]:
        w_rot, w_pre_rot, r_fp16, q_sub_fp16 = apply_row_norm_and_rotation(
            w_centered,
            rotation=rotation,
            rotation_seed=cfg.rotation_seed,
            row_norm_p=cfg.row_norm_p,
            enable_subband_klt=cfg.enable_subband_klt,
        )
        t_out = dict(pre_tensors)
        pk_out = list(pre_expert_keys)
        rs_b = 0
        klt_b = 0
        klt_applied = False
        if r_fp16 is not None:
            t_out["pre_row_scales"] = r_fp16
            pk_out.append("pre_row_scales")
            rs_b = int(r_fp16.numel()) * int(r_fp16.element_size())
        if q_sub_fp16 is not None:
            t_out["shared_q_sub"] = q_sub_fp16
            klt_b = int(q_sub_fp16.numel()) * int(q_sub_fp16.element_size())
            klt_applied = True
        return w_rot, w_pre_rot, t_out, pk_out, rs_b, klt_b, klt_applied

    def _finish_post_quant_polish(qt_obj: Frank2QuantizedTensor, w_pre_ref: torch.Tensor) -> None:
        if cfg.enable_affine_row_polish:
            if _apply_affine_row_polish(qt_obj, w_centered, cfg.norm_preserve_beta):
                return
        if cfg.norm_preserve_beta > 0.0:
            _apply_d4_norm_preserve(qt_obj, w_pre_ref, cfg.norm_preserve_beta)

    def _prepare_split_halves(
        n_hi: int,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        Dict[str, torch.Tensor], List[str], int, int, int, bool,
    ]:
        """Prepare `(w_rot_hi, w_rot_lo, w_pre_hi, w_pre_lo, tensors, per_expert_keys, pre_rs_b, split_tmeta_b, extra_scalar_b, is_energy)`."""
        t_out = dict(pre_tensors)
        pk_out = list(pre_expert_keys)
        if cfg.enable_energy_row_split:
            w_hi_c, w_lo_c, mask_u8 = _split_rows_by_energy(w_centered, n_hi)
            w_rot_hi, w_pre_hi, r_hi, _ = apply_row_norm_and_rotation(
                w_hi_c, rotation=rotation, rotation_seed=cfg.rotation_seed, row_norm_p=cfg.row_norm_p
            )
            w_rot_lo, w_pre_lo, r_lo, _ = apply_row_norm_and_rotation(
                w_lo_c, rotation=rotation, rotation_seed=cfg.rotation_seed, row_norm_p=cfg.row_norm_p
            )
            t_out["row_tier_mask"] = mask_u8
            pk_out.append("row_tier_mask")
            rs_b = 0
            if r_hi is not None and r_lo is not None:
                t_out["pre_row_scales_hi"] = r_hi
                t_out["pre_row_scales_lo"] = r_lo
                pk_out.extend(("pre_row_scales_hi", "pre_row_scales_lo"))
                rs_b = int(r_hi.numel()) * 2 + int(r_lo.numel()) * 2
            return w_rot_hi, w_rot_lo, w_pre_hi, w_pre_lo, t_out, pk_out, rs_b, int(mask_u8.numel()), 0, True

        w_rot, w_pre_rot, r_fp16, _ = apply_row_norm_and_rotation(
            w_centered, rotation=rotation, rotation_seed=cfg.rotation_seed, row_norm_p=cfg.row_norm_p
        )
        rs_b = 0
        if r_fp16 is not None:
            t_out["pre_row_scales"] = r_fp16
            pk_out.append("pre_row_scales")
            rs_b = int(r_fp16.numel()) * 2
        return (
            w_rot[:, :n_hi, :], w_rot[:, n_hi:, :],
            w_pre_rot[:, :n_hi, :], w_pre_rot[:, n_hi:, :],
            t_out, pk_out, rs_b, SPLIT_ROW_HEADER_BYTES, SPLIT_ROW_HEADER_BYTES, False,
        )

    # =========================================================================
    # Branch -1: Rung 7 VR-BW16 Row-Parallel Entropy-Coded Uniform s * Λ_16
    # =========================================================================
    if use_vr_bw16:
        k_pad = ((k_orig + 15) // 16) * 16
        pad_k = k_pad - k_orig
        w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
        w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
        vr_t, pay_b, core_rsc_b, vr_meta_b = encode_vr_bw16_core(
            w_pad,
            k_orig=k_orig,
            target_bpw=cfg.target_bpw,
            pre_overhead_bytes=shared_mean_bytes + lowrank_svd_bytes + pre_tmeta_bytes + rs_b + klt_b,
            unit_row_scaled=unit_row_scaled,
            vr_context_split=cfg.vr_context_split,
            vr_delta_row_lens=cfg.vr_delta_row_lens,
            vr_bayes_centroids=cfg.vr_bayes_centroids,
        )
        tensors.update(vr_t)
        per_expert_keys.append("row_byte_lens")
        if "row_scales" in vr_t:
            per_expert_keys.append("row_scales")
        ledger = ByteLedger(
            weight_payload_bytes=pay_b,
            row_scale_bytes=rs_b + core_rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + klt_b + vr_meta_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="vr_bw16",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "has_pre_row_scales": unit_row_scaled,
                "subband_klt_applied": klt_applied,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": False,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=0,
        )
        _finish_post_quant_polish(qt, w_pre_rot)
        return qt

    # =========================================================================
    # Branch 0: Rung 4 GS-BW16 Stateless 16D Barnes-Wall Lattice Codec
    # =========================================================================
    if use_gs_bw16:
        k_pad = ((k_orig + 15) // 16) * 16
        pad_k = k_pad - k_orig

        if not cfg.match_target_bpw:
            tier = (
                _GS_BW16_TIER_BY_NAME[cfg.gs_e8_tier]
                if (cfg.gs_e8_tier is not None and cfg.gs_e8_tier in _GS_BW16_TIER_BY_NAME)
                else min(GS_BW16_PARETO_TIERS, key=lambda t: abs(t.payload_bpw - cfg.target_bpw))
            )
            w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
            w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
            pay, s_tbl, rsc = _encode_bw16_dispatch(w_pad, tier)
            tensors["payload"] = pay
            per_expert_keys.append("payload")
            tensors["shared_s_table"] = s_tbl
            core_rsc_b = 0
            if rsc is not None:
                tensors["row_scales"] = rsc
                per_expert_keys.append("row_scales")
                core_rsc_b = int(rsc.numel()) * 2
            ledger = ByteLedger(
                weight_payload_bytes=int(pay.numel()),
                row_scale_bytes=rs_b + core_rsc_b,
                shared_mean_bytes=shared_mean_bytes,
                lowrank_svd_bytes=lowrank_svd_bytes,
                transform_meta_bytes=pre_tmeta_bytes + klt_b + int(s_tbl.numel()) * 2,
            )
            qt = Frank2QuantizedTensor(
                orig_shape=orig_shape,
                padded_shape=(e_cnt, n, k_pad),
                codec="gs_bw16_single",
                config=cfg,
                ledger=ledger,
                tensors=tensors,
                meta={
                    "q": tier.q,
                    "k_s": tier.k_s,
                    "bits_per_16w": tier.bits_per_16w,
                    "tier_name": tier.name,
                    "rotation": rotation,
                    "rotation_seed": cfg.rotation_seed,
                    "has_pre_row_scales": unit_row_scaled,
                    "subband_klt_applied": klt_applied,
                    "moe_mean_applied": moe_mean_applied,
                    "moe_subspace_applied": moe_subspace_applied,
                    "lowrank_applied": lowrank_applied,
                    "ruiz_applied": ruiz_applied,
                    "centering_applied": centering_applied,
                    "energy_row_split": False,
                    "pad_k": pad_k,
                    "per_expert_keys": tuple(per_expert_keys),
                },
                extra_scalar_bytes=0,
            )
            _finish_post_quant_polish(qt, w_pre_rot)
            return qt

        hi_tier, lo_tier, n_hi = select_gs_bw16_matched_bpw_split(
            e_cnt=e_cnt,
            n=n,
            k_orig=k_orig,
            k_pad=k_pad,
            target_bpw=cfg.target_bpw,
            pre_overhead_bytes=pre_overhead_bytes,
            unit_row_scaled=unit_row_scaled,
            split_meta_bytes=split_meta_bytes,
        )
        if n_hi == n or n_hi == 0:
            tier = hi_tier if n_hi == n else lo_tier
            w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
            w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
            pay, s_tbl, rsc = _encode_bw16_dispatch(w_pad, tier)
            tensors["payload"] = pay
            per_expert_keys.append("payload")
            tensors["shared_s_table"] = s_tbl
            core_rsc_b = 0
            if rsc is not None:
                tensors["row_scales"] = rsc
                per_expert_keys.append("row_scales")
                core_rsc_b = int(rsc.numel()) * 2
            ledger = ByteLedger(
                weight_payload_bytes=int(pay.numel()),
                row_scale_bytes=rs_b + core_rsc_b,
                shared_mean_bytes=shared_mean_bytes,
                lowrank_svd_bytes=lowrank_svd_bytes,
                transform_meta_bytes=pre_tmeta_bytes + klt_b + int(s_tbl.numel()) * 2,
            )
            qt = Frank2QuantizedTensor(
                orig_shape=orig_shape,
                padded_shape=(e_cnt, n, k_pad),
                codec="gs_bw16_single",
                config=cfg,
                ledger=ledger,
                tensors=tensors,
                meta={
                    "q": tier.q,
                    "k_s": tier.k_s,
                    "bits_per_16w": tier.bits_per_16w,
                    "tier_name": tier.name,
                    "rotation": rotation,
                    "rotation_seed": cfg.rotation_seed,
                    "has_pre_row_scales": unit_row_scaled,
                    "subband_klt_applied": klt_applied,
                    "moe_mean_applied": moe_mean_applied,
                    "moe_subspace_applied": moe_subspace_applied,
                    "lowrank_applied": lowrank_applied,
                    "ruiz_applied": ruiz_applied,
                    "centering_applied": centering_applied,
                    "energy_row_split": False,
                    "pad_k": pad_k,
                    "per_expert_keys": tuple(per_expert_keys),
                },
                extra_scalar_bytes=0,
            )
            _finish_post_quant_polish(qt, w_pre_rot)
            return qt

        (
            w_rot_hi, w_rot_lo, w_pre_hi, w_pre_lo,
            tensors, per_expert_keys, rs_b, sp_meta_b, extra_sc_b, is_energy,
        ) = _prepare_split_halves(n_hi)
        w_pad_hi = F.pad(w_rot_hi, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_hi
        w_pad_lo = F.pad(w_rot_lo, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_lo
        pay_hi, st_hi, rsc_hi = _encode_bw16_dispatch(w_pad_hi, hi_tier)
        pay_lo, st_lo, rsc_lo = _encode_bw16_dispatch(w_pad_lo, lo_tier)
        tensors["payload_hi"] = pay_hi
        tensors["payload_lo"] = pay_lo
        per_expert_keys.extend(("payload_hi", "payload_lo"))
        tensors["shared_s_table_hi"] = st_hi
        tensors["shared_s_table_lo"] = st_lo
        core_rsc_b = 0
        if rsc_hi is not None and rsc_lo is not None:
            tensors["row_scales_hi"] = rsc_hi
            tensors["row_scales_lo"] = rsc_lo
            per_expert_keys.extend(("row_scales_hi", "row_scales_lo"))
            core_rsc_b = int(rsc_hi.numel()) * 2 + int(rsc_lo.numel()) * 2
        st_bytes = int(st_hi.numel()) * 2 + int(st_lo.numel()) * 2
        ledger = ByteLedger(
            weight_payload_bytes=int(pay_hi.numel()) + int(pay_lo.numel()),
            row_scale_bytes=rs_b + core_rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + st_bytes + sp_meta_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="gs_bw16_split",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "split_row": int(n_hi),
                "hi_q": hi_tier.q,
                "hi_k_s": hi_tier.k_s,
                "hi_bits_per_16w": hi_tier.bits_per_16w,
                "hi_tier_name": hi_tier.name,
                "lo_q": lo_tier.q,
                "lo_k_s": lo_tier.k_s,
                "lo_bits_per_16w": lo_tier.bits_per_16w,
                "lo_tier_name": lo_tier.name,
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "has_pre_row_scales": unit_row_scaled,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": is_energy,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=extra_sc_b,
        )
        if cfg.norm_preserve_beta > 0.0:
            if is_energy:
                _apply_d4_norm_preserve(qt, w_centered, cfg.norm_preserve_beta, w_pre_rot_hi=w_pre_hi, w_pre_rot_lo=w_pre_lo)
            else:
                _apply_d4_norm_preserve(qt, torch.cat((w_pre_hi, w_pre_lo), dim=1), cfg.norm_preserve_beta)
        return qt

    # =========================================================================
    # Branch A: Rung 2 GS-E8 Stateless Lattice Codec
    # =========================================================================
    if use_gs_e8:
        k_pad = ((k_orig + 7) // 8) * 8
        pad_k = k_pad - k_orig

        if not cfg.match_target_bpw:
            if cfg.gs_e8_tier is not None and cfg.gs_e8_tier in _GS_E8_TIER_BY_NAME:
                tier = _GS_E8_TIER_BY_NAME[cfg.gs_e8_tier]
            else:
                tier = min(GS_E8_PARETO_TIERS, key=lambda t: abs(t.payload_bpw - cfg.target_bpw))
            w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
            w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
            pay, s_tbl, rsc = _encode_e8_dispatch(w_pad, tier)
            tensors["payload"] = pay
            per_expert_keys.append("payload")
            tensors["shared_s_table"] = s_tbl
            core_rsc_b = 0
            if rsc is not None:
                tensors["row_scales"] = rsc
                per_expert_keys.append("row_scales")
                core_rsc_b = int(rsc.numel()) * int(rsc.element_size())
            ledger = ByteLedger(
                weight_payload_bytes=int(pay.numel()),
                row_scale_bytes=rs_b + core_rsc_b,
                shared_mean_bytes=shared_mean_bytes,
                lowrank_svd_bytes=lowrank_svd_bytes,
                transform_meta_bytes=pre_tmeta_bytes + klt_b + int(s_tbl.numel()) * int(s_tbl.element_size()),
            )
            qt = Frank2QuantizedTensor(
                orig_shape=orig_shape,
                padded_shape=(e_cnt, n, k_pad),
                codec="gs_e8_single",
                config=cfg,
                ledger=ledger,
                tensors=tensors,
                meta={
                    "q": tier.q,
                    "k_s": tier.k_s,
                    "bits_per_8w": tier.bits_per_8w,
                    "tier_name": tier.name,
                    "rotation": rotation,
                    "rotation_seed": cfg.rotation_seed,
                    "has_pre_row_scales": unit_row_scaled,
                    "subband_klt_applied": klt_applied,
                    "moe_mean_applied": moe_mean_applied,
                    "moe_subspace_applied": moe_subspace_applied,
                    "lowrank_applied": lowrank_applied,
                    "ruiz_applied": ruiz_applied,
                    "centering_applied": centering_applied,
                    "energy_row_split": False,
                    "pad_k": pad_k,
                    "per_expert_keys": tuple(per_expert_keys),
                },
                extra_scalar_bytes=0,
            )
            _finish_post_quant_polish(qt, w_pre_rot)
            return qt

        hi_tier, lo_tier, n_hi = select_gs_e8_matched_bpw_split(
            e_cnt=e_cnt,
            n=n,
            k_orig=k_orig,
            k_pad=k_pad,
            target_bpw=cfg.target_bpw,
            pre_overhead_bytes=pre_overhead_bytes,
            unit_row_scaled=unit_row_scaled,
            split_header_bytes=split_meta_bytes,
        )
        if n_hi == n or n_hi == 0:
            tier = hi_tier if n_hi == n else lo_tier
            w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
            w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
            pay, s_tbl, rsc = _encode_e8_dispatch(w_pad, tier)
            tensors["payload"] = pay
            per_expert_keys.append("payload")
            tensors["shared_s_table"] = s_tbl
            core_rsc_b = 0
            if rsc is not None:
                tensors["row_scales"] = rsc
                per_expert_keys.append("row_scales")
                core_rsc_b = int(rsc.numel()) * int(rsc.element_size())
            ledger = ByteLedger(
                weight_payload_bytes=int(pay.numel()),
                row_scale_bytes=rs_b + core_rsc_b,
                shared_mean_bytes=shared_mean_bytes,
                lowrank_svd_bytes=lowrank_svd_bytes,
                transform_meta_bytes=pre_tmeta_bytes + klt_b + int(s_tbl.numel()) * int(s_tbl.element_size()),
            )
            qt = Frank2QuantizedTensor(
                orig_shape=orig_shape,
                padded_shape=(e_cnt, n, k_pad),
                codec="gs_e8_single",
                config=cfg,
                ledger=ledger,
                tensors=tensors,
                meta={
                    "q": tier.q,
                    "k_s": tier.k_s,
                    "bits_per_8w": tier.bits_per_8w,
                    "tier_name": tier.name,
                    "rotation": rotation,
                    "rotation_seed": cfg.rotation_seed,
                    "has_pre_row_scales": unit_row_scaled,
                    "subband_klt_applied": klt_applied,
                    "moe_mean_applied": moe_mean_applied,
                    "moe_subspace_applied": moe_subspace_applied,
                    "lowrank_applied": lowrank_applied,
                    "ruiz_applied": ruiz_applied,
                    "centering_applied": centering_applied,
                    "energy_row_split": False,
                    "pad_k": pad_k,
                    "per_expert_keys": tuple(per_expert_keys),
                },
                extra_scalar_bytes=0,
            )
            _finish_post_quant_polish(qt, w_pre_rot)
            return qt

        (
            w_rot_hi, w_rot_lo, w_pre_hi, w_pre_lo,
            tensors, per_expert_keys, rs_b, sp_meta_b, extra_sc_b, is_energy,
        ) = _prepare_split_halves(n_hi)
        w_pad_hi = F.pad(w_rot_hi, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_hi
        w_pad_lo = F.pad(w_rot_lo, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_lo
        pay_hi, st_hi, rsc_hi = _encode_e8_dispatch(w_pad_hi, hi_tier)
        pay_lo, st_lo, rsc_lo = _encode_e8_dispatch(w_pad_lo, lo_tier)
        tensors["payload_hi"] = pay_hi
        tensors["payload_lo"] = pay_lo
        per_expert_keys.extend(("payload_hi", "payload_lo"))
        tensors["shared_s_table_hi"] = st_hi
        tensors["shared_s_table_lo"] = st_lo
        core_rsc_b = 0
        if rsc_hi is not None and rsc_lo is not None:
            tensors["row_scales_hi"] = rsc_hi
            tensors["row_scales_lo"] = rsc_lo
            per_expert_keys.extend(("row_scales_hi", "row_scales_lo"))
            core_rsc_b = int(rsc_hi.numel()) * 2 + int(rsc_lo.numel()) * 2
        st_bytes = int(st_hi.numel()) * 2 + int(st_lo.numel()) * 2
        ledger = ByteLedger(
            weight_payload_bytes=int(pay_hi.numel()) + int(pay_lo.numel()),
            row_scale_bytes=rs_b + core_rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + st_bytes + sp_meta_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="gs_e8_split",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "split_row": int(n_hi),
                "hi_q": hi_tier.q,
                "hi_k_s": hi_tier.k_s,
                "hi_bits_per_8w": hi_tier.bits_per_8w,
                "hi_tier_name": hi_tier.name,
                "lo_q": lo_tier.q,
                "lo_k_s": lo_tier.k_s,
                "lo_bits_per_8w": lo_tier.bits_per_8w,
                "lo_tier_name": lo_tier.name,
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "has_pre_row_scales": unit_row_scaled,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": is_energy,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=extra_sc_b,
        )
        if cfg.norm_preserve_beta > 0.0:
            if is_energy:
                _apply_d4_norm_preserve(qt, w_centered, cfg.norm_preserve_beta, w_pre_rot_hi=w_pre_hi, w_pre_rot_lo=w_pre_lo)
            else:
                _apply_d4_norm_preserve(qt, torch.cat((w_pre_hi, w_pre_lo), dim=1), cfg.norm_preserve_beta)
        return qt

    # =========================================================================
    # Branch B: Scalar Mode-C v2 (`ue4m3` or `D2+D3 u4_affine`)
    # =========================================================================
    if cfg.base_codec == "mode_c_v2_preset":
        assert cfg.n16 is not None
        spec = MODE_C_V2_SPECS[int(cfg.n16)]
        bits = float(spec["bits"])
        gs = int(spec["group_size"])
        w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
        w_pad, pad_k = _pad_last_dim_to_multiple(w_rot, gs)
        k_pad = int(w_pad.shape[-1])
        core_t, pay_b, gsc_b, rsc_b, pad_b = _encode_scalar_core(
            w_pad,
            bits=bits,
            group_size=gs,
            scale_format="ue4m3",
            scale_opt_iters=cfg.scale_opt_iters,
            align_4kib=cfg.align_4kib,
            unit_row_scaled=unit_row_scaled,
        )
        tensors.update(core_t)
        per_expert_keys.extend(core_t.keys())
        ledger = ByteLedger(
            weight_payload_bytes=pay_b,
            group_scale_bytes=gsc_b,
            row_scale_bytes=rs_b + rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + klt_b,
            alignment_pad_bytes=pad_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="mode_c_v2_single",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "bits": bits,
                "group_size": gs,
                "scale_format": "ue4m3",
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "align_4kib": cfg.align_4kib,
                "n16": int(cfg.n16),
                "has_pre_row_scales": unit_row_scaled,
                "subband_klt_applied": klt_applied,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": False,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=0,
        )
        _finish_post_quant_polish(qt, w_pre_rot)
        return qt

    gs = int(cfg.group_size)
    k_pad = ((k_orig + gs - 1) // gs) * gs
    pad_k = k_pad - k_orig
    scale_fmt = cfg.scale_format if cfg.scale_format in ("ue4m3", "u4_affine") else "ue4m3"

    if not cfg.match_target_bpw:
        bits = float(cfg.bits)
        w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
        w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
        core_t, pay_b, gsc_b, rsc_b, pad_b = _encode_scalar_core(
            w_pad,
            bits=bits,
            group_size=gs,
            scale_format=scale_fmt,
            scale_opt_iters=cfg.scale_opt_iters,
            align_4kib=cfg.align_4kib,
            unit_row_scaled=unit_row_scaled,
        )
        tensors.update(core_t)
        per_expert_keys.extend(core_t.keys())
        ledger = ByteLedger(
            weight_payload_bytes=pay_b,
            group_scale_bytes=gsc_b,
            row_scale_bytes=rs_b + rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + klt_b,
            alignment_pad_bytes=pad_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="mode_c_v2_single",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "bits": bits,
                "group_size": gs,
                "scale_format": scale_fmt,
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "align_4kib": cfg.align_4kib,
                "has_pre_row_scales": unit_row_scaled,
                "subband_klt_applied": klt_applied,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": False,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=0,
        )
        _finish_post_quant_polish(qt, w_pre_rot)
        return qt

    (hi_bits, hi_gs), (lo_bits, lo_gs), n_hi = _select_scalar_matched_bpw_split(
        e_cnt=e_cnt,
        n=n,
        k_orig=k_orig,
        k_pad=k_pad,
        target_bpw=cfg.target_bpw,
        group_size=gs,
        scale_format=scale_fmt,
        pre_overhead_bytes=pre_overhead_bytes,
        unit_row_scaled=unit_row_scaled,
        split_meta_bytes=split_meta_bytes,
    )
    if n_hi == n or n_hi == 0:
        use_bits, use_gs = (hi_bits, hi_gs) if n_hi == n else (lo_bits, lo_gs)
        w_rot, w_pre_rot, tensors, per_expert_keys, rs_b, klt_b, klt_applied = _finish_single_rotation()
        w_pad = F.pad(w_rot, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot
        core_t, pay_b, gsc_b, rsc_b, pad_b = _encode_scalar_core(
            w_pad,
            bits=use_bits,
            group_size=use_gs,
            scale_format=scale_fmt,
            scale_opt_iters=cfg.scale_opt_iters,
            align_4kib=cfg.align_4kib,
            unit_row_scaled=unit_row_scaled,
        )
        tensors.update(core_t)
        per_expert_keys.extend(core_t.keys())
        ledger = ByteLedger(
            weight_payload_bytes=pay_b,
            group_scale_bytes=gsc_b,
            row_scale_bytes=rs_b + rsc_b,
            shared_mean_bytes=shared_mean_bytes,
            lowrank_svd_bytes=lowrank_svd_bytes,
            transform_meta_bytes=pre_tmeta_bytes + klt_b,
            alignment_pad_bytes=pad_b,
        )
        qt = Frank2QuantizedTensor(
            orig_shape=orig_shape,
            padded_shape=(e_cnt, n, k_pad),
            codec="mode_c_v2_single",
            config=cfg,
            ledger=ledger,
            tensors=tensors,
            meta={
                "bits": use_bits,
                "group_size": use_gs,
                "scale_format": scale_fmt,
                "rotation": rotation,
                "rotation_seed": cfg.rotation_seed,
                "align_4kib": cfg.align_4kib,
                "has_pre_row_scales": unit_row_scaled,
                "subband_klt_applied": klt_applied,
                "moe_mean_applied": moe_mean_applied,
                "moe_subspace_applied": moe_subspace_applied,
                "lowrank_applied": lowrank_applied,
                "ruiz_applied": ruiz_applied,
                "centering_applied": centering_applied,
                "energy_row_split": False,
                "pad_k": pad_k,
                "per_expert_keys": tuple(per_expert_keys),
            },
            extra_scalar_bytes=0,
        )
        _finish_post_quant_polish(qt, w_pre_rot)
        return qt

    (
        w_rot_hi, w_rot_lo, w_pre_hi, w_pre_lo,
        tensors, per_expert_keys, rs_b, sp_meta_b, extra_sc_b, is_energy,
    ) = _prepare_split_halves(n_hi)
    w_pad_hi = F.pad(w_rot_hi, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_hi
    w_pad_lo = F.pad(w_rot_lo, (0, pad_k), mode="constant", value=0.0) if pad_k else w_rot_lo
    t_hi, pb_hi, gb_hi, rb_hi, pad_hi = _encode_scalar_core(
        w_pad_hi,
        bits=hi_bits,
        group_size=hi_gs,
        scale_format=scale_fmt,
        scale_opt_iters=cfg.scale_opt_iters,
        align_4kib=cfg.align_4kib,
        unit_row_scaled=unit_row_scaled,
    )
    t_lo, pb_lo, gb_lo, rb_lo, pad_lo = _encode_scalar_core(
        w_pad_lo,
        bits=lo_bits,
        group_size=lo_gs,
        scale_format=scale_fmt,
        scale_opt_iters=cfg.scale_opt_iters,
        align_4kib=cfg.align_4kib,
        unit_row_scaled=unit_row_scaled,
    )
    for k_name, v in t_hi.items():
        tensors[f"{k_name}_hi"] = v
        per_expert_keys.append(f"{k_name}_hi")
    for k_name, v in t_lo.items():
        tensors[f"{k_name}_lo"] = v
        per_expert_keys.append(f"{k_name}_lo")

    ledger = ByteLedger(
        weight_payload_bytes=pb_hi + pb_lo,
        group_scale_bytes=gb_hi + gb_lo,
        row_scale_bytes=rs_b + rb_hi + rb_lo,
        shared_mean_bytes=shared_mean_bytes,
        lowrank_svd_bytes=lowrank_svd_bytes,
        transform_meta_bytes=pre_tmeta_bytes + sp_meta_b,
        alignment_pad_bytes=pad_hi + pad_lo,
    )
    qt = Frank2QuantizedTensor(
        orig_shape=orig_shape,
        padded_shape=(e_cnt, n, k_pad),
        codec="mode_c_v2_split",
        config=cfg,
        ledger=ledger,
        tensors=tensors,
        meta={
            "split_row": int(n_hi),
            "hi_bits": hi_bits,
            "hi_group_size": hi_gs,
            "lo_bits": lo_bits,
            "lo_group_size": lo_gs,
            "scale_format": scale_fmt,
            "rotation": rotation,
            "rotation_seed": cfg.rotation_seed,
            "align_4kib": cfg.align_4kib,
            "has_pre_row_scales": unit_row_scaled,
            "moe_mean_applied": moe_mean_applied,
            "moe_subspace_applied": moe_subspace_applied,
            "ruiz_applied": ruiz_applied,
            "centering_applied": centering_applied,
            "energy_row_split": is_energy,
            "pad_k": pad_k,
            "per_expert_keys": tuple(per_expert_keys),
        },
        extra_scalar_bytes=extra_sc_b,
    )
    if cfg.norm_preserve_beta > 0.0:
        if is_energy:
            _apply_d4_norm_preserve(qt, w_centered, cfg.norm_preserve_beta, w_pre_rot_hi=w_pre_hi, w_pre_rot_lo=w_pre_lo)
        else:
            _apply_d4_norm_preserve(qt, torch.cat((w_pre_hi, w_pre_lo), dim=1), cfg.norm_preserve_beta)
    return qt


def _decode_split_core_halves(qt: Frank2QuantizedTensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode split-codec halves `(w_rot_hi [E, n_hi, K_orig], w_rot_lo [E, n_lo, K_orig])`."""
    e_cnt, n, k_pad = qt.padded_shape
    k_orig = qt.orig_shape[-1]
    meta = qt.meta
    n_hi = int(meta["split_row"])
    n_lo = n - n_hi

    if qt.codec == "gs_bw16_split":
        w_hi = decode_gs_bw16_core(
            qt.tensors["payload_hi"],
            qt.tensors["shared_s_table_hi"],
            qt.tensors.get("row_scales_hi"),
            e_cnt=e_cnt, n=n_hi, k_pad=k_pad,
            q=int(meta["hi_q"]), bits_per_16w=int(meta["hi_bits_per_16w"]),
        )
        w_lo = decode_gs_bw16_core(
            qt.tensors["payload_lo"],
            qt.tensors["shared_s_table_lo"],
            qt.tensors.get("row_scales_lo"),
            e_cnt=e_cnt, n=n_lo, k_pad=k_pad,
            q=int(meta["lo_q"]), bits_per_16w=int(meta["lo_bits_per_16w"]),
        )
    elif qt.codec == "gs_e8_split":
        w_hi = decode_gs_e8_core(
            qt.tensors["payload_hi"],
            qt.tensors["shared_s_table_hi"],
            qt.tensors.get("row_scales_hi"),
            e_cnt=e_cnt, n=n_hi, k_pad=k_pad,
            q=int(meta["hi_q"]), bits_per_8w=int(meta["hi_bits_per_8w"]),
        )
        w_lo = decode_gs_e8_core(
            qt.tensors["payload_lo"],
            qt.tensors["shared_s_table_lo"],
            qt.tensors.get("row_scales_lo"),
            e_cnt=e_cnt, n=n_lo, k_pad=k_pad,
            q=int(meta["lo_q"]), bits_per_8w=int(meta["lo_bits_per_8w"]),
        )
    elif qt.codec == "mode_c_v2_split":
        scale_fmt = str(meta.get("scale_format", "ue4m3"))
        align_4kib = bool(meta["align_4kib"])
        w_hi = _decode_scalar_core(
            qt.tensors, key_suffix="_hi", e_cnt=e_cnt, n=n_hi, k_pad=k_pad,
            bits=float(meta["hi_bits"]), group_size=int(meta["hi_group_size"]),
            scale_format=scale_fmt, align_4kib=align_4kib,
        )
        w_lo = _decode_scalar_core(
            qt.tensors, key_suffix="_lo", e_cnt=e_cnt, n=n_lo, k_pad=k_pad,
            bits=float(meta["lo_bits"]), group_size=int(meta["lo_group_size"]),
            scale_format=scale_fmt, align_4kib=align_4kib,
        )
    else:
        raise ValueError(f"Not a split codec: {qt.codec!r}")

    if k_pad != k_orig:
        w_hi = w_hi[..., :k_orig]
        w_lo = w_lo[..., :k_orig]
    return w_hi, w_lo


def _decode_core_only(qt: Frank2QuantizedTensor) -> torch.Tensor:
    """Decode core codec back into rotated `[E, N, K_orig]` FP32 space (before inverse Rung-1)."""
    e_cnt, n, k_pad = qt.padded_shape
    k_orig = qt.orig_shape[-1]
    meta = qt.meta

    if qt.codec == "vr_bw16":
        w3 = decode_vr_bw16_core(
            qt.tensors,
            e_cnt=e_cnt,
            n=n,
            k_pad=k_pad,
        )
    elif qt.codec == "gs_bw16_single":
        w3 = decode_gs_bw16_core(
            qt.tensors["payload"],
            qt.tensors["shared_s_table"],
            qt.tensors.get("row_scales"),
            e_cnt=e_cnt,
            n=n,
            k_pad=k_pad,
            q=int(meta["q"]),
            bits_per_16w=int(meta["bits_per_16w"]),
        )
    elif qt.codec == "gs_e8_single":
        w3 = decode_gs_e8_core(
            qt.tensors["payload"],
            qt.tensors["shared_s_table"],
            qt.tensors.get("row_scales"),
            e_cnt=e_cnt,
            n=n,
            k_pad=k_pad,
            q=int(meta["q"]),
            bits_per_8w=int(meta["bits_per_8w"]),
        )
    elif qt.codec == "mode_c_v2_single":
        w3 = _decode_scalar_core(
            qt.tensors,
            key_suffix="",
            e_cnt=e_cnt,
            n=n,
            k_pad=k_pad,
            bits=float(meta["bits"]),
            group_size=int(meta["group_size"]),
            scale_format=str(meta.get("scale_format", "ue4m3")),
            align_4kib=bool(meta["align_4kib"]),
        )
    elif qt.codec in ("gs_bw16_split", "gs_e8_split", "mode_c_v2_split"):
        w_hi, w_lo = _decode_split_core_halves(qt)
        return torch.cat((w_hi, w_lo), dim=1)
    else:
        raise ValueError(f"Unknown Frank2 codec={qt.codec!r}")

    if k_pad != k_orig:
        w3 = w3[..., :k_orig]
    return w3


def dequantize_tensor(qt: Frank2QuantizedTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Stateless, deterministic decoder for `Frank2QuantizedTensor`."""
    meta = qt.meta
    rotation = str(meta.get("rotation", "h32"))
    rotation_seed = int(meta.get("rotation_seed", 0))
    has_pre_rs = bool(meta.get("has_pre_row_scales", False))

    if meta.get("energy_row_split", False):
        # R2-12: Inverse rotation + pre_row_scales WITHIN each band, scatter to [0..N-1], then B5->A2->B1
        n = qt.padded_shape[1]
        w_rot_hi, w_rot_lo = _decode_split_core_halves(qt)
        x_hi = apply_inverse_rotation(w_rot_hi, rotation=rotation, rotation_seed=rotation_seed)
        x_lo = apply_inverse_rotation(w_rot_lo, rotation=rotation, rotation_seed=rotation_seed)
        if has_pre_rs:
            x_hi = x_hi * qt.tensors["pre_row_scales_hi"].to(device=x_hi.device, dtype=torch.float32).unsqueeze(-1)
            x_lo = x_lo * qt.tensors["pre_row_scales_lo"].to(device=x_lo.device, dtype=torch.float32).unsqueeze(-1)
        x_scat = _scatter_rows_from_mask(x_hi, x_lo, qt.tensors["row_tier_mask"], n)
        w3 = invert_rung1_post_row(
            x_scat,
            qt.tensors,
            centering_applied=bool(meta.get("centering_applied", False)),
            ruiz_applied=bool(meta.get("ruiz_applied", False)),
            lowrank_applied=bool(meta.get("lowrank_applied", False)),
            moe_subspace_applied=bool(meta.get("moe_subspace_applied", False)),
            moe_mean_applied=bool(meta.get("moe_mean_applied", False)),
        )
    else:
        w_rot_hat = _decode_core_only(qt)
        w3 = invert_rung1_precondition(
            w_rot_hat,
            qt.tensors,
            rotation=rotation,
            rotation_seed=rotation_seed,
            has_pre_row_scales=has_pre_rs,
            subband_klt_applied=bool(meta.get("subband_klt_applied", False)),
            centering_applied=bool(meta.get("centering_applied", False)),
            ruiz_applied=bool(meta.get("ruiz_applied", False)),
            lowrank_applied=bool(meta.get("lowrank_applied", False)),
            moe_subspace_applied=bool(meta.get("moe_subspace_applied", False)),
            moe_mean_applied=bool(meta.get("moe_mean_applied", False)),
        )
    if len(qt.orig_shape) == 2:
        return w3[0].to(dtype)
    return w3.to(dtype)


def check_law6_m1_vs_m16(
    qt: Frank2QuantizedTensor,
    x: Optional[torch.Tensor] = None,
    *,
    expert_idx: int = 0,
    dtype: torch.dtype = torch.float32,
) -> float:
    """Verify Law-6 stateless M=1 vs M=16 consistency (`max_abs_diff == 0.0`)."""
    w1 = qt.dequantize_expert(expert_idx, dtype=dtype) if len(qt.orig_shape) == 3 else qt.dequantize(dtype=dtype)
    w16 = qt.dequantize_expert(expert_idx, dtype=dtype) if len(qt.orig_shape) == 3 else qt.dequantize(dtype=dtype)
    w_diff = float((w1 - w16).abs().amax().item())
    if w_diff != 0.0:
        return w_diff

    k = int(w1.shape[-1])
    if x is None:
        gen = torch.Generator(device="cpu").manual_seed(12345)
        x16 = torch.randn((16, k), generator=gen, dtype=dtype).to(device=w1.device)
    else:
        x16 = x.to(device=w1.device, dtype=dtype)
        if x16.shape[0] < 2:
            x16 = x16.repeat(16, 1)
    y1 = (x16[0:1].unsqueeze(1) * w1.unsqueeze(0)).sum(dim=-1)
    y16 = (x16.unsqueeze(1) * w16.unsqueeze(0)).sum(dim=-1)
    return float((y1[0] - y16[0]).abs().amax().item())


# =============================================================================
# Universal HF Graph Discovery & Model-Level Quantization (Zero Hardcoded Names)
# =============================================================================

_ALLOWED_CUSTOM_2D_PARAM_NAMES = frozenset({
    "weight",
    "w1",
    "w2",
    "w3",
    "w1_weight",
    "w2_weight",
    "w13_weight",
    "gate_up_proj",
    "down_proj",
    "qkv_proj",
    "o_proj",
    "c_attn",
    "c_proj",
    "c_fc",
})

_NONLINEAR_2D_SKIP_SUBSTRINGS = (
    "pos_embed",
    "patch_embed",
    "position_embedding",
    "scale",
    "norm",
    "bias",
    "inv_freq",
    "cos_cached",
    "sin_cached",
    "mask",
    "codebook",
)


def detect_rmsnorm_unit_offset(module: nn.Module) -> bool:
    """Structurally & functionally detect Gemma-style unit-offset RMSNorm `(1 + weight) * norm(x)`."""
    if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.LayerNorm)):
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() == 0:
        return False
    if getattr(module, "unit_offset", False) or getattr(module, "add_unit_offset", False):
        return True
    cls_name = type(module).__name__.lower()
    if "rmsnorm" in cls_name or "rms_norm" in cls_name:
        # 1-microsecond exact functional probe: x = [+1, -1, +1, -1, ...] has mean=0, rms=1.
        # Standard RMSNorm yields y*x == w; unit-offset RMSNorm yields y*x == 1 + w (zero false positives!).
        try:
            n_d = int(w.numel())
            with torch.no_grad():
                x_alt = torch.ones((1, 1, n_d), device=w.device, dtype=w.dtype)
                if n_d >= 2:
                    x_alt[..., 1::2] = -1.0
                y = module(x_alt)
                if isinstance(y, tuple):
                    y = y[0]
                if isinstance(y, torch.Tensor) and y.numel() == n_d:
                    eff = (y.detach().to(torch.float32).reshape(-1) * x_alt.to(torch.float32).reshape(-1))
                    w_f = w.detach().to(torch.float32)
                    err_std = float((eff - w_f).abs().mean().item())
                    err_uo = float((eff - (1.0 + w_f)).abs().mean().item())
                    return (err_uo < 0.05) and (err_uo + 0.25 < err_std)
        except Exception:
            pass
        if "gemma" in cls_name:
            return True
        w_f = w.detach().to(torch.float32)
        mean_abs_from_0 = float(w_f.abs().mean().item())
        mean_abs_from_1 = float((w_f - 1.0).abs().mean().item())
        return mean_abs_from_0 + 0.25 < mean_abs_from_1
    return False


def _is_embedding_or_head(
    name: str,
    module: Optional[nn.Module],
    tied_ptrs: set[int],
    param: torch.Tensor,
) -> Tuple[bool, bool]:
    is_embed = isinstance(module, nn.Embedding)
    lname = name.lower()
    tail = lname.rsplit(".", 1)[-1]
    is_head = False
    if tail in ("lm_head", "unembed") or lname.endswith(".lm_head") or lname == "output":
        is_head = True
    if not is_embed and int(param.data_ptr()) in tied_ptrs:
        is_head = True
    return is_embed, is_head


@dataclass(frozen=True)
class QuantTarget:
    name: str
    module: nn.Module
    param_name: str
    shape: Tuple[int, ...]
    kind: str  # "linear_2d" | "moe_3d" | "embedding" | "lm_head"


@dataclass
class LayerQuantResult:
    name: str
    shape: Tuple[int, ...]
    kind: str
    ledger: ByteLedger
    metrics: Optional[QuantMetrics]
    encode_ms: float
    decode_ms: float


@dataclass
class ModelQuantReport:
    config: Frank2Config
    quantized_params: int
    skipped_params: int
    total_params: int
    quantized_ledger: ByteLedger
    skipped_bytes: int
    wall_time_s: float
    layers: List[LayerQuantResult]
    skipped_names: List[Tuple[str, str]]
    quantized_tensors: Optional[Dict[str, Frank2QuantizedTensor]] = None

    @property
    def quantized_effective_bpw(self) -> float:
        if self.quantized_params <= 0:
            return 0.0
        return self.quantized_ledger.effective_bpw(self.quantized_params)

    @property
    def full_model_bytes(self) -> int:
        return self.quantized_ledger.total_bytes + self.skipped_bytes

    @property
    def full_model_effective_bpw(self) -> float:
        if self.total_params <= 0:
            return 0.0
        return 8.0 * float(self.full_model_bytes) / float(self.total_params)

    @property
    def mean_sqnr_db(self) -> float:
        vals = [
            r.metrics.sqnr_db
            for r in self.layers
            if r.metrics is not None and math.isfinite(r.metrics.sqnr_db)
        ]
        return sum(vals) / float(len(vals)) if vals else float("nan")

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "quantized_layers": len(self.layers),
            "quantized_params": self.quantized_params,
            "skipped_params": self.skipped_params,
            "total_params": self.total_params,
            "quantized_bytes": self.quantized_ledger.total_bytes,
            "skipped_bytes": self.skipped_bytes,
            "full_model_bytes": self.full_model_bytes,
            "quantized_effective_bpw": self.quantized_effective_bpw,
            "full_model_effective_bpw": self.full_model_effective_bpw,
            "mean_sqnr_db": self.mean_sqnr_db,
            "wall_time_s": self.wall_time_s,
            "ledger": self.quantized_ledger.to_dict(self.quantized_params),
        }


def discover_quantizable_targets(
    model: nn.Module,
    cfg: Frank2Config,
) -> Tuple[List[QuantTarget], List[Tuple[str, str]]]:
    """Universally discover quantizable 2D Linear & 3D MoE weights in any HF/PyTorch model."""
    embed_ptrs: set[int] = set()
    head_ptrs: set[int] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) and getattr(mod, "weight", None) is not None:
            embed_ptrs.add(int(mod.weight.data_ptr()))
        else:
            lname = mod_name.lower()
            tail = lname.rsplit(".", 1)[-1]
            if tail in ("lm_head", "unembed") or lname.endswith(".lm_head") or lname == "output":
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.Tensor):
                    head_ptrs.add(int(w.data_ptr()))

    tied_embed_head_ptrs = embed_ptrs & head_ptrs
    if tied_embed_head_ptrs and (cfg.quantize_embeddings != cfg.quantize_lm_head):
        raise ValueError(
            "Tied embedding/lm_head storage detected: quantize_embeddings "
            f"({cfg.quantize_embeddings}) and quantize_lm_head ({cfg.quantize_lm_head}) "
            "must match (or untie/clone the tensor first) to prevent silent cross-mutation."
        )

    targets: List[QuantTarget] = []
    skipped: List[Tuple[str, str]] = []
    seen_ptrs: set[int] = set()

    for mod_name, mod in model.named_modules():
        for pname, param in mod.named_parameters(recurse=False):
            if param is None or param.numel() == 0:
                continue
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            ptr = int(param.data_ptr())
            if ptr in seen_ptrs:
                skipped.append((full_name, "tied_duplicate_storage"))
                continue

            if param.ndim < 2:
                skipped.append((full_name, f"ndim_{param.ndim}"))
                seen_ptrs.add(ptr)
                continue

            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                skipped.append((full_name, "conv_protected"))
                seen_ptrs.add(ptr)
                continue

            if cfg.protect_law5_spine:
                role = classify_law5_spine_role(full_name) or classify_law5_spine_role(mod_name)
                if role is not None:
                    skipped.append((full_name, f"law5_{role}"))
                    seen_ptrs.add(ptr)
                    continue

            is_embed, is_head = _is_embedding_or_head(mod_name, mod, embed_ptrs, param)
            if is_embed and not cfg.quantize_embeddings:
                skipped.append((full_name, "embedding_protected"))
                seen_ptrs.add(ptr)
                continue
            if is_head and not cfg.quantize_lm_head:
                skipped.append((full_name, "lm_head_protected"))
                seen_ptrs.add(ptr)
                continue

            if isinstance(mod, nn.Linear) and pname == "weight" and param.ndim == 2:
                kind = "lm_head" if is_head else "linear_2d"
                targets.append(QuantTarget(full_name, mod, pname, tuple(int(d) for d in param.shape), kind))
                seen_ptrs.add(ptr)
            elif isinstance(mod, nn.Embedding) and pname == "weight" and param.ndim == 2 and cfg.quantize_embeddings:
                targets.append(QuantTarget(full_name, mod, pname, tuple(int(d) for d in param.shape), "embedding"))
                seen_ptrs.add(ptr)
            elif param.ndim == 3:
                targets.append(QuantTarget(full_name, mod, pname, tuple(int(d) for d in param.shape), "moe_3d"))
                seen_ptrs.add(ptr)
            elif param.ndim == 2 and not isinstance(mod, nn.Embedding):
                lname_full = full_name.lower()
                if (
                    pname.lower() in _ALLOWED_CUSTOM_2D_PARAM_NAMES
                    and not any(sub in lname_full for sub in _NONLINEAR_2D_SKIP_SUBSTRINGS)
                ):
                    targets.append(QuantTarget(full_name, mod, pname, tuple(int(d) for d in param.shape), "linear_2d"))
                else:
                    skipped.append((full_name, "non_linear_2d_protected"))
                seen_ptrs.add(ptr)
            else:
                skipped.append((full_name, f"unsupported_ndim_{param.ndim}"))
                seen_ptrs.add(ptr)

    return targets, skipped


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    cfg: Frank2Config,
    *,
    in_place_dequant: bool = True,
    keep_quantized: bool = False,
    compute_sqnr: bool = True,
) -> ModelQuantReport:
    """Zero-data quantize all eligible layers of any HF/PyTorch model with exact Law-8 byte accounting."""
    t0 = time.perf_counter()

    # Rung 9 (R2-2): Strict pure Pre-RMSNorm offline Q_res conjugation (0 bpw, auto-skips non-eligible models!)
    if cfg.enable_qres_conjugation:
        apply_model_qres_conjugation(model, detect_rmsnorm_unit_offset)

    # Rung 8 (R6-7 + R2-1): Exact-for-all-x 0-bpw chain balancing ONCE before allocation & quantization (Guard #5!)
    if cfg.enable_chain_balance:
        apply_model_chain_balance(model)

    # Rung 12 (R10-2): Exact-for-all-x 0-bpw per-KV-head orthogonal rotation on W_v <-> W_o
    if cfg.enable_v_o_head_rot:
        apply_model_vo_head_rotation(model)

    targets, skipped_reasons = discover_quantizable_targets(model, cfg)
    target_ptrs = {int(getattr(t.module, t.param_name).data_ptr()) for t in targets}

    # Rung 12 (R7-4b): Joint Law-7-safe norm-folding of c_fp16 into Pre-RMSNorm (0 bpw, zero Law-5 consumers!)
    norm_folded_names: set[str] = (
        apply_model_norm_fold_ruiz(model, targets, detect_rmsnorm_unit_offset, ruiz_p=cfg.ruiz_p)
        if cfg.enable_norm_fold_ruiz
        else set()
    )

    seen_ptrs: set[int] = set()
    quantized_params = 0
    skipped_params = 0
    skipped_bytes = 0
    for _, param in model.named_parameters():
        ptr = int(param.data_ptr())
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        if ptr in target_ptrs:
            quantized_params += int(param.numel())
        else:
            skipped_params += int(param.numel())
            skipped_bytes += int(param.numel()) * int(param.element_size())

    total_ledger = ByteLedger()
    layer_results_by_idx: List[Optional[LayerQuantResult]] = [None] * len(targets)
    kept_qt: Optional[Dict[str, Frank2QuantizedTensor]] = {} if keep_quantized else None

    need_graph = bool(
        cfg.enable_proxy_ldlq or cfg.enable_cross_proj_absorb or cfg.enable_stein_drift_cancel
    )
    graph_ctx = (
        extract_model_graph_context(model, targets, detect_rmsnorm_unit_offset)
        if need_graph
        else None
    )

    # Cache FP32 originals & quantized weights ONLY for upstream producers (`v_proj`, `gate_proj`, `up_proj`, `k_proj`)
    # and release them immediately after their block's consumer (`o_proj`, `down_proj`, `q_proj`) completes!
    prod_orig_cache: Dict[str, torch.Tensor] = {}
    prod_hat_cache: Dict[str, torch.Tensor] = {}
    softmax_pairs = (
        discover_softmax_temp_pairs(model, targets)
        if cfg.enable_softmax_temp_restore
        else {}
    )
    softmax_k_producers = {p.k_name for p in softmax_pairs.values()}
    softmax_k_orig_cache: Dict[str, torch.Tensor] = {}
    softmax_k_hat_cache: Dict[str, torch.Tensor] = {}
    fp16_max = float(torch.finfo(torch.float16).max)

    def _topological_order(indices: List[int]) -> List[int]:
        has_graph_deps = graph_ctx is not None and bool(graph_ctx.upstream_of)
        if (not has_graph_deps) and (not softmax_pairs):
            return indices
        idx_set = set(indices)
        name_to_idx = {targets[i].name: i for i in indices}
        visited: set[int] = set()
        order: List[int] = []

        def _visit(i: int) -> None:
            if i in visited:
                return
            visited.add(i)
            tname = targets[i].name
            if graph_ctx is not None:
                for up_name in graph_ctx.upstream_of.get(tname, ()):
                    up_i = name_to_idx.get(up_name)
                    if up_i is not None and up_i in idx_set:
                        _visit(up_i)
            if tname in softmax_pairs:
                k_i = name_to_idx.get(softmax_pairs[tname].k_name)
                if k_i is not None and k_i in idx_set:
                    _visit(k_i)
            order.append(i)

        for i in indices:
            _visit(i)
        return order

    def _encode_one_target(
        tgt_idx: int,
        layer_cfg: Frank2Config,
    ) -> None:
        nonlocal total_ledger
        tgt = targets[tgt_idx]
        param = getattr(tgt.module, tgt.param_name)
        orig_dtype = param.dtype
        w_orig_ref = param.data.detach().clone()

        # Apply R4-6 cross-projection absorption into work tensor BEFORE quantizing consumer!
        w_for_quant = param.data
        o_bias_delta: Optional[torch.Tensor] = None
        if graph_ctx is not None and cfg.enable_cross_proj_absorb:
            if tgt.name in graph_ctx.attn_pairs_by_o:
                ap = graph_ctx.attn_pairs_by_o[tgt.name]
                if ap.v_name in prod_orig_cache and ap.v_name in prod_hat_cache:
                    w_for_quant, o_bias_delta = apply_vo_residual_absorption(
                        ap,
                        prod_orig_cache.pop(ap.v_name),
                        prod_hat_cache.pop(ap.v_name),
                        w_orig_ref,
                    )
            elif tgt.name in graph_ctx.ffn_pairs_by_down:
                fp = graph_ctx.ffn_pairs_by_down[tgt.name]
                if (
                    fp.gate_name in prod_orig_cache
                    and fp.gate_name in prod_hat_cache
                    and fp.up_name in prod_orig_cache
                    and fp.up_name in prod_hat_cache
                ):
                    w_for_quant = apply_stein_ffn_absorption(
                        fp,
                        prod_orig_cache[fp.gate_name],
                        prod_hat_cache[fp.gate_name],
                        prod_orig_cache[fp.up_name],
                        prod_hat_cache[fp.up_name],
                        w_orig_ref,
                    )

        d_in_vec = (
            graph_ctx.d_in_by_name.get(tgt.name)
            if (
                graph_ctx is not None
                and layer_cfg.enable_proxy_ldlq
                and layer_cfg.proxy_ldlq_mode == "graph_salience"
            )
            else None
        )
        # R5-4 Selective D4 (Law-11 single-source): beta=1.0 on direct-parent conv & residual writers!
        if layer_cfg.selective_d4 and is_selective_d4_boost_target(model, tgt):
            layer_cfg = layer_cfg.with_updates(norm_preserve_beta=1.0)
        # R7-4b: skip per-tensor ruiz_col_scales on layers already folded into preceding RMSNorm (0 bpw!)
        if tgt.name in norm_folded_names and layer_cfg.enable_ruiz_equilibration:
            layer_cfg = layer_cfg.with_updates(enable_ruiz_equilibration=False)

        te0 = time.perf_counter()
        qt = quantize_tensor(w_for_quant, layer_cfg, d_in=d_in_vec)
        te1 = time.perf_counter()

        td0 = time.perf_counter()
        w_hat = qt.dequantize(dtype=torch.float32)
        td1 = time.perf_counter()

        # R7-8 Unweighted causal per-head softmax-temp restoration (strictly AFTER D4, FP16-snapped, bit-exact qt!)
        if tgt.name in softmax_pairs:
            sp = softmax_pairs[tgt.name]
            if sp.k_name in softmax_k_orig_cache and sp.k_name in softmax_k_hat_cache:
                w_hat, _ = apply_softmax_temp_restore_to_qt(
                    qt,
                    sp,
                    w_orig_ref,
                    w_hat,
                    softmax_k_orig_cache.pop(sp.k_name),
                    softmax_k_hat_cache.pop(sp.k_name),
                    in_place_bias=in_place_dequant,
                )
        if tgt.name in softmax_k_producers:
            softmax_k_orig_cache[tgt.name] = w_orig_ref
            softmax_k_hat_cache[tgt.name] = w_hat.detach().clone()

        # Apply R3-4 Stein W_down mean-drift bias cancel (Guard #6: honest ByteLedger when bias is None!)
        if (
            graph_ctx is not None
            and cfg.enable_stein_drift_cancel
            and tgt.name in graph_ctx.ffn_pairs_by_down
        ):
            fp = graph_ctx.ffn_pairs_by_down[tgt.name]
            if fp.gate_name in prod_orig_cache and fp.up_name in prod_orig_cache:
                delta_b = compute_stein_down_drift_bias(
                    fp,
                    prod_orig_cache[fp.gate_name],
                    prod_orig_cache[fp.up_name],
                    w_orig_ref,
                    w_hat,
                    w_gate_hat=prod_hat_cache.get(fp.gate_name),
                    w_up_hat=prod_hat_cache.get(fp.up_name),
                    stein_alpha=cfg.stein_alpha,
                )
                if fp.down_module.bias is not None:
                    if in_place_dequant:
                        fp.down_module.bias.data.add_(delta_b.to(dtype=fp.down_module.bias.dtype))
                else:
                    db_fp16 = delta_b.clamp(min=-fp16_max, max=fp16_max).to(torch.float16).contiguous()
                    if in_place_dequant:
                        fp.down_module.bias = nn.Parameter(
                            db_fp16.to(device=param.device, dtype=orig_dtype),
                            requires_grad=False,
                        )
                    qt.tensors["down_bias_corr"] = db_fp16
                    db_bytes = int(db_fp16.numel()) * int(db_fp16.element_size())
                    qt.ledger = ByteLedger(
                        weight_payload_bytes=qt.ledger.weight_payload_bytes,
                        group_scale_bytes=qt.ledger.group_scale_bytes,
                        row_scale_bytes=qt.ledger.row_scale_bytes,
                        shared_mean_bytes=qt.ledger.shared_mean_bytes,
                        lowrank_svd_bytes=qt.ledger.lowrank_svd_bytes,
                        sparse_outlier_bytes=qt.ledger.sparse_outlier_bytes,
                        transform_meta_bytes=qt.ledger.transform_meta_bytes + db_bytes,
                        alignment_pad_bytes=qt.ledger.alignment_pad_bytes,
                    )
                    qt.ledger.assert_matches_tensors(qt.tensors.values(), extra_scalar_bytes=qt.extra_scalar_bytes)

        # Free FFN producer caches once down_proj has finished both R4-6 and R3-4
        if graph_ctx is not None and tgt.name in graph_ctx.ffn_pairs_by_down:
            fp = graph_ctx.ffn_pairs_by_down[tgt.name]
            prod_orig_cache.pop(fp.gate_name, None)
            prod_hat_cache.pop(fp.gate_name, None)
            prod_orig_cache.pop(fp.up_name, None)
            prod_hat_cache.pop(fp.up_name, None)

        # Cache producer orig + hat for downstream consumer in same block
        if graph_ctx is not None and tgt.name in graph_ctx.producers:
            if cfg.enable_cross_proj_absorb or cfg.enable_stein_drift_cancel:
                prod_orig_cache[tgt.name] = w_orig_ref
                prod_hat_cache[tgt.name] = w_hat.detach().clone()

        enc_ms = (te1 - te0) * 1000.0
        dec_ms = (td1 - td0) * 1000.0
        metrics = (
            evaluate_quantization(w_orig_ref, w_hat, qt.ledger, encode_ms=enc_ms, decode_ms=dec_ms)
            if compute_sqnr
            else None
        )
        if in_place_dequant:
            param.data.copy_(w_hat.to(dtype=orig_dtype))
            if o_bias_delta is not None and isinstance(tgt.module, nn.Linear) and tgt.module.bias is not None:
                tgt.module.bias.data.add_(o_bias_delta.to(dtype=tgt.module.bias.dtype))

        total_ledger = total_ledger.merge(qt.ledger)
        layer_results_by_idx[tgt_idx] = LayerQuantResult(
            name=tgt.name,
            shape=tgt.shape,
            kind=tgt.kind,
            ledger=qt.ledger,
            metrics=metrics,
            encode_ms=enc_ms,
            decode_ms=dec_ms,
        )
        if kept_qt is not None:
            kept_qt[tgt.name] = qt

    if cfg.enable_zero_data_allocation and len(targets) > 1 and (cfg.base_codec == "vr_bw16" or cfg.quantizer == "vr_bw16"):
        # Continuous R4-8 water-filling for VR-BW16 + #440 smooth running byte-error feedback + middle-layer reconciler!
        rates = compute_continuous_waterfill_bpw(model, targets, cfg)
        target_total_bytes = (float(cfg.target_bpw) * float(quantized_params)) / 8.0
        # Pick largest non-producer tensor closest to the MIDDLE of the network (NEVER layers.0 or layers[-1]!)
        non_prod = [
            i for i in range(len(targets))
            if (graph_ctx is None or targets[i].name not in graph_ctx.producers)
            and (targets[i].name not in softmax_k_producers)
        ]
        cand = non_prod if non_prod else list(range(len(targets)))
        max_numel = max(int(getattr(targets[i].module, targets[i].param_name).numel()) for i in cand)
        big_cand = [i for i in cand if int(getattr(targets[i].module, targets[i].param_name).numel()) >= int(0.8 * max_numel)]
        mid_pos = len(targets) // 2
        reconcile_idx = min(big_cand, key=lambda i: abs(i - mid_pos))

        main_order = _topological_order([i for i in range(len(targets)) if i != reconcile_idx])
        b_min = 2.0 if float(cfg.target_bpw) >= 2.8 else 1.5
        b_max = 5.0
        planned_bits_so_far = 0.0
        rem_params = float(quantized_params)
        for idx in main_order:
            actual_bits_so_far = 8.0 * float(total_ledger.total_bytes)
            err_bits = actual_bits_so_far - planned_bits_so_far
            adj = max(-0.04, min(0.04, err_bits / max(rem_params, 1.0)))
            b_adj = max(b_min, min(b_max, float(rates[idx]) - adj))
            layer_cfg = cfg.with_updates(
                target_bpw=b_adj,
                match_target_bpw=True,
                enable_zero_data_allocation=False,
            )
            _encode_one_target(idx, layer_cfg)
            p_i = float(getattr(targets[idx].module, targets[idx].param_name).numel())
            planned_bits_so_far += p_i * float(rates[idx])
            rem_params -= p_i

        # Exact remaining-byte reconciliation on middle-layer reconcile_idx (now within ~0.005 bpw of plan!)
        param_r = getattr(targets[reconcile_idx].module, targets[reconcile_idx].param_name)
        rem_bytes = max(1.0, target_total_bytes - float(total_ledger.total_bytes))
        rem_bpw = max(1.2, min(6.0, 8.0 * rem_bytes / float(param_r.numel())))
        rec_cfg = cfg.with_updates(
            target_bpw=rem_bpw,
            match_target_bpw=True,
            enable_zero_data_allocation=False,
        )
        _encode_one_target(reconcile_idx, rec_cfg)
        layer_results = [r for r in layer_results_by_idx if r is not None]
    elif cfg.enable_zero_data_allocation and len(targets) > 1:
        plans = compute_zero_data_allocation(model, targets, cfg, norm_folded_names=norm_folded_names)
        plan_by_idx = {p.target_index: p for p in plans}
        target_total_bytes = (float(cfg.target_bpw) * float(quantized_params)) / 8.0

        # Ensure boundary tensor is NOT an upstream producer whose consumer would be quantized before it
        boundary_idx = next((p.target_index for p in plans if p.is_boundary), None)
        is_up_prod = (
            boundary_idx is not None
            and (
                (
                    graph_ctx is not None
                    and (cfg.enable_cross_proj_absorb or cfg.enable_stein_drift_cancel)
                    and targets[boundary_idx].name in graph_ctx.producers
                )
                or (targets[boundary_idx].name in softmax_k_producers)
            )
        )
        if is_up_prod:
            # Pick largest non-producer tensor (e.g., down_proj/o_proj) for clean boundary reconciliation
            non_prod = [
                i for i in range(len(targets))
                if (graph_ctx is None or targets[i].name not in graph_ctx.producers)
                and (targets[i].name not in softmax_k_producers)
            ]
            if non_prod:
                boundary_idx = max(non_prod, key=lambda i: int(getattr(targets[i].module, targets[i].param_name).numel()))

        non_boundary_order = _topological_order(
            [i for i in range(len(targets)) if i != boundary_idx]
        )
        for idx in non_boundary_order:
            plan = plan_by_idx[idx]
            if isinstance(plan.tier.spec, (GSE8Tier, GSBW16Tier)):
                layer_cfg = cfg.with_updates(
                    match_target_bpw=False,
                    gs_e8_tier=plan.tier.spec.name,
                    enable_zero_data_allocation=False,
                )
            else:
                b_val, gs_val = plan.tier.spec
                layer_cfg = cfg.with_updates(
                    match_target_bpw=False,
                    bits=float(b_val),
                    group_size=int(gs_val),
                    enable_zero_data_allocation=False,
                )
            _encode_one_target(idx, layer_cfg)

        if boundary_idx is not None:
            tgt = targets[boundary_idx]
            param = getattr(tgt.module, tgt.param_name)
            rem_bytes = max(1.0, target_total_bytes - float(total_ledger.total_bytes))
            boundary_bpw = 8.0 * rem_bytes / float(param.numel())
            b_cfg = cfg.with_updates(
                target_bpw=boundary_bpw,
                match_target_bpw=True,
                enable_zero_data_allocation=False,
            )
            _encode_one_target(boundary_idx, b_cfg)

        layer_results = [r for r in layer_results_by_idx if r is not None]
    else:
        for idx in _topological_order(list(range(len(targets)))):
            _encode_one_target(idx, cfg)
        layer_results = [r for r in layer_results_by_idx if r is not None]

    wall_s = time.perf_counter() - t0
    return ModelQuantReport(
        config=cfg,
        quantized_params=quantized_params,
        skipped_params=skipped_params,
        total_params=quantized_params + skipped_params,
        quantized_ledger=total_ledger,
        skipped_bytes=skipped_bytes,
        wall_time_s=wall_s,
        layers=layer_results,
        skipped_names=skipped_reasons,
        quantized_tensors=kept_qt,
    )
