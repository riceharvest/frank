"""Frank2 (`FRK2`) Rung-2 Gain-Shape Nested Voronoi `E_8 / q E_8` (`GS-E8`) Stateless Lattice Codec.

Key properties:
  - Zero-LUT algebraic `E_8` nearest-point rounding & Voronoi modulo folding with
    Conway-Sloane non-degenerate tie-breaker `TAU` guaranteeing bit-exact
    encode/decode bijection (`max(|pm_enc - pm_dec|) == 0.0`).
  - Vectorized GPU/CPU chunked encoding (bounded VRAM, fast on RTX 3060 / B70) and
    100% stateless parallel decode (Law 2 & Law 6 compliant).
  - Exact tight bit-packing per expert `[E, bytes_per_expert]` (Law 8 & Law 9 compliant).
  - Supports arbitrary exact matched-bpw targets via row-splitting across the 9
    Pareto-optimal `(q, K_s, bits_per_8w)` tiers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

# Conway-Sloane non-degenerate Voronoi boundary tie-breaker (exact FP32/FP64 bijection)
GS_E8_TAU_TUPLE: Tuple[float, ...] = (
    0.0013, 0.0029, 0.0047, 0.0071, 0.0103, 0.0137, 0.0179, 0.0223,
)

# Exact integer matrix `4 * G_E8^{-1}` so `c = ((2 * p) @ M_INT_4X) >> 2` has zero float error!
# Recall G_E8 rows:
#   row 0: [ 2,  0,  0,  0,  0,  0,  0,  0]
#   row 1: [-1,  1,  0,  0,  0,  0,  0,  0]
#   row 2: [ 0, -1,  1,  0,  0,  0,  0,  0]
#   row 3: [ 0,  0, -1,  1,  0,  0,  0,  0]
#   row 4: [ 0,  0,  0, -1,  1,  0,  0,  0]
#   row 5: [ 0,  0,  0,  0, -1,  1,  0,  0]
#   row 6: [ 0,  0,  0,  0,  0, -1,  1,  0]
#   row 7: [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]
# Columns of 2 * G_E8^{-1}:
#   col 0 (2*c0): [ 1,  1,  1,  1,  1,  1,  1, -7]
#   col 1 (2*c1): [ 0,  2,  2,  2,  2,  2,  2,-12]
#   col 2 (2*c2): [ 0,  0,  2,  2,  2,  2,  2,-10]
#   col 3 (2*c3): [ 0,  0,  0,  2,  2,  2,  2, -8]
#   col 4 (2*c4): [ 0,  0,  0,  0,  2,  2,  2, -6]
#   col 5 (2*c5): [ 0,  0,  0,  0,  0,  2,  2, -4]
#   col 6 (2*c6): [ 0,  0,  0,  0,  0,  0,  2, -2]
#   col 7 (2*c7): [ 0,  0,  0,  0,  0,  0,  0,  4]
_G_E8_INV_2X_LIST = [
    [ 1,  0,  0,  0,  0,  0,  0,  0],
    [ 1,  2,  0,  0,  0,  0,  0,  0],
    [ 1,  2,  2,  0,  0,  0,  0,  0],
    [ 1,  2,  2,  2,  0,  0,  0,  0],
    [ 1,  2,  2,  2,  2,  0,  0,  0],
    [ 1,  2,  2,  2,  2,  2,  0,  0],
    [ 1,  2,  2,  2,  2,  2,  2,  0],
    [-7,-12,-10, -8, -6, -4, -2,  4],
]


@dataclass(frozen=True)
class GSE8Tier:
    name: str
    q: int
    k_s: int
    bits_per_8w: int
    approx_gauss_sqnr_db: float

    @property
    def payload_bpw(self) -> float:
        return float(self.bits_per_8w) / 8.0


# Verified Pareto-optimal GS-E8 tier ladder (`k_s * q^8 <= 2^bits_per_8w`)
GS_E8_PARETO_TIERS: Tuple[GSE8Tier, ...] = (
    GSE8Tier("q3_k8",   3,  8, 16,  6.80),
    GSE8Tier("q4_k8",   4,  8, 19, 12.10),
    GSE8Tier("q5_k10",  5, 10, 22, 13.80),
    GSE8Tier("q6_k9",   6,  9, 24, 15.80),
    GSE8Tier("q7_k5",   7,  5, 25, 16.30),
    GSE8Tier("q7_k11",  7, 11, 26, 17.20),
    GSE8Tier("q8_k8",   8,  8, 27, 18.18),
    GSE8Tier("q8_k16",  8, 16, 28, 18.60),
    GSE8Tier("q16_k4", 16,  4, 34, 23.00),
)

_TAU_CACHE: Dict[str, torch.Tensor] = {}
_LANES8_CACHE: Dict[str, torch.Tensor] = {}
_Q_POW_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _get_tau(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _TAU_CACHE.get(key)
    if t is None:
        t = torch.tensor(GS_E8_TAU_TUPLE, device=device, dtype=torch.float32)
        _TAU_CACHE[key] = t
    return t


def _get_lanes8(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _LANES8_CACHE.get(key)
    if t is None:
        t = torch.arange(8, device=device, dtype=torch.int64)
        _LANES8_CACHE[key] = t
    return t


def _get_q_powers(q: int, device: torch.device) -> torch.Tensor:
    key = (int(q), str(device))
    t = _Q_POW_CACHE.get(key)
    if t is None:
        t = torch.tensor([q ** j for j in range(8)], device=device, dtype=torch.int64)
        _Q_POW_CACHE[key] = t
    return t


def round_d8(u: torch.Tensor) -> torch.Tensor:
    """Branchless, atomic-free GPU/CPU nearest-point rounding to `D_8` lattice (even integer sum)."""
    f = torch.floor(u + 0.5)
    diff = u - f
    odd = (f.sum(dim=-1).to(torch.int32) & 1) != 0
    j_star = diff.abs().argmax(dim=-1, keepdim=True)
    is_j = j_star == _get_lanes8(u.device)
    flip_mask = is_j & odd.unsqueeze(-1)
    return torch.where(flip_mask, f + torch.where(diff >= 0.0, 1.0, -1.0), f)


def round_e8(v: torch.Tensor) -> torch.Tensor:
    """Branchless GPU/CPU nearest-point rounding to `E_8 = D_8 U (D_8 + 0.5)`."""
    f0 = round_d8(v)
    f1 = round_d8(v - 0.5) + 0.5
    e0 = (v - f0).pow(2).sum(dim=-1, keepdim=True)
    e1 = (v - f1).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(e0 <= e1, f0, f1)


def e8_voronoi_mod(p: torch.Tensor, q: int, tau: torch.Tensor) -> torch.Tensor:
    """Fold `p in E_8` into the Conway-Sloane `TAU`-shifted Voronoi cell of `q E_8`."""
    inv_q = 1.0 / float(q)
    return p - float(q) * round_e8((p - tau) * inv_q)


def e8_coords_from_point(pm: torch.Tensor, q: int) -> torch.Tensor:
    """Exact integer lattice coordinates `c in {0..q-1}^8` from `pm in E_8` (pure integer, CUDA/XPU/CPU safe)."""
    # Algebraic inverse of G_E8 on exact integer `p2 = round(2 * pm)` (zero matmul, zero float error):
    #   d_j = p2_j - p2_7  (j=0..6)
    #   c_k = (sum_{j=k}^6 d_j) >> 1  for k=1..6
    #   c_0 = (sum_{j=0}^6 d_j) >> 2
    #   c_7 = p2_7
    p2 = torch.round(pm * 2.0).to(torch.int64)
    p7 = p2[..., 7]
    d6 = p2[..., 6] - p7
    s5 = d6 + (p2[..., 5] - p7)
    s4 = s5 + (p2[..., 4] - p7)
    s3 = s4 + (p2[..., 3] - p7)
    s2 = s3 + (p2[..., 2] - p7)
    s1 = s2 + (p2[..., 1] - p7)
    s0 = s1 + (p2[..., 0] - p7)
    c_raw = torch.stack(
        (s0 >> 2, s1 >> 1, s2 >> 1, s3 >> 1, s4 >> 1, s5 >> 1, d6 >> 1, p7),
        dim=-1,
    )
    return torch.remainder(c_raw, int(q))


def e8_point_from_coords(c: torch.Tensor) -> torch.Tensor:
    """Algebraic zero-LUT `p_raw = c @ G_E8` (7 subs + 8 adds + 0.5*c_7)."""
    cf = c.to(torch.float32)
    half_c7 = 0.5 * cf[..., 7]
    v0 = 2.0 * cf[..., 0] - cf[..., 1] + half_c7
    v1 = cf[..., 1] - cf[..., 2] + half_c7
    v2 = cf[..., 2] - cf[..., 3] + half_c7
    v3 = cf[..., 3] - cf[..., 4] + half_c7
    v4 = cf[..., 4] - cf[..., 5] + half_c7
    v5 = cf[..., 5] - cf[..., 6] + half_c7
    v6 = cf[..., 6] + half_c7
    v7 = half_c7
    return torch.stack((v0, v1, v2, v3, v4, v5, v6, v7), dim=-1)


def pack_uint_bits(codes_i64: torch.Tensor, nbits: int) -> torch.Tensor:
    """Vectorized GPU/CPU tight bit-packing of 2D `[E, num_codes]` `int64` (`nbits <= 56`) into `[E, bytes]` `uint8`."""
    e_cnt, num_codes = int(codes_i64.shape[0]), int(codes_i64.shape[1])
    total_bytes = (num_codes * nbits + 7) // 8
    dev = codes_i64.device
    if num_codes == 0:
        return torch.empty((e_cnt, 0), device=dev, dtype=torch.uint8)

    if nbits == 16:
        w = codes_i64.to(torch.int32)
        return torch.stack(((w & 0xFF).to(torch.uint8), ((w >> 8) & 0xFF).to(torch.uint8)), dim=-1).reshape(e_cnt, total_bytes).contiguous()
    if nbits == 24:
        w = codes_i64.to(torch.int32)
        return torch.stack(
            ((w & 0xFF).to(torch.uint8), ((w >> 8) & 0xFF).to(torch.uint8), ((w >> 16) & 0xFF).to(torch.uint8)),
            dim=-1,
        ).reshape(e_cnt, total_bytes).contiguous()
    if nbits == 32:
        w = codes_i64
        return torch.stack(
            [((w >> (8 * b)) & 0xFF).to(torch.uint8) for b in range(4)],
            dim=-1,
        ).reshape(e_cnt, total_bytes).contiguous()

    # General 8-word group vectorized packing on `dev` (zero host sync!)
    pad_w = (-num_codes) % 8
    if pad_w:
        w = F.pad(codes_i64, (0, pad_w), mode="constant", value=0)
    else:
        w = codes_i64
    groups = w.reshape(e_cnt, -1, 8)
    n_groups = int(groups.shape[1])
    out = torch.zeros((e_cnt, n_groups, nbits), device=dev, dtype=torch.uint8)
    for w_idx in range(8):
        bit_off = w_idx * nbits
        byte_start = bit_off // 8
        bit_shift = bit_off % 8
        shifted = groups[:, :, w_idx] << bit_shift
        span = (nbits + bit_shift + 7) // 8
        for b in range(span):
            out[:, :, byte_start + b] |= ((shifted >> (8 * b)) & 0xFF).to(torch.uint8)
    return out.reshape(e_cnt, n_groups * nbits)[:, :total_bytes].contiguous()


def unpack_uint_bits(data_u8: torch.Tensor, num_codes: int, nbits: int) -> torch.Tensor:
    """Vectorized GPU/CPU unpack `[E, bytes]` `uint8` back into `[E, num_codes]` `int64`."""
    e_cnt = int(data_u8.shape[0])
    dev = data_u8.device
    if num_codes == 0:
        return torch.empty((e_cnt, 0), device=dev, dtype=torch.int64)

    if nbits == 16:
        b = data_u8[:, : num_codes * 2].reshape(e_cnt, num_codes, 2).to(torch.int64)
        return b[..., 0] | (b[..., 1] << 8)
    if nbits == 24:
        b = data_u8[:, : num_codes * 3].reshape(e_cnt, num_codes, 3).to(torch.int64)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    if nbits == 32:
        b = data_u8[:, : num_codes * 4].reshape(e_cnt, num_codes, 4).to(torch.int64)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)

    padded_codes = ((num_codes + 7) // 8) * 8
    n_groups = padded_codes // 8
    needed_bytes = n_groups * nbits
    raw = data_u8
    if int(raw.shape[1]) < needed_bytes:
        raw = F.pad(raw, (0, needed_bytes - int(raw.shape[1])), mode="constant", value=0)
    else:
        raw = raw[:, :needed_bytes]
    g_bytes = raw.reshape(e_cnt, n_groups, nbits).to(torch.int64)
    words = torch.empty((e_cnt, n_groups, 8), device=dev, dtype=torch.int64)
    mask = (1 << nbits) - 1
    for w_idx in range(8):
        bit_off = w_idx * nbits
        byte_start = bit_off // 8
        bit_shift = bit_off % 8
        span = (nbits + bit_shift + 7) // 8
        acc = g_bytes[:, :, byte_start]
        for b in range(1, span):
            acc = acc | (g_bytes[:, :, byte_start + b] << (8 * b))
        words[:, :, w_idx] = (acc >> bit_shift) & mask
    return words.reshape(e_cnt, padded_codes)[:, :num_codes]


def _fit_gs_e8_s_table(
    v_all: torch.Tensor,
    q: int,
    k_s: int,
    *,
    max_samples: int = 16384,
    iters: int = 3,
) -> torch.Tensor:
    """Fit adaptive `[K_s]` FP16 gain table on subsampled 8D vectors `v_all [M, 8]`."""
    dev = v_all.device
    m = int(v_all.shape[0])
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    if m == 0:
        return torch.zeros((k_s,), device=dev, dtype=torch.float16)

    if m > max_samples:
        # Deterministic strided subsample (zero randomness, bit-reproducible!)
        idx = torch.linspace(0, m - 1, steps=max_samples, device=dev).long()
        v_sub = v_all[idx]
    else:
        v_sub = v_all

    norms = v_sub.norm(dim=-1)  # [S]
    max_norm = float(norms.amax().item())
    if max_norm <= 0.0:
        return torch.zeros((k_s,), device=dev, dtype=torch.float16)

    probs = torch.linspace(0.06, 0.992, steps=k_s, device=dev, dtype=torch.float32)
    q_norms = torch.quantile(norms, probs)
    s_table = (q_norms / (0.55 * float(q))).clamp(min=fp16_tiny, max=fp16_max)
    # Ensure strictly distinct positive initial scales if quantiles collapsed
    if k_s > 1 and float((s_table[-1] - s_table[0]).item()) < 1e-6:
        s_table = (s_table[0] * torch.linspace(0.5, 1.5, steps=k_s, device=dev)).clamp(min=fp16_tiny, max=fp16_max)

    tau = _get_tau(dev)
    s_n = int(v_sub.shape[0])

    for _ in range(int(iters)):
        best_err = torch.full((s_n,), float("inf"), device=dev, dtype=torch.float32)
        best_k = torch.zeros((s_n,), device=dev, dtype=torch.int64)
        best_pm = torch.zeros_like(v_sub)
        for ki in range(k_s):
            sk = s_table[ki].clamp(min=fp16_tiny)
            p = round_e8(v_sub / sk)
            pm = e8_voronoi_mod(p, q, tau)
            err = (v_sub - pm * sk).pow(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_k = torch.where(better, torch.full_like(best_k, ki), best_k)
            best_pm = torch.where(better.unsqueeze(-1), pm, best_pm)

        # Closed-form least-squares update per gain index k
        dot = (v_sub * best_pm).sum(dim=-1)
        den = best_pm.pow(2).sum(dim=-1)
        num_k = torch.zeros((k_s,), device=dev, dtype=torch.float32).scatter_add_(0, best_k, dot)
        den_k = torch.zeros((k_s,), device=dev, dtype=torch.float32).scatter_add_(0, best_k, den)
        valid = den_k > 1e-12
        updated = (num_k / den_k.clamp(min=1e-12)).clamp(min=fp16_tiny, max=fp16_max)
        s_table = torch.where(valid, updated, s_table)

    return s_table.clamp(min=fp16_tiny, max=fp16_max).to(torch.float16).contiguous()


def encode_gs_e8_core(
    w3_rot: torch.Tensor,
    *,
    tier: GSE8Tier,
    unit_row_scaled: bool = False,
    chunk_vecs: int = 262144,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Vectorized GPU/CPU `GS-E8` encoder for `[E, N, K_pad]` (`K_pad % 8 == 0`).

    Returns `(payload_u8 [E, bytes_per_expert], s_table_fp16 [K_s], row_scales_fp16 [E, N] or None)`.
    When `unit_row_scaled=True`, skips duplicate per-row scaling (`row_scales_fp16=None`).
    """
    e_cnt, n, k_pad = int(w3_rot.shape[0]), int(w3_rot.shape[1]), int(w3_rot.shape[2])
    if k_pad % 8 != 0:
        raise ValueError(f"GS-E8 requires K_pad % 8 == 0, got {k_pad}")

    dev = w3_rot.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    wf = w3_rot.to(dtype=torch.float32)
    row_scales_fp16: Optional[torch.Tensor] = None
    if not unit_row_scaled:
        row_rms = wf.pow(2).mean(dim=-1).sqrt()  # [E, N]
        nz_row = row_rms > 0.0
        rs_eval = row_rms.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
        rs_eval = torch.where(nz_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
        row_scales_fp16 = torch.where(nz_row, rs_eval, torch.zeros_like(rs_eval)).to(torch.float16).contiguous()
        safe_rs = torch.where(nz_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
        v_norm = torch.where(nz_row.unsqueeze(-1), wf / safe_rs, torch.zeros_like(wf))
    else:
        v_norm = wf

    n_blk_per_e = n * (k_pad // 8)
    v_flat = v_norm.reshape(-1, 8)  # [E * n_blk_per_e, 8]
    total_vecs = int(v_flat.shape[0])

    s_table_fp16 = _fit_gs_e8_s_table(v_flat, tier.q, tier.k_s)
    s_table_f32 = s_table_fp16.to(torch.float32)
    tau = _get_tau(dev)
    q = int(tier.q)
    k_s = int(tier.k_s)
    q8 = q ** 8
    q_pows = _get_q_powers(q, dev)

    codes_flat = torch.empty((total_vecs,), device=dev, dtype=torch.int64)
    if float(s_table_f32.amax().item()) <= 0.0:
        codes_flat.zero_()
    else:
        for c0 in range(0, total_vecs, chunk_vecs):
            c1 = min(total_vecs, c0 + chunk_vecs)
            vc = v_flat[c0:c1]
            cn = c1 - c0
            best_err = torch.full((cn,), float("inf"), device=dev, dtype=torch.float32)
            best_k = torch.zeros((cn,), device=dev, dtype=torch.int64)
            best_pm = torch.zeros_like(vc)
            for ki in range(k_s):
                sk = s_table_f32[ki]
                safe_sk = sk if float(sk.item()) > 0.0 else torch.tensor(fp16_tiny, device=dev, dtype=torch.float32)
                p = round_e8(vc / safe_sk)
                pm = e8_voronoi_mod(p, q, tau)
                err = (vc - pm * sk).pow(2).sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_k = torch.where(better, torch.full_like(best_k, ki), best_k)
                best_pm = torch.where(better.unsqueeze(-1), pm, best_pm)
            coords = e8_coords_from_point(best_pm, q)  # [cn, 8] in 0..q-1
            codes_flat[c0:c1] = best_k * q8 + (coords * q_pows).sum(dim=-1)

    payload_u8 = pack_uint_bits(codes_flat.reshape(e_cnt, n_blk_per_e), tier.bits_per_8w)
    return payload_u8, s_table_fp16, row_scales_fp16


def decode_gs_e8_core(
    payload_u8: torch.Tensor,
    s_table_fp16: torch.Tensor,
    row_scales_fp16: Optional[torch.Tensor],
    *,
    e_cnt: int,
    n: int,
    k_pad: int,
    q: int,
    bits_per_8w: int,
    chunk_vecs: int = 262144,
) -> torch.Tensor:
    """Stateless parallel chunked `GS-E8` decoder returning `[E, N, K_pad]` FP32 (bounded VRAM)."""
    dev = payload_u8.device
    n_blk_per_e = n * (k_pad // 8)
    codes_flat = unpack_uint_bits(payload_u8, n_blk_per_e, bits_per_8w).reshape(-1)  # [E * n_blk_per_e]
    total_vecs = int(codes_flat.shape[0])
    q_int = int(q)
    q8 = q_int ** 8
    is_pow2 = (q_int & (q_int - 1)) == 0
    shift = q_int.bit_length() - 1
    mask = q_int - 1

    tau = _get_tau(dev)
    s_table_f32 = s_table_fp16.to(device=dev, dtype=torch.float32)
    v_hat_flat = torch.empty((total_vecs, 8), device=dev, dtype=torch.float32)

    for c0 in range(0, total_vecs, chunk_vecs):
        c1 = min(total_vecs, c0 + chunk_vecs)
        cc = codes_flat[c0:c1]
        if is_pow2:
            k_idx = cc >> (8 * shift)
            c_lanes = [(cc >> (j * shift)) & mask for j in range(8)]
        else:
            k_idx = cc // q8
            rem = cc - k_idx * q8
            c_lanes = []
            for _ in range(8):
                c_lanes.append(rem % q_int)
                rem = rem // q_int
        coords = torch.stack(c_lanes, dim=-1)  # [cn, 8]
        p_raw = e8_point_from_coords(coords)
        p_dec = e8_voronoi_mod(p_raw, q_int, tau)
        s_vals = s_table_f32[k_idx]  # [cn]
        v_hat_flat[c0:c1] = p_dec * s_vals.unsqueeze(-1)

    v_hat = v_hat_flat.reshape(e_cnt, n, k_pad)
    if row_scales_fp16 is not None:
        rs = row_scales_fp16.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        v_hat = v_hat * rs
    return v_hat


def gs_e8_exact_bytes(
    *,
    e_cnt: int,
    n_rows: int,
    k_pad: int,
    tier: GSE8Tier,
    unit_row_scaled: bool,
) -> int:
    """Exact total bytes for `n_rows` encoded with one `GSE8Tier` (payload + s_table + optional row_scales)."""
    n_blk_per_e = n_rows * (k_pad // 8)
    pay_b = e_cnt * ((n_blk_per_e * tier.bits_per_8w + 7) // 8)
    st_b = 2 * tier.k_s
    rs_b = 0 if unit_row_scaled else (2 * e_cnt * n_rows)
    return pay_b + st_b + rs_b


def select_gs_e8_matched_bpw_split(
    *,
    e_cnt: int,
    n: int,
    k_orig: int,
    k_pad: int,
    target_bpw: float,
    pre_overhead_bytes: int,
    unit_row_scaled: bool,
    split_header_bytes: int = 4,
) -> Tuple[GSE8Tier, GSE8Tier, int]:
    """Solve exact `(hi_tier, lo_tier, n_hi)` row-split on `GS_E8_PARETO_TIERS` to match `target_bpw`."""
    num_params = e_cnt * n * k_orig
    target_core_bytes = (target_bpw * float(num_params)) / 8.0 - float(pre_overhead_bytes)

    tiers = GS_E8_PARETO_TIERS
    full_bytes = [
        gs_e8_exact_bytes(e_cnt=e_cnt, n_rows=n, k_pad=k_pad, tier=t, unit_row_scaled=unit_row_scaled)
        for t in tiers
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
    hi_tier = tiers[lo_idx + 1]
    lo_tier = tiers[lo_idx]

    # Estimate continuous n_hi and evaluate neighborhood cleanly with exact integer byte formula
    b_lo_row = (e_cnt * (k_pad // 8) * lo_tier.bits_per_8w) / 8.0 + (0.0 if unit_row_scaled else 2.0 * e_cnt)
    b_hi_row = (e_cnt * (k_pad // 8) * hi_tier.bits_per_8w) / 8.0 + (0.0 if unit_row_scaled else 2.0 * e_cnt)
    fixed_split = 2 * (hi_tier.k_s + lo_tier.k_s) + split_header_bytes
    n_hi_est = (target_core_bytes - fixed_split - n * b_lo_row) / max(1e-6, b_hi_row - b_lo_row)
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
            tot = full_bytes[lo_idx + 1]
        else:
            tot = (
                gs_e8_exact_bytes(e_cnt=e_cnt, n_rows=cand, k_pad=k_pad, tier=hi_tier, unit_row_scaled=unit_row_scaled)
                + gs_e8_exact_bytes(e_cnt=e_cnt, n_rows=n - cand, k_pad=k_pad, tier=lo_tier, unit_row_scaled=unit_row_scaled)
                + split_header_bytes
            )
        err = abs(float(tot) - target_core_bytes)
        if err < best_err:
            best_err = err
            best_n_hi = cand
    return hi_tier, lo_tier, best_n_hi
