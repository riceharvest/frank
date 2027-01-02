"""Frank2 (`FRK2`) Rung-1 Zero-Data Preconditioning & Orthogonal Transforms.

Strictly obeys Law 7 (exact inversion), Law 8 (honest byte accounting),
Law 9 (routed-expert isolation), and Law 10 (preconditioning BEFORE rotation):
  1. B1: Auto-gated MoE shared-mean subtraction (`E >= 4`, 3D routed experts only).
  2. A2: Damped Ruiz matrix equilibration (`c_fp16` col scales + `r_fp16` row scales).
  3. B5: Row DC mean centering (`mu_fp16`, strictly after `c_fp16`, before rotation).
  4. A3: Exact dyadic block-local 1-sided / 2-sided Hadamard (`H_32`, `H_64`,
     `two_sided_h32`, `two_sided_h64`, zero padding on arbitrary non-pow2 dims).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .accounting import SHANNON_DB_PER_BIT

_HADAMARD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_SIGN_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}

SEED_RIGHT_DEFAULT = 0x9E3779B9
SEED_LEFT_DEFAULT = 0x85EBCA6B
SEED_RIGHT_BF2 = 0xC2B2AE35
SEED_LEFT_BF2 = 0x27D4EB2F


def get_hadamard_matrix(size: int, device: torch.device) -> torch.Tensor:
    """Return cached orthonormal symmetric Walsh-Hadamard matrix `H_size` (power of 2)."""
    n = int(size)
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    key = (n, str(device))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    cur = 1
    while cur < n:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        cur *= 2
    h = (h * (1.0 / math.sqrt(float(n)))).to(device=device).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def splitmix32_signs(length: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic bit-identical SplitMix32 sign vector in `{-1.0, +1.0}^length`."""
    n = int(length)
    s_u32 = int(seed) & 0xFFFFFFFF
    key = (n, s_u32, str(device))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    idx = np.arange(n, dtype=np.uint32)
    x = (idx ^ np.uint32(s_u32)) * np.uint32(0x85EBCA6B)
    x = (x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    x = x ^ (x >> np.uint32(16))
    signs = np.where((x & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)
    t = torch.from_numpy(signs).to(device=device)
    _SIGN_CACHE[key] = t
    return t


def _dyadic_chunks(dim: int, block_size: int) -> List[Tuple[int, int]]:
    """Decompose arbitrary `dim >= 1` into `(start, pow2_len)` exact dyadic blocks (`<= block_size`)."""
    chunks: List[Tuple[int, int]] = []
    pos = 0
    full = (dim // block_size) * block_size
    if full > 0:
        chunks.append((0, full))  # handled as batched block_size matmul
        pos = full
    rem = dim - pos
    while rem > 0:
        p2 = 1 << (rem.bit_length() - 1)
        chunks.append((pos, p2))
        pos += p2
        rem -= p2
    return chunks


def apply_dyadic_hadamard_last(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact orthonormal symmetric dyadic block-local Hadamard along last dim (`Q^T Q = I`)."""
    d = int(x.shape[-1])
    if d <= 1 or block_size <= 1:
        return x
    if d % block_size == 0:
        h = get_hadamard_matrix(block_size, x.device)
        return torch.matmul(x.reshape(-1, block_size), h).reshape(x.shape)

    out = torch.empty_like(x)
    pos = 0
    full = (d // block_size) * block_size
    if full > 0:
        h_full = get_hadamard_matrix(block_size, x.device)
        seg = x[..., :full]
        out[..., :full] = torch.matmul(seg.reshape(-1, block_size), h_full).reshape(seg.shape)
        pos = full
    rem = d - pos
    while rem > 0:
        p2 = 1 << (rem.bit_length() - 1)
        seg = x[..., pos : pos + p2]
        if p2 == 1:
            out[..., pos : pos + 1] = seg
        else:
            h_p2 = get_hadamard_matrix(p2, x.device)
            out[..., pos : pos + p2] = torch.matmul(seg.reshape(-1, p2), h_p2).reshape(seg.shape)
        pos += p2
        rem -= p2
    return out


def parse_rotation_spec(rotation: str) -> Tuple[int, int]:
    """Return `(left_block_size, right_block_size)` where `0` means identity."""
    if rotation == "none":
        return 0, 0
    if rotation == "h32":
        return 0, 32
    if rotation == "h64":
        return 0, 64
    if rotation == "h128":
        return 0, 128
    if rotation == "h256":
        return 0, 256
    if rotation == "two_sided_h32":
        return 32, 32
    if rotation == "two_sided_h64":
        return 64, 64
    if rotation == "two_sided_bf64":
        return 64, 64
    if rotation == "asym_h64_r128":
        return 64, 128
    if rotation == "asym_h64_r256":
        return 64, 256
    if rotation == "asym_h64_rbf64":
        return 64, 64
    if rotation == "asym_h32_r256":
        return 32, 256
    if rotation == "asym_h32_r512":
        return 32, 512
    raise ValueError(f"Unsupported rotation={rotation!r}")


def _apply_bf64_forward_last(x: torch.Tensor, seed1: int, seed2: int) -> torch.Tensor:
    """`R6-2` 2-Stage Global Stride-Butterfly `(D_1 H_64) P_stride (D_2 H_64)` along last dim (`Q^T Q = I`)."""
    d = int(x.shape[-1])
    d1 = splitmix32_signs(d, seed1, x.device)
    y1 = apply_dyadic_hadamard_last(x * d1, 64)
    n_blk = d // 64
    if n_blk < 2:
        return y1
    full = n_blk * 64
    lead = x.shape[:-1]
    pref = y1[..., :full].reshape(*lead, n_blk, 64).transpose(-1, -2).contiguous().reshape(*lead, full)
    d2 = splitmix32_signs(full, seed2, x.device)
    pref2 = apply_dyadic_hadamard_last(pref * d2, 64)
    if full == d:
        return pref2
    return torch.cat((pref2, y1[..., full:]), dim=-1)


def _apply_bf64_inverse_last(y: torch.Tensor, seed1: int, seed2: int) -> torch.Tensor:
    """Exact orthogonal inverse of `_apply_bf64_forward_last`."""
    d = int(y.shape[-1])
    d1 = splitmix32_signs(d, seed1, y.device)
    n_blk = d // 64
    if n_blk < 2:
        return apply_dyadic_hadamard_last(y, 64) * d1
    full = n_blk * 64
    lead = y.shape[:-1]
    d2 = splitmix32_signs(full, seed2, y.device)
    z1 = apply_dyadic_hadamard_last(y[..., :full], 64) * d2
    z1_unperm = z1.reshape(*lead, 64, n_blk).transpose(-1, -2).contiguous().reshape(*lead, full)
    z2 = z1_unperm if full == d else torch.cat((z1_unperm, y[..., full:]), dim=-1)
    return apply_dyadic_hadamard_last(z2, 64) * d1


def apply_forward_rotation(
    x: torch.Tensor,
    rotation: str,
    rotation_seed: int = 0,
) -> torch.Tensor:
    """Apply `(H_{bL} D_L) X (D_R H_{bR})` or `two_sided_bf64` to `[E, N, K]` FP32 tensor (exact orthonormal)."""
    if rotation == "two_sided_bf64":
        y = _apply_bf64_forward_last(
            x, SEED_RIGHT_DEFAULT ^ int(rotation_seed), SEED_RIGHT_BF2 ^ int(rotation_seed)
        )
        yt = y.transpose(-1, -2).contiguous()
        y = _apply_bf64_forward_last(
            yt, SEED_LEFT_DEFAULT ^ int(rotation_seed), SEED_LEFT_BF2 ^ int(rotation_seed)
        ).transpose(-1, -2).contiguous()
        return y
    if rotation == "asym_h64_rbf64":
        y = _apply_bf64_forward_last(
            x, SEED_RIGHT_DEFAULT ^ int(rotation_seed), SEED_RIGHT_BF2 ^ int(rotation_seed)
        )
        n = int(y.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), y.device)
        yt = (y * d_l.unsqueeze(-1)).transpose(-1, -2).contiguous()
        return apply_dyadic_hadamard_last(yt, 64).transpose(-1, -2).contiguous()
    b_l, b_r = parse_rotation_spec(rotation)
    y = x
    if b_r > 0:
        k = int(y.shape[-1])
        d_r = splitmix32_signs(k, SEED_RIGHT_DEFAULT ^ int(rotation_seed), y.device)
        y = apply_dyadic_hadamard_last(y * d_r, b_r)
    if b_l > 0:
        n = int(y.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), y.device)
        yt = (y * d_l.unsqueeze(-1)).transpose(-1, -2).contiguous()
        y = apply_dyadic_hadamard_last(yt, b_l).transpose(-1, -2).contiguous()
    return y


def apply_inverse_rotation(
    y: torch.Tensor,
    rotation: str,
    rotation_seed: int = 0,
) -> torch.Tensor:
    """Exact inverse of `apply_forward_rotation`."""
    if rotation == "two_sided_bf64":
        xt = y.transpose(-1, -2).contiguous()
        x = _apply_bf64_inverse_last(
            xt, SEED_LEFT_DEFAULT ^ int(rotation_seed), SEED_LEFT_BF2 ^ int(rotation_seed)
        ).transpose(-1, -2).contiguous()
        x = _apply_bf64_inverse_last(
            x, SEED_RIGHT_DEFAULT ^ int(rotation_seed), SEED_RIGHT_BF2 ^ int(rotation_seed)
        )
        return x
    if rotation == "asym_h64_rbf64":
        n = int(y.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), y.device)
        xt = y.transpose(-1, -2).contiguous()
        x = apply_dyadic_hadamard_last(xt, 64).transpose(-1, -2).contiguous() * d_l.unsqueeze(-1)
        return _apply_bf64_inverse_last(
            x, SEED_RIGHT_DEFAULT ^ int(rotation_seed), SEED_RIGHT_BF2 ^ int(rotation_seed)
        )
    b_l, b_r = parse_rotation_spec(rotation)
    x = y
    if b_l > 0:
        n = int(x.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), x.device)
        xt = x.transpose(-1, -2).contiguous()
        x = apply_dyadic_hadamard_last(xt, b_l).transpose(-1, -2).contiguous() * d_l.unsqueeze(-1)
    if b_r > 0:
        k = int(x.shape[-1])
        d_r = splitmix32_signs(k, SEED_RIGHT_DEFAULT ^ int(rotation_seed), x.device)
        x = apply_dyadic_hadamard_last(x, b_r) * d_r
    return x


def _str_to_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported aux dtype {name!r}")


@dataclass
class PreconditionState:
    """Exact reversible Rung-1 preconditioning state + stored tensors & byte counts."""

    w_rot: torch.Tensor                  # [E, N, K] FP32 ready for core codec
    w_pre_rot: torch.Tensor              # [E, N, K] FP32 just before rotation (for D4 norm check)
    tensors: Dict[str, torch.Tensor]     # Stored auxiliary tensors
    per_expert_keys: Tuple[str, ...]     # Keys indexed on dim 0 by expert e (Law 9)
    shared_mean_bytes: int = 0
    row_scale_bytes: int = 0
    transform_meta_bytes: int = 0
    has_pre_row_scales: bool = False     # True if pre_row_scales normalized rows before H_bL
    moe_mean_applied: bool = False
    ruiz_applied: bool = False
    centering_applied: bool = False
    rotation: str = "h32"
    rotation_seed: int = 0


def check_ruiz_auto_gate(w3: torch.Tensor) -> bool:
    """R3-6 auto-gate for A2 Ruiz (`c_fp16`): True iff column RMS imbalance warrants `16/N` bpw."""
    col_rms = w3.detach().to(torch.float32).pow(2).mean(dim=-2).sqrt()
    c_max = float(col_rms.amax().item())
    if c_max <= 0.0:
        return False
    c_med = float(col_rms.median().item())
    c_mean = float(col_rms.mean().item())
    c_std = float(col_rms.std(unbiased=False).item()) if col_rms.numel() > 1 else 0.0
    ratio_col = c_max / max(c_med, 1e-8)
    cv_col = c_std / max(c_mean, 1e-8)
    return (ratio_col > 1.35) or (cv_col > 0.12)


def check_centering_auto_gate(w3: torch.Tensor) -> bool:
    """R3-6 auto-gate for B5 row DC centering (`mu_fp16`): True iff removed energy beats `16/K` bpw."""
    wf = w3.detach().to(torch.float32)
    k = int(wf.shape[-1])
    sig_pow = float(wf.pow(2).sum(dtype=torch.float64).item())
    if sig_pow <= 1e-18:
        return False
    mu_f32 = wf.mean(dim=-1)
    mu_pow = float(k) * float(mu_f32.pow(2).sum(dtype=torch.float64).item())
    rem_ratio = max(1.0 - mu_pow / sig_pow, 1e-12)
    gain_db = -10.0 * math.log10(rem_ratio)
    thresh_db = SHANNON_DB_PER_BIT * (16.0 / float(max(1, k))) + 0.05
    return gain_db > thresh_db


def apply_rung1_stage_pre_row(
    w3: torch.Tensor,
    *,
    orig_ndim: int,
    enable_moe_shared_mean: bool = False,
    moe_shared_mean_dtype: str = "bf16",
    max_moe_mean_bpw: Optional[float] = None,
    enable_moe_aligned_subspace: bool = False,
    moe_subspace_rank: int = 64,
    enable_lowrank_residual: bool = False,
    lowrank_rank: int = 0,
    enable_ruiz_equilibration: bool = False,
    ruiz_iters: int = 6,
    ruiz_p: float = 0.5,
    ruiz_scale_dtype: str = "fp16",
    enable_channel_centering: bool = False,
    auto_gate_precond: bool = False,
    auto_gate_centering: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[str], int, int, int, bool, bool, bool, bool, bool]:
    """Execute pre-row stages ONLY: B1 -> R2-4 (MoE subspace) -> R6-5 (RD-gated low-rank) -> A2 -> B5.

    Returns `(w_centered, tensors, per_expert_keys, shared_mean_bytes, lowrank_svd_bytes,
              transform_meta_bytes, moe_mean_applied, moe_subspace_applied, lowrank_applied,
              ruiz_applied, centering_applied)`.
    """
    e_cnt, n, k = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    w_work = w3.detach().to(dtype=torch.float32)
    tensors: Dict[str, torch.Tensor] = {}
    per_expert_keys: List[str] = []
    shared_mean_bytes = 0
    lowrank_svd_bytes = 0
    transform_meta_bytes = 0
    moe_mean_applied = False
    moe_subspace_applied = False
    lowrank_applied = False
    ruiz_applied = False
    centering_applied = False

    # 1. B1: Auto-gated MoE shared-mean subtraction (3D routed experts E >= 4 only, Law 9)
    if enable_moe_shared_mean and orig_ndim == 3 and e_cnt >= 4:
        mean_dtype = _str_to_dtype(moe_shared_mean_dtype)
        elem_b = 2 if mean_dtype in (torch.float16, torch.bfloat16) else 4
        cost_bpw = (8.0 * float(elem_b)) / float(e_cnt)
        budget_ok = (max_moe_mean_bpw is None) or (cost_bpw <= float(max_moe_mean_bpw))
        if budget_ok:
            w_bar_q = w_work.mean(dim=0).to(dtype=mean_dtype)  # [N, K]
            sig_pow = float(w_work.pow(2).sum(dtype=torch.float64).item())
            if sig_pow > 0.0:
                resid = w_work - w_bar_q.to(torch.float32).unsqueeze(0)
                err_pow = float(resid.pow(2).sum(dtype=torch.float64).item())
                ratio = max(err_pow / sig_pow, 1e-12)
                gain_db = -10.0 * math.log10(ratio)
                threshold_db = SHANNON_DB_PER_BIT * cost_bpw + 0.15
                if gain_db > threshold_db:
                    w_work = resid
                    tensors["shared_mean"] = w_bar_q.contiguous()
                    shared_mean_bytes = int(w_bar_q.numel()) * int(w_bar_q.element_size())
                    moe_mean_applied = True

    # 1b. R2-4: Auto-gated MoE Permutation-Invariant Aligned-Axis Shared Subspace (3D E >= 8, Law 8/9!)
    if enable_moe_aligned_subspace and orig_ndim == 3 and e_cnt >= 8 and moe_subspace_rank > 0:
        r = min(int(moe_subspace_rank), n // 4, k // 4)
        if r >= 4:
            sub_bytes = 2 * n * r + e_cnt * r * k + 2 * e_cnt * r
            sub_bpw = 8.0 * float(sub_bytes) / float(e_cnt * n * k)
            rem_cap = None if max_moe_mean_bpw is None else max(0.0, float(max_moe_mean_bpw) - (8.0 * shared_mean_bytes / float(e_cnt * n * k)))
            if rem_cap is None or sub_bpw <= rem_cap:
                sig_pow = float(w_work.pow(2).sum(dtype=torch.float64).item())
                if sig_pow > 0.0:
                    # Compute symmetric Gram C = sum_e W_e W_e^T [N, N]
                    # Use chunked matmul to bound VRAM
                    c_gram = torch.zeros((n, n), device=w_work.device, dtype=torch.float32)
                    for e_i in range(e_cnt):
                        we = w_work[e_i]
                        c_gram.addmm_(we, we.T)
                    evals, evecs = torch.linalg.eigh(c_gram.cpu())
                    u_bf16 = evecs[:, -r:].to(device=w_work.device, dtype=torch.bfloat16).contiguous()  # [N, r]
                    u_f32 = u_bf16.to(torch.float32)
                    # Project per expert V_e = U^T @ W_e [E, r, K], quantize V_e to int8 + FP16 row scale
                    v_all = torch.matmul(u_f32.T.unsqueeze(0), w_work)  # [E, r, K]
                    v_amax = v_all.abs().amax(dim=-1)  # [E, r]
                    nz_v = v_amax > 0.0
                    vs_eval = (v_amax / 127.0).clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                    vs_eval = torch.where(nz_v & (vs_eval == 0.0), torch.full_like(vs_eval, fp16_tiny), vs_eval)
                    v_sc_fp16 = torch.where(nz_v, vs_eval, torch.zeros_like(vs_eval)).to(torch.float16).contiguous()
                    safe_vs = torch.where(nz_v, vs_eval, torch.ones_like(vs_eval)).unsqueeze(-1)
                    v_q_i8 = torch.round(v_all / safe_vs).clamp(-127, 127).to(torch.int8).contiguous()
                    v_rec = v_q_i8.to(torch.float32) * v_sc_fp16.to(torch.float32).unsqueeze(-1)
                    w_sub = torch.matmul(u_f32.unsqueeze(0), v_rec)  # [E, N, K]
                    resid_sub = w_work - w_sub
                    err_pow = float(resid_sub.pow(2).sum(dtype=torch.float64).item())
                    gain_db = -10.0 * math.log10(max(err_pow / sig_pow, 1e-12))
                    if gain_db > SHANNON_DB_PER_BIT * sub_bpw + 0.15:
                        w_work = resid_sub
                        tensors["shared_moe_u"] = u_bf16
                        tensors["moe_v_q"] = v_q_i8
                        tensors["moe_v_scale"] = v_sc_fp16
                        per_expert_keys.extend(("moe_v_q", "moe_v_scale"))
                        lowrank_svd_bytes = (
                            int(u_bf16.numel()) * 2
                            + int(v_q_i8.numel())
                            + int(v_sc_fp16.numel()) * 2
                        )
                        moe_subspace_applied = True

    # 1c. R6-5: Unweighted RD-Gated Low-Rank Spike Peeling (strictly BEFORE A2/B5/A3, Law 6/8/9/10!)
    if enable_lowrank_residual and lowrank_rank > 0:
        r_lr = min(int(lowrank_rank), n // 4, k // 4)
        if r_lr >= 1:
            lr_bytes = e_cnt * (n * r_lr + r_lr * k) + 2 * e_cnt * (2 * r_lr)
            lr_bpw = 8.0 * float(lr_bytes) / float(e_cnt * n * k)
            used_bpw = 8.0 * float(shared_mean_bytes + lowrank_svd_bytes) / float(e_cnt * n * k)
            rem_cap = None if max_moe_mean_bpw is None else max(0.0, float(max_moe_mean_bpw) - used_bpw)
            if rem_cap is None or lr_bpw <= rem_cap:
                sig_pow = float(w_work.pow(2).sum(dtype=torch.float64).item())
                if sig_pow > 1e-18:
                    # Deterministic Law-6 cosine basis init `[K, r_lr]` (zero RNG!)
                    idx_k = torch.arange(k, device=w_work.device, dtype=torch.float32).unsqueeze(1) + 0.5
                    idx_r = torch.arange(1, r_lr + 1, device=w_work.device, dtype=torch.float32).unsqueeze(0)
                    q_init = torch.cos((math.pi / float(k)) * idx_k * idx_r)  # [K, r_lr]
                    q_cur = q_init.unsqueeze(0).expand(e_cnt, k, r_lr).contiguous()
                    # 3-step deterministic subspace power iteration (batched across experts)
                    for _ in range(3):
                        z_u = torch.matmul(w_work, q_cur)  # [E, N, r_lr]
                        q_u, _ = torch.linalg.qr(z_u)
                        z_v = torch.matmul(w_work.transpose(-1, -2), q_u)  # [E, K, r_lr]
                        q_cur, _ = torch.linalg.qr(z_v)
                    u_f = q_u  # [E, N, r_lr]
                    # Per-rank symmetric INT8 (1 byte/elem, ~44 dB factor fidelity, CPU/CUDA/XPU universal)
                    u_amax = u_f.abs().amax(dim=1, keepdim=True)  # [E, 1, r_lr]
                    nz_u = u_amax > 0.0
                    us_eval = (u_amax / 127.0).clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                    us_eval = torch.where(nz_u & (us_eval == 0.0), torch.full_like(us_eval, fp16_tiny), us_eval)
                    u_sc_fp16 = torch.where(nz_u, us_eval, torch.zeros_like(us_eval)).to(torch.float16).contiguous()
                    safe_us = torch.where(nz_u, us_eval, torch.ones_like(us_eval))
                    u_q_i8 = torch.round(u_f / safe_us).clamp(-127, 127).to(torch.int8).contiguous()
                    u_rec = u_q_i8.to(torch.float32) * u_sc_fp16.to(torch.float32)  # [E, N, r_lr]

                    # Least-squares optimal V_r given quantized u_rec: (u_rec^T u_rec + eps I)^{-1} u_rec^T W
                    gram_u = torch.matmul(u_rec.transpose(-1, -2), u_rec)  # [E, r_lr, r_lr]
                    gram_u = gram_u + 1e-6 * torch.eye(r_lr, device=w_work.device, dtype=torch.float32).unsqueeze(0)
                    rhs_v = torch.matmul(u_rec.transpose(-1, -2), w_work)  # [E, r_lr, K]
                    v_f = torch.linalg.solve(gram_u, rhs_v)  # [E, r_lr, K]

                    v_amax = v_f.abs().amax(dim=-1, keepdim=True)  # [E, r_lr, 1]
                    nz_v = v_amax > 0.0
                    vs_eval = (v_amax / 127.0).clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
                    vs_eval = torch.where(nz_v & (vs_eval == 0.0), torch.full_like(vs_eval, fp16_tiny), vs_eval)
                    v_sc_fp16 = torch.where(nz_v, vs_eval, torch.zeros_like(vs_eval)).to(torch.float16).contiguous()
                    safe_vs = torch.where(nz_v, vs_eval, torch.ones_like(vs_eval))
                    v_q_i8 = torch.round(v_f / safe_vs).clamp(-127, 127).to(torch.int8).contiguous()
                    v_rec = v_q_i8.to(torch.float32) * v_sc_fp16.to(torch.float32)  # [E, r_lr, K]

                    # Guard #6: measure unweighted Frobenius RD gain AFTER quantizing (U, V)!
                    resid_lr = w_work - torch.matmul(u_rec, v_rec)
                    err_pow = float(resid_lr.pow(2).sum(dtype=torch.float64).item())
                    gain_db = -10.0 * math.log10(max(err_pow / sig_pow, 1e-12))
                    if gain_db > SHANNON_DB_PER_BIT * lr_bpw + 0.15:
                        w_work = resid_lr
                        tensors["lr_u_q"] = u_q_i8
                        tensors["lr_u_scale"] = u_sc_fp16
                        tensors["lr_v_q"] = v_q_i8
                        tensors["lr_v_scale"] = v_sc_fp16
                        per_expert_keys.extend(("lr_u_q", "lr_u_scale", "lr_v_q", "lr_v_scale"))
                        lowrank_svd_bytes += (
                            int(u_q_i8.numel())
                            + int(u_sc_fp16.numel()) * 2
                            + int(v_q_i8.numel())
                            + int(v_sc_fp16.numel()) * 2
                        )
                        lowrank_applied = True

    # 2. A2: Damped Ruiz Equilibration (strictly BEFORE B5 and A3, Law 10; optional R3-6 auto-gate)
    if enable_ruiz_equilibration and ruiz_iters > 0 and ruiz_p > 0.0:
        do_ruiz = (not auto_gate_precond) or check_ruiz_auto_gate(w_work)
        if do_ruiz:
            eps = 1e-6
            m_eq = w_work.clone()
            c = torch.ones((e_cnt, k), device=w_work.device, dtype=torch.float32)
            for _ in range(int(ruiz_iters)):
                sr = (m_eq.pow(2).mean(dim=-1).sqrt() + eps).pow(float(ruiz_p))
                sr_geo = sr.log().mean(dim=-1, keepdim=True).exp().clamp(min=eps)
                sr = (sr / sr_geo).clamp(min=eps)
                m_eq = m_eq / sr.unsqueeze(-1)

                sc = (m_eq.pow(2).mean(dim=-2).sqrt() + eps).pow(float(ruiz_p))
                sc_geo = sc.log().mean(dim=-1, keepdim=True).exp().clamp(min=eps)
                sc = (sc / sc_geo).clamp(min=eps)
                m_eq = m_eq / sc.unsqueeze(-2)
                c = c * sc

            c_dtype = _str_to_dtype(ruiz_scale_dtype)
            if c_dtype == torch.float16:
                c_q = c.clamp(min=fp16_tiny, max=fp16_max).to(torch.float16)
            else:
                c_q = c.clamp(min=eps, max=1e4).to(c_dtype)
            w_work = w_work / c_q.to(torch.float32).unsqueeze(-2)
            tensors["ruiz_col_scales"] = c_q.contiguous()
            per_expert_keys.append("ruiz_col_scales")
            transform_meta_bytes += int(c_q.numel()) * int(c_q.element_size())
            ruiz_applied = True

    # 3. B5: Row DC Mean Centering (strictly AFTER c_q, BEFORE A3, Law 10; optional R3-6 / R7-4 auto-gate)
    if enable_channel_centering:
        do_center = (not (auto_gate_precond or auto_gate_centering)) or check_centering_auto_gate(w_work)
        if do_center:
            mu_f32 = w_work.mean(dim=-1)  # [E, N]
            mu_fp16 = mu_f32.clamp(min=-fp16_max, max=fp16_max).to(torch.float16)
            w_work = w_work - mu_fp16.to(torch.float32).unsqueeze(-1)
            tensors["row_mean"] = mu_fp16.contiguous()
            per_expert_keys.append("row_mean")
            transform_meta_bytes += int(mu_fp16.numel()) * int(mu_fp16.element_size())
            centering_applied = True

    return (
        w_work,
        tensors,
        per_expert_keys,
        shared_mean_bytes,
        lowrank_svd_bytes,
        transform_meta_bytes,
        moe_mean_applied,
        moe_subspace_applied,
        lowrank_applied,
        ruiz_applied,
        centering_applied,
    )


def fit_subband_klt_64(
    w_pre_rot: torch.Tensor,
    *,
    k_orig: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """`R8-1` RD-Gated 64x64 `Subband-KLT` `Q_sub = U_klt @ diag(H_16, H_16, H_16, H_16)`.

    Computes 64x64 block covariance `C` along `K`, checks strict unweighted Law-8 RD gate
    `10*log10(AM(sigma_b^2)/GM(sigma_b^2)) > 6.0206 * (8192*8/P) + 0.20 dB`, and snaps
    `Q_dec = Q_sub.T` to FP16 with exact FP64->FP32 `Q_enc = inv(Q_dec)` (Law 7 zero drift!).
    Returns `(q_dec_fp16 [64, 64], q_enc_f32 [64, 64])` or `None` if gated off.
    """
    e_cnt, n, k = int(w_pre_rot.shape[0]), int(w_pre_rot.shape[1]), int(w_pre_rot.shape[2])
    num_params = e_cnt * n * int(k_orig)
    full = (k // 64) * 64
    if full < 64 or num_params <= 0:
        return None
    dev = w_pre_rot.device
    b64 = w_pre_rot[..., :full].reshape(-1, 64).to(torch.float32)
    n_blk = int(b64.shape[0])
    if n_blk < 64:
        return None
    cov = torch.matmul(b64.T, b64).to(torch.float64) / float(n_blk)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov.cpu())
    evals_desc = evals.flip(0).clamp(min=0.0)
    u_klt = evecs.flip(1)  # [64, 64] descending eigenvectors as columns

    sig_b = evals_desc.reshape(4, 16).mean(dim=1)  # 4 eigen-band variances
    am = float(sig_b.mean().item())
    if am <= 1e-18:
        return None
    gm = float(torch.exp(torch.log(sig_b.clamp(min=1e-12)).mean()).item())
    g_tc_db = 10.0 * math.log10(max(am / max(gm, 1e-12), 1.0))
    bpw_q = (8192.0 * 8.0) / float(num_params)
    if g_tc_db <= SHANNON_DB_PER_BIT * bpw_q + 0.20:
        return None

    h16 = get_hadamard_matrix(16, torch.device("cpu")).to(torch.float64)
    d_h16 = torch.block_diag(h16, h16, h16, h16)  # [64, 64]
    q_sub = torch.matmul(u_klt, d_h16)  # [64, 64] orthogonal
    q_dec_fp16_cpu = q_sub.T.to(torch.float16).contiguous()
    try:
        q_dec_f64 = q_dec_fp16_cpu.to(torch.float64)
        q_enc_f64 = torch.linalg.inv(q_dec_f64)
        err_inv = float((torch.matmul(q_enc_f64, q_dec_f64) - torch.eye(64, dtype=torch.float64)).abs().amax().item())
        if (not math.isfinite(err_inv)) or err_inv > 1e-4:
            return None
    except Exception:
        return None
    return (
        q_dec_fp16_cpu.to(device=dev).contiguous(),
        q_enc_f64.to(device=dev, dtype=torch.float32).contiguous(),
    )


def apply_subband_klt_forward(
    x: torch.Tensor,
    q_enc: torch.Tensor,
    *,
    b_l: int,
    rotation_seed: int = 0,
) -> torch.Tensor:
    """Apply right `Q_enc` on `0..(K//64)*64` (+ dyadic tail) and optional local left `H_{bL} D_L`."""
    k = int(x.shape[-1])
    full = (k // 64) * 64
    y = torch.empty_like(x)
    if full > 0:
        seg = x[..., :full]
        y[..., :full] = torch.matmul(seg.reshape(-1, 64), q_enc).reshape(seg.shape)
    if full < k:
        rem = k - full
        d_tail = splitmix32_signs(rem, SEED_RIGHT_DEFAULT ^ int(rotation_seed), x.device)
        y[..., full:] = apply_dyadic_hadamard_last(x[..., full:] * d_tail, 64)
    if b_l > 0:
        n = int(y.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), y.device)
        yt = (y * d_l.unsqueeze(-1)).transpose(-1, -2).contiguous()
        y = apply_dyadic_hadamard_last(yt, b_l).transpose(-1, -2).contiguous()
    return y


def apply_subband_klt_inverse(
    y: torch.Tensor,
    q_dec_fp16: torch.Tensor,
    *,
    b_l: int,
    rotation_seed: int = 0,
) -> torch.Tensor:
    """Exact Law-7 inverse of `apply_subband_klt_forward` (0 FP16 drift!)."""
    x = y
    if b_l > 0:
        n = int(x.shape[-2])
        d_l = splitmix32_signs(n, SEED_LEFT_DEFAULT ^ int(rotation_seed), x.device)
        xt = x.transpose(-1, -2).contiguous()
        x = apply_dyadic_hadamard_last(xt, b_l).transpose(-1, -2).contiguous() * d_l.unsqueeze(-1)
    k = int(x.shape[-1])
    full = (k // 64) * 64
    out = torch.empty_like(x)
    if full > 0:
        q_dec = q_dec_fp16.to(device=x.device, dtype=torch.float32)
        seg = x[..., :full]
        out[..., :full] = torch.matmul(seg.reshape(-1, 64), q_dec).reshape(seg.shape)
    if full < k:
        rem = k - full
        d_tail = splitmix32_signs(rem, SEED_RIGHT_DEFAULT ^ int(rotation_seed), x.device)
        out[..., full:] = apply_dyadic_hadamard_last(x[..., full:], 64) * d_tail
    return out


def apply_row_norm_and_rotation(
    w_centered: torch.Tensor,
    *,
    rotation: str = "h32",
    rotation_seed: int = 0,
    row_norm_p: float = 1.0,
    enable_subband_klt: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Apply optional `pre_row_scales` (if `b_l > 0`, damped by `row_norm_p`) + A3 or R8-1 Subband-KLT.

    Returns `(w_rot, w_pre_rot, pre_row_scales_fp16_or_None, shared_q_sub_fp16_or_None)`.
    """
    b_l, _ = parse_rotation_spec(rotation)
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    w_work = w_centered
    r_fp16: Optional[torch.Tensor] = None
    if b_l > 0:
        row_rms = w_work.pow(2).mean(dim=-1).sqrt()  # [E, N]
        nz_row = row_rms > 0.0
        if abs(float(row_norm_p) - 1.0) < 1e-6:
            r_raw = row_rms
        else:
            # R9-1: smooth damped intra-matrix row water-filling (0 extra bytes!)
            r_raw = torch.zeros_like(row_rms)
            for e_i in range(int(row_rms.shape[0])):
                nz_e = nz_row[e_i]
                if bool(nz_e.any().item()):
                    rms_e = row_rms[e_i]
                    gmean = rms_e[nz_e].clamp(min=1e-8).log().mean().exp().clamp(min=1e-8)
                    r_raw[e_i] = torch.where(
                        nz_e,
                        gmean * (rms_e / gmean).pow(float(row_norm_p)),
                        torch.zeros_like(rms_e),
                    )
        r_eval = r_raw.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
        r_eval = torch.where(nz_row & (r_eval == 0.0), torch.full_like(r_eval, fp16_tiny), r_eval)
        r_fp16 = torch.where(nz_row, r_eval, torch.zeros_like(r_eval)).to(torch.float16).contiguous()
        safe_r = torch.where(nz_row, r_eval, torch.ones_like(r_eval)).unsqueeze(-1)
        w_work = torch.where(nz_row.unsqueeze(-1), w_work / safe_r, torch.zeros_like(w_work))

    w_pre_rot = w_work
    q_sub_fp16: Optional[torch.Tensor] = None
    if enable_subband_klt:
        klt_res = fit_subband_klt_64(w_pre_rot, k_orig=int(w_pre_rot.shape[-1]))
        if klt_res is not None:
            q_sub_fp16, q_enc = klt_res
            w_rot = apply_subband_klt_forward(w_pre_rot, q_enc, b_l=b_l, rotation_seed=rotation_seed)
            return w_rot, w_pre_rot, r_fp16, q_sub_fp16

    w_rot = apply_forward_rotation(w_pre_rot, rotation=rotation, rotation_seed=rotation_seed)
    return w_rot, w_pre_rot, r_fp16, None


def apply_rung1_precondition(
    w3: torch.Tensor,
    *,
    orig_ndim: int,
    enable_moe_shared_mean: bool = False,
    moe_shared_mean_dtype: str = "bf16",
    max_moe_mean_bpw: Optional[float] = None,
    enable_ruiz_equilibration: bool = False,
    ruiz_iters: int = 6,
    ruiz_p: float = 0.5,
    ruiz_scale_dtype: str = "fp16",
    enable_channel_centering: bool = False,
    auto_gate_precond: bool = False,
    auto_gate_centering: bool = False,
    rotation: str = "h32",
    rotation_seed: int = 0,
) -> PreconditionState:
    """Execute canonical Law-10 Rung-1 pipeline: B1 -> A2 -> B5 -> (r_norm if H_bL) -> A3."""
    (
        w_centered,
        tensors,
        per_expert_keys,
        shared_mean_bytes,
        _lowrank_svd_bytes,
        transform_meta_bytes,
        moe_mean_applied,
        _moe_subspace_applied,
        _lowrank_applied,
        ruiz_applied,
        centering_applied,
    ) = apply_rung1_stage_pre_row(
        w3,
        orig_ndim=orig_ndim,
        enable_moe_shared_mean=enable_moe_shared_mean,
        moe_shared_mean_dtype=moe_shared_mean_dtype,
        max_moe_mean_bpw=max_moe_mean_bpw,
        enable_ruiz_equilibration=enable_ruiz_equilibration,
        ruiz_iters=ruiz_iters,
        ruiz_p=ruiz_p,
        ruiz_scale_dtype=ruiz_scale_dtype,
        enable_channel_centering=enable_channel_centering,
        auto_gate_precond=auto_gate_precond,
        auto_gate_centering=auto_gate_centering,
    )

    w_rot, w_pre_rot, r_fp16, _q_sub = apply_row_norm_and_rotation(
        w_centered,
        rotation=rotation,
        rotation_seed=rotation_seed,
    )
    row_scale_bytes = 0
    has_pre_row_scales = False
    if r_fp16 is not None:
        tensors["pre_row_scales"] = r_fp16
        per_expert_keys.append("pre_row_scales")
        row_scale_bytes = int(r_fp16.numel()) * int(r_fp16.element_size())
        has_pre_row_scales = True

    return PreconditionState(
        w_rot=w_rot,
        w_pre_rot=w_pre_rot,
        tensors=tensors,
        per_expert_keys=tuple(per_expert_keys),
        shared_mean_bytes=shared_mean_bytes,
        row_scale_bytes=row_scale_bytes,
        transform_meta_bytes=transform_meta_bytes,
        has_pre_row_scales=has_pre_row_scales,
        moe_mean_applied=moe_mean_applied,
        ruiz_applied=ruiz_applied,
        centering_applied=centering_applied,
        rotation=rotation,
        rotation_seed=rotation_seed,
    )


def invert_rung1_post_row(
    w_centered_hat: torch.Tensor,
    tensors: Dict[str, torch.Tensor],
    *,
    centering_applied: bool = False,
    ruiz_applied: bool = False,
    lowrank_applied: bool = False,
    moe_subspace_applied: bool = False,
    moe_mean_applied: bool = False,
) -> torch.Tensor:
    """Undo post-band stages ONLY: B5 -> A2 -> R6-5 low-rank -> R2-4 MoE subspace -> B1."""
    x = w_centered_hat.to(torch.float32)
    if centering_applied:
        mu = tensors["row_mean"].to(device=x.device, dtype=torch.float32).unsqueeze(-1)
        x = x + mu
    if ruiz_applied:
        c = tensors["ruiz_col_scales"].to(device=x.device, dtype=torch.float32).unsqueeze(-2)
        x = x * c
    if lowrank_applied:
        uq = tensors["lr_u_q"].to(device=x.device, dtype=torch.float32)
        us = tensors["lr_u_scale"].to(device=x.device, dtype=torch.float32)
        vq = tensors["lr_v_q"].to(device=x.device, dtype=torch.float32)
        vs = tensors["lr_v_scale"].to(device=x.device, dtype=torch.float32)
        x = x + torch.matmul(uq * us, vq * vs)
    if moe_subspace_applied:
        u = tensors["shared_moe_u"].to(device=x.device, dtype=torch.float32)  # [N, r]
        vq = tensors["moe_v_q"].to(device=x.device, dtype=torch.float32)      # [E, r, K]
        vs = tensors["moe_v_scale"].to(device=x.device, dtype=torch.float32).unsqueeze(-1)  # [E, r, 1]
        x = x + torch.matmul(u.unsqueeze(0), vq * vs)
    if moe_mean_applied:
        w_bar = tensors["shared_mean"].to(device=x.device, dtype=torch.float32).unsqueeze(0)
        x = x + w_bar
    return x


def invert_rung1_precondition(
    w_rot_hat: torch.Tensor,
    tensors: Dict[str, torch.Tensor],
    *,
    rotation: str = "h32",
    rotation_seed: int = 0,
    has_pre_row_scales: bool = False,
    subband_klt_applied: bool = False,
    centering_applied: bool = False,
    ruiz_applied: bool = False,
    lowrank_applied: bool = False,
    moe_subspace_applied: bool = False,
    moe_mean_applied: bool = False,
) -> torch.Tensor:
    """Exact Law-7 inverse of `apply_rung1_precondition`: inv_A3/KLT -> pre_row_scales -> B5 -> A2 -> R6-5 -> R2-4 -> B1."""
    if subband_klt_applied:
        b_l, _ = parse_rotation_spec(rotation)
        x = apply_subband_klt_inverse(
            w_rot_hat.to(torch.float32),
            tensors["shared_q_sub"],
            b_l=b_l,
            rotation_seed=rotation_seed,
        )
    else:
        x = apply_inverse_rotation(w_rot_hat.to(torch.float32), rotation=rotation, rotation_seed=rotation_seed)
    if has_pre_row_scales:
        r = tensors["pre_row_scales"].to(device=x.device, dtype=torch.float32).unsqueeze(-1)
        x = x * r
    return invert_rung1_post_row(
        x,
        tensors,
        centering_applied=centering_applied,
        ruiz_applied=ruiz_applied,
        lowrank_applied=lowrank_applied,
        moe_subspace_applied=moe_subspace_applied,
        moe_mean_applied=moe_mean_applied,
    )
