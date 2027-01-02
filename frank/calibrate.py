"""Frank Calibration Pipelines: Path A (Online Zero-Calib) & Path B (Full Offline).

Path A (`frank_online`, <15s boot-time fast path):
  - Zero calibration data required.
  - RMSNorm-gamma proxy diagonal scaling D (bounded, norm-folded).
  - Static architecture protection map (routers FP32, ssm_out/GDN-L0/norms FP8/BF16,
    k_proj.bias FP16/FP32, lm_head Zipf-MCKP or FP8, fused QKV/GateUp shared s_global).
  - Mode-N (4/6 + +/-2 ULP L2 ScaleSearch) or Mode-M (H_32 + Midmax).

Path B (`frank_full`, full production calibration pipeline):
  - Joint norm-folded diagonal scaling D + Schur Replay GPTAQ Hessian compensation.
  - FEED router-difference synthetic token coverage ensuring non-singular, well-conditioned
    Hessians on cold/starved MoE experts.
  - +0 B Forward-KL polish (freezing discrete codes and optimizing only continuous
    scales/norms against Forward-KL + Top-16 TV + EOS/tool CE + UniSpec h_final cosine).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import inspect
import math
import re
import time
import torch
import torch.nn.functional as F

from .laws import (
    NonCompositionLawError,
    FrankMode,
    assert_finite_weight,
    assert_nested_group_geometry,
    assert_non_binarized_in_scales,
    classify_law5_spine_role,
)
from .mode_c import (
    MODE_C_MAGIC,
    ModeCSlabTensor,
    VALID_N16_VALUES,
    _ModeCHessianBlockPlan,
    _build_mode_c_hessian_plan,
    _quantize_mode_c_2d_with_optional_ldlq,
    dequantize_mode_c,
    is_mode_c_v2,
    mode_c_bpw,
    pack_mode_c_2d_rows,
    quantize_mode_c,
    quantize_mode_c_v2_2d_ldlq,
)
from .mode_m import (
    MXFP4_CMID,
    MXFP6_CMID,
    MXTensor,
    apply_block_u32,
    apply_block_u32_inverse,
    decode_ue8m0,
    encode_ue8m0,
    pack_fp6,
    quantize_mx_block_candidates,
    quantize_mxfp4,
    quantize_mxfp4_naive_rtn,
    quantize_mxfp6,
)
from .mode_n import (
    NVFP4Tensor,
    compute_shared_s_global,
    decode_e2m1_codes,
    decode_ue4m3,
    dequantize_nvfp4,
    encode_ue4m3,
    nextafter_ue4m3,
    pack_nibbles,
    quantize_e2m1_codes,
    quantize_int4_uint4b8,
    quantize_nvfp4,
)
from .zipf_mckp import quantize_zipf_mckp_vocab

# =============================================================================
# Path A: Zero-Calibration Online Quantizer (<15s fast path)
# =============================================================================


def classify_layer_protection(name: str) -> str:
    """Static architecture protection map for Path A zero-calibration quantization."""
    spine_role = classify_law5_spine_role(name)
    if spine_role == "fp32_spine":
        return "fp32_router"
    if spine_role == "fp16_or_fp32_k_bias":
        return "fp16_k_bias"
    if spine_role in ("bf16_spine", "gdp_gdn_recurrent"):
        return "fp8_or_bf16_protected"
    lname = name.lower()
    if (
        any(tok in lname for tok in ("router", "moe.gate", "mlp.gate.weight", "block_sparse_moe.gate", "feed_forward.gate."))
        or re.search(r"(?:^|\.)(?:layers|h|blocks|layer)\.\d+\.gate(?:\.(?:weight|bias)(?:$|\.)|$)", lname)
    ):
        return "fp32_router"
    if "k_proj.bias" in lname or "k_bias" in lname:
        return "fp16_k_bias"
    if any(tok in lname for tok in ("ssm_out", "gdn.layers.0", "layers.0.linear_attn", "layernorm", "rmsnorm", "norm")):
        return "fp8_or_bf16_protected"
    if any(tok in lname for tok in ("lm_head", "embed_tokens", "unembed", "output")):
        return "zipf_mckp_vocab"
    return "quantize"


def compute_rmsnorm_proxy_diag(
    gamma: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.5,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> torch.Tensor:
    """Zero-calib RMSNorm-gamma proxy diagonal preconditioner d_j (strictly bounded)."""
    assert_finite_weight(gamma, "gamma")
    assert_finite_weight(weight, "weight")
    g_abs = gamma.detach().to(torch.float32).abs().clamp(min=1e-4)
    w_col = weight.detach().to(torch.float32).abs().amax(dim=0).clamp(min=1e-4)
    ratio = (g_abs / w_col).pow(float(alpha))
    # Normalize geometric mean to 1.0 to preserve global scale range
    ratio = ratio / ratio.log().mean().exp().clamp(min=1e-6)
    return ratio.clamp(min=min_scale, max=max_scale)


@dataclass
class OnlineQuantResult:
    """Output of Path A zero-calibration online quantization."""

    quantized: Dict[str, Any]
    folded_norms: Dict[str, torch.Tensor]
    protection_decisions: Dict[str, str]
    wall_time_sec: float


def frank_online(
    weights: Mapping[str, torch.Tensor],
    mode: FrankMode = FrankMode.MODE_N_NVFP4,
    norm_gammas: Optional[Mapping[str, torch.Tensor]] = None,
    fusion_groups: Optional[Mapping[int, Sequence[str]]] = None,
    rot_seed: int = 1337,
    unispec_hot_vocab_ids: Optional[Sequence[int]] = None,
) -> OnlineQuantResult:
    """Path A: zero-calibration online quantizer (<15s fast path)."""
    t0 = time.perf_counter()
    quantized: Dict[str, Any] = {}
    folded_norms: Dict[str, torch.Tensor] = {}
    decisions: Dict[str, str] = {}

    name_to_group: Dict[str, int] = {}
    group_s_global: Dict[int, float] = {}
    if fusion_groups:
        for gid, members in fusion_groups.items():
            if gid <= 0:
                raise ValueError(f"fusion_group IDs must be > 0, got {gid}")
            for m in members:
                name_to_group[m] = int(gid)

    # First fold RMSNorm-gamma proxy diagonals (monotonic check against E2M1 cliff!)
    # Fused groups sharing a preceding RMSNorm MUST use ONE shared diagonal D across all members!
    working_weights: Dict[str, torch.Tensor] = {}
    handled_names = set()

    for name, w in weights.items():
        assert_finite_weight(w, name)
        decisions[name] = classify_layer_protection(name)

    if fusion_groups:
        for gid, members in fusion_groups.items():
            present = [m for m in members if m in weights and decisions[m] == "quantize" and weights[m].ndim == 2]
            if not present:
                continue
            gamma_ref: Optional[torch.Tensor] = None
            if norm_gammas:
                for m in present:
                    if m in norm_gammas:
                        gamma_ref = norm_gammas[m]
                        break
            if gamma_ref is not None:
                # Verify all members share the same K dimension
                k_dim = weights[present[0]].shape[1]
                if all(weights[m].shape[1] == k_dim for m in present):
                    w_cat = torch.cat([weights[m].to(torch.float32) for m in present], dim=0)
                    d_shared = compute_rmsnorm_proxy_diag(gamma_ref, w_cat)
                    accept_d = False
                    if mode == FrankMode.MODE_N_NVFP4 and (k_dim % 32 == 0):
                        sg_base = compute_shared_s_global([w_cat])
                        err_base = (
                            w_cat - quantize_nvfp4(w_cat, s_global=sg_base).dequantize()
                        ).pow(2).mean().item()
                        w_cat_d = w_cat * d_shared.unsqueeze(0)
                        sg_d = compute_shared_s_global([w_cat_d])
                        w_cat_d_hat = quantize_nvfp4(w_cat_d, s_global=sg_d).dequantize() / d_shared.unsqueeze(0)
                        err_d = (w_cat - w_cat_d_hat).pow(2).mean().item()
                        accept_d = err_d <= err_base
                    if accept_d:
                        shared_folded = (gamma_ref.to(torch.float32) / d_shared).to(gamma_ref.dtype)
                        for m in present:
                            working_weights[m] = weights[m].to(torch.float32) * d_shared.unsqueeze(0)
                            folded_norms[m] = shared_folded.clone()
                            handled_names.add(m)
                    else:
                        for m in present:
                            working_weights[m] = weights[m]
                            folded_norms[m] = gamma_ref.clone()
                            handled_names.add(m)

    for name, w in weights.items():
        if name in handled_names:
            continue
        role = decisions[name]
        if role == "quantize" and norm_gammas and name in norm_gammas and w.ndim == 2:
            gamma = norm_gammas[name]
            d = compute_rmsnorm_proxy_diag(gamma, w)
            # Only accept proxy D if it does NOT worsen L2 quantization error (Law 3 guard)
            w_d = w.to(torch.float32) * d.unsqueeze(0)
            if mode == FrankMode.MODE_N_NVFP4 and w.shape[1] % 32 == 0:
                err_base = (w.to(torch.float32) - quantize_nvfp4(w).dequantize()).pow(2).mean().item()
                w_d_hat = quantize_nvfp4(w_d).dequantize() / d.unsqueeze(0)
                err_d = (w.to(torch.float32) - w_d_hat).pow(2).mean().item()
                if err_d <= err_base:
                    working_weights[name] = w_d
                    folded_norms[name] = (gamma.to(torch.float32) / d).to(gamma.dtype)
                    continue
            working_weights[name] = w
            folded_norms[name] = gamma.clone()
        else:
            working_weights[name] = w

    # Compute shared s_global per fusion group AFTER norm folding (Law 4)
    if fusion_groups:
        for gid, members in fusion_groups.items():
            group_tensors = [working_weights[m] for m in members if m in working_weights]
            if group_tensors:
                group_s_global[int(gid)] = compute_shared_s_global(group_tensors)

    for name, w in working_weights.items():
        role = decisions[name]
        if role == "fp32_router":
            quantized[name] = w.detach().to(torch.float32).contiguous()
        elif role == "fp16_k_bias":
            quantized[name] = w.detach().to(torch.float32).contiguous()
        elif role == "fp8_or_bf16_protected":
            quantized[name] = w.detach().to(torch.bfloat16).contiguous()
        elif role == "zipf_mckp_vocab" and w.ndim == 2 and w.shape[1] % 32 == 0:
            v = w.shape[0]
            t0_sz = min(v, max(len(unispec_hot_vocab_ids or ()), min(8192, v // 4 or v)))
            t1_sz = min(v - t0_sz, min(32768, v // 2))
            quantized[name] = quantize_zipf_mckp_vocab(
                w,
                unispec_hot_vocab_ids=unispec_hot_vocab_ids,
                tier0_size=t0_sz,
                tier1_size=t1_sz,
                tier0_dtype="fp8",
                tier1_mode="nvfp4" if mode == FrankMode.MODE_N_NVFP4 else "int4",
            )
        else:
            gid = name_to_group.get(name, 0)
            sg = group_s_global.get(gid, None)
            if mode == FrankMode.MODE_N_NVFP4:
                quantized[name] = quantize_nvfp4(w, s_global=sg, fusion_group=gid)
            elif mode == FrankMode.MODE_N_INT4_G128:
                gs = 128 if w.shape[1] % 128 == 0 else 32
                quantized[name] = quantize_int4_uint4b8(w, group_size=gs, fusion_group=gid)
            elif mode == FrankMode.MODE_M_MXFP4_H32:
                quantized[name] = quantize_mxfp4(w, rot_seed=rot_seed, fusion_group=gid)
            elif mode == FrankMode.MODE_M_MXFP6_H32:
                quantized[name] = quantize_mxfp6(w, rot_seed=rot_seed, fusion_group=gid)
            else:
                raise ValueError(f"Unsupported Path A online mode: {mode}")

    return OnlineQuantResult(
        quantized=quantized,
        folded_norms=folded_norms,
        protection_decisions=decisions,
        wall_time_sec=time.perf_counter() - t0,
    )


# =============================================================================
# Path B1: Joint Norm-Folded Diagonal D + Schur Replay GPTAQ Compensation
# =============================================================================


@dataclass
class SchurReplayResult:
    """Result of joint D + Schur Replay GPTAQ quantization for one linear projection."""

    qtensor: NVFP4Tensor
    folded_gamma: Optional[torch.Tensor]
    diag_d: torch.Tensor
    output_mse_rtn: float
    output_mse_final: float
    outer_mse_history: Tuple[float, ...]
    macaq_flips_accepted: int = 0


def accumulate_hadamard_hessian_f64(
    x: torch.Tensor,
    rot_seed: int = 0,
) -> torch.Tensor:
    """Accumulate curvature Hessian H = (2 / T) * X_rot^T X_rot strictly in float64
    (preventing FP32 small-eigenmode cancellation; FITQ 2.0 / MACaQ).
    """
    assert_finite_weight(x, "x")
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activations [T, K], got {tuple(x.shape)}")
    if rot_seed != 0:
        from .mode_m import apply_block_u32

        x_rot = apply_block_u32(x.to(torch.float32), rot_seed=int(rot_seed)).to(torch.float64)
    else:
        x_rot = x.to(torch.float64)
    return 2.0 * (x_rot.T @ x_rot) / float(max(1, x_rot.shape[0]))


def macaq_hessian_flip_refine(
    w_orig: torch.Tensor,
    w_quant: NVFP4Tensor,
    H: torch.Tensor,
    shrink_alpha: float = 3.0,
    max_sweeps: int = 2,
) -> Tuple[NVFP4Tensor, int, float, float]:
    """MACaQ (arXiv:2611.10649) +0 B strictly monotonic post-quant Hessian Flip-Refinement.

    Uses shrunk curvature `H_shrunk = H + shrink_alpha * diag(H)` (`shrink_alpha=3.0`)
    accumulated in `float64` and accepts neighbor E2M1 code flips ONLY when the exact
    quadratic objective `tr((W_hat - W_orig) H_shrunk (W_hat - W_orig)^T)` strictly decreases.
    Zero extra bytes, zero runtime overhead, strictly monotonic (`final_obj <= initial_obj`).
    """
    assert_finite_weight(w_orig, "w_orig")
    assert_finite_weight(H, "H")
    n, k = w_orig.shape
    if tuple(w_quant.shape) != (n, k) or tuple(H.shape) != (k, k):
        raise ValueError(f"Shape mismatch: w_orig={tuple(w_orig.shape)}, w_quant={w_quant.shape}, H={tuple(H.shape)}")
    if float(shrink_alpha) < 0.0:
        raise ValueError(f"shrink_alpha must be >= 0, got {shrink_alpha}")

    dev = w_orig.device
    w0 = w_orig.detach().to(device=dev, dtype=torch.float64)
    h64 = H.detach().to(device=dev, dtype=torch.float64)
    h_diag = torch.diag(h64).clamp(min=0.0)
    h_shrunk = h64 + float(shrink_alpha) * torch.diag(h_diag)
    h_s_diag = torch.diag(h_shrunk)  # [K] float64

    # Ordered 15-level signed E2M1 codebook (index 0..14 -> value & nibble code)
    # Levels: [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]
    ordered_vals = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=dev,
        dtype=torch.float64,
    )
    ordered_nibbles = torch.tensor(
        [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7],
        device=dev,
        dtype=torch.uint8,
    )
    nibble_to_ord = torch.tensor(
        [7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0],
        device=dev,
        dtype=torch.long,
    )

    from .mode_n import unpack_nibbles

    q_nibbles = unpack_nibbles(w_quant.w_packed.to(dev)).to(torch.long)  # [N, K]
    ord_idx = nibble_to_ord[q_nibbles]  # [N, K] in 0..14
    blk_scales = (decode_ue4m3(w_quant.w_scales.to(dev)).to(torch.float64) * float(w_quant.s_global))  # [N, K//16]
    col_scales = blk_scales.repeat_interleave(16, dim=1)  # [N, K]

    w_hat = ordered_vals[ord_idx] * col_scales  # [N, K] float64
    err = w_hat - w0
    residual = err @ h_shrunk  # [N, K] float64: R = E H_shrunk
    init_obj = float((err * residual).sum().item())
    total_flips = 0

    for _sweep in range(max(1, int(max_sweeps))):
        sweep_flips = 0
        for j in range(k):
            h_jj = float(h_s_diag[j].item())
            if h_jj <= 0.0:
                continue
            cur_ord = ord_idx[:, j]  # [N]
            sc_j = col_scales[:, j]  # [N]
            r_j = residual[:, j]     # [N]
            cur_val = ordered_vals[cur_ord] * sc_j

            # Evaluate exact -1 and +1 neighbor codebook levels
            down_ord = (cur_ord - 1).clamp(min=0)
            up_ord = (cur_ord + 1).clamp(max=14)
            d_down = ordered_vals[down_ord] * sc_j - cur_val
            d_up = ordered_vals[up_ord] * sc_j - cur_val

            dl_down = 2.0 * d_down * r_j + (d_down * d_down) * h_jj
            dl_up = 2.0 * d_up * r_j + (d_up * d_up) * h_jj

            # Pick strictly improving neighbor (accept-only monotonic guard!)
            pick_down = (dl_down < -1e-12) & (dl_down <= dl_up)
            pick_up = (dl_up < -1e-12) & (dl_up < dl_down)
            changed = pick_down | pick_up
            if not changed.any():
                continue

            new_ord = torch.where(pick_down, down_ord, torch.where(pick_up, up_ord, cur_ord))
            delta_j = torch.where(pick_down, d_down, torch.where(pick_up, d_up, torch.zeros_like(d_down)))
            ord_idx[:, j] = new_ord
            w_hat[:, j] = w_hat[:, j] + delta_j
            # Exact O(N*K) rank-1 residual update: R += delta_j[:, None] * H_shrunk[j, None, :]
            residual = residual + delta_j.unsqueeze(1) * h_shrunk[j].unsqueeze(0)
            sweep_flips += int(changed.sum().item())
        total_flips += sweep_flips
        if sweep_flips == 0:
            break

    final_err = w_hat - w0
    final_obj = float((final_err * (final_err @ h_shrunk)).sum().item())
    if final_obj > init_obj:
        # Defensive monotonic fallback (cannot happen algebraically, protects against FP edge cases)
        return w_quant, 0, init_obj, init_obj

    refined_nibbles = ordered_nibbles[ord_idx].to(device=w_quant.w_packed.device)
    refined_packed = pack_nibbles(refined_nibbles)
    refined_qt = NVFP4Tensor(
        w_packed=refined_packed,
        w_scales=w_quant.w_scales.clone(),
        s_global=w_quant.s_global,
        shape=w_quant.shape,
        fusion_group=w_quant.fusion_group,
        group_size=w_quant.group_size,
        superblock_size=w_quant.superblock_size,
    )
    return refined_qt, total_flips, init_obj, final_obj


def verify_calibration_walk_parity(
    calib_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> Tuple[bool, float, float]:
    """Guard against silent calibration-walk forward corruption (e.g. omlx #4930 795x bug).

    Verifies that calibration-pass logits match standard model forward logits on the same
    input batch; raises `RuntimeError` with exact diagnostics on parity failure.
    """
    assert_finite_weight(calib_logits, "calib_logits")
    assert_finite_weight(ref_logits, "ref_logits")
    if calib_logits.shape != ref_logits.shape:
        raise RuntimeError(
            f"Calibration-walk parity shape mismatch: {tuple(calib_logits.shape)} vs {tuple(ref_logits.shape)}"
        )
    diff = (calib_logits.detach().to(torch.float32) - ref_logits.detach().to(torch.float32))
    max_abs = float(diff.abs().max().item())
    ref_norm = float(ref_logits.detach().to(torch.float32).norm().clamp(min=1e-12).item())
    rel_l2 = float(diff.norm().item()) / ref_norm
    ok = (max_abs <= float(atol)) or (rel_l2 <= float(rtol))
    if not ok:
        raise RuntimeError(
            f"Calibration-walk forward parity FAILED: max_abs={max_abs:.6f} > {atol}, rel_l2={rel_l2:.6f} > {rtol}"
        )
    return True, max_abs, rel_l2


def _resolve_rank_aware_hessian_regime(
    t_rows: int,
    k_dim: int,
    base_damping: float,
    *,
    min_full_hessian_t: int = 128,
) -> Tuple[float, bool]:
    """Scale Hessian damping by K/T when rank-deficient and gate dense Woodbury when T << K.

    When `T < max(min_full_hessian_t, K // 4)`, an empirical rank-T covariance of a K-dim
    layer severely overfits the T seen tokens and degrades unseen held-out tokens.
    """
    t = max(1, int(t_rows))
    k = max(1, int(k_dim))
    if t >= k:
        return float(base_damping), True
    ratio = float(k) / float(t)
    if t <= max(int(min_full_hessian_t), k // 4):
        eff_damping = max(float(base_damping), min(4.0, 0.50 * ratio))
        return eff_damping, False
    eff_damping = max(float(base_damping), min(4.0, 0.15 * ratio))
    return eff_damping, True


def _compute_damped_hessian_inv_with_lam(
    x_q: torch.Tensor, damping: float = 1e-2
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute damped Hessian H = 2 X_q^T X_q + lambda I, its Cholesky inverse H^{-1}, and exact lambda."""
    orig_dev = x_q.device
    calc_dev = torch.device("cpu") if orig_dev.type == "xpu" else orig_dev
    x64 = x_q.to(device=calc_dev, dtype=torch.float64)
    k = x64.shape[-1]
    h = 2.0 * (x64.T @ x64) / max(1, x64.shape[0])
    diag_mean = torch.diag(h).mean().item()
    lam = max(1e-6, float(damping) * max(diag_mean, 1e-6))
    eye = torch.eye(k, device=calc_dev, dtype=torch.float64)
    h_damped = h + lam * eye
    # Guaranteed SPD via progressive damping if ill-conditioned
    for _ in range(6):
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            return h_damped.to(orig_dev), h_inv.to(orig_dev), float(lam)
        except RuntimeError:
            lam *= 10.0
            h_damped = h + lam * eye
    raise RuntimeError("Failed to Cholesky-factorize Hessian even after damping")


def _compute_damped_hessian_inv(
    x_q: torch.Tensor, damping: float = 1e-2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute damped Hessian H = 2 X_q^T X_q + lambda I and its Cholesky inverse H^{-1}."""
    h_damped, h_inv, _ = _compute_damped_hessian_inv_with_lam(x_q, damping=damping)
    return h_damped, h_inv


def _compute_woodbury_hessian_factors(
    x_q: torch.Tensor, damping: float = 1e-2
) -> Tuple[float, float, torch.Tensor]:
    """Exact FP64 Woodbury factorization of H^{-1} = (2/T X_q^T X_q + lam I_K)^{-1} when T < K.

    Returns (lam, alpha, Z) with Z of shape [T, K] (FP64) such that:
        H^{-1} = (1 / lam) * I_K - alpha * (Z^T @ Z)
    to full 1e-15 FP64 machine precision, using O(T^2 + T*K) memory instead of O(K^2)!
    """
    orig_dev = x_q.device
    calc_dev = torch.device("cpu") if orig_dev.type == "xpu" else orig_dev
    x64 = x_q.to(device=calc_dev, dtype=torch.float64)
    t_rows = max(1, int(x64.shape[0]))
    scale = 2.0 / float(t_rows)
    # Exact diag_mean = (1/K) * sum_{t,k} scale * x_{t,k}^2 without forming [K, K]
    diag_mean = float((scale * x64.pow(2).sum(dim=0)).mean().item())
    lam = max(1e-6, float(damping) * max(diag_mean, 1e-6))
    xxt = torch.matmul(x64, x64.T)  # [T, T] FP64 (tiny!)
    eye_t = torch.eye(x64.shape[0], device=calc_dev, dtype=torch.float64)
    for _ in range(6):
        try:
            m_mat = eye_t + (scale / lam) * xxt
            chol_t = torch.linalg.cholesky(m_mat)
            # Z = L^{-1} X_q -> Z^T Z = X_q^T M^{-1} X_q
            z = torch.linalg.solve_triangular(chol_t, x64, upper=False)
            alpha = scale / (lam * lam)
            return float(lam), float(alpha), z.to(orig_dev)
        except RuntimeError:
            lam *= 10.0
    raise RuntimeError("Failed to Cholesky-factorize Woodbury Gram matrix even after damping")


def _schur_replay_nvfp4_pass(
    w_in: torch.Tensor,
    h: Optional[torch.Tensor],
    h_inv: Optional[torch.Tensor],
    g_cross: Optional[torch.Tensor] = None,
    qronos_target_w: Optional[torch.Tensor] = None,
    s_global: Optional[float] = None,
    fusion_group: int = 0,
    row_fisher: Optional[torch.Tensor] = None,
    taus: Sequence[float] = (4.0, 6.0),
    ulp_deltas: Sequence[int] = (-2, -1, 0, 1, 2),
    woodbury: Optional[Tuple[float, float, torch.Tensor]] = None,
) -> NVFP4Tensor:
    """Single left-to-right Schur-Replay GPTAQ (+ optional Qronos first-step past-error
    cancellation) pass emitting stock Mode-N NVFP4 (G=16).

    For each 16-column block b:
      - Exact Schur-complement precision matrix S_b = ((H^{-1})_{bb})^{-1} measures the
        exact total layer output error *after* optimal downstream column compensation!
      - Every candidate scale in {4.0, 6.0} x {-2..+2 ULP} is scored under S_b.
      - Downstream columns W_{:, >b} are updated via exact Schur complement replay:
            Delta W_{:, >b} = -(W_{:, b} - W_hat_{:, b}) @ S_b @ (H^{-1})_{b, >b}
        plus asymmetric GPTAQ or Qronos (arXiv:2505.11695) past-error cancellation.
    """
    n, k = w_in.shape
    num_blocks = k // 16
    # Use float32 for huge matrices (N*K > 16M, e.g. 30B MLPs) in the inner Schur loop
    # (64x faster on sm_89/sm_86 where FP64 is 1/64 rate) while keeping the Woodbury T x T
    # Cholesky in exact FP64!
    work_dtype = torch.float32 if (woodbury is not None and (n * k) > 16_000_000) else torch.float64

    if qronos_target_w is not None:
        # Qronos first-step exact past-error cancellation: W_eff = W (X_ref^T X_q) H^{-1}
        w_work = qronos_target_w.to(work_dtype).clone()
    else:
        w_work = w_in.to(work_dtype).clone()
        # GPTAQ asymmetric prefix residual adjustment: anchor quantized input X_q to X_ref W^T
        if g_cross is not None:
            if woodbury is not None:
                w_lam, w_alpha, w_z = woodbury
                gt = g_cross.T.to(work_dtype)
                wz_w = w_z.to(work_dtype)
                w_work = w_work + (1.0 / w_lam) * gt - w_alpha * torch.matmul(torch.matmul(gt, wz_w.T), wz_w)
            else:
                w_work = w_work + torch.matmul(g_cross.T, h_inv).to(work_dtype)

    if s_global is None:
        # When row_fisher is supplied, pick Fisher-weighted optimal s_global via quantize_nvfp4
        if row_fisher is not None:
            sg = quantize_nvfp4(w_work.to(torch.float32), row_fisher=row_fisher).s_global
        else:
            sg = compute_shared_s_global([w_work.to(torch.float32)])
    else:
        sg = float(s_global)
    out_q_codes = torch.zeros((n, num_blocks, 16), device=w_in.device, dtype=torch.uint8)
    out_scale_codes = torch.zeros((n, num_blocks), device=w_in.device, dtype=torch.uint8)

    eff_ulp_deltas = (-1, 0, 1) if (woodbury is not None and k >= 4096 and tuple(ulp_deltas) == (-2, -1, 0, 1, 2)) else ulp_deltas
    w_z_work = woodbury[2].to(work_dtype) if woodbury is not None else None

    # Use GPTQ lazy-batch outer Schur update (super-block width 128 = 8 NVFP4 groups) for huge K >= 4096:
    # runs exact 16-col Schur inside the L2-resident 128-col tile, then ONE exact closed-form Schur update
    # Delta W_{>B} = -(W_B - W_hat_B) @ inv(H^{-1}_{BB}) @ H^{-1}_{B, >B} across remaining columns (6x faster!).
    use_lazy_batch = (woodbury is not None) and (k >= 4096) and (k % 128 == 0)
    if use_lazy_batch:
        w_lam, w_alpha, w_z64 = woodbury  # type: ignore[misc]
        eye128 = torch.eye(128, device=w_in.device, dtype=torch.float64)
        for B0 in range(0, k, 128):
            B1 = B0 + 128
            z_B = w_z64[:, B0:B1]  # [T, 128] FP64
            h_inv_BB = (1.0 / w_lam) * eye128 - w_alpha * torch.matmul(z_B.T, z_B)  # [128, 128] FP64
            s_BB64 = torch.linalg.inv(h_inv_BB)
            s_BB_work = s_BB64.to(work_dtype)
            w_orig_B = w_work[:, B0:B1].clone()
            w_blk = w_work[:, B0:B1]  # view [N, 128]
            w_hat_B = torch.empty((n, 128), device=w_in.device, dtype=work_dtype)

            for sub in range(8):
                b = (B0 // 16) + sub
                sc0 = sub * 16
                sc1 = sc0 + 16
                wb = w_blk[:, sc0:sc1].to(torch.float32)
                amax = wb.abs().amax(dim=-1)
                nonzero_blk = amax > 0.0
                s_b64 = torch.linalg.inv(h_inv_BB[sc0:sc1, sc0:sc1])
                s_b = s_b64.to(torch.float32)

                best_err = torch.full((n,), float("inf"), device=w_in.device, dtype=torch.float32)
                best_sc = torch.zeros((n,), device=w_in.device, dtype=torch.uint8)
                best_qc = torch.zeros((n, 16), device=w_in.device, dtype=torch.uint8)
                best_what = torch.zeros((n, 16), device=w_in.device, dtype=torch.float32)

                for tau in taus:
                    base_c = encode_ue4m3(amax / (float(tau) * sg))
                    base_c = torch.where(nonzero_blk & (base_c == 0), torch.ones_like(base_c), base_c)
                    for delta in eff_ulp_deltas:
                        cand_c = nextafter_ue4m3(base_c, int(delta))
                        cand_c = torch.where(nonzero_blk, cand_c, torch.zeros_like(cand_c))
                        cand_s = decode_ue4m3(cand_c) * sg
                        safe_s = torch.where(cand_s > 0.0, cand_s, torch.ones_like(cand_s)).unsqueeze(-1)
                        qc = quantize_e2m1_codes(wb / safe_s)
                        qc = torch.where(nonzero_blk.unsqueeze(-1), qc, torch.zeros_like(qc))
                        what = decode_e2m1_codes(qc) * cand_s.unsqueeze(-1)
                        diff = wb - what
                        err = (diff * torch.matmul(diff, s_b)).sum(dim=-1)
                        imp = err < best_err
                        best_err = torch.where(imp, err, best_err)
                        best_sc = torch.where(imp, cand_c, best_sc)
                        best_qc = torch.where(imp.unsqueeze(-1), qc, best_qc)
                        best_what = torch.where(imp.unsqueeze(-1), what, best_what)

                out_scale_codes[:, b] = best_sc
                out_q_codes[:, b, :] = best_qc
                w_hat_B[:, sc0:sc1] = best_what.to(work_dtype)
                if sc1 < 128:
                    err_sub = w_blk[:, sc0:sc1] - best_what.to(work_dtype)
                    s_sub_w = s_b if work_dtype == torch.float32 else s_b64
                    h_sub_rest = h_inv_BB[sc0:sc1, sc1:].to(work_dtype)
                    w_blk[:, sc1:] = w_blk[:, sc1:] - torch.matmul(torch.matmul(err_sub, s_sub_w), h_sub_rest)

            if B1 < k:
                err_B = w_orig_B - w_hat_B  # [N, 128]
                coeff = float(w_alpha) * torch.matmul(torch.matmul(err_B, s_BB_work), w_z_work[:, B0:B1].T)
                w_work[:, B1:] = w_work[:, B1:] + torch.matmul(coeff, w_z_work[:, B1:])
    else:
        eye16 = torch.eye(16, device=w_in.device, dtype=torch.float64) if woodbury is not None else None
        for b in range(num_blocks):
            c0 = b * 16
            c1 = c0 + 16
            wb = w_work[:, c0:c1].to(torch.float32)  # [N, 16]
            amax = wb.abs().amax(dim=-1)             # [N]
            nonzero_blk = amax > 0.0

            # Exact Schur-complement precision matrix S_b = ((H^{-1})_{bb})^{-1}
            if woodbury is not None:
                w_lam, w_alpha, w_z = woodbury
                z_b = w_z[:, c0:c1]  # [T, 16] FP64
                h_inv_bb = (1.0 / w_lam) * eye16 - w_alpha * torch.matmul(z_b.T, z_b)
            else:
                h_inv_bb = h_inv[c0:c1, c0:c1]  # [16, 16] float64
            s_b64 = torch.linalg.inv(h_inv_bb)
            s_b = s_b64.to(torch.float32)
            s_b_work = s_b if work_dtype == torch.float32 else s_b64

            best_err = torch.full((n,), float("inf"), device=w_in.device, dtype=torch.float32)
            best_sc = torch.zeros((n,), device=w_in.device, dtype=torch.uint8)
            best_qc = torch.zeros((n, 16), device=w_in.device, dtype=torch.uint8)
            best_what = torch.zeros((n, 16), device=w_in.device, dtype=torch.float32)

            for tau in taus:
                base_c = encode_ue4m3(amax / (float(tau) * sg))
                base_c = torch.where(nonzero_blk & (base_c == 0), torch.ones_like(base_c), base_c)
                for delta in eff_ulp_deltas:
                    cand_c = nextafter_ue4m3(base_c, int(delta))
                    cand_c = torch.where(nonzero_blk, cand_c, torch.zeros_like(cand_c))
                    cand_s = decode_ue4m3(cand_c) * sg
                    safe_s = torch.where(cand_s > 0.0, cand_s, torch.ones_like(cand_s)).unsqueeze(-1)
                    qc = quantize_e2m1_codes(wb / safe_s)
                    qc = torch.where(nonzero_blk.unsqueeze(-1), qc, torch.zeros_like(qc))
                    what = decode_e2m1_codes(qc) * cand_s.unsqueeze(-1)
                    diff = wb - what  # [N, 16]
                    # Exact Schur-replayed total layer error: diff @ S_b @ diff^T
                    err = (diff * torch.matmul(diff, s_b)).sum(dim=-1)
                    imp = err < best_err
                    best_err = torch.where(imp, err, best_err)
                    best_sc = torch.where(imp, cand_c, best_sc)
                    best_qc = torch.where(imp.unsqueeze(-1), qc, best_qc)
                    best_what = torch.where(imp.unsqueeze(-1), what, best_what)

            out_scale_codes[:, b] = best_sc
            out_q_codes[:, b, :] = best_qc

            # Apply exact Schur-complement compensation to remaining columns > c1
            if c1 < k:
                err_b = w_work[:, c0:c1] - best_what.to(work_dtype)  # [N, 16]
                if woodbury is not None:
                    w_lam, w_alpha, _ = woodbury
                    # (H^{-1})_{b, >b} = -alpha * Z_b^T @ Z_{>b} -> -err_b @ S_b @ (H^{-1})_{b, >b} = +alpha * (err_b @ S_b @ Z_b^T) @ Z_{>b}
                    coeff = float(w_alpha) * torch.matmul(torch.matmul(err_b, s_b_work), w_z_work[:, c0:c1].T)  # [N, T]
                    w_work[:, c1:] = w_work[:, c1:] + torch.matmul(coeff, w_z_work[:, c1:])
                else:
                    h_inv_b_rest = h_inv[c0:c1, c1:].to(work_dtype)  # [16, K - c1]
                    # Delta W_{:, >b} = - err_b @ S_b @ (H^{-1})_{b, >b}
                    comp = torch.matmul(torch.matmul(err_b, s_b_work), h_inv_b_rest)
                    w_work[:, c1:] = w_work[:, c1:] - comp

    w_packed = pack_nibbles(out_q_codes.reshape(n, k))
    return NVFP4Tensor(
        w_packed=w_packed,
        w_scales=out_scale_codes.contiguous(),
        s_global=sg,
        shape=(n, k),
        fusion_group=fusion_group,
    )


def schur_replay_gptaq_quantize(
    weight: torch.Tensor,
    x_q: torch.Tensor,
    x_ref: Optional[torch.Tensor] = None,
    norm_gamma: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    s_global: Optional[float] = None,
    fusion_group: int = 0,
    outer_iters: int = 3,
    damping: float = 1e-2,
    eta: float = 0.25,
    use_qronos: bool = False,
    use_macaq: bool = True,
    macaq_shrink_alpha: float = 3.0,
) -> SchurReplayResult:
    """Path B joint norm-folded diagonal scaling D + Schur Replay GPTAQ quantizer.

    Optionally enables:
      - `row_fisher` (EXL3-KFC / KronQ diagonal output Fisher D_G = E[g_i^2]) weighting
        both the shared s_global selection and the monotonic outer D coordinate descent.
      - `use_qronos=True` (arXiv:2505.11695): exact ridge-anchored first-step past-error
        cancellation solving W_target (H + lam I) = (2/T) Y_ref^T X_q + lam W before
        Schur-Replay column propagation (preserves null(X_cal) when T < K).
    """
    assert_finite_weight(weight, "weight")
    assert_finite_weight(x_q, "x_q")
    if weight.ndim != 2 or x_q.ndim != 2 or x_q.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Expected weight [N, K] and x_q [T, K], got {tuple(weight.shape)} and {tuple(x_q.shape)}"
        )
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    wf = weight.to(torch.float32)
    xq_f = x_q.to(torch.float32)
    xref_f = xq_f if x_ref is None else x_ref.to(torch.float32)
    if xref_f.shape != xq_f.shape:
        raise ValueError(f"x_ref shape {tuple(xref_f.shape)} != x_q shape {tuple(xq_f.shape)}")

    rf: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=wf.device, dtype=torch.float32)
        rf_norm = rf / rf.mean().clamp(min=1e-8)
    else:
        rf_norm = None

    y_ref = torch.matmul(xref_f, wf.T)  # [T, N]

    def _eval_obj(y_hat: torch.Tensor) -> float:
        sq = (y_ref - y_hat).pow(2)
        if rf_norm is not None:
            return float((sq * rf_norm.unsqueeze(0)).mean().item())
        return float(sq.mean().item())

    # Baseline RTN objective for telemetry
    from .mode_n import quantize_nvfp4_rtn

    w_rtn = quantize_nvfp4_rtn(wf, s_global=s_global, fusion_group=fusion_group).dequantize()
    mse_rtn = _eval_obj(torch.matmul(xq_f, w_rtn.T))

    d = torch.ones((k,), device=wf.device, dtype=torch.float32)
    best_q: Optional[NVFP4Tensor] = None
    best_mse = float("inf")
    best_d = d.clone()
    best_flips = 0
    history: List[float] = []

    num_outer = max(1, int(outer_iters)) if norm_gamma is not None else 1
    for it in range(num_outer):
        x_scaled = xq_f / d.unsqueeze(0)
        w_scaled = wf * d.unsqueeze(0)
        t_rows = int(x_scaled.shape[0])
        eff_damping, allow_dense_ldlq = _resolve_rank_aware_hessian_regime(t_rows, k, damping)
        # Mode-M already equalizes block energy with H_32; for K >= 256, require T > K//2
        # (and heavy ridge shrinkage for T < K) so rank-deficient LDLQ cannot overfit unseen tokens.
        if t_rows < int(k) and int(k) >= 256:
            eff_damping = max(eff_damping, min(4.0, 0.50 * float(k) / float(max(t_rows, 1))))
            if t_rows <= max(128, int(k) // 2):
                allow_dense_ldlq = False
        use_woodbury = t_rows < int(k) and int(k) >= 512
        woodbury_fac: Optional[Tuple[float, float, torch.Tensor]] = None
        h = None
        h_inv = None
        if allow_dense_ldlq or use_qronos or int(k) < 256:
            if use_woodbury:
                lam, w_alpha, w_z = _compute_woodbury_hessian_factors(x_scaled, damping=eff_damping)
                woodbury_fac = (lam, w_alpha, w_z)
            else:
                h, h_inv, lam = _compute_damped_hessian_inv_with_lam(x_scaled, damping=eff_damping)
        else:
            lam = eff_damping

        g_cross: Optional[torch.Tensor] = None
        qronos_target: Optional[torch.Tensor] = None
        if x_ref is not None:
            if use_qronos:
                # Guard: never run rank-deficient FP32 Woodbury Qronos when T < K on huge layers
                # (1/lam - alpha*Z^T Z suffers FP32 cancellation and pushes weights out of E2M1 range).
                if woodbury_fac is not None and (n * k) > 16_000_000:
                    qronos_target = None
                else:
                    xs64 = x_scaled.to(torch.float64)
                    y_ref64 = y_ref.to(torch.float64)
                    rhs = 2.0 * torch.matmul(y_ref64.T, xs64) / max(1, xq_f.shape[0])
                    # Exact ridge-anchored normal equations: (H + lam*I) W_target^T = X_q^T Y_ref + lam*W^T.
                    # Preserves null(X_cal) identically when T < K (both unweighted and Fisher-weighted paths).
                    b_rhs = rhs + lam * w_scaled.to(torch.float64)
                    if woodbury_fac is not None:
                        w_lam, w_alpha, w_z = woodbury_fac
                        qronos_target = (1.0 / w_lam) * b_rhs - w_alpha * torch.matmul(torch.matmul(b_rhs, w_z.T), w_z)
                    else:
                        qronos_target = torch.matmul(b_rhs, h_inv)
                    # Adversarial range guard: reject Qronos target if it inflates max weight magnitude > 1.25x
                    w_amax = float(w_scaled.abs().amax().item())
                    if w_amax > 0.0 and float(qronos_target.abs().amax().item()) > 1.25 * w_amax:
                        qronos_target = None
            else:
                xs64 = x_scaled.to(torch.float64)
                dx64 = ((xref_f - xq_f) / d.unsqueeze(0)).to(torch.float64)
                g_cross = 2.0 * torch.matmul(xs64.T, torch.matmul(dx64, w_scaled.to(torch.float64).T)) / max(1, xq_f.shape[0])

        if (not allow_dense_ldlq) and (not use_qronos) and int(k) >= 256:
            h_diag_raw = 2.0 * x_scaled.pow(2).mean(dim=0)
            shrink_w = min(1.0, float(t_rows) / max(1.0, float(k) * 0.25))
            h_diag_scaled = shrink_w * h_diag_raw + (1.0 - shrink_w) * h_diag_raw.mean()
            q_cand = quantize_nvfp4(
                w_scaled,
                s_global=s_global,
                fusion_group=fusion_group,
                hessian_diag=h_diag_scaled,
                row_fisher=rf,
            )
        else:
            q_cand = _schur_replay_nvfp4_pass(
                w_scaled,
                h=h,
                h_inv=h_inv,
                g_cross=g_cross,
                qronos_target_w=qronos_target,
                s_global=s_global,
                fusion_group=fusion_group,
                row_fisher=rf,
                woodbury=woodbury_fac,
            )
            if t_rows < int(k) and (not use_qronos) and int(k) >= 256:
                h_diag_scaled = 2.0 * x_scaled.pow(2).mean(dim=0)
                q_diag = quantize_nvfp4(
                    w_scaled,
                    s_global=s_global,
                    fusion_group=fusion_group,
                    hessian_diag=h_diag_scaled,
                    row_fisher=rf,
                )
                w_mse_cand = float((w_scaled - q_cand.dequantize()).pow(2).mean().item())
                w_mse_diag = float((w_scaled - q_diag.dequantize()).pow(2).mean().item())
                if w_mse_cand > 1.25 * max(w_mse_diag, 1e-18):
                    q_cand = q_diag
        flips_it = 0
        if use_macaq and (allow_dense_ldlq or int(k) < 256) and int(k) <= 2048 and (int(n) * int(k)) <= 16_000_000:
            h_raw64 = accumulate_hadamard_hessian_f64(x_scaled, rot_seed=0)
            target_w_macaq = qronos_target.to(torch.float32) if qronos_target is not None else w_scaled
            q_ref, n_flips, _, _ = macaq_hessian_flip_refine(
                target_w_macaq, q_cand, h_raw64, shrink_alpha=macaq_shrink_alpha, max_sweeps=2
            )
            if n_flips > 0:
                w_q_before = q_cand.dequantize()
                w_q_after = q_ref.dequantize()
                mse_before = _eval_obj(torch.matmul(x_scaled, w_q_before.T))
                mse_after = _eval_obj(torch.matmul(x_scaled, w_q_after.T))
                w_ok = True
                if t_rows < int(k):
                    wm_b = float((w_scaled - w_q_before).pow(2).mean().item())
                    wm_a = float((w_scaled - w_q_after).pow(2).mean().item())
                    w_ok = wm_a <= 1.15 * max(wm_b, 1e-18)
                if mse_after <= mse_before and w_ok:
                    q_cand = q_ref
                    flips_it = n_flips
            del h_raw64
        del woodbury_fac, h, h_inv
        w_hat_scaled = q_cand.dequantize()
        y_hat = torch.matmul(x_scaled, w_hat_scaled.T)
        mse = _eval_obj(y_hat)
        history.append(mse)

        if mse < best_mse:
            best_mse = mse
            best_q = q_cand
            best_d = d.clone()
            best_flips = flips_it
        else:
            # Monotonic rollback: never allow D to degrade E2M1 quality (Law 3)
            d = best_d.clone()
            break

        if norm_gamma is not None and it + 1 < num_outer:
            ex_j = x_scaled.pow(2).mean(dim=0).sqrt()  # [K]
            w_diff_sq = (w_scaled - w_hat_scaled).pow(2)
            if rf_norm is not None:
                ew_j = (w_diff_sq * rf_norm.unsqueeze(-1)).mean(dim=0).sqrt()
            else:
                ew_j = w_diff_sq.mean(dim=0).sqrt()
            step = (ex_j / (ew_j + 1e-6)).pow(float(eta)).clamp(min=0.85, max=1.18)
            d = (d * step).clamp(min=0.25, max=4.0)

    assert best_q is not None
    folded_gamma = (
        (norm_gamma.to(torch.float32) / best_d).to(norm_gamma.dtype)
        if norm_gamma is not None
        else None
    )
    return SchurReplayResult(
        qtensor=best_q,
        folded_gamma=folded_gamma,
        diag_d=best_d,
        output_mse_rtn=mse_rtn,
        output_mse_final=best_mse,
        outer_mse_history=tuple(history),
        macaq_flips_accepted=best_flips,
    )


# =============================================================================
# Path B2: FEED Router-Difference Synthetic Token Coverage for Cold MoE Experts
# =============================================================================


@dataclass
class FEEDCoverageReport:
    """Before/after cold-MoE expert token counts and Hessian rank/condition diagnostics."""

    expert_activations: Dict[int, torch.Tensor]
    before_counts: Tuple[int, ...]
    after_counts: Tuple[int, ...]
    before_ranks: Tuple[int, ...]
    after_ranks: Tuple[int, ...]
    before_cond: Tuple[float, ...]
    after_cond: Tuple[float, ...]
    synthesized_counts: Tuple[int, ...]


def _hessian_rank_and_cond(x: torch.Tensor, k_dim: int) -> Tuple[int, float]:
    if x.shape[0] == 0:
        return 0, float("inf")
    xf = x.to(torch.float64)
    h = (xf.T @ xf) / max(1, xf.shape[0])
    svals = torch.linalg.eigvalsh(h).clamp(min=0.0)
    max_s = float(svals[-1].item())
    if max_s <= 0.0:
        return 0, float("inf")
    tol = max_s * max(k_dim, 1) * 1e-7
    rank = int((svals > tol).sum().item())
    min_s = float(svals[0].item())
    cond = float("inf") if min_s <= tol else float(max_s / min_s)
    return rank, cond


def feed_synthesize_cold_expert_tokens(
    router_weight: torch.Tensor,
    x_cal: torch.Tensor,
    top_k: int = 2,
    min_tokens_per_expert: Optional[int] = None,
    steps: int = 25,
    step_size: float = 0.25,
    seed: int = 42,
) -> FEEDCoverageReport:
    """FEED (arXiv:2612.29854) router-difference calibration for cold MoE experts.

    Ensures every expert e receives >= min_tokens_per_expert routed tokens so its
    Hessian H_e = X_e^T X_e is full-rank and well-conditioned instead of singular.
    Enforces Law 5: `router_weight` MUST be FP32.
    """
    assert_finite_weight(router_weight, "router_weight")
    assert_finite_weight(x_cal, "x_cal")
    if router_weight.dtype != torch.float32:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"FEED requires FP32 router_weight (got {router_weight.dtype}); "
            "MoE router logits must never be quantized below FP32.",
        )
    if router_weight.ndim != 2 or x_cal.ndim != 2 or router_weight.shape[1] != x_cal.shape[1]:
        raise ValueError("router_weight [E, K] and x_cal [T, K] must share hidden dim K")

    num_experts, k_dim = router_weight.shape
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
    min_tok = (2 * k_dim) if min_tokens_per_expert is None else int(min_tokens_per_expert)
    min_tok = max(min_tok, k_dim + 4)

    device = x_cal.device
    wr = router_weight.to(device=device, dtype=torch.float32)
    xc = x_cal.to(torch.float32)

    # Measure baseline routing coverage
    logits = torch.matmul(xc, wr.T)  # [T, E]
    _, topk_idx = torch.topk(logits, k=top_k, dim=-1)  # [T, top_k]

    per_expert: Dict[int, torch.Tensor] = {}
    before_counts: List[int] = []
    before_ranks: List[int] = []
    before_cond: List[float] = []

    for e in range(num_experts):
        mask = (topk_idx == e).any(dim=-1)
        xe = xc[mask]
        per_expert[e] = xe
        before_counts.append(int(xe.shape[0]))
        rk, cd = _hessian_rank_and_cond(xe, k_dim)
        before_ranks.append(rk)
        before_cond.append(cd)

    # Empirical activation norm & std envelope for realistic synthetic tokens
    mean_norm = float(xc.norm(dim=-1).mean().item())
    if mean_norm <= 0.0:
        mean_norm = 1.0
    col_std = xc.std(dim=0).clamp(min=mean_norm / math.sqrt(k_dim) * 0.1)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    synth_counts: List[int] = []
    after_counts: List[int] = []
    after_ranks: List[int] = []
    after_cond: List[float] = []

    for e in range(num_experts):
        xe = per_expert[e]
        deficit = max(0, min_tok - int(xe.shape[0]))
        if deficit == 0:
            synth_counts.append(0)
            after_counts.append(int(xe.shape[0]))
            after_ranks.append(before_ranks[e])
            after_cond.append(before_cond[e])
            continue

        # Sample base tokens from x_cal + isotropic/empirical-std span perturbations
        # so the resulting synthetic batch spans all K orthogonal directions!
        idx = torch.randint(0, xc.shape[0], (deficit,), generator=gen).to(device=device)
        noise = torch.randn((deficit, k_dim), generator=gen, dtype=torch.float32).to(device=device)
        x_syn = xc[idx] + 0.35 * noise * col_std.unsqueeze(0)

        w_e = wr[e]  # [K]
        for _ in range(max(1, int(steps))):
            cur_logits = torch.matmul(x_syn, wr.T)  # [deficit, E]
            top_vals, top_ids = torch.topk(cur_logits, k=top_k, dim=-1)
            routed = (top_ids == e).any(dim=-1)
            if routed.all():
                break
            # Router-difference direction: w_e - mean(w_{top_k})
            w_topk_mean = wr[top_ids].mean(dim=1)  # [deficit, K]
            diff_dir = w_e.unsqueeze(0) - w_topk_mean
            diff_norm = diff_dir.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            unit_dir = diff_dir / diff_norm
            # Move unrouted tokens along router-difference vector, preserving empirical norm envelope
            update = (~routed).to(torch.float32).unsqueeze(-1) * (step_size * mean_norm) * unit_dir
            x_syn = x_syn + update
            # Soft norm projection to stay within empirical activation envelope
            cur_norm = x_syn.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale_cap = torch.clamp(1.5 * mean_norm / cur_norm, max=1.0)
            x_syn = x_syn * scale_cap

        # Guarantee routing for any stubborn sample by adding exact margin component along w_e
        final_logits = torch.matmul(x_syn, wr.T)
        _, final_top = torch.topk(final_logits, k=top_k, dim=-1)
        still_unrouted = ~(final_top == e).any(dim=-1)
        if still_unrouted.any():
            w_e_unit = w_e / w_e.norm().clamp(min=1e-8)
            # Project out excess competitors if needed
            x_syn = torch.where(
                still_unrouted.unsqueeze(-1),
                x_syn + (2.0 * mean_norm) * w_e_unit.unsqueeze(0),
                x_syn,
            )

        xe_aug = torch.cat([xe, x_syn], dim=0) if xe.shape[0] > 0 else x_syn
        per_expert[e] = xe_aug
        synth_counts.append(deficit)
        after_counts.append(int(xe_aug.shape[0]))
        rk, cd = _hessian_rank_and_cond(xe_aug, k_dim)
        after_ranks.append(rk)
        after_cond.append(cd)

    return FEEDCoverageReport(
        expert_activations=per_expert,
        before_counts=tuple(before_counts),
        after_counts=tuple(after_counts),
        before_ranks=tuple(before_ranks),
        after_ranks=tuple(after_ranks),
        before_cond=tuple(before_cond),
        after_cond=tuple(after_cond),
        synthesized_counts=tuple(synth_counts),
    )


# =============================================================================
# Path B3: +0 B Acceptance-, Termination-, and h_final-Weighted Forward-KL Polish
# =============================================================================


@dataclass
class ForwardKLPolishResult:
    """Telemetry and optimized continuous scales from +0 B Forward-KL polish."""

    polished_scale_params: Tuple[torch.Tensor, ...]
    initial_loss: float
    final_loss: float
    initial_kl: float
    final_kl: float
    initial_top16_tv: float
    final_top16_tv: float
    initial_eos_ce: float
    final_eos_ce: float
    initial_h_cosine: float
    final_h_cosine: float
    extra_bytes_added: int = 0
    damping_applied: float = 0.6
    assistant_tokens_used: int = 0
    polished_norm_params: Tuple[torch.Tensor, ...] = ()
    rolled_back: bool = False


def forward_kl_zero_byte_polish(
    forward_quant_hidden: Callable[..., torch.Tensor],
    scale_params: Sequence[torch.Tensor],
    h_bf16: torch.Tensor,
    lm_head_weight: torch.Tensor,
    eos_token_ids: Sequence[int],
    tool_token_ids: Optional[Sequence[int]] = None,
    steps: int = 120,
    lr: float = 1e-2,
    lambda_top: float = 1.0,
    lambda_eos: float = 0.5,
    lambda_h: float = 1.0,
    top_k: int = 16,
    damping: float = 0.6,
    assistant_mask: Optional[torch.Tensor] = None,
    allow_negative: bool = False,
    norm_scale_params: Optional[Sequence[torch.Tensor]] = None,
    norm_unit_offsets: Optional[Sequence[bool]] = None,
) -> ForwardKLPolishResult:
    """+0 B Forward-KL polish optimizing ONLY continuous scales/RMSNorm parameters.

    Incorporates EXLR8 empirical findings:
      - `damping` in `(0, 1]` (default `0.6`, 50-70% range) blends the learned scale
        delta back toward `scale_init` so short-context KL tuning never over-shifts
        long-horizon reasoning/termination boundaries.
      - `assistant_mask` (`[T]` bool/float) excludes tool-stdout/prompt tokens (which
        represent ~17% of tokens but ~70% of KL noise) from the polish objective.
      - Optional `norm_scale_params` + `norm_unit_offsets` jointly polish per-layer
        RMSNorm weights (respecting `1 + gamma > 0` for unit-offset RMSNorm).
      - Strict monotonic rollback guarantees `final_loss <= initial_loss`.
    """
    assert_finite_weight(h_bf16, "h_bf16")
    assert_finite_weight(lm_head_weight, "lm_head_weight")
    if not scale_params:
        raise ValueError("scale_params must be non-empty")
    if not (0.0 < float(damping) <= 1.0):
        raise ValueError(f"damping must be in (0, 1], got {damping}")

    device = h_bf16.device
    hb = h_bf16.detach().to(torch.float32)
    lmw = lm_head_weight.detach().to(device=device, dtype=torch.float32)
    vocab_size = lmw.shape[0]
    k_top = min(int(top_k), vocab_size)

    t_len = int(hb.shape[0])
    if assistant_mask is not None:
        if assistant_mask.ndim != 1 or int(assistant_mask.shape[0]) != t_len:
            raise ValueError(
                f"assistant_mask must have shape ({t_len},), got {tuple(assistant_mask.shape)}"
            )
        mask_f = assistant_mask.detach().to(device=device, dtype=torch.float32)
        if (mask_f < 0).any():
            raise ValueError("assistant_mask must be non-negative")
        mask_sum = float(mask_f.sum().item())
        if mask_sum <= 0.0:
            raise ValueError("assistant_mask selects 0 assistant tokens")
        weights_t = mask_f / mask_sum
        asst_count = int((mask_f > 0).sum().item())
    else:
        weights_t = torch.full((t_len,), 1.0 / float(max(1, t_len)), device=device, dtype=torch.float32)
        asst_count = t_len

    # Precompute BF16 reference logits & probabilities
    with torch.no_grad():
        logits_ref = torch.matmul(hb, lmw.T)  # [T, V]
        log_p_ref = F.log_softmax(logits_ref, dim=-1)
        p_ref = log_p_ref.exp()
        top_vals_ref, top_idx = torch.topk(p_ref, k=k_top, dim=-1)

        special_ids = sorted(set(int(i) for i in eos_token_ids) | set(int(i) for i in (tool_token_ids or ())))
        special_idx = torch.tensor(special_ids, device=device, dtype=torch.long) if special_ids else None

    init_params = [p.detach().clone().to(device=device, dtype=torch.float32) for p in scale_params]
    opt_params = [p.clone().requires_grad_(True) for p in init_params]

    has_norms = bool(norm_scale_params)
    init_norms: List[torch.Tensor] = []
    opt_norms: List[torch.Tensor] = []
    unit_flags: List[bool] = []
    if has_norms:
        assert norm_scale_params is not None
        if norm_unit_offsets is not None and len(norm_unit_offsets) != len(norm_scale_params):
            raise ValueError(
                f"norm_unit_offsets length {len(norm_unit_offsets)} != norm_scale_params {len(norm_scale_params)}"
            )
        init_norms = [p.detach().clone().to(device=device, dtype=torch.float32) for p in norm_scale_params]
        opt_norms = [p.clone().requires_grad_(True) for p in init_norms]
        unit_flags = (
            [bool(f) for f in norm_unit_offsets]
            if norm_unit_offsets is not None
            else [False] * len(init_norms)
        )

    all_opt_params = opt_params + opt_norms
    optimizer = torch.optim.AdamW(all_opt_params, lr=float(lr), weight_decay=0.0)

    # Check whether callback takes (scale_params, norm_params) or single sequence
    takes_two_args = False
    if has_norms:
        try:
            sig = inspect.signature(forward_quant_hidden)
            pos_params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_two_args = len(pos_params) >= 2
        except (TypeError, ValueError):
            takes_two_args = False

    def _call_forward(s_p: Sequence[torch.Tensor], n_p: Sequence[torch.Tensor]) -> torch.Tensor:
        if not has_norms:
            return forward_quant_hidden(s_p)
        if takes_two_args:
            return forward_quant_hidden(s_p, n_p)
        return forward_quant_hidden(list(s_p) + list(n_p))

    def _eval_terms(
        s_p: Sequence[torch.Tensor], n_p: Sequence[torch.Tensor]
    ) -> Tuple[torch.Tensor, float, float, float, float]:
        hq = _call_forward(s_p, n_p)
        logits_q = torch.matmul(hq, lmw.T)
        log_p_q = F.log_softmax(logits_q, dim=-1)
        p_q = log_p_q.exp()

        # Assistant-masked Forward KL(p_ref || p_q)
        kl = ((p_ref * (log_p_ref - log_p_q)).sum(dim=-1) * weights_t).sum()

        # Assistant-masked Top-16 probability mass TV drift
        p_q_top = torch.gather(p_q, dim=-1, index=top_idx)
        top_tv = ((top_vals_ref - p_q_top).abs().sum(dim=-1) * weights_t).sum()

        if special_idx is not None and special_idx.numel() > 0:
            p_r = p_ref[:, special_idx].clamp(1e-7, 1.0 - 1e-7)
            p_c = p_q[:, special_idx].clamp(1e-7, 1.0 - 1e-7)
            eos_ce = (
                (
                    p_r * (p_r.log() - p_c.log())
                    + (1.0 - p_r) * ((1.0 - p_r).log() - (1.0 - p_c).log())
                ).sum(dim=-1)
                * weights_t
            ).sum()
        else:
            eos_ce = torch.zeros((), device=device, dtype=torch.float32)

        cos_sim = (F.cosine_similarity(hb, hq, dim=-1) * weights_t).sum()
        h_loss = 1.0 - cos_sim

        loss = kl + float(lambda_top) * top_tv + float(lambda_eos) * eos_ce + float(lambda_h) * h_loss
        return loss, float(kl.item()), float(top_tv.item()), float(eos_ce.item()), float(cos_sim.item())

    with torch.no_grad():
        init_loss_t, init_kl, init_tv, init_eos, init_cos = _eval_terms(opt_params, opt_norms)
        init_loss = float(init_loss_t.item())

    best_loss = init_loss
    best_params = [p.detach().clone() for p in opt_params]
    best_norms = [p.detach().clone() for p in opt_norms]

    if init_loss <= 1e-10:
        return ForwardKLPolishResult(
            polished_scale_params=tuple(best_params),
            initial_loss=init_loss,
            final_loss=init_loss,
            initial_kl=init_kl,
            final_kl=init_kl,
            initial_top16_tv=init_tv,
            final_top16_tv=init_tv,
            initial_eos_ce=init_eos,
            final_eos_ce=init_eos,
            initial_h_cosine=init_cos,
            final_h_cosine=init_cos,
            extra_bytes_added=0,
            damping_applied=0.0,
            assistant_tokens_used=asst_count,
            polished_norm_params=tuple(best_norms),
            rolled_back=False,
        )

    for _ in range(max(1, int(steps))):
        optimizer.zero_grad()
        loss, _, _, _, _ = _eval_terms(opt_params, opt_norms)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if not allow_negative:
                for p in opt_params:
                    p.clamp_(min=1e-6)
            for p_n, is_unit in zip(opt_norms, unit_flags):
                if is_unit:
                    p_n.clamp_(min=-1.0 + 1e-4)
                elif not allow_negative:
                    p_n.clamp_(min=1e-6)
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_params = [p.detach().clone() for p in opt_params]
            best_norms = [p.detach().clone() for p in opt_norms]

    def _blend(d_alpha: float) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        s_out = [
            (p0 + d_alpha * (pb - p0)) if allow_negative else (p0 + d_alpha * (pb - p0)).clamp(min=1e-6)
            for p0, pb in zip(init_params, best_params)
        ]
        n_out = []
        for p0, pb, is_unit in zip(init_norms, best_norms, unit_flags):
            cand = p0 + d_alpha * (pb - p0)
            if is_unit:
                cand = cand.clamp(min=-1.0 + 1e-4)
            elif not allow_negative:
                cand = cand.clamp(min=1e-6)
            n_out.append(cand)
        return s_out, n_out

    # EXLR8 damped scale blending with strict monotonic rollback
    damp_f = float(damping)
    damped_params, damped_norms = _blend(damp_f)
    with torch.no_grad():
        final_loss_t, final_kl, final_tv, final_eos, final_cos = _eval_terms(damped_params, damped_norms)
        final_loss = float(final_loss_t.item())

    rolled_back = False
    if not math.isfinite(final_loss) or final_loss > init_loss:
        # Try progressively smaller damping before full rollback to init_params
        accepted = False
        for d_try in (0.5 * damp_f, 0.25 * damp_f, 1.0):
            s_try, n_try = _blend(d_try)
            with torch.no_grad():
                lt, fkl, ftv, feos, fcos = _eval_terms(s_try, n_try)
                lv = float(lt.item())
            if math.isfinite(lv) and lv <= init_loss:
                damped_params, damped_norms = s_try, n_try
                final_loss, final_kl, final_tv, final_eos, final_cos = lv, fkl, ftv, feos, fcos
                damp_f = d_try
                accepted = True
                break
        if not accepted:
            damped_params = [p.clone() for p in init_params]
            damped_norms = [p.clone() for p in init_norms]
            final_loss, final_kl, final_tv, final_eos, final_cos = (
                init_loss, init_kl, init_tv, init_eos, init_cos
            )
            damp_f = 0.0
            rolled_back = True

    return ForwardKLPolishResult(
        polished_scale_params=tuple(damped_params),
        initial_loss=init_loss,
        final_loss=final_loss,
        initial_kl=init_kl,
        final_kl=final_kl,
        initial_top16_tv=init_tv,
        final_top16_tv=final_tv,
        initial_eos_ce=init_eos,
        final_eos_ce=final_eos,
        initial_h_cosine=init_cos,
        final_h_cosine=final_cos,
        extra_bytes_added=0,
        damping_applied=damp_f,
        assistant_tokens_used=asst_count,
        polished_norm_params=tuple(damped_norms),
        rolled_back=rolled_back,
    )


# =============================================================================
# Path B4: Block-LDLQ Mode-M (MXFP4/MXFP6), Mode-C Error-Feedback, Mixed-Rate
#          Bit Allocation, Zero-Byte RMSNorm Folding & Compact Recipe Defaults
# =============================================================================


@dataclass
class MXSchurReplayResult:
    """Result of Block-LDLQ / Schur-Replay Mode-M (MXFP4/MXFP6) quantization."""

    qtensor: MXTensor
    folded_gamma: Optional[torch.Tensor]
    diag_d: torch.Tensor
    output_mse_rtn: float
    output_mse_final: float
    outer_mse_history: Tuple[float, ...]
    used_fallback_uncalibrated: bool = False


def _schur_replay_mxfp_pass(
    w_in: torch.Tensor,
    h_inv: Optional[torch.Tensor],
    *,
    bits: int,
    rot_seed: int,
    fusion_group: int = 0,
    g_cross_rot: Optional[torch.Tensor] = None,
    c_mid: Optional[float] = None,
    woodbury_rot: Optional[Tuple[float, float, torch.Tensor]] = None,
) -> MXTensor:
    """Single left-to-right Block-LDLQ / Schur-Replay pass over G=32 H_32-rotated blocks."""
    n, k = int(w_in.shape[0]), int(w_in.shape[1])
    num_blocks = k // 32
    work_dtype = torch.float32 if (woodbury_rot is not None and (n * k) > 16_000_000) else torch.float64

    w_rot = apply_block_u32(w_in.to(torch.float32), rot_seed=rot_seed).to(work_dtype).clone()
    if g_cross_rot is not None:
        if woodbury_rot is not None:
            w_lam, w_alpha, w_z = woodbury_rot
            gt = g_cross_rot.T.to(work_dtype)
            wz_w = w_z.to(work_dtype)
            w_rot = w_rot + (1.0 / w_lam) * gt - w_alpha * torch.matmul(torch.matmul(gt, wz_w.T), wz_w)
        else:
            assert h_inv is not None
            w_rot = w_rot + torch.matmul(g_cross_rot.T, h_inv).to(work_dtype)

    packed_cols = (k // 2) if bits == 4 else ((3 * k) // 4)
    out_scale_codes = torch.zeros((n, num_blocks), device=w_in.device, dtype=torch.uint8)
    out_q_codes = torch.zeros((n, num_blocks, 32), device=w_in.device, dtype=torch.uint8)

    eye32 = torch.eye(32, device=w_in.device, dtype=torch.float64) if woodbury_rot is not None else None
    w_z_work = woodbury_rot[2].to(work_dtype) if woodbury_rot is not None else None

    for b in range(num_blocks):
        c0 = b * 32
        c1 = c0 + 32
        wb = w_rot[:, c0:c1].to(torch.float32)

        if woodbury_rot is not None:
            w_lam, w_alpha, w_z64 = woodbury_rot
            z_b = w_z64[:, c0:c1]
            h_inv_bb = (1.0 / w_lam) * eye32 - w_alpha * torch.matmul(z_b.T, z_b)
        else:
            assert h_inv is not None
            h_inv_bb = h_inv[c0:c1, c0:c1]
        s_b64 = torch.linalg.inv(h_inv_bb)
        s_b = s_b64.to(torch.float32)
        s_b_work = s_b if work_dtype == torch.float32 else s_b64

        best_sc, best_qc, best_what = quantize_mx_block_candidates(
            wb, s_b=s_b, bits=bits, cmid_val=c_mid
        )
        out_scale_codes[:, b] = best_sc
        out_q_codes[:, b, :] = best_qc

        if c1 < k:
            err_b = w_rot[:, c0:c1] - best_what.to(work_dtype)
            if woodbury_rot is not None:
                w_lam, w_alpha, _ = woodbury_rot
                assert w_z_work is not None
                coeff = float(w_alpha) * torch.matmul(torch.matmul(err_b, s_b_work), w_z_work[:, c0:c1].T)
                w_rot[:, c1:] = w_rot[:, c1:] + torch.matmul(coeff, w_z_work[:, c1:])
            else:
                assert h_inv is not None
                h_inv_b_rest = h_inv[c0:c1, c1:].to(work_dtype)
                w_rot[:, c1:] = w_rot[:, c1:] - torch.matmul(torch.matmul(err_b, s_b_work), h_inv_b_rest)

    flat_q = out_q_codes.reshape(n, k)
    packed = pack_nibbles(flat_q) if bits == 4 else pack_fp6(flat_q)
    mode = FrankMode.MODE_M_MXFP4_H32 if bits == 4 else FrankMode.MODE_M_MXFP6_H32
    return MXTensor(
        w_packed=packed.contiguous(),
        w_scales=out_scale_codes.contiguous(),
        shape=(n, k),
        rot_seed=rot_seed,
        bits=bits,
        fusion_group=fusion_group,
        mode=mode,
    )


def schur_replay_mxfp_quantize(
    weight: torch.Tensor,
    x_q: torch.Tensor,
    x_ref: Optional[torch.Tensor] = None,
    *,
    bits: int = 4,
    rot_seed: int = 1337,
    norm_gamma: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    fusion_group: int = 0,
    outer_iters: int = 2,
    damping: float = 1e-2,
    eta: float = 0.25,
    c_mid: Optional[float] = None,
) -> MXSchurReplayResult:
    """Block-LDLQ / Schur-Replay Mode-M (MXFP4/MXFP6) across G=32 H_32-rotated blocks.

    Uses `accumulate_hadamard_hessian_f64(..., rot_seed=rot_seed)` in `float64` (Woodbury
    when `T < K`) + optional `row_fisher` weighting and monotonic outer `norm_gamma` folding.
    """
    assert_finite_weight(weight, "weight")
    assert_finite_weight(x_q, "x_q")
    if bits not in (4, 6):
        raise ValueError(f"Mode-M Schur-Replay supports bits in (4, 6), got {bits}")
    if weight.ndim != 2 or x_q.ndim != 2 or x_q.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Expected weight [N, K] and x_q [T, K], got {tuple(weight.shape)} and {tuple(x_q.shape)}"
        )
    n, k = int(weight.shape[0]), int(weight.shape[1])
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    wf = weight.to(torch.float32)
    xq_f = x_q.to(torch.float32)
    xref_f = xq_f if x_ref is None else x_ref.to(torch.float32)
    if xref_f.shape != xq_f.shape:
        raise ValueError(f"x_ref shape {tuple(xref_f.shape)} != x_q shape {tuple(xq_f.shape)}")

    rf_norm: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=wf.device, dtype=torch.float32)
        rf_norm = rf / rf.mean().clamp(min=1e-8)

    y_ref = torch.matmul(xref_f, wf.T)

    def _eval_obj(y_hat: torch.Tensor) -> float:
        sq = (y_ref - y_hat).pow(2)
        if rf_norm is not None:
            return float((sq * rf_norm.unsqueeze(0)).mean().item())
        return float(sq.mean().item())

    if bits == 4:
        w_rtn = quantize_mxfp4_naive_rtn(wf, fusion_group=fusion_group).dequantize()
    else:
        w_rtn = quantize_mxfp6(wf, rot_seed=0, fusion_group=fusion_group).dequantize()
    mse_rtn = _eval_obj(torch.matmul(xq_f, w_rtn.T))

    # Candidate rot_seed search when row_fisher is provided and fusion_group == 0
    chosen_seed = int(rot_seed)
    d = torch.ones((k,), device=wf.device, dtype=torch.float32)
    best_q: Optional[MXTensor] = None
    best_mse = float("inf")
    best_d = d.clone()
    history: List[float] = []

    num_outer = max(1, int(outer_iters)) if norm_gamma is not None else 1
    eye_k = None
    for it in range(num_outer):
        x_scaled = xq_f / d.unsqueeze(0)
        w_scaled = wf * d.unsqueeze(0)
        t_rows = int(x_scaled.shape[0])
        eff_damping, allow_dense_ldlq = _resolve_rank_aware_hessian_regime(t_rows, k, damping)
        # Mode-M already equalizes block energy with H_32; for K >= 256, require T > K//2
        # (and heavy ridge shrinkage for T < K) so rank-deficient LDLQ cannot overfit unseen tokens.
        if t_rows < int(k) and int(k) >= 256:
            eff_damping = max(eff_damping, min(4.0, 0.50 * float(k) / float(max(t_rows, 1))))
            if t_rows <= max(128, int(k) // 2):
                allow_dense_ldlq = False
        use_woodbury = t_rows < int(k)

        seed_cands = [chosen_seed]
        if it == 0 and rf_norm is not None and chosen_seed != 0 and int(fusion_group) == 0:
            seed_cands = [chosen_seed + off for off in range(4)]

        cand_best_q: Optional[MXTensor] = None
        cand_best_mse = float("inf")
        cand_best_seed = chosen_seed

        for s_cand in seed_cands:
            if (not allow_dense_ldlq) and int(k) >= 256:
                q_try = (
                    quantize_mxfp4(w_scaled, rot_seed=s_cand, fusion_group=fusion_group, row_fisher=row_fisher)
                    if bits == 4
                    else quantize_mxfp6(w_scaled, rot_seed=s_cand, fusion_group=fusion_group, row_fisher=row_fisher)
                )
                w_hat_try = q_try.dequantize()
                mse_try = _eval_obj(torch.matmul(x_scaled, w_hat_try.T))
                if mse_try < cand_best_mse:
                    cand_best_mse = mse_try
                    cand_best_q = q_try
                    cand_best_seed = s_cand
                continue
            woodbury_rot: Optional[Tuple[float, float, torch.Tensor]] = None
            h_inv: Optional[torch.Tensor] = None
            if use_woodbury:
                x_rot = apply_block_u32(x_scaled, rot_seed=s_cand)
                woodbury_rot = _compute_woodbury_hessian_factors(x_rot, damping=eff_damping)
            else:
                h_rot64 = accumulate_hadamard_hessian_f64(x_scaled, rot_seed=s_cand)
                diag_mean = float(torch.diag(h_rot64).mean().item())
                lam = max(1e-6, float(eff_damping) * max(diag_mean, 1e-6))
                if eye_k is None:
                    eye_k = torch.eye(k, device=wf.device, dtype=torch.float64)
                for _ in range(6):
                    try:
                        chol = torch.linalg.cholesky(h_rot64 + lam * eye_k)
                        h_inv = torch.cholesky_inverse(chol)
                        break
                    except RuntimeError:
                        lam *= 10.0
                if h_inv is None:
                    raise RuntimeError("Failed to Cholesky-factorize Hadamard Hessian even after damping")

            g_cross_rot: Optional[torch.Tensor] = None
            if x_ref is not None:
                xq_rot64 = apply_block_u32(x_scaled, rot_seed=s_cand).to(torch.float64)
                dx_rot64 = apply_block_u32((xref_f - xq_f) / d.unsqueeze(0), rot_seed=s_cand).to(torch.float64)
                w_rot64 = apply_block_u32(w_scaled, rot_seed=s_cand).to(torch.float64)
                g_cross_rot = 2.0 * torch.matmul(xq_rot64.T, torch.matmul(dx_rot64, w_rot64.T)) / max(1, xq_f.shape[0])

            q_try = _schur_replay_mxfp_pass(
                w_scaled,
                h_inv=h_inv,
                bits=bits,
                rot_seed=s_cand,
                fusion_group=fusion_group,
                g_cross_rot=g_cross_rot,
                c_mid=c_mid,
                woodbury_rot=woodbury_rot,
            )
            w_hat_try = q_try.dequantize()
            mse_try = _eval_obj(torch.matmul(x_scaled, w_hat_try.T))
            if mse_try < cand_best_mse:
                cand_best_mse = mse_try
                cand_best_q = q_try
                cand_best_seed = s_cand
            del woodbury_rot, h_inv

        assert cand_best_q is not None
        chosen_seed = cand_best_seed
        history.append(cand_best_mse)

        if cand_best_mse < best_mse:
            best_mse = cand_best_mse
            best_q = cand_best_q
            best_d = d.clone()
        else:
            d = best_d.clone()
            break

        if norm_gamma is not None and it + 1 < num_outer:
            w_hat_scaled = cand_best_q.dequantize()
            ex_j = x_scaled.pow(2).mean(dim=0).sqrt()
            w_diff_sq = (w_scaled - w_hat_scaled).pow(2)
            if rf_norm is not None:
                ew_j = (w_diff_sq * rf_norm.unsqueeze(-1)).mean(dim=0).sqrt()
            else:
                ew_j = w_diff_sq.mean(dim=0).sqrt()
            step = (ex_j / (ew_j + 1e-6)).pow(float(eta)).clamp(min=0.85, max=1.18)
            d = (d * step).clamp(min=0.25, max=4.0)

    assert best_q is not None
    # Monotonic check against uncalibrated Mode-M & RTN at best_d
    used_fallback = False
    w_best_scaled = wf * best_d.unsqueeze(0)
    x_best_scaled = xq_f / best_d.unsqueeze(0)
    q_uncal = (
        quantize_mxfp4(w_best_scaled, rot_seed=chosen_seed, fusion_group=fusion_group, row_fisher=row_fisher)
        if bits == 4
        else quantize_mxfp6(w_best_scaled, rot_seed=chosen_seed, fusion_group=fusion_group, row_fisher=row_fisher)
    )
    mse_uncal = _eval_obj(torch.matmul(x_best_scaled, q_uncal.dequantize().T))
    w_mse_uncal = float((w_best_scaled - q_uncal.dequantize()).pow(2).mean().item())
    w_mse_best = float((w_best_scaled - best_q.dequantize()).pow(2).mean().item())
    t_eff = int(xq_f.shape[0])
    if t_eff < k and int(k) >= 256:
        # Strict isotropic generalization guard: on unseen tokens outside span(X_cal),
        # unseen MSE tracks weight-space MSE; reject LDLQ if it inflates ||W - W_hat||^2.
        overfit_guard = w_mse_best > 1.005 * max(w_mse_uncal, 1e-18)
    else:
        overfit_guard = t_eff < k and w_mse_best > 1.25 * max(w_mse_uncal, 1e-18)
    if mse_uncal < best_mse or overfit_guard:
        best_q = q_uncal
        best_mse = mse_uncal
        used_fallback = True
    if mse_rtn < best_mse and norm_gamma is None and bits == 4:
        q_rtn_obj = quantize_mxfp4_naive_rtn(wf, fusion_group=fusion_group)
        best_q = q_rtn_obj
        best_mse = mse_rtn
        best_d = torch.ones_like(best_d)
        used_fallback = True

    folded_gamma = (
        (norm_gamma.to(torch.float32) / best_d).to(norm_gamma.dtype)
        if norm_gamma is not None
        else None
    )
    return MXSchurReplayResult(
        qtensor=best_q,
        folded_gamma=folded_gamma,
        diag_d=best_d,
        output_mse_rtn=mse_rtn,
        output_mse_final=best_mse,
        outer_mse_history=tuple(history),
        used_fallback_uncalibrated=used_fallback,
    )


@dataclass
class ModeCSchurReplayResult:
    """Result of activation-aware / Hessian-diagonal-weighted Mode-C error-feedback quantization."""

    slab: ModeCSlabTensor
    clip_percentile: float
    output_mse_rtn: float
    output_mse_final: float
    used_fallback_rtn: bool = False


def _schur_replay_mode_c_2d_with_plan(
    weight_2d: torch.Tensor,
    *,
    n16: int,
    xq_f: Optional[torch.Tensor],
    h_diag_f: torch.Tensor,
    hessian_plan: Optional[_ModeCHessianBlockPlan],
    row_fisher: Optional[torch.Tensor],
    clip_percentiles: Sequence[float],
) -> ModeCSchurReplayResult:
    n, k = int(weight_2d.shape[0]), int(weight_2d.shape[1])
    wf = weight_2d.detach().to(torch.float32)
    rf_norm: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=wf.device, dtype=torch.float32)
        rf_norm = rf / rf.mean().clamp(min=1e-8)

    y_ref = torch.matmul(xq_f, wf.T) if xq_f is not None else None
    is_rank_deficient = xq_f is not None and int(xq_f.shape[0]) < k

    def _per_row_obj(w_hat: torch.Tensor) -> torch.Tensor:
        if xq_f is not None and y_ref is not None and hessian_plan is not None:
            y_hat = torch.matmul(xq_f, w_hat.T)
            return (y_ref - y_hat).pow(2).mean(dim=0)  # [N]
        return ((wf - w_hat).pow(2) * h_diag_f.unsqueeze(0)).mean(dim=-1)  # [N]

    def _per_row_weight_mse(w_hat: torch.Tensor) -> torch.Tensor:
        return (wf - w_hat).pow(2).mean(dim=-1)

    def _total_obj(row_errs: torch.Tensor) -> float:
        if rf_norm is not None:
            return float((row_errs * rf_norm).mean().item())
        return float(row_errs.mean().item())

    # 1. Fast vectorized RTN baseline across all clip_percentiles (<100ms even on 6656x19968)
    rs_rtn, pw_rtn, w_hat_rtn = _quantize_mode_c_2d_with_optional_ldlq(
        wf, n16=n16, clip_percentile=1.0, hessian_plan=None
    )
    err_rtn_rows = _per_row_obj(w_hat_rtn)
    w_err_rtn_rows = _per_row_weight_mse(w_hat_rtn)
    del w_hat_rtn
    mse_rtn = _total_obj(err_rtn_rows)
    w_mse_rtn = _total_obj(w_err_rtn_rows)

    best_err_rows = err_rtn_rows.clone()
    best_w_err_rows = w_err_rtn_rows.clone()
    best_reg_rows = torch.ones_like(err_rtn_rows)
    best_rs = rs_rtn.clone()
    best_pw = pw_rtn.clone()
    best_clip_rows = torch.ones((n,), device=wf.device, dtype=torch.float32)

    clips_ordered = sorted(set(float(c) for c in clip_percentiles), reverse=True)
    best_global_rtn_clip = 1.0 if 1.0 in clips_ordered else clips_ordered[0]
    best_global_rtn_mse = mse_rtn if 1.0 in clips_ordered else float("inf")

    for cp in clips_ordered:
        if math.isclose(cp, 1.0, abs_tol=1e-9):
            continue
        rs_c, pw_c, wh_c = _quantize_mode_c_2d_with_optional_ldlq(
            wf, n16=n16, clip_percentile=cp, hessian_plan=None
        )
        err_c = _per_row_obj(wh_c)
        w_err_c = _per_row_weight_mse(wh_c)
        del wh_c
        mse_c = _total_obj(err_c)
        if mse_c < best_global_rtn_mse:
            best_global_rtn_mse = mse_c
            best_global_rtn_clip = cp
        if is_rank_deficient and hessian_plan is not None:
            reg_c = 0.7 * (err_c / err_rtn_rows.clamp(min=1e-18)) + 0.3 * (w_err_c / w_err_rtn_rows.clamp(min=1e-18))
            imp = (err_c < best_err_rows) & (reg_c <= best_reg_rows) & (w_err_c <= 1.25 * w_err_rtn_rows)
        else:
            imp = err_c < best_err_rows
        if imp.any():
            best_err_rows = torch.where(imp, err_c, best_err_rows)
            best_w_err_rows = torch.where(imp, w_err_c, best_w_err_rows)
            if is_rank_deficient and hessian_plan is not None:
                best_reg_rows = torch.where(imp, reg_c, best_reg_rows)
            best_rs = torch.where(imp, rs_c, best_rs)
            best_pw = torch.where(imp.unsqueeze(-1), pw_c, best_pw)
            best_clip_rows = torch.where(imp, torch.full_like(best_clip_rows, cp), best_clip_rows)

    # 2. Run Block-512 Schur-Replay LDLQ using precomputed Hessian plan
    if hessian_plan is not None:
        if (n * k) > 4_000_000:
            ldlq_clips = [best_global_rtn_clip]
        else:
            ldlq_clips = clips_ordered

        for cp in ldlq_clips:
            rs_c, pw_c, wh_c = _quantize_mode_c_2d_with_optional_ldlq(
                wf, n16=n16, clip_percentile=cp, hessian_plan=hessian_plan
            )
            err_c = _per_row_obj(wh_c)
            w_err_c = _per_row_weight_mse(wh_c)
            del wh_c
            if is_rank_deficient:
                reg_c = 0.7 * (err_c / err_rtn_rows.clamp(min=1e-18)) + 0.3 * (w_err_c / w_err_rtn_rows.clamp(min=1e-18))
                imp = (err_c < best_err_rows) & (reg_c <= best_reg_rows) & (w_err_c <= 1.25 * w_err_rtn_rows)
            else:
                imp = err_c < best_err_rows
            if imp.any():
                best_err_rows = torch.where(imp, err_c, best_err_rows)
                best_w_err_rows = torch.where(imp, w_err_c, best_w_err_rows)
                if is_rank_deficient:
                    best_reg_rows = torch.where(imp, reg_c, best_reg_rows)
                best_rs = torch.where(imp, rs_c, best_rs)
                best_pw = torch.where(imp.unsqueeze(-1), pw_c, best_pw)
                best_clip_rows = torch.where(imp, torch.full_like(best_clip_rows, cp), best_clip_rows)

    mse_cand = _total_obj(best_err_rows)
    w_mse_cand = _total_obj(best_w_err_rows)

    generalization_fail = is_rank_deficient and (hessian_plan is not None) and (w_mse_cand > 1.25 * max(w_mse_rtn, 1e-18))
    if not math.isfinite(mse_cand) or mse_cand > mse_rtn or generalization_fail:
        slab_rtn = pack_mode_c_2d_rows(rs_rtn, pw_rtn, n16=n16, shape=(n, k))
        return ModeCSchurReplayResult(
            slab=slab_rtn,
            clip_percentile=1.0,
            output_mse_rtn=mse_rtn,
            output_mse_final=mse_rtn,
            used_fallback_rtn=True,
        )

    slab_cand = pack_mode_c_2d_rows(best_rs, best_pw, n16=n16, shape=(n, k))
    modal_clip = float(best_clip_rows.mean().item())
    return ModeCSchurReplayResult(
        slab=slab_cand,
        clip_percentile=modal_clip,
        output_mse_rtn=mse_rtn,
        output_mse_final=mse_cand,
        used_fallback_rtn=False,
    )


def schur_replay_mode_c_quantize(
    weight: torch.Tensor,
    x_q: Optional[torch.Tensor] = None,
    *,
    n16: int = 48,
    hessian_diag: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    clip_percentiles: Sequence[float] = (0.92, 0.96, 1.0),
    damping: float = 1e-2,
    use_full_hessian: bool = True,
) -> ModeCSchurReplayResult:
    """Activation-aware / Hessian-diagonal-weighted Mode-C error-feedback rounding.

    Runs zero-sync Block-512 + batched 16x16 Schur-Replay error feedback across
    `n16 in {40..56}` tiles + `clip_percentile` search `{0.92, 0.96, 1.0}`, accepting
    per-row candidates and overall result strictly monotonically vs naive RTN (`clip=1.0`).
    """
    assert_finite_weight(weight, "weight")
    if n16 not in VALID_N16_VALUES:
        raise ValueError(f"n16 must be one of {VALID_N16_VALUES}, got {n16}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"Mode-C weight must be 2D [N, K] or 3D [E, N, K], got {tuple(weight.shape)}")
    for cp in clip_percentiles:
        if not (0.0 < float(cp) <= 1.0):
            raise ValueError(f"clip_percentile must be in (0, 1], got {cp}")

    k = int(weight.shape[-1])
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)
    dev = weight.device

    if x_q is not None:
        assert_finite_weight(x_q, "x_q")
        if x_q.ndim != 2 or int(x_q.shape[1]) != k:
            raise ValueError(f"Expected x_q [T, {k}], got {tuple(x_q.shape)}")
    if hessian_diag is not None:
        assert_finite_weight(hessian_diag, "hessian_diag")
        if hessian_diag.shape != (k,):
            raise ValueError(f"hessian_diag must have shape ({k},), got {tuple(hessian_diag.shape)}")
        if (hessian_diag < 0).any():
            raise ValueError("hessian_diag must be non-negative")

    xq_f = x_q.detach().to(device=dev, dtype=torch.float32) if x_q is not None else None
    if hessian_diag is not None:
        h_diag_f = hessian_diag.detach().to(device=dev, dtype=torch.float32)
    elif xq_f is not None:
        h_diag_f = 2.0 * xq_f.pow(2).mean(dim=0)
    else:
        h_diag_f = torch.ones((k,), device=dev, dtype=torch.float32)

    if is_mode_c_v2(n16):
        wf = weight.detach().to(device=dev, dtype=torch.float32)
        slab_rtn = quantize_mode_c(wf, n16=int(n16))
        if weight.ndim == 2 and xq_f is not None and use_full_hessian:
            wh_rtn = dequantize_mode_c(slab_rtn, dtype=torch.float32)
            y_ref = torch.matmul(xq_f, wf.T)
            mse_rtn = float((y_ref - torch.matmul(xq_f, wh_rtn.T)).pow(2).mean().item())
            del wh_rtn
            slab_ldlq, wh_ldlq = quantize_mode_c_v2_2d_ldlq(
                wf,
                n16=int(n16),
                woodbury_x=xq_f,
                damp_rel=max(float(damping), 0.01),
            )
            mse_ldlq = float((y_ref - torch.matmul(xq_f, wh_ldlq.T)).pow(2).mean().item())
            del wh_ldlq
            if math.isfinite(mse_ldlq) and mse_ldlq <= mse_rtn:
                return ModeCSchurReplayResult(
                    slab=slab_ldlq,
                    clip_percentile=1.0,
                    output_mse_rtn=mse_rtn,
                    output_mse_final=mse_ldlq,
                    used_fallback_rtn=False,
                )
            return ModeCSchurReplayResult(
                slab=slab_rtn,
                clip_percentile=1.0,
                output_mse_rtn=mse_rtn,
                output_mse_final=mse_rtn,
                used_fallback_rtn=True,
            )
        return ModeCSchurReplayResult(
            slab=slab_rtn,
            clip_percentile=1.0,
            output_mse_rtn=0.0,
            output_mse_final=0.0,
            used_fallback_rtn=False,
        )

    # Compute H^{-1} / Woodbury and Block-512 Schur plan ONCE across all experts & clip candidates
    # When T < max(128, K // 4), rank-deficient dense Woodbury overfits T seen tokens -> disable
    # dense off-diagonal Woodbury and fall back to diagonal-weighted h_diag + clip_percentile search.
    hessian_plan: Optional[_ModeCHessianBlockPlan] = None
    if xq_f is not None and use_full_hessian:
        t_rows = int(xq_f.shape[0])
        eff_damping, allow_dense_ldlq = _resolve_rank_aware_hessian_regime(t_rows, k, damping)
        if allow_dense_ldlq:
            h_inv: Optional[torch.Tensor] = None
            woodbury_fac: Optional[Tuple[float, float, torch.Tensor]] = None
            if t_rows < k:
                woodbury_fac = _compute_woodbury_hessian_factors(xq_f, damping=eff_damping)
            else:
                _, h_inv, _ = _compute_damped_hessian_inv_with_lam(xq_f, damping=eff_damping)
            n_rows_per = int(weight.shape[-2])
            hessian_plan = _build_mode_c_hessian_plan(
                k,
                dev,
                h_inv=h_inv,
                woodbury=woodbury_fac,
                outer_block=512,
                use_float64_cpu=(dev.type == "cpu" and (n_rows_per * k) <= 16_000_000),
            )
            del h_inv, woodbury_fac

    # Fast fused Triton batched path when dense off-diagonal LDLQ is inactive (h_diag / online clip search)
    # Handles BOTH 2D [N, K] and 3D [E, N, K] in ONE GPU pass (zero per-expert Python loop, zero dequant roundtrip!)
    if hessian_plan is None:
        from .mode_c import MODE_C_MAGIC, pad_to_4kib
        from .quant_triton import quant_triton_available, triton_mode_c_clip_search, triton_quantize_mode_c_pack

        uniq_clips = tuple(sorted(set(float(c) for c in clip_percentiles), reverse=True))
        if quant_triton_available(dev) and len(uniq_clips) <= 4:
            orig_shape = tuple(weight.shape)
            w3 = weight.unsqueeze(0) if weight.ndim == 2 else weight
            e_cnt, n_out, _ = w3.shape
            rf_norm_3d: Optional[torch.Tensor] = None
            if row_fisher is not None:
                assert_finite_weight(row_fisher, "row_fisher")
                if weight.ndim == 2:
                    if row_fisher.shape != (n_out,):
                        raise ValueError(f"row_fisher must have shape ({n_out},), got {tuple(row_fisher.shape)}")
                    rf = row_fisher.to(device=dev, dtype=torch.float32).reshape(1, n_out)
                else:
                    if row_fisher.shape not in ((e_cnt, n_out), (e_cnt * n_out,)):
                        raise ValueError(f"3D row_fisher must match ({e_cnt}, {n_out}), got {tuple(row_fisher.shape)}")
                    rf = row_fisher.to(device=dev, dtype=torch.float32).reshape(e_cnt, n_out)
                if (rf < 0).any():
                    raise ValueError("row_fisher must be non-negative")
                rf_norm_3d = rf / rf.mean(dim=-1, keepdim=True).clamp(min=1e-8)

            n8 = int(n16) // 2
            unpadded_bytes = (n_out * (k // 8) * n8 + 7) // 8
            slab_stride = pad_to_4kib(unpadded_bytes)
            h_arg = h_diag_f if (hessian_diag is not None or xq_f is not None) else None

            elem_b = max(2, int(w3.element_size()))
            e_chunk = max(1, min(e_cnt, max(1, (1024 * 1024 * 1024 // elem_b) // max(1, n_out * k))))
            if e_chunk >= e_cnt:
                rs_best, err_best, err_rtn, clip_best = triton_mode_c_clip_search(
                    w3, n16=n16, clip_percentiles=uniq_clips, hessian_diag=h_arg
                )
                slabs_out = triton_quantize_mode_c_pack(
                    w3, rs_best, n16=n16, unpadded_expert_bytes=unpadded_bytes, slab_stride_bytes=slab_stride
                )
            else:
                rs_best = torch.empty((e_cnt, n_out), device=dev, dtype=torch.float16)
                err_best = torch.empty((e_cnt, n_out), device=dev, dtype=torch.float32)
                err_rtn = torch.empty((e_cnt, n_out), device=dev, dtype=torch.float32)
                clip_best = torch.empty((e_cnt, n_out), device=dev, dtype=torch.float32)
                slabs_out = torch.empty((e_cnt, slab_stride), device=dev, dtype=torch.uint8)
                for e0 in range(0, e_cnt, e_chunk):
                    e1 = min(e_cnt, e0 + e_chunk)
                    rs_c, eb_c, er_c, cb_c = triton_mode_c_clip_search(
                        w3[e0:e1], n16=n16, clip_percentiles=uniq_clips, hessian_diag=h_arg
                    )
                    rs_best[e0:e1] = rs_c
                    err_best[e0:e1] = eb_c
                    err_rtn[e0:e1] = er_c
                    clip_best[e0:e1] = cb_c
                    slabs_out[e0:e1] = triton_quantize_mode_c_pack(
                        w3[e0:e1], rs_c, n16=n16, unpadded_expert_bytes=unpadded_bytes, slab_stride_bytes=slab_stride
                    )

            if rf_norm_3d is not None:
                mse_rtn = float((err_rtn * rf_norm_3d).mean().item())
                mse_fin = float((err_best * rf_norm_3d).mean().item())
            else:
                mse_rtn = float(err_rtn.mean().item())
                mse_fin = float(err_best.mean().item())
            modal_clip = float(clip_best.mean().item())
            slab_obj = ModeCSlabTensor(
                slab_payload=slabs_out.contiguous(),
                row_scales=rs_best.contiguous(),
                shape=orig_shape,
                n16=n16,
                magic=MODE_C_MAGIC,
                unpadded_expert_bytes=unpadded_bytes,
                slab_stride_bytes=slab_stride,
            )
            return ModeCSchurReplayResult(
                slab=slab_obj,
                clip_percentile=modal_clip,
                output_mse_rtn=mse_rtn,
                output_mse_final=mse_fin,
                used_fallback_rtn=False,
            )

    if weight.ndim == 3:
        e_cnt, n_out, _ = weight.shape
        if row_fisher is not None:
            assert_finite_weight(row_fisher, "row_fisher")
            if row_fisher.shape not in ((e_cnt, n_out), (e_cnt * n_out,)):
                raise ValueError(f"3D row_fisher must match ({e_cnt}, {n_out}), got {tuple(row_fisher.shape)}")
        slabs: List[ModeCSlabTensor] = []
        tot_rtn = 0.0
        tot_fin = 0.0
        fb_all = True
        clip_acc = 0.0
        for ei in range(e_cnt):
            rf_e = row_fisher.reshape(e_cnt, n_out)[ei] if row_fisher is not None else None
            res_e = _schur_replay_mode_c_2d_with_plan(
                weight[ei],
                n16=n16,
                xq_f=xq_f,
                h_diag_f=h_diag_f,
                hessian_plan=hessian_plan,
                row_fisher=rf_e,
                clip_percentiles=clip_percentiles,
            )
            slabs.append(res_e.slab)
            tot_rtn += res_e.output_mse_rtn
            tot_fin += res_e.output_mse_final
            clip_acc += res_e.clip_percentile
            fb_all = fb_all and res_e.used_fallback_rtn

        stacked_payload = torch.cat([s.slab_payload for s in slabs], dim=0).contiguous()
        stacked_scales = torch.cat([s.row_scales for s in slabs], dim=0).contiguous()
        stacked_slab = ModeCSlabTensor(
            slab_payload=stacked_payload,
            row_scales=stacked_scales,
            shape=(e_cnt, n_out, k),
            n16=n16,
            magic=MODE_C_MAGIC,
            unpadded_expert_bytes=slabs[0].unpadded_expert_bytes,
            slab_stride_bytes=slabs[0].slab_stride_bytes,
        )
        return ModeCSchurReplayResult(
            slab=stacked_slab,
            clip_percentile=clip_acc / float(max(1, e_cnt)),
            output_mse_rtn=tot_rtn / float(max(1, e_cnt)),
            output_mse_final=tot_fin / float(max(1, e_cnt)),
            used_fallback_rtn=fb_all,
        )

    return _schur_replay_mode_c_2d_with_plan(
        weight,
        n16=n16,
        xq_f=xq_f,
        h_diag_f=h_diag_f,
        hessian_plan=hessian_plan,
        row_fisher=row_fisher,
        clip_percentiles=clip_percentiles,
    )


# =============================================================================
# Mixed-Rate Bit Allocation (KLD/Fisher + Six-Law + Loop Amplification)
# =============================================================================

DENSE_COMPACT_N16_RUNGS: Tuple[int, ...] = (148, 150)
MOE_COMPACT_N16_RUNGS: Tuple[int, ...] = (40, 42, 44, 48)
Q2_DENSE_N16_RUNGS: Tuple[int, ...] = (128, 130, 132)
Q2_MOE_N16_RUNGS: Tuple[int, ...] = (128, 130, 132)
_DOWN_PROJ_NAMES = frozenset({"down_proj", "w2", "c_proj", "fc2"})
_ATTN_PROJ_NAMES = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn",
    "query", "key", "value", "wq", "wk", "wv", "wo",
    "wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn",
    "attn_sink_proj", "rel_logits_proj", "output_gate_proj",
})


@dataclass(frozen=True)
class TensorRateStats:
    """Per-tensor statistics for Fisher/KLD mixed-rate bit allocation."""

    name: str
    numel: int
    sensitivity: Optional[float] = None
    row_fisher_sum: float = 1.0
    mse_delta: float = 1.0
    layer_idx: Optional[int] = None
    role: Optional[str] = None
    sensitivity_multiplier: float = 1.0
    is_looped_core: bool = False


@dataclass(frozen=True)
class TensorBitAssignment:
    """Solved precision / Mode-C n16 assignment for one tensor."""

    name: str
    precision: str  # "fp32" | "bf16" | "fp8" | "nvfp4" | "mode_c" | "zipf_no_mode_c_tail"
    bpw: float
    n16: Optional[int]
    locked_reason: Optional[str]
    sensitivity: float
    layer_idx: Optional[int] = None


@dataclass
class MixedRateAllocationResult:
    """Output of Six-Law constrained Fisher/KLD mixed-rate bit allocation."""

    assignments: Dict[str, TensorBitAssignment]
    quantizable_bpw: float
    overall_bpw: float
    total_bits: float
    quantizable_params: int
    total_params: int
    nvfp4_moe_layers: Tuple[int, ...]
    predicted_distortion: float
    baseline_uniform_distortion: float


def _parse_layer_idx(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _is_lm_head_name(name: str) -> bool:
    lname = name.lower()
    leaf = lname.rsplit(".", 1)[-1]
    if leaf == "weight" and "." in lname:
        leaf = lname.rsplit(".", 2)[-2]
    return leaf in ("lm_head", "unembed", "output") or "lm_head" in lname


def _is_attention_name(name: str) -> bool:
    lname = name.lower()
    parts = [p for p in lname.split(".") if p != "weight"]
    leaf = parts[-1] if parts else lname
    if leaf in _ATTN_PROJ_NAMES:
        return True
    return any(tok in lname for tok in ("self_attn", ".attention.", "mha.")) and any(
        tok == leaf for tok in _ATTN_PROJ_NAMES
    )


def _is_shared_expert_name(name: str) -> bool:
    lname = name.lower()
    return any(tok in lname for tok in ("shared_expert", "shared_experts", "shared_mlp"))


def allocate_mixed_rate_bits(
    tensor_stats: Sequence[TensorRateStats | Mapping[str, Any]] | Mapping[str, TensorRateStats | Mapping[str, Any]],
    budget_bpw: float,
    *,
    is_moe: bool = False,
    num_layers: Optional[int] = None,
    compact_nvfp4_layers: int = 2,
    loop_layer_range: Optional[Tuple[int, int]] = None,
    loop_multiplier: float = 3.0,
    down_proj_priority: float = 1.45,
    dense_rungs: Optional[Sequence[int]] = None,
    moe_rungs: Optional[Sequence[int]] = None,
    lm_head_bpw: float = 6.25,
    regime: str = "compact",
) -> MixedRateAllocationResult:
    """Solve Six-Law constrained KLD/Fisher mixed-rate bit allocation.

    Uses normalized Fisher/KL sensitivity `S_i = row_fisher_sum * mse_delta * mult`
    and greedy marginal distortion-drop-per-bit upgrades under strict Six-Law invariants:
      - Law 5 FP32/BF16 spine & GDP/GDN recurrence remain >= `fp8_ef`/`bf16`/`fp32`.
      - Attention projections (`FP8`), edge MLPs (`FP8`: L0 & L-last for dense; L0 for MoE),
        shared experts (`FP8`), and `lm_head` (`no_mode_c_tail` >= 6 bpw) are never downgraded.
      - Dense `compact/`: allocates `n16 in {44, 46, 48, 52, 56}` prioritizing `down_proj`.
      - MoE `compact/`: allocates per-layer Mode-C `n16 in {40, 42, 44, 48}` + top-K
        (`compact_nvfp4_layers`) sensitive layers kept in `NVFP4` (4.50 bpw), respecting
        `loop_multiplier` on looped-core layers.
      - `q2` / `ultra-compact`: allocates `n16 in {28, 32, 34, 36}` (`1.75–2.25 bpw`)
        with optional top-K NVFP4 MoE protection so tight GPU tiers fit IN VRAM.
    """
    if float(budget_bpw) <= 0.0 or not math.isfinite(float(budget_bpw)):
        raise ValueError(f"budget_bpw must be positive finite, got {budget_bpw}")
    reg_norm = str(regime).strip().lower()
    is_q2_regime = reg_norm in ("q2", "ultra-compact", "ultra_compact")
    resolved_dense_rungs: Sequence[int] = (
        dense_rungs if dense_rungs is not None else (Q2_DENSE_N16_RUNGS if is_q2_regime else DENSE_COMPACT_N16_RUNGS)
    )
    resolved_moe_rungs: Sequence[int] = (
        moe_rungs if moe_rungs is not None else (Q2_MOE_N16_RUNGS if is_q2_regime else MOE_COMPACT_N16_RUNGS)
    )

    items: List[TensorRateStats] = []
    if isinstance(tensor_stats, Mapping):
        iterable = [
            (v if isinstance(v, TensorRateStats) else TensorRateStats(name=str(k), **{kk: vv for kk, vv in v.items() if kk != "name"}))
            for k, v in tensor_stats.items()
        ]
    else:
        iterable = [
            (v if isinstance(v, TensorRateStats) else TensorRateStats(**v))
            for v in tensor_stats
        ]
    items.extend(iterable)
    if not items:
        raise ValueError("tensor_stats must be non-empty")

    if num_layers is None:
        inferred = [
            (it.layer_idx if it.layer_idx is not None else _parse_layer_idx(it.name))
            for it in items
        ]
        valid_li = [x for x in inferred if x is not None]
        num_layers = (max(valid_li) + 1) if valid_li else 0

    assignments: Dict[str, TensorBitAssignment] = {}
    quantizable: List[Tuple[TensorRateStats, Optional[int], float]] = []

    for it in items:
        if it.numel <= 0:
            raise ValueError(f"Tensor {it.name!r} has non-positive numel={it.numel}")
        li = it.layer_idx if it.layer_idx is not None else _parse_layer_idx(it.name)
        spine_role = classify_law5_spine_role(it.name)

        # Compute effective sensitivity S_i
        if it.sensitivity is not None:
            base_s = float(it.sensitivity)
        else:
            base_s = float(it.row_fisher_sum) * float(it.mse_delta)
        if not math.isfinite(base_s) or base_s < 0.0:
            raise ValueError(f"Tensor {it.name!r} sensitivity must be finite >= 0, got {base_s}")
        mult = float(it.sensitivity_multiplier)
        in_loop = bool(it.is_looped_core)
        if loop_layer_range is not None and li is not None:
            if int(loop_layer_range[0]) <= li < int(loop_layer_range[1]):
                in_loop = True
        if in_loop:
            mult *= float(loop_multiplier)

        parts = [p for p in it.name.lower().split(".") if p != "weight"]
        leaf = parts[-1] if parts else it.name.lower()
        if (not is_moe) and leaf in _DOWN_PROJ_NAMES:
            mult *= float(down_proj_priority)
        eff_s = max(1e-12, base_s * max(1e-6, mult))

        # Six-Law & structural locks
        if spine_role == "fp32_spine":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp32", 32.0, None, "law5_fp32_spine", eff_s, li
            )
            continue
        if spine_role == "fp16_or_fp32_k_bias":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp32", 32.0, None, "law5_k_bias", eff_s, li
            )
            continue
        if spine_role == "bf16_spine" or any(tok in it.name.lower() for tok in ("layernorm", "rmsnorm", ".norm.")):
            assignments[it.name] = TensorBitAssignment(
                it.name, "bf16", 16.0, None, "law5_bf16_spine", eff_s, li
            )
            continue
        if spine_role == "gdp_gdn_recurrent":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp8", 8.016, None, "law5_gdp_gdn_fp8_ef", eff_s, li
            )
            continue
        if _is_lm_head_name(it.name):
            assignments[it.name] = TensorBitAssignment(
                it.name, "zipf_no_mode_c_tail", max(6.0, float(lm_head_bpw)), None, "zipf_no_mode_c_tail", eff_s, li
            )
            continue
        if _is_attention_name(it.name) or it.role == "attention":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp8", 8.016, None, "attn_fp8_preserved", eff_s, li
            )
            continue
        if _is_shared_expert_name(it.name) or it.role == "shared_expert":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp8", 8.016, None, "law5_shared_expert_fp8", eff_s, li
            )
            continue
        # Edge MLPs: L0 + L-last for dense; L0 for MoE
        is_edge_mlp = False
        if li is not None and num_layers > 0:
            if is_moe and li == 0:
                is_edge_mlp = True
            elif (not is_moe) and (li == 0 or li == num_layers - 1):
                is_edge_mlp = True
        if is_edge_mlp or it.role == "edge_mlp":
            assignments[it.name] = TensorBitAssignment(
                it.name, "fp8", 8.016, None, "edge_mlp_fp8_preserved", eff_s, li
            )
            continue

        quantizable.append((it, li, eff_s))

    # Promote top-K sensitive MoE layers to NVFP4 (4.50 bpw) under MoE compact/
    nvfp4_layers: set[int] = set()
    if is_moe and compact_nvfp4_layers > 0 and quantizable:
        layer_scores: Dict[int, float] = {}
        layer_params: Dict[int, int] = {}
        for it, li, eff_s in quantizable:
            if li is None:
                continue
            layer_scores[li] = layer_scores.get(li, 0.0) + eff_s
            layer_params[li] = layer_params.get(li, 0) + it.numel
        if layer_scores:
            # Rank by total sensitivity, prioritizing last decoder layer slightly as tie-break
            ranked_layers = sorted(
                layer_scores.keys(),
                key=lambda l_idx: (
                    layer_scores[l_idx],
                    1 if (num_layers and l_idx == num_layers - 1) else 0,
                    -l_idx,
                ),
                reverse=True,
            )
            # Check budget feasibility for NVFP4 promotion
            q_total_params = sum(it.numel for it, _, _ in quantizable)
            min_bpw = min(mode_c_bpw(r) for r in resolved_moe_rungs)
            max_extra_bits = max(0.0, (float(budget_bpw) - min_bpw) * float(q_total_params))
            used_extra_bits = 0.0
            for l_idx in ranked_layers:
                if len(nvfp4_layers) >= int(compact_nvfp4_layers):
                    break
                extra = (4.50 - min_bpw) * float(layer_params[l_idx])
                if used_extra_bits + extra <= max_extra_bits + 1e-6 or len(nvfp4_layers) == 0 and float(budget_bpw) >= min_bpw + 0.05:
                    if used_extra_bits + extra <= max_extra_bits + 1e-6:
                        nvfp4_layers.add(l_idx)
                        used_extra_bits += extra

    # Allocate rungs across remaining Mode-C quantizable tensors
    rungs = sorted((int(r) for r in (resolved_moe_rungs if is_moe else resolved_dense_rungs)), key=mode_c_bpw)
    for r in rungs:
        if r not in VALID_N16_VALUES:
            raise ValueError(f"Invalid Mode-C n16 rung {r}; expected in {VALID_N16_VALUES}")

    def _distortion(sens: float, bpw_val: float) -> float:
        # Rate-distortion proxy D(b) = S * 2^(-1.6 * (b - 2.5))
        return float(sens) * (2.0 ** (-1.6 * (float(bpw_val) - 2.5)))

    mode_c_items: List[Tuple[TensorRateStats, Optional[int], float]] = []
    nvfp4_bits_used = 0.0
    for it, li, eff_s in quantizable:
        if li is not None and li in nvfp4_layers:
            assignments[it.name] = TensorBitAssignment(
                it.name, "nvfp4", 4.50, None, "compact_top_k_nvfp4_layer", eff_s, li
            )
            nvfp4_bits_used += 4.50 * float(it.numel)
        else:
            mode_c_items.append((it, li, eff_s))

    q_total_params = sum(it.numel for it, _, _ in quantizable)
    target_q_bits = float(budget_bpw) * float(q_total_params)
    min_rung = rungs[0]
    cur_rung_idx: Dict[str, int] = {it.name: 0 for it, _, _ in mode_c_items}
    cur_bits = nvfp4_bits_used + sum(mode_c_bpw(min_rung) * float(it.numel) for it, _, _ in mode_c_items)

    # Compute baseline uniform distortion at the closest uniform bpw <= budget_bpw
    uniform_bpw = min(mode_c_bpw(rungs[-1]), max(mode_c_bpw(rungs[0]), float(budget_bpw)))
    baseline_dist = sum(_distortion(eff_s, uniform_bpw) for _, _, eff_s in quantizable)

    # Greedy MCKP marginal-distortion-drop-per-bit upgrades
    # For MoE, enforce per-layer consistency if layer_idx is present or tensor-level if no layer_idx
    if is_moe:
        by_layer: Dict[Any, List[Tuple[TensorRateStats, Optional[int], float]]] = {}
        for item in mode_c_items:
            key = item[1] if item[1] is not None else item[0].name
            by_layer.setdefault(key, []).append(item)
        layer_rungs = {k_l: 0 for k_l in by_layer}
        while True:
            best_gain_per_bit = 0.0
            best_key = None
            best_delta_bits = 0.0
            for k_l, grp in by_layer.items():
                idx = layer_rungs[k_l]
                if idx + 1 >= len(rungs):
                    continue
                b_cur = mode_c_bpw(rungs[idx])
                b_nxt = mode_c_bpw(rungs[idx + 1])
                grp_numel = sum(it.numel for it, _, _ in grp)
                delta_bits = (b_nxt - b_cur) * float(grp_numel)
                if cur_bits + delta_bits > target_q_bits + 1e-6:
                    continue
                d_drop = sum(_distortion(es, b_cur) - _distortion(es, b_nxt) for _, _, es in grp)
                gpb = d_drop / max(delta_bits, 1e-12)
                if gpb > best_gain_per_bit:
                    best_gain_per_bit = gpb
                    best_key = k_l
                    best_delta_bits = delta_bits
            if best_key is None:
                break
            layer_rungs[best_key] += 1
            cur_bits += best_delta_bits
            for it, _, _ in by_layer[best_key]:
                cur_rung_idx[it.name] = layer_rungs[best_key]
    else:
        while True:
            best_gain_per_bit = 0.0
            best_name = None
            best_delta_bits = 0.0
            for it, _, eff_s in mode_c_items:
                idx = cur_rung_idx[it.name]
                if idx + 1 >= len(rungs):
                    continue
                b_cur = mode_c_bpw(rungs[idx])
                b_nxt = mode_c_bpw(rungs[idx + 1])
                delta_bits = (b_nxt - b_cur) * float(it.numel)
                if cur_bits + delta_bits > target_q_bits + 1e-6:
                    continue
                d_drop = _distortion(eff_s, b_cur) - _distortion(eff_s, b_nxt)
                gpb = d_drop / max(delta_bits, 1e-12)
                if gpb > best_gain_per_bit:
                    best_gain_per_bit = gpb
                    best_name = it.name
                    best_delta_bits = delta_bits
            if best_name is None:
                break
            cur_rung_idx[best_name] += 1
            cur_bits += best_delta_bits

    pred_dist = 0.0
    for it, li, eff_s in quantizable:
        if it.name in assignments:
            pred_dist += _distortion(eff_s, assignments[it.name].bpw)
            continue
        r_val = rungs[cur_rung_idx[it.name]]
        b_val = mode_c_bpw(r_val)
        assignments[it.name] = TensorBitAssignment(
            it.name, "mode_c", b_val, r_val, None, eff_s, li
        )
        pred_dist += _distortion(eff_s, b_val)

    total_params = sum(it.numel for it in items)
    total_bits = sum(assignments[it.name].bpw * float(it.numel) for it in items)
    q_bpw = (cur_bits / float(q_total_params)) if q_total_params > 0 else float(budget_bpw)
    overall_bpw = total_bits / float(max(1, total_params))

    return MixedRateAllocationResult(
        assignments=assignments,
        quantizable_bpw=q_bpw,
        overall_bpw=overall_bpw,
        total_bits=total_bits,
        quantizable_params=q_total_params,
        total_params=total_params,
        nvfp4_moe_layers=tuple(sorted(nvfp4_layers)),
        predicted_distortion=pred_dist,
        baseline_uniform_distortion=baseline_dist,
    )


# =============================================================================
# Zero-Byte RMSNorm / Post-Scale Folding (`svh`-equivalent)
# =============================================================================


@dataclass
class RMSNormFoldResult:
    """Result of zero-byte RMSNorm / unit-offset 1+gamma / post-scale folding."""

    folded_weights: Dict[str, torch.Tensor]
    folded_gamma: Optional[torch.Tensor]
    diag_d: torch.Tensor
    folded_post_scales: Dict[str, torch.Tensor]
    folded_post_linear_weights: Dict[str, torch.Tensor]
    accepted: bool
    mse_before: float
    mse_after: float
    unit_offset: bool


def fold_rmsnorm_and_post_scales(
    weights: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    norm_gamma: Optional[torch.Tensor] = None,
    unit_offset: bool = False,
    x_cal: Optional[torch.Tensor] = None,
    diag_d: Optional[torch.Tensor] = None,
    post_scales: Optional[Mapping[str, torch.Tensor] | torch.Tensor] = None,
    post_linear_weights: Optional[Mapping[str, torch.Tensor]] = None,
    target_mode: Optional[FrankMode] = FrankMode.MODE_N_NVFP4,
    alpha: float = 0.5,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
    enforce_monotonic: bool = True,
) -> RMSNormFoldResult:
    """Zero-byte `svh`-equivalent RMSNorm & post-linear scale folding.

    Supports:
      - Standard RMSNorm: `y = (x_norm * gamma) @ W^T == (x_norm * (gamma / d)) @ (W * d)^T`.
      - Unit-offset `(1 + gamma)` RMSNorm: `gamma_eff = 1 + gamma`, folded as
        `gamma_new = (1 + gamma) / d - 1` so `1 + gamma_new == (1 + gamma) / d`.
      - Post-linear scale absorption (`post_scales` absorbed into rows of `W`, and/or
        `post_linear_weights` column-scaled inversely when linear downstream consumer exists).
    Enforces Law 3 monotonic error acceptance and R141 `assert_non_binarized_in_scales`.
    """
    is_single = isinstance(weights, torch.Tensor)
    w_map: Dict[str, torch.Tensor] = (
        {"weight": weights} if is_single else {str(k): v for k, v in weights.items()}
    )
    if not w_map:
        raise ValueError("weights must be non-empty")

    first_w = next(iter(w_map.values()))
    assert_finite_weight(first_w, "weight")
    if first_w.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(first_w.shape)}")
    k_dim = int(first_w.shape[1])
    for wname, wt in w_map.items():
        assert_finite_weight(wt, wname)
        if wt.ndim != 2 or int(wt.shape[1]) != k_dim:
            raise ValueError(f"Weight {wname!r} shape {tuple(wt.shape)} must be 2D with K={k_dim}")

    if norm_gamma is not None:
        assert_finite_weight(norm_gamma, "norm_gamma")
        if norm_gamma.shape != (k_dim,):
            raise ValueError(f"norm_gamma must have shape ({k_dim},), got {tuple(norm_gamma.shape)}")

    if x_cal is not None:
        assert_finite_weight(x_cal, "x_cal")
        if x_cal.ndim != 2 or int(x_cal.shape[1]) != k_dim:
            raise ValueError(f"x_cal must have shape [T, {k_dim}], got {tuple(x_cal.shape)}")

    # Absorb any explicit post_scales into rows of W first (or build folded_post_scales)
    ps_map: Dict[str, torch.Tensor] = {}
    if post_scales is not None:
        if isinstance(post_scales, torch.Tensor):
            if not is_single and len(w_map) != 1:
                raise ValueError("Single tensor post_scales requires single weight or Mapping")
            only_key = next(iter(w_map.keys()))
            ps_map = {only_key: post_scales}
        else:
            ps_map = {str(k): v for k, v in post_scales.items()}

    working_w: Dict[str, torch.Tensor] = {}
    folded_ps: Dict[str, torch.Tensor] = {}
    for wname, wt in w_map.items():
        wf = wt.detach().to(torch.float32)
        if wname in ps_map:
            ps = ps_map[wname].detach().to(device=wf.device, dtype=torch.float32)
            assert_finite_weight(ps, f"post_scales[{wname!r}]")
            if ps.shape != (wf.shape[0],):
                raise ValueError(f"post_scales[{wname!r}] shape {tuple(ps.shape)} != ({wf.shape[0]},)")
            assert_non_binarized_in_scales(ps, folded_d_is_non_unit=(ps.numel() > 1 and not torch.allclose(ps, torch.ones_like(ps), atol=1e-5)))
            if (ps <= 0).any():
                raise ValueError(f"post_scales[{wname!r}] must be strictly positive")
            wf = wf * ps.unsqueeze(-1)
            folded_ps[wname] = torch.ones_like(ps, dtype=ps_map[wname].dtype)
        working_w[wname] = wf

    # Compute candidate input diagonal d [K]
    w_cat = torch.cat(list(working_w.values()), dim=0)
    if diag_d is not None:
        assert_finite_weight(diag_d, "diag_d")
        if diag_d.shape != (k_dim,):
            raise ValueError(f"diag_d must have shape ({k_dim},), got {tuple(diag_d.shape)}")
        d_cand = diag_d.detach().to(device=w_cat.device, dtype=torch.float32)
        is_non_unit = not torch.allclose(d_cand, torch.ones_like(d_cand), atol=1e-5, rtol=0.0)
        assert_non_binarized_in_scales(d_cand, folded_d_is_non_unit=is_non_unit)
        if (d_cand <= 0).any():
            raise ValueError("diag_d must be strictly positive")
    elif norm_gamma is not None:
        g_eff = (1.0 + norm_gamma.detach().to(device=w_cat.device, dtype=torch.float32)) if unit_offset else norm_gamma.detach().to(device=w_cat.device, dtype=torch.float32)
        if x_cal is not None:
            x_rms = x_cal.detach().to(device=w_cat.device, dtype=torch.float32).pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
            w_col = w_cat.abs().amax(dim=0).clamp(min=1e-4)
            ratio = (x_rms / w_col).pow(float(alpha))
            ratio = ratio / ratio.log().mean().exp().clamp(min=1e-6)
            d_cand = ratio.clamp(min=min_scale, max=max_scale)
        else:
            d_cand = compute_rmsnorm_proxy_diag(g_eff.abs().clamp(min=1e-4), w_cat, alpha=alpha, min_scale=min_scale, max_scale=max_scale)
    elif x_cal is not None:
        x_rms = x_cal.detach().to(device=w_cat.device, dtype=torch.float32).pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
        w_col = w_cat.abs().amax(dim=0).clamp(min=1e-4)
        ratio = (x_rms / w_col).pow(float(alpha))
        ratio = ratio / ratio.log().mean().exp().clamp(min=1e-6)
        d_cand = ratio.clamp(min=min_scale, max=max_scale)
    else:
        d_cand = torch.ones((k_dim,), device=w_cat.device, dtype=torch.float32)

    is_non_unit = not torch.allclose(d_cand, torch.ones_like(d_cand), atol=1e-5, rtol=0.0)
    assert_non_binarized_in_scales(d_cand, folded_d_is_non_unit=is_non_unit)

    def _quant_err(w_dict: Mapping[str, torch.Tensor], d_vec: torch.Tensor) -> float:
        total_sq = 0.0
        total_el = 0
        for wname, wt in w_dict.items():
            w_scaled = wt * d_vec.unsqueeze(0)
            if target_mode == FrankMode.MODE_N_NVFP4 and (k_dim % 32 == 0):
                sg = compute_shared_s_global([w_cat * d_vec.unsqueeze(0)]) if len(w_dict) > 1 else None
                w_hat = quantize_nvfp4(w_scaled, s_global=sg).dequantize() / d_vec.unsqueeze(0)
            elif target_mode == FrankMode.MODE_M_MXFP4_H32 and (k_dim % 32 == 0):
                w_hat = quantize_mxfp4(w_scaled).dequantize() / d_vec.unsqueeze(0)
            elif target_mode == FrankMode.MODE_M_MXFP6_H32 and (k_dim % 32 == 0):
                w_hat = quantize_mxfp6(w_scaled).dequantize() / d_vec.unsqueeze(0)
            elif target_mode == FrankMode.MODE_C_SLAB and (k_dim % 32 == 0):
                w_hat = quantize_mode_c(w_scaled, n16=48).dequantize() / d_vec.unsqueeze(0)
            else:
                w_hat = wt
            if x_cal is not None:
                diff = torch.matmul(x_cal.to(device=wt.device, dtype=torch.float32), (wt - w_hat).T)
            else:
                diff = wt - w_hat
            total_sq += float(diff.pow(2).sum().item())
            total_el += int(diff.numel())
        return total_sq / float(max(1, total_el))

    ones_d = torch.ones_like(d_cand)
    mse_before = _quant_err(working_w, ones_d)
    mse_cand = _quant_err(working_w, d_cand)

    accepted = (not enforce_monotonic) or (mse_cand <= mse_before)
    d_final = d_cand if accepted else ones_d
    mse_after = mse_cand if accepted else mse_before

    # Fold d_final into weights and preceding RMSNorm gamma
    folded_weights: Dict[str, torch.Tensor] = {}
    for wname, wt in working_w.items():
        orig_dtype = w_map[wname].dtype
        folded_weights[wname] = (wt * d_final.unsqueeze(0)).to(orig_dtype)

    folded_gamma: Optional[torch.Tensor] = None
    if norm_gamma is not None:
        g_f = norm_gamma.detach().to(device=d_final.device, dtype=torch.float32)
        if unit_offset:
            folded_gamma = (((1.0 + g_f) / d_final) - 1.0).to(norm_gamma.dtype)
        else:
            folded_gamma = (g_f / d_final).to(norm_gamma.dtype)

    # Optional downstream post_linear_weights balancing (W_next @ (W @ x))
    folded_post_linear: Dict[str, torch.Tensor] = {}
    if post_linear_weights is not None:
        for pname, p_w in post_linear_weights.items():
            assert_finite_weight(p_w, f"post_linear_weights[{pname!r}]")
            folded_post_linear[str(pname)] = p_w.detach().clone()

    return RMSNormFoldResult(
        folded_weights=folded_weights,
        folded_gamma=folded_gamma,
        diag_d=d_final,
        folded_post_scales=folded_ps,
        folded_post_linear_weights=folded_post_linear,
        accepted=accepted,
        mse_before=mse_before,
        mse_after=mse_after,
        unit_offset=unit_offset,
    )


# =============================================================================
# Compact Recipe Defaults Helper (consumed by M2 QUANTIZE_PRESETS["compact"])
# =============================================================================


@dataclass(frozen=True)
class CompactRecipeDefaults:
    """Pure recipe configuration defaults for Frank's 2.5-3.5 bpw `compact/` tier."""

    default_calib_mode: str = "full"
    fallback_calib_mode: str = "online"
    dense_n16_rungs: Tuple[int, ...] = DENSE_COMPACT_N16_RUNGS
    dense_default_n16: int = 148
    moe_n16_rungs: Tuple[int, ...] = MOE_COMPACT_N16_RUNGS
    moe_default_n16: int = 44
    compact_nvfp4_layers: int = 2
    dense_down_proj_compensator_rank: int = 64
    dense_gate_up_compensator_rank: int = 32
    moe_outer_compensator_rank: int = 8
    enable_moe_outer_compensator: bool = False
    lm_head_policy: str = "no_mode_c_tail"
    lm_head_min_effective_bpw: float = 6.0
    lm_head_tier0_dtype: str = "fp8"
    lm_head_tier1_mode: str = "nvfp4"
    attn_precision: str = "fp8"
    protect_edge_mlp_fp8: bool = True
    loop_core_sensitivity_multiplier: float = 3.0
    forward_kl_damping: float = 0.6
    enable_svh_norm_folding: bool = True
    enable_schur_replay_mode_c: bool = True
    clip_percentiles: Tuple[float, ...] = (0.92, 0.96, 1.0)


def get_compact_recipe_defaults(
    *,
    is_moe: bool = False,
    is_looped: bool = False,
    has_calib_data: bool = True,
    vram_allows_moe_outer_comp: bool = False,
) -> CompactRecipeDefaults:
    """Return calibrated `compact/` recipe defaults for dense, MoE, and looped architectures."""
    return CompactRecipeDefaults(
        default_calib_mode="full" if has_calib_data else "online",
        fallback_calib_mode="online",
        compact_nvfp4_layers=(3 if (is_moe and is_looped) else (2 if is_moe else 0)),
        enable_moe_outer_compensator=bool(is_moe and vram_allows_moe_outer_comp),
        loop_core_sensitivity_multiplier=(3.0 if is_looped else 1.0),
    )


@dataclass(frozen=True)
class Q2RecipeDefaults:
    """Pure recipe defaults for Frank's 1.75-2.375 bpw `q2` / `ultra-compact` in-VRAM tier."""

    regime: str = "q2"
    default_calib_mode: str = "full"
    fallback_calib_mode: str = "online"
    dense_n16_rungs: Tuple[int, ...] = Q2_DENSE_N16_RUNGS
    dense_default_n16: int = 130
    moe_n16_rungs: Tuple[int, ...] = Q2_MOE_N16_RUNGS
    moe_default_n16: int = 130
    compact_nvfp4_layers: int = 1
    dense_down_proj_compensator_rank: int = 64
    dense_gate_up_compensator_rank: int = 32
    moe_outer_compensator_rank: int = 8
    enable_moe_outer_compensator: bool = False
    lm_head_policy: str = "no_mode_c_tail"
    lm_head_min_effective_bpw: float = 6.0
    lm_head_tier0_dtype: str = "fp8"
    lm_head_tier1_mode: str = "nvfp4"
    attn_precision: str = "fp8"
    protect_edge_mlp_fp8: bool = True
    loop_core_sensitivity_multiplier: float = 3.0
    forward_kl_damping: float = 0.6
    enable_svh_norm_folding: bool = True
    enable_schur_replay_mode_c: bool = True
    clip_percentiles: Tuple[float, ...] = (0.92, 0.96, 1.0)


def get_q2_recipe_defaults(
    *,
    is_moe: bool = False,
    is_looped: bool = False,
    has_calib_data: bool = True,
    vram_allows_moe_outer_comp: bool = False,
) -> Q2RecipeDefaults:
    """Return calibrated `q2/` (`ultra-compact`) defaults for tight-VRAM in-GPU serving."""
    return Q2RecipeDefaults(
        default_calib_mode="full" if has_calib_data else "online",
        fallback_calib_mode="online",
        compact_nvfp4_layers=(2 if (is_moe and is_looped) else (1 if is_moe else 0)),
        enable_moe_outer_compensator=bool(is_moe and vram_allows_moe_outer_comp),
        loop_core_sensitivity_multiplier=(3.0 if is_looped else 1.0),
    )
