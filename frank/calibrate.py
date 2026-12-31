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
import math
import time
import torch
import torch.nn.functional as F

from .laws import (
    NonCompositionLawError,
    FrankMode,
    assert_finite_weight,
    assert_nested_group_geometry,
)
from .mode_m import (
    MXTensor,
    apply_block_u32,
    apply_block_u32_inverse,
    decode_ue8m0,
    encode_ue8m0,
    quantize_mxfp4,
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
    lname = name.lower()
    if any(tok in lname for tok in ("router", "moe.gate", "mlp.gate.weight", "block_sparse_moe.gate")):
        return "fp32_router"
    if "k_proj.bias" in lname or "k_bias" in lname:
        return "fp16_k_bias"
    if any(tok in lname for tok in ("ssm_out", "gdn.layers.0", "layers.0.linear_attn", "layernorm", "rmsnorm", "norm")):
        return "fp8_or_bf16_protected"
    if any(tok in lname for tok in ("lm_head", "embed_tokens")):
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


def _compute_damped_hessian_inv_with_lam(
    x_q: torch.Tensor, damping: float = 1e-2
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute damped Hessian H = 2 X_q^T X_q + lambda I, its Cholesky inverse H^{-1}, and exact lambda."""
    x64 = x_q.to(torch.float64)
    k = x64.shape[-1]
    h = 2.0 * (x64.T @ x64) / max(1, x64.shape[0])
    diag_mean = torch.diag(h).mean().item()
    lam = max(1e-6, float(damping) * max(diag_mean, 1e-6))
    eye = torch.eye(k, device=x64.device, dtype=torch.float64)
    h_damped = h + lam * eye
    # Guaranteed SPD via progressive damping if ill-conditioned
    for _ in range(6):
        try:
            chol = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(chol)
            return h_damped, h_inv, float(lam)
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
    x64 = x_q.to(torch.float64)
    t_rows = max(1, int(x64.shape[0]))
    scale = 2.0 / float(t_rows)
    # Exact diag_mean = (1/K) * sum_{t,k} scale * x_{t,k}^2 without forming [K, K]
    diag_mean = float((scale * x64.pow(2).sum(dim=0)).mean().item())
    lam = max(1e-6, float(damping) * max(diag_mean, 1e-6))
    xxt = torch.matmul(x64, x64.T)  # [T, T] FP64 (tiny!)
    eye_t = torch.eye(x64.shape[0], device=x64.device, dtype=torch.float64)
    for _ in range(6):
        try:
            m_mat = eye_t + (scale / lam) * xxt
            chol_t = torch.linalg.cholesky(m_mat)
            # Z = L^{-1} X_q -> Z^T Z = X_q^T M^{-1} X_q
            z = torch.linalg.solve_triangular(chol_t, x64, upper=False)
            alpha = scale / (lam * lam)
            return float(lam), float(alpha), z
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
        use_woodbury = int(x_scaled.shape[0]) < int(k) and int(k) >= 512
        woodbury_fac: Optional[Tuple[float, float, torch.Tensor]] = None
        h = None
        h_inv = None
        if use_woodbury:
            lam, w_alpha, w_z = _compute_woodbury_hessian_factors(x_scaled, damping=damping)
            woodbury_fac = (lam, w_alpha, w_z)
        else:
            h, h_inv, lam = _compute_damped_hessian_inv_with_lam(x_scaled, damping=damping)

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
        flips_it = 0
        if use_macaq and int(k) <= 2048 and (int(n) * int(k)) <= 16_000_000:
            h_raw64 = accumulate_hadamard_hessian_f64(x_scaled, rot_seed=0)
            target_w_macaq = qronos_target.to(torch.float32) if qronos_target is not None else w_scaled
            q_ref, n_flips, _, _ = macaq_hessian_flip_refine(
                target_w_macaq, q_cand, h_raw64, shrink_alpha=macaq_shrink_alpha, max_sweeps=2
            )
            if n_flips > 0:
                mse_before = _eval_obj(torch.matmul(x_scaled, q_cand.dequantize().T))
                mse_after = _eval_obj(torch.matmul(x_scaled, q_ref.dequantize().T))
                if mse_after <= mse_before:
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


def forward_kl_zero_byte_polish(
    forward_quant_hidden: Callable[[Sequence[torch.Tensor]], torch.Tensor],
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
) -> ForwardKLPolishResult:
    """+0 B Forward-KL polish optimizing ONLY continuous scales/RMSNorm parameters.

    Incorporates EXLR8 empirical findings:
      - `damping` in `(0, 1]` (default `0.6`, 50-70% range) blends the learned scale
        delta back toward `scale_init` so short-context KL tuning never over-shifts
        long-horizon reasoning/termination boundaries.
      - `assistant_mask` (`[T]` bool/float) excludes tool-stdout/prompt tokens (which
        represent ~17% of tokens but ~70% of KL noise) from the polish objective.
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
    optimizer = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=0.0)

    def _eval_terms(params: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, float, float, float, float]:
        hq = forward_quant_hidden(params)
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
        init_loss_t, init_kl, init_tv, init_eos, init_cos = _eval_terms(opt_params)
        init_loss = float(init_loss_t.item())

    best_loss = init_loss
    best_params = [p.detach().clone() for p in opt_params]

    for _ in range(max(1, int(steps))):
        optimizer.zero_grad()
        loss, _, _, _, _ = _eval_terms(opt_params)
        loss.backward()
        optimizer.step()
        if not allow_negative:
            with torch.no_grad():
                for p in opt_params:
                    p.clamp_(min=1e-6)
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_params = [p.detach().clone() for p in opt_params]

    # EXLR8 50-70% damped scale blending: p_out = p_init + damping * (p_best - p_init)
    damp_f = float(damping)
    damped_params = [
        (p0 + damp_f * (pb - p0)) if allow_negative else (p0 + damp_f * (pb - p0)).clamp(min=1e-6)
        for p0, pb in zip(init_params, best_params)
    ]
    with torch.no_grad():
        final_loss_t, final_kl, final_tv, final_eos, final_cos = _eval_terms(damped_params)
        final_loss = float(final_loss_t.item())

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
    )
