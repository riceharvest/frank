"""Frank2 (`FRK2`) Rung-3 Universal Zero-Data Topology Convex MCKP Allocator (E1 + E2).

Strictly zero-data, zero hardcoded model names, Law-5 & Law-8 exact:
  - Direct-parent `nn.Conv1d` detector (`M_conv = 4.0`, Rule-Keeper #385 Guard #6:
    strictly direct parent of the `nn.Linear`, NEVER sibling in decoder block!).
  - Narrow-projection leverage (`M_size = clamp((P_median / P_m)^0.35, 1.0, 3.0)`),
    automatically protecting GQA `k_proj`/`v_proj` and MLA `kv_a`.
  - First/last layer U-curve (`M_pos = 1.8` for first 2 and last 1 discovered layer indices).
  - Pure-weight kurtosis & Frobenius energy (`S_m`).
  - Exact greedy convex MCKP over the lower convex hull of the active codec's Pareto
    tier ladder, plus exact boundary-tensor remaining-byte reconciliation so model-level
    `quantized_effective_bpw` matches `target_bpw` within `±0.001 bpw`.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .config import Frank2Config
from .gs_bw16 import GS_BW16_PARETO_TIERS, GSBW16Tier, gs_bw16_exact_bytes
from .gs_e8 import GS_E8_PARETO_TIERS, GSE8Tier, gs_e8_exact_bytes
from .transforms import (
    check_centering_auto_gate,
    check_ruiz_auto_gate,
    parse_rotation_spec,
)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h|layer)\.(\d+)\.")


@dataclass(frozen=True)
class CodecRatePoint:
    """One discrete codec rate option for convex MCKP."""

    label: str
    payload_bpw: float
    approx_sqnr_db: float
    # Codec-specific descriptor: either GSE8Tier or (bits, group_size)
    spec: Any

    @property
    def distortion_ratio(self) -> float:
        return 10.0 ** (-self.approx_sqnr_db / 10.0)


@dataclass(frozen=True)
class LayerAllocationPlan:
    """Per-tensor MCKP allocation output."""

    target_index: int
    name: str
    sensitivity: float
    m_conv: float
    m_size: float
    m_pos: float
    kurtosis: float
    tier: CodecRatePoint
    is_boundary: bool = False


def _lower_convex_hull(points: Sequence[CodecRatePoint]) -> List[CodecRatePoint]:
    """Return strictly increasing-rate lower convex hull of `(payload_bpw, distortion_ratio)`."""
    pts = sorted(points, key=lambda p: (p.payload_bpw, p.distortion_ratio))
    # Filter to strictly decreasing distortion as rate increases
    mono: List[CodecRatePoint] = []
    for p in pts:
        if mono and p.distortion_ratio >= mono[-1].distortion_ratio:
            continue
        mono.append(p)
    hull: List[CodecRatePoint] = []
    for p in mono:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # Cross product check: keep lower convex envelope (decreasing marginal -dD/db)
            slope_ab = (b.distortion_ratio - a.distortion_ratio) / max(1e-9, b.payload_bpw - a.payload_bpw)
            slope_bp = (p.distortion_ratio - b.distortion_ratio) / max(1e-9, p.payload_bpw - b.payload_bpw)
            if slope_bp <= slope_ab:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def get_codec_hull_tiers(cfg: Frank2Config) -> List[CodecRatePoint]:
    """Build lower convex hull of discrete Pareto rate points for `cfg.base_codec`."""
    if cfg.base_codec == "gs_bw16" or cfg.quantizer == "gs_bw16":
        min_bpw = 2.1875 if float(cfg.target_bpw) >= 2.8 else 1.8125
        pts = [
            CodecRatePoint(
                label=t.name,
                payload_bpw=t.payload_bpw,
                approx_sqnr_db=t.approx_gauss_sqnr_db,
                spec=t,
            )
            for t in GS_BW16_PARETO_TIERS
            if t.payload_bpw >= min_bpw - 1e-6
        ]
        return _lower_convex_hull(pts)

    if cfg.base_codec == "gs_e8" or cfg.quantizer == "gs_e8":
        min_bpw = 2.375 if float(cfg.target_bpw) >= 2.8 else 2.0
        pts = [
            CodecRatePoint(
                label=t.name,
                payload_bpw=t.payload_bpw,
                approx_sqnr_db=t.approx_gauss_sqnr_db,
                spec=t,
            )
            for t in GS_E8_PARETO_TIERS
            if t.payload_bpw >= min_bpw - 1e-6
        ]
        return _lower_convex_hull(pts)

    # Scalar Mode-C v2 ladder (1.58b, 2.0b, 3.0b, 4.0b)
    gs = int(cfg.group_size)
    scale_bpw = (4.0 / float(gs)) if cfg.scale_format == "u4_affine" else (8.0 / float(gs))
    scalar_pts = [
        CodecRatePoint("b1.58", 1.625 + scale_bpw, 7.80, (1.58, gs)),
        CodecRatePoint("b2.0",  2.000 + scale_bpw, 10.20, (2.0, gs)),
        CodecRatePoint("b3.0",  3.000 + scale_bpw, 15.05, (3.0, gs)),
        CodecRatePoint("b4.0",  4.000 + scale_bpw, 20.40, (4.0, gs)),
    ]
    return _lower_convex_hull(scalar_pts)


def _estimate_tensor_tier_bytes(
    shape: Tuple[int, ...],
    tier: CodecRatePoint,
    cfg: Frank2Config,
    *,
    ruiz_active: bool = True,
    center_active: bool = True,
) -> int:
    """Exact core + preconditioning byte estimate for one tensor at `tier` (Guard #4)."""
    if len(shape) == 2:
        e_cnt, n, k_orig = 1, shape[0], shape[1]
    else:
        e_cnt, n, k_orig = shape[0], shape[1], shape[2]

    b_l, _ = parse_rotation_spec(cfg.rotation)
    unit_row_scaled = b_l > 0

    pre_bytes = 0
    if cfg.enable_ruiz_equilibration and cfg.ruiz_iters > 0 and cfg.ruiz_p > 0.0 and ruiz_active:
        c_eb = 2 if cfg.ruiz_scale_dtype in ("fp16", "bf16") else 4
        pre_bytes += e_cnt * k_orig * c_eb
    if cfg.enable_channel_centering and center_active:
        pre_bytes += 2 * e_cnt * n
    if unit_row_scaled:
        pre_bytes += 2 * e_cnt * n

    if isinstance(tier.spec, GSBW16Tier):
        k_pad = ((k_orig + 15) // 16) * 16
        core_bytes = gs_bw16_exact_bytes(
            e_cnt=e_cnt,
            n_rows=n,
            k_pad=k_pad,
            tier=tier.spec,
            unit_row_scaled=unit_row_scaled,
        )
        return pre_bytes + core_bytes

    if isinstance(tier.spec, GSE8Tier):
        k_pad = ((k_orig + 7) // 8) * 8
        core_bytes = gs_e8_exact_bytes(
            e_cnt=e_cnt,
            n_rows=n,
            k_pad=k_pad,
            tier=tier.spec,
            unit_row_scaled=unit_row_scaled,
        )
        return pre_bytes + core_bytes

    bits, gs = tier.spec
    k_pad = ((k_orig + gs - 1) // gs) * gs
    n_grp = k_pad // gs
    if bits == 1.58:
        pbytes = (gs // 5) + (1 if (gs % 5) > 0 else 0)
    elif bits == 2.0:
        pbytes = gs // 4
    elif bits == 3.0:
        pbytes = 3 * (gs // 8)
    elif bits == 4.0:
        pbytes = gs // 2
    else:
        raise ValueError(f"Unsupported scalar bits={bits}")
    pay_b = e_cnt * n * n_grp * pbytes
    if cfg.scale_format == "u4_affine":
        gsc_b = e_cnt * n * ((n_grp + 1) // 2)
        rsc_b = (4 * e_cnt) if unit_row_scaled else (4 * e_cnt * n)
    else:
        gsc_b = e_cnt * n * n_grp
        rsc_b = (2 * e_cnt) if unit_row_scaled else (2 * e_cnt * n)
    return pre_bytes + pay_b + gsc_b + rsc_b


def _compute_pr_multiplier(w: torch.Tensor) -> float:
    """R8-5: Exact pure-weight spectral participation ratio `PR(W) = ||W||_F^4 / ||G||_F^2` multiplier."""
    wf = w.detach().to(torch.float32)
    if wf.ndim == 3:
        e_cnt = int(wf.shape[0])
        step = max(1, e_cnt // 8)
        mats = [wf[e] for e in range(0, e_cnt, step)][:8]
    else:
        mats = [wf]
    ratios: List[float] = []
    for m in mats:
        n, k = int(m.shape[0]), int(m.shape[1])
        frob2 = float(m.pow(2).sum(dtype=torch.float64).item())
        if frob2 <= 1e-24:
            ratios.append(1.0)
            continue
        gram = torch.matmul(m, m.T) if n <= k else torch.matmul(m.T, m)
        gram_frob2 = float(gram.pow(2).sum(dtype=torch.float64).item())
        pr = (frob2 * frob2) / max(gram_frob2, 1e-24)
        ratios.append(max(0.05, min(1.0, pr / float(max(1, min(n, k))))))
    pr_ratio = sum(ratios) / float(max(1, len(ratios)))
    return (1.0 / pr_ratio) ** 0.15


def _extract_layer_index(name: str) -> Optional[int]:
    m = _LAYER_IDX_RE.search(name)
    if m is None:
        return None
    return int(m.group(1))


def _direct_parent_has_conv1d(model: nn.Module, target: Any) -> bool:
    """Guard #6: check ONLY direct parent of an `nn.Linear` (`linear_2d`) for `nn.Conv1d`."""
    if getattr(target, "kind", None) != "linear_2d" or not isinstance(getattr(target, "module", None), nn.Linear):
        return False
    parts = target.name.split(".")
    if len(parts) < 3:
        parent = model
    else:
        parent_path = ".".join(parts[:-2])
        try:
            parent = model.get_submodule(parent_path)
        except AttributeError:
            return False
    return any(isinstance(child, nn.Conv1d) for child in parent.children())


@torch.no_grad()
def compute_zero_data_allocation(
    model: nn.Module,
    targets: Sequence[Any],
    cfg: Frank2Config,
    *,
    norm_folded_names: Optional[set[str]] = None,
) -> List[LayerAllocationPlan]:
    """Solve universal zero-data topology convex MCKP across `targets` for exact `cfg.target_bpw`."""
    if not targets:
        return []

    hull = get_codec_hull_tiers(cfg)
    num_t = len(targets)
    params_list = [int(getattr(t.module, t.param_name).numel()) for t in targets]
    total_params = sum(params_list)
    target_total_bytes = (float(cfg.target_bpw) * float(total_params)) / 8.0

    # Median parameter count for M_size
    sorted_p = sorted(params_list)
    mid = num_t // 2
    p_median = float(sorted_p[mid]) if (num_t % 2 == 1) else 0.5 * float(sorted_p[mid - 1] + sorted_p[mid])

    # Layer index range for first-2 / last-1 U-curve M_pos
    layer_indices = [_extract_layer_index(t.name) for t in targets]
    valid_idxs = [i for i in layer_indices if i is not None]
    l_min = min(valid_idxs) if valid_idxs else None
    l_max = max(valid_idxs) if valid_idxs else None

    # Compute universal structural sensitivities + R3-6 auto-gate predictions (Guard #4)
    use_func_rel = (cfg.allocation_mode == "functional_rel")
    sens: List[float] = []
    obj_weights: List[float] = []
    meta_info: List[Tuple[float, float, float, float]] = []
    pre_gates: List[Tuple[bool, bool]] = []
    for i, tgt in enumerate(targets):
        w = getattr(tgt.module, tgt.param_name).data.to(torch.float32)
        w3_tmp = w.unsqueeze(0) if w.ndim == 2 else w
        ruiz_en = (
            cfg.enable_ruiz_equilibration
            and cfg.ruiz_iters > 0
            and cfg.ruiz_p > 0.0
            and (norm_folded_names is None or tgt.name not in norm_folded_names)
        )
        if cfg.auto_gate_precond:
            r_act = check_ruiz_auto_gate(w3_tmp) if ruiz_en else False
            c_act = check_centering_auto_gate(w3_tmp) if cfg.enable_channel_centering else False
        else:
            r_act = ruiz_en
            c_act = (
                check_centering_auto_gate(w3_tmp)
                if (cfg.enable_channel_centering and cfg.auto_gate_centering)
                else cfg.enable_channel_centering
            )
        pre_gates.append((r_act, c_act))
        p_m = float(params_list[i])
        m_conv = 4.0 if _direct_parent_has_conv1d(model, tgt) else 1.0
        m_size = max(1.0, min(3.0, (p_median / max(1.0, p_m)) ** 0.35))
        li = layer_indices[i]
        if li is not None and l_min is not None and l_max is not None and l_max > l_min:
            pos_mult = 1.6 if use_func_rel else 1.8
            m_pos = pos_mult if (li <= l_min + 1 or li == l_max) else 1.0
        else:
            m_pos = 1.0

        xc = w - w.mean()
        var = float(xc.pow(2).mean().item())
        if var > 1e-24:
            kurt = float(xc.pow(4).mean().item()) / (var * var)
        else:
            kurt = 3.0
        m_kurt = 1.0 + 0.15 * math.log1p(max(0.0, kurt - 3.0))
        m_pr = _compute_pr_multiplier(w) if cfg.alloc_use_pr else 1.0

        if use_func_rel:
            # R4-8: 100% scale-invariant equal-functional-perturbation objective:
            #   obj = sum_m w_m * (P_m ** alloc_param_exp) * D(b_m)
            # Marginal gain per bit scales as w_m / P_m^(1 - alpha) -> auto-boosts narrow GQA K/V & conv!
            w_m = m_conv * m_pos * m_kurt * m_pr
            sens.append(w_m)
            obj_weights.append(w_m * (p_m ** float(cfg.alloc_param_exp)))
        else:
            mean_sq = float(w.pow(2).mean().item())
            s_m = m_conv * m_size * m_pos * m_kurt * max(mean_sq, 1e-12)
            sens.append(s_m)
            obj_weights.append(s_m * p_m)
        meta_info.append((m_conv, m_size, m_pos, kurt))

    # Precompute exact byte costs per (target, hull_tier) including R3-6 gates (Guard #4)
    tier_bytes: List[List[int]] = [
        [
            _estimate_tensor_tier_bytes(
                tgt.shape, pt, cfg, ruiz_active=pre_gates[i][0], center_active=pre_gates[i][1]
            )
            for pt in hull
        ]
        for i, tgt in enumerate(targets)
    ]

    # Start every tensor at lowest hull tier (index 0)
    cur_idx = [0] * num_t
    used_bytes = sum(tier_bytes[i][0] for i in range(num_t))

    # Max-heap (negated slope) of marginal distortion reduction per extra byte
    heap: List[Tuple[float, int, int]] = []
    for i in range(num_t):
        if len(hull) > 1:
            d_dist = obj_weights[i] * (hull[0].distortion_ratio - hull[1].distortion_ratio)
            d_bytes = max(1, tier_bytes[i][1] - tier_bytes[i][0])
            heapq.heappush(heap, (-(d_dist / float(d_bytes)), i, 1))

    boundary_idx: Optional[int] = None
    while heap and used_bytes < target_total_bytes:
        neg_slope, i, next_t = heapq.heappop(heap)
        if cur_idx[i] + 1 != next_t:
            continue
        delta_b = tier_bytes[i][next_t] - tier_bytes[i][cur_idx[i]]
        if used_bytes + delta_b <= target_total_bytes:
            cur_idx[i] = next_t
            used_bytes += delta_b
            if next_t + 1 < len(hull):
                d_dist = obj_weights[i] * (
                    hull[next_t].distortion_ratio - hull[next_t + 1].distortion_ratio
                )
                d_bytes = max(1, tier_bytes[i][next_t + 1] - tier_bytes[i][next_t])
                heapq.heappush(heap, (-(d_dist / float(d_bytes)), i, next_t + 1))
        else:
            if boundary_idx is None:
                boundary_idx = i
            break

    # If no tensor straddled (e.g. exact match or budget above max), pick largest tensor as boundary reconciler
    if boundary_idx is None and num_t > 0:
        boundary_idx = max(range(num_t), key=lambda idx: params_list[idx])

    plans: List[LayerAllocationPlan] = []
    for i, tgt in enumerate(targets):
        m_conv, m_size, m_pos, kurt = meta_info[i]
        plans.append(
            LayerAllocationPlan(
                target_index=i,
                name=tgt.name,
                sensitivity=sens[i],
                m_conv=m_conv,
                m_size=m_size,
                m_pos=m_pos,
                kurtosis=kurt,
                tier=hull[cur_idx[i]],
                is_boundary=(i == boundary_idx),
            )
        )
    return plans


@torch.no_grad()
def compute_continuous_waterfill_bpw(
    model: nn.Module,
    targets: Sequence[Any],
    cfg: Frank2Config,
) -> List[float]:
    """Continuous `R4-8` exact water-filling rates `b_m*` for `VR-BW16` (zero row-splitting!).

    `b_m(b_0) = clamp(b_0 + 0.5 * log2(w_m / P_m^{1 - alloc_param_exp}), b_min, b_max)`
    solved via 48-step bisection on `b_0` so `sum(P_m * b_m) == target_bpw * sum(P_m)`.
    """
    if not targets:
        return []
    num_t = len(targets)
    params_list = [int(getattr(t.module, t.param_name).numel()) for t in targets]
    total_params = float(sum(params_list))
    target_bits_total = float(cfg.target_bpw) * total_params

    layer_indices = [_extract_layer_index(t.name) for t in targets]
    valid_idxs = [i for i in layer_indices if i is not None]
    l_min = min(valid_idxs) if valid_idxs else None
    l_max = max(valid_idxs) if valid_idxs else None

    offsets: List[float] = []
    alpha = float(cfg.alloc_param_exp)
    for i, tgt in enumerate(targets):
        w = getattr(tgt.module, tgt.param_name).data.to(torch.float32)
        p_m = float(params_list[i])
        m_conv = 4.0 if _direct_parent_has_conv1d(model, tgt) else 1.0
        li = layer_indices[i]
        if li is not None and l_min is not None and l_max is not None and l_max > l_min:
            m_pos = 1.6 if (li <= l_min + 1 or li == l_max) else 1.0
        else:
            m_pos = 1.0
        xc = w - w.mean()
        var = float(xc.pow(2).mean().item())
        kurt = float(xc.pow(4).mean().item()) / (var * var) if var > 1e-24 else 3.0
        m_kurt = 1.0 + 0.15 * math.log1p(max(0.0, kurt - 3.0))
        m_pr = _compute_pr_multiplier(w) if cfg.alloc_use_pr else 1.0
        w_m = m_conv * m_pos * m_kurt * m_pr
        # Exact Lagrangian shift: 0.5 * log2(w_m / P_m^(1 - alpha))
        offsets.append(0.5 * (math.log2(max(w_m, 1e-12)) - (1.0 - alpha) * math.log2(max(p_m, 1.0))))

    b_min = 2.0 if float(cfg.target_bpw) >= 2.8 else 1.5
    b_max = 5.0

    def _total_bits(b0: float) -> float:
        s = 0.0
        for i in range(num_t):
            bm = max(b_min, min(b_max, b0 + offsets[i]))
            s += float(params_list[i]) * bm
        return s

    lo = b_min - max(offsets) - 1.0
    hi = b_max - min(offsets) + 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _total_bits(mid) < target_bits_total:
            lo = mid
        else:
            hi = mid
    b0_star = 0.5 * (lo + hi)
    return [max(b_min, min(b_max, b0_star + offsets[i])) for i in range(num_t)]

