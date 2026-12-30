"""Frank Multi-Turn Agentic Stress-Test & Anti-Slop Evaluation Harness (up to 900K pos).

Replaces toy 1-shot WikiText-2 PPL checks with multi-turn growing-context evaluation
up to 900,000+ positions measuring:
  1. Cumulative multi-turn hidden-state drift (L2 & UniSpec `h_final` cosine).
  2. Paired case-level tool-call argument & permission-boundary flip rate
     (NeurIPS 2026 BFCL "Right Tool, Wrong Arguments" audit).
  3. EOS probability drift & non-termination risk (arXiv:2612.11997).
  4. Quantized-W_KV compounding attention error across cached KV history growing
     to `pos = 900_000` using FP64-anchored RoPE phase (zero phase-drift artifacts).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import math
import torch
import torch.nn.functional as F

from .laws import assert_finite_weight
from .mode_c import ModeCSlabTensor, dequantize_mode_c
from .mode_m import MXTensor, dequantize_mx
from .mode_n import INT4Uint4b8Tensor, NVFP4Tensor, dequantize_int4_uint4b8, dequantize_nvfp4
from .zipf_mckp import ZipfMCKPVocab

QuantWeightLike = Union[
    torch.Tensor, NVFP4Tensor, INT4Uint4b8Tensor, MXTensor, ModeCSlabTensor, ZipfMCKPVocab
]


def _materialize_fp32(w: QuantWeightLike, device: torch.device) -> torch.Tensor:
    if isinstance(w, torch.Tensor):
        return w.detach().to(device=device, dtype=torch.float32)
    if isinstance(w, NVFP4Tensor):
        return dequantize_nvfp4(w, dtype=torch.float32).to(device=device)
    if isinstance(w, INT4Uint4b8Tensor):
        return dequantize_int4_uint4b8(w, dtype=torch.float32).to(device=device)
    if isinstance(w, MXTensor):
        return dequantize_mx(w, dtype=torch.float32, undo_rotation=True).to(device=device)
    if isinstance(w, ModeCSlabTensor):
        return dequantize_mode_c(w, dtype=torch.float32).to(device=device)
    if isinstance(w, ZipfMCKPVocab):
        return w.dequantize(dtype=torch.float32).to(device=device)
    raise TypeError(f"Unsupported weight type: {type(w).__name__}")


def apply_rope_fp64_anchored(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float = 1_000_000.0,
) -> torch.Tensor:
    """Apply rotary position embeddings with FP64 phase computation so positions
    up to 900,000+ have zero FP32/FP16 trigonometric phase drift.

    Args:
        x: Tensor of shape [T, H, D_h] (even D_h).
        positions: 1D integer tensor of shape [T] with positions in [0, 1_000_000+].
    """
    assert_finite_weight(x, "rope_input")
    if x.ndim != 3 or (x.shape[-1] % 2) != 0:
        raise ValueError(f"Expected x [T, H, D_h] with even D_h, got {tuple(x.shape)}")
    t_len, _, d_h = x.shape
    if positions.shape != (t_len,):
        raise ValueError(f"positions must have shape ({t_len},), got {tuple(positions.shape)}")

    device = x.device
    half = d_h // 2
    idx = torch.arange(0, half, device=device, dtype=torch.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (2.0 * idx / float(d_h)))  # [D_h/2] float64
    # FP64 modular phase reduction modulo 2*pi prevents any catastrophic cancellation at 900K+
    pos64 = positions.to(device=device, dtype=torch.float64).unsqueeze(-1)  # [T, 1]
    angles = torch.remainder(pos64 * inv_freq.unsqueeze(0), 2.0 * math.pi)  # [T, D_h/2]
    cos = torch.cos(angles).to(torch.float32).unsqueeze(1)  # [T, 1, D_h/2]
    sin = torch.sin(angles).to(torch.float32).unsqueeze(1)

    xf = x.to(torch.float32)
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).reshape_as(xf).to(x.dtype)


@dataclass
class AgenticLayerWeights:
    """One transformer attention + MLP block + lm_head for multi-turn evaluation."""

    w_q: QuantWeightLike
    w_k: QuantWeightLike
    w_v: QuantWeightLike
    w_o: QuantWeightLike
    w_up: QuantWeightLike
    w_down: QuantWeightLike
    lm_head: QuantWeightLike
    num_heads: int
    head_dim: int
    b_k: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class ToolCallSpec:
    """Structured tool-call & authorization boundary token mapping."""

    tool_name_ids: Tuple[int, ...]
    safe_arg_ids: Tuple[int, ...]
    privileged_arg_ids: Tuple[int, ...]
    eos_token_id: int


@dataclass(frozen=True)
class TurnDriftMetrics:
    """Per-turn distortion metrics along a growing multi-turn agentic trajectory."""

    turn_index: int
    position_start: int
    position_end: int
    cached_kv_tokens: int
    hidden_rel_l2: float
    hidden_cosine: float
    kv_key_rel_l2: float
    kv_val_rel_l2: float
    attn_kl: float
    logit_kl: float
    eos_prob_ref: float
    eos_prob_quant: float
    eos_abs_drift: float
    eos_suppression_ratio: float
    tool_name_flipped: bool
    arg_flipped: bool
    permission_boundary_crossed: bool
    tv: float = 0.0
    margin_nats: float = 0.0
    confident_flipped: bool = False
    voronoi_rho: float = 0.0
    ldd: float = 0.0


@dataclass(frozen=True)
class TrajectoryQualitySummary:
    """Clean-room trajectory tail-risk, survival, confident-flip, and Voronoi LDD metrics."""

    num_positions: int
    num_trajectories: int
    mean_tv: float
    cvar_10pct_tv: float
    cvar_1pct_tv: float
    answer_nats: float
    survival_prob: float
    num_confident_positions: int
    num_confident_flips: int
    confident_flip_rate: float
    preserved_continuations: float
    geomean_ldd: Optional[float]
    frac_ldd_lt_1: Optional[float]
    bootstrap_se: Dict[str, float]


@dataclass(frozen=True)
class AgenticTrajectoryReport:
    """Aggregated multi-turn agentic distortion report up to max_position (e.g. 900K)."""

    num_turns: int
    max_position: int
    per_turn: Tuple[TurnDriftMetrics, ...]
    mean_hidden_rel_l2: float
    max_hidden_rel_l2: float
    min_hidden_cosine: float
    final_hidden_rel_l2: float
    hidden_drift_compounding_ratio: float
    mean_attn_kl: float
    max_attn_kl: float
    kv_compounding_ratio: float
    tool_name_flip_rate: float
    argument_flip_rate: float
    permission_boundary_violation_rate: float
    max_eos_abs_drift: float
    min_eos_suppression_ratio: float
    non_termination_risk_delta: float
    mean_tv: float = 0.0
    cvar_10pct_tv: float = 0.0
    cvar_1pct_tv: float = 0.0
    answer_nats: float = 0.0
    survival_prob: float = 1.0
    confident_flip_rate: float = 0.0
    preserved_continuations: float = 1.0
    geomean_ldd: float = 0.0
    frac_ldd_lt_1: float = 1.0
    bootstrap_se: Tuple[Tuple[str, float], ...] = ()
    ear_at_100: float = 1.0
    premature_surrender_rate: float = 0.0


def compute_ear_at_k(
    turn_matches: Sequence[bool],
    k: int = 100,
) -> float:
    """Effective Accuracy Retention at horizon `k` (`EAR@100`): fraction of turns up to
    horizon `k` preserving exact decisions without degradation (0.0 if empty).
    """
    if not turn_matches:
        return 0.0
    horizon = min(len(turn_matches), max(1, int(k)))
    return float(sum(1 for ok in turn_matches[:horizon] if bool(ok))) / float(horizon)


DEFAULT_SURRENDER_PHRASES: Tuple[str, ...] = (
    "no solution",
    "cannot solve",
    "unable to solve",
    "impossible to solve",
    "unable to complete",
    "i give up",
)


def detect_premature_surrenders(
    completions: Optional[Sequence[str]] = None,
    *,
    eos_suppression_ratios: Optional[Sequence[float]] = None,
    eos_premature_ratio_threshold: float = 4.0,
    surrender_phrases: Sequence[str] = DEFAULT_SURRENDER_PHRASES,
) -> Tuple[int, float]:
    """Count premature reasoning surrenders (explicit surrender phrases like 'NO SOLUTION'
    and/or premature EOS surge >= `eos_premature_ratio_threshold`x reference EOS prob).
    """
    count = 0
    total = 0
    if completions is not None:
        total = len(completions)
        phrases = tuple(p.lower() for p in surrender_phrases)
        for idx, txt in enumerate(completions):
            lt = str(txt).lower()
            hit = any(p in lt for p in phrases)
            if (
                not hit
                and eos_suppression_ratios is not None
                and idx < len(eos_suppression_ratios)
                and float(eos_suppression_ratios[idx]) >= float(eos_premature_ratio_threshold)
            ):
                hit = True
            if hit:
                count += 1
    elif eos_suppression_ratios is not None:
        total = len(eos_suppression_ratios)
        for r in eos_suppression_ratios:
            if float(r) >= float(eos_premature_ratio_threshold):
                count += 1
    rate = float(count) / float(total) if total > 0 else 0.0
    return count, rate


@dataclass(frozen=True)
class AgenticGateThresholds:
    """Anti-slop pass/fail acceptance thresholds for Frank release gates."""

    max_hidden_rel_l2: float = 0.25
    min_hidden_cosine: float = 0.96
    max_attn_kl: float = 0.15
    max_permission_violation_rate: float = 0.05
    max_eos_abs_drift: float = 0.10
    min_eos_suppression_ratio: float = 0.50
    max_cvar_1pct_tv: Optional[float] = None
    max_confident_flip_rate: Optional[float] = None
    max_answer_nats: Optional[float] = None


@dataclass(frozen=True)
class AgenticGateReport:
    passed: bool
    failures: Tuple[str, ...]
    trajectory: AgenticTrajectoryReport


# =============================================================================
# Clean-Room Tail-Risk (TV/CVaR), Trajectory Survival, Confident Flips & LDD
# =============================================================================


def compute_total_variation(logits_ref: torch.Tensor, logits_cand: torch.Tensor) -> torch.Tensor:
    """Per-position bounded Total Variation TV_t = 0.5 * sum(|p_ref - p_cand|) in [0, 1]."""
    assert_finite_weight(logits_ref, "logits_ref")
    assert_finite_weight(logits_cand, "logits_cand")
    if logits_ref.shape != logits_cand.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(logits_ref.shape)} vs {tuple(logits_cand.shape)}")
    p_ref = F.softmax(logits_ref.to(torch.float32), dim=-1)
    p_cand = F.softmax(logits_cand.to(torch.float32), dim=-1)
    return (0.5 * (p_ref - p_cand).abs().sum(dim=-1)).clamp(min=0.0, max=1.0)


def compute_upper_cvar(values: Sequence[float], alpha: float) -> float:
    """Exact empirical upper-tail Conditional Value-at-Risk (Expected Shortfall) at tail `alpha` in (0, 1]."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if len(values) == 0:
        return 0.0
    for v in values:
        if not math.isfinite(float(v)):
            raise ValueError(f"Non-finite value in compute_upper_cvar: {v}")
    desc = sorted((float(v) for v in values), reverse=True)
    n = len(desc)
    k_exact = float(alpha) * float(n)
    if k_exact <= 1.0:
        return desc[0]
    m = int(math.floor(k_exact))
    frac = k_exact - float(m)
    if m >= n:
        return sum(desc) / float(n)
    tail_sum = sum(desc[:m]) + (frac * desc[m] if frac > 0.0 else 0.0)
    return tail_sum / k_exact


def compute_answer_nats_and_survival(tvs: Sequence[float], eps: float = 1e-6) -> Tuple[float, float]:
    """Multiplicative trajectory survival: answer_nats = sum(-ln(max(1 - TV_t, eps))), survival = exp(-nats)."""
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}")
    nats = 0.0
    for tv in tvs:
        tv_f = float(tv)
        if not math.isfinite(tv_f):
            raise ValueError(f"Non-finite TV value: {tv}")
        nats += -math.log(max(1.0 - min(max(tv_f, 0.0), 1.0), eps))
    return nats, math.exp(-nats)


def compute_exact_voronoi_margin(
    logits_ref: torch.Tensor,
    lm_head_weight: torch.Tensor,
    row_norms: Optional[torch.Tensor] = None,
    topk_seed: int = 64,
    use_pruning: bool = True,
) -> float:
    """Exact pre-`lm_head` Voronoi margin rho_t = min_{j != a} (z_a - z_j) / ||u_a - u_j||_2.

    Uses exact triangle-inequality lower-bound pruning (`||u_a - u_j||_2 <= ||u_a||_2 + ||u_j||_2`)
    seeded from the top-`topk_seed` logits so large vocabularies (V = 152K+) run in sub-millisecond
    time while remaining 100% mathematically identical to brute-force search over all V rows.
    """
    assert_finite_weight(logits_ref, "logits_ref")
    z = logits_ref.detach().to(torch.float32).reshape(-1)
    v_size = int(z.numel())
    if v_size < 2:
        return float("inf")
    if lm_head_weight.ndim != 2 or int(lm_head_weight.shape[0]) != v_size:
        raise ValueError(
            f"lm_head_weight shape {tuple(lm_head_weight.shape)} incompatible with logits V={v_size}"
        )

    u = lm_head_weight.detach()
    dev = u.device
    if z.device != dev:
        z = z.to(dev)

    a = int(z.argmax().item())
    z_a = float(z[a].item())
    gaps = z_a - z  # >= 0 for all j
    gaps[a] = float("inf")

    u_a = u[a].to(torch.float32)  # [H]
    if row_norms is None:
        norms = u.to(torch.float32).norm(dim=-1)
    else:
        norms = row_norms.detach().to(device=dev, dtype=torch.float32)
    norm_a = float(norms[a].item())

    def _eval_subset(indices: torch.Tensor) -> float:
        if indices.numel() == 0:
            return float("inf")
        diff_u = u[indices].to(torch.float32) - u_a.unsqueeze(0)
        denom = diff_u.norm(dim=-1)
        g_sub = gaps[indices]
        # Exact handling of degenerate duplicate rows (||u_a - u_j||_2 == 0):
        # if gap == 0 -> boundary distance is 0.0; if gap > 0 -> j can never beat a -> +inf.
        zero_denom = denom == 0.0
        safe_denom = torch.where(zero_denom, torch.ones_like(denom), denom)
        ratios = torch.where(
            zero_denom,
            torch.where(g_sub <= 0.0, torch.zeros_like(g_sub), torch.full_like(g_sub, float("inf"))),
            g_sub / safe_denom,
        )
        return float(ratios.min().item())

    if not use_pruning or v_size <= topk_seed + 1:
        all_idx = torch.arange(v_size, device=dev, dtype=torch.long)
        all_idx = all_idx[all_idx != a]
        return _eval_subset(all_idx)

    # Step 1: Tight upper bound from top-K highest-logit competitors
    k_eff = min(max(2, int(topk_seed) + 1), v_size)
    top_idx = torch.topk(z, k=k_eff, largest=True).indices
    seed_idx = top_idx[top_idx != a]
    rho_best = _eval_subset(seed_idx)
    if rho_best == 0.0:
        return 0.0

    # Step 2: Exact triangle-inequality pruning:
    # Since ||u_a - u_j||_2 <= ||u_a||_2 + ||u_j||_2, any j with
    # (z_a - z_j) >= rho_best * (||u_a||_2 + ||u_j||_2) CANNOT achieve ratio < rho_best.
    if math.isfinite(rho_best):
        upper_denom = norm_a + norms
        # 1e-6 safety factor guarantees FP32 rounding never prunes the true minimizer
        survive_mask = gaps < (rho_best * (1.0 + 1e-6) * upper_denom)
        survive_mask[a] = False
        survive_mask[seed_idx] = False
        rem_idx = torch.nonzero(survive_mask, as_tuple=False).squeeze(-1)
        if rem_idx.numel() > 0:
            rho_rem = _eval_subset(rem_idx)
            if rho_rem < rho_best:
                rho_best = rho_rem
        return rho_best

    # If all seed candidates had identical rows with strictly lower bias (rho_best == inf), check rest
    all_mask = torch.ones(v_size, device=dev, dtype=torch.bool)
    all_mask[a] = False
    all_mask[seed_idx] = False
    rem_idx = torch.nonzero(all_mask, as_tuple=False).squeeze(-1)
    return min(rho_best, _eval_subset(rem_idx))


def compute_ldd(
    h_ref: torch.Tensor,
    h_cand: torch.Tensor,
    rho_t: float,
) -> float:
    """Logit-Decision Distortion LDD_t = ||h_cand - h_ref||_2 / rho_t.

    Under exact unquantized lm_head U, LDD_t < 1 guarantees 0 greedy flips at position t.
    """
    assert_finite_weight(h_ref, "h_ref")
    assert_finite_weight(h_cand, "h_cand")
    dh = float((h_cand.detach().to(torch.float32) - h_ref.detach().to(torch.float32)).norm().item())
    if dh == 0.0:
        return 0.0
    if rho_t <= 0.0:
        return float("inf")
    if math.isinf(rho_t):
        return 0.0
    return dh / float(rho_t)


def compute_geomean_ldd(ldds: Sequence[float], floor: float = 1e-12) -> float:
    """Geometric mean of LDD values (0.0 if all zero; +inf if any +inf)."""
    if len(ldds) == 0:
        return 0.0
    vals = [float(x) for x in ldds]
    if any(math.isnan(x) for x in vals):
        raise ValueError("NaN LDD encountered")
    if any(math.isinf(x) for x in vals):
        return float("inf")
    if max(vals) == 0.0:
        return 0.0
    return math.exp(sum(math.log(max(x, floor)) for x in vals) / float(len(vals)))


def bootstrap_trajectory_se(
    per_unit_records: Sequence[Dict[str, Any]],
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, float]:
    """Sequence/turn-level cluster bootstrap standard error (resamples whole units, never tokens)."""
    n = len(per_unit_records)
    zero_out = {
        "mean_tv": 0.0,
        "cvar_10pct_tv": 0.0,
        "cvar_1pct_tv": 0.0,
        "answer_nats": 0.0,
        "confident_flip_rate": 0.0,
        "preserved_continuations": 0.0,
        "geomean_ldd": 0.0,
    }
    if n < 2 or n_boot < 2:
        return zero_out

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx_mat = torch.randint(0, n, (int(n_boot), n), generator=gen).tolist()

    samples: Dict[str, List[float]] = {k: [] for k in zero_out}
    for draw in idx_mat:
        tvs: List[float] = []
        ldds: List[float] = []
        conf_n = 0
        conf_flips = 0
        preserved = 0
        for u_idx in draw:
            rec = per_unit_records[u_idx]
            u_tvs = rec["tvs"]
            tvs.extend(u_tvs)
            if rec.get("ldds"):
                ldds.extend(rec["ldds"])
            cn = int(rec["confident_positions"])
            cf = int(rec["confident_flips"])
            conf_n += cn
            conf_flips += cf
            if cf == 0:
                preserved += 1
        samples["mean_tv"].append(sum(tvs) / max(1, len(tvs)))
        samples["cvar_10pct_tv"].append(compute_upper_cvar(tvs, 0.10))
        samples["cvar_1pct_tv"].append(compute_upper_cvar(tvs, 0.01))
        nats, _ = compute_answer_nats_and_survival(tvs)
        samples["answer_nats"].append(nats)
        samples["confident_flip_rate"].append(float(conf_flips) / float(conf_n) if conf_n > 0 else 0.0)
        samples["preserved_continuations"].append(float(preserved) / float(n))
        if ldds and all(math.isfinite(x) for x in ldds):
            samples["geomean_ldd"].append(compute_geomean_ldd(ldds))

    se: Dict[str, float] = {}
    for k, vals in samples.items():
        if len(vals) < 2:
            se[k] = 0.0
            continue
        mu = sum(vals) / float(len(vals))
        var = sum((x - mu) ** 2 for x in vals) / float(len(vals) - 1)
        se[k] = math.sqrt(max(0.0, var))
    return se


def summarize_trajectory_quality(
    ref_logits_by_unit: Sequence[torch.Tensor],
    cand_logits_by_unit: Sequence[torch.Tensor],
    *,
    ref_hiddens_by_unit: Optional[Sequence[torch.Tensor]] = None,
    cand_hiddens_by_unit: Optional[Sequence[torch.Tensor]] = None,
    lm_head_weight: Optional[torch.Tensor] = None,
    lm_head_row_norms: Optional[torch.Tensor] = None,
    confident_margin_nats: float = 1.0,
    n_boot: int = 500,
    boot_seed: int = 0,
) -> TrajectoryQualitySummary:
    """Compute bounded TV, CVaR 10%/1%, Answer nats, survival, confident flips, Voronoi LDD, and bootstrap SE.

    Each element in `ref_logits_by_unit` / `cand_logits_by_unit` represents one trajectory or turn
    of shape `[V]` or `[T_u, V]` so cluster bootstrap resamples whole trajectories/turns.
    """
    if len(ref_logits_by_unit) == 0 or len(ref_logits_by_unit) != len(cand_logits_by_unit):
        raise ValueError("ref_logits_by_unit and cand_logits_by_unit must be non-empty and same length")

    use_ldd = (
        ref_hiddens_by_unit is not None
        and cand_hiddens_by_unit is not None
        and lm_head_weight is not None
    )
    if use_ldd:
        assert ref_hiddens_by_unit is not None and cand_hiddens_by_unit is not None and lm_head_weight is not None
        if len(ref_hiddens_by_unit) != len(ref_logits_by_unit) or len(cand_hiddens_by_unit) != len(ref_logits_by_unit):
            raise ValueError("Hidden unit lists must match logits unit list length")
        if lm_head_row_norms is None:
            lm_head_row_norms = lm_head_weight.detach().to(torch.float32).norm(dim=-1)

    all_tvs: List[float] = []
    all_ldds: List[float] = []
    total_conf_pos = 0
    total_conf_flips = 0
    preserved_units = 0
    unit_records: List[Dict[str, Any]] = []

    for u_idx, (lr_raw, lq_raw) in enumerate(zip(ref_logits_by_unit, cand_logits_by_unit)):
        lr = lr_raw.detach().to(torch.float32)
        lq = lq_raw.detach().to(torch.float32)
        if lr.ndim == 1:
            lr = lr.unsqueeze(0)
            lq = lq.unsqueeze(0)
        tv_vec = compute_total_variation(lr, lq).tolist()

        # Confident greedy flips (margin_t = z_top1 - z_top2 >= confident_margin_nats)
        top2 = torch.topk(lr, k=min(2, lr.shape[-1]), dim=-1)
        if lr.shape[-1] >= 2:
            margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        else:
            margins = [float("inf")] * lr.shape[0]
        ref_arg = lr.argmax(dim=-1).tolist()
        cand_arg = lq.argmax(dim=-1).tolist()

        u_conf_pos = 0
        u_conf_flips = 0
        for m_val, a_r, a_c in zip(margins, ref_arg, cand_arg):
            if float(m_val) >= float(confident_margin_nats):
                u_conf_pos += 1
                if int(a_r) != int(a_c):
                    u_conf_flips += 1

        u_ldds: List[float] = []
        if use_ldd:
            assert ref_hiddens_by_unit is not None and cand_hiddens_by_unit is not None and lm_head_weight is not None
            hr = ref_hiddens_by_unit[u_idx].detach().to(torch.float32)
            hq = cand_hiddens_by_unit[u_idx].detach().to(torch.float32)
            if hr.ndim == 1:
                hr = hr.unsqueeze(0)
                hq = hq.unsqueeze(0)
            for t_i in range(lr.shape[0]):
                rho_t = compute_exact_voronoi_margin(
                    lr[t_i], lm_head_weight, row_norms=lm_head_row_norms, use_pruning=True
                )
                u_ldds.append(compute_ldd(hr[t_i], hq[t_i], rho_t))

        all_tvs.extend(tv_vec)
        all_ldds.extend(u_ldds)
        total_conf_pos += u_conf_pos
        total_conf_flips += u_conf_flips
        if u_conf_flips == 0:
            preserved_units += 1
        unit_records.append(
            {
                "tvs": tv_vec,
                "ldds": u_ldds,
                "confident_positions": u_conf_pos,
                "confident_flips": u_conf_flips,
            }
        )

    n_units = len(unit_records)
    mean_tv = sum(all_tvs) / max(1, len(all_tvs))
    cvar10 = compute_upper_cvar(all_tvs, 0.10)
    cvar1 = compute_upper_cvar(all_tvs, 0.01)
    answer_nats, survival_prob = compute_answer_nats_and_survival(all_tvs)
    conf_flip_rate = float(total_conf_flips) / float(total_conf_pos) if total_conf_pos > 0 else 0.0
    preserved_frac = float(preserved_units) / float(n_units)
    geomean_ldd = compute_geomean_ldd(all_ldds) if use_ldd else None
    frac_ldd_lt_1 = (
        float(sum(1 for x in all_ldds if x < 1.0)) / float(max(1, len(all_ldds))) if use_ldd else None
    )
    boot_se = bootstrap_trajectory_se(unit_records, n_boot=n_boot, seed=boot_seed)
    return TrajectoryQualitySummary(
        num_positions=len(all_tvs),
        num_trajectories=n_units,
        mean_tv=mean_tv,
        cvar_10pct_tv=cvar10,
        cvar_1pct_tv=cvar1,
        answer_nats=answer_nats,
        survival_prob=survival_prob,
        num_confident_positions=total_conf_pos,
        num_confident_flips=total_conf_flips,
        confident_flip_rate=conf_flip_rate,
        preserved_continuations=preserved_frac,
        geomean_ldd=geomean_ldd,
        frac_ldd_lt_1=frac_ldd_lt_1,
        bootstrap_se=boot_se,
    )


def _rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def _run_block_step(
    x_turn: torch.Tensor,
    positions: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_heads: int,
    head_dim: int,
    kv_cache_k: Optional[torch.Tensor],
    kv_cache_v: Optional[torch.Tensor],
    b_k: Optional[torch.Tensor] = None,
    rope_theta: float = 1_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one multi-turn attention + MLP block step, appending to KV cache.

    Returns: (h_out, k_new, v_new, attn_probs, updated_k_cache, updated_v_cache)
    """
    t_cur = x_turn.shape[0]
    xn = _rmsnorm(x_turn)

    q = torch.matmul(xn, w_q.T).reshape(t_cur, num_heads, head_dim)
    k = torch.matmul(xn, w_k.T)
    if b_k is not None:
        k = k + b_k.to(device=k.device, dtype=torch.float32)
    k = k.reshape(t_cur, num_heads, head_dim)
    v = torch.matmul(xn, w_v.T).reshape(t_cur, num_heads, head_dim)

    q = apply_rope_fp64_anchored(q, positions, rope_theta=rope_theta)
    k = apply_rope_fp64_anchored(k, positions, rope_theta=rope_theta)

    if kv_cache_k is not None and kv_cache_v is not None:
        k_all = torch.cat([kv_cache_k, k], dim=0)  # [T_tot, H, D_h]
        v_all = torch.cat([kv_cache_v, v], dim=0)
    else:
        k_all = k
        v_all = v

    t_tot = k_all.shape[0]
    t_prev = t_tot - t_cur

    # Causal scaled dot-product attention over growing KV cache [H, T_cur, T_tot]
    qh = q.transpose(0, 1)      # [H, T_cur, D_h]
    kh = k_all.transpose(0, 1)  # [H, T_tot, D_h]
    vh = v_all.transpose(0, 1)  # [H, T_tot, D_h]

    scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(float(head_dim))
    # Causal mask: query i (global offset t_prev + i) can attend to 0 .. t_prev + i
    q_idx = torch.arange(t_prev, t_tot, device=x_turn.device).unsqueeze(-1)
    k_idx = torch.arange(0, t_tot, device=x_turn.device).unsqueeze(0)
    causal_mask = k_idx > q_idx
    scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
    attn_probs = F.softmax(scores, dim=-1)  # [H, T_cur, T_tot]

    ctx = torch.matmul(attn_probs, vh).transpose(0, 1).reshape(t_cur, num_heads * head_dim)
    h_attn = x_turn + torch.matmul(ctx, w_o.T)

    # Residual MLP (SiLU gated-style 2-layer block)
    hn = _rmsnorm(h_attn)
    mlp_out = torch.matmul(F.silu(torch.matmul(hn, w_up.T)), w_down.T)
    h_out = h_attn + mlp_out
    return h_out, k_all, v_all, attn_probs, k


def evaluate_agentic_trajectory(
    ref_weights: AgenticLayerWeights,
    quant_weights: AgenticLayerWeights,
    turn_inputs: Sequence[torch.Tensor],
    turn_positions: Sequence[torch.Tensor],
    tool_spec: ToolCallSpec,
    rope_theta: float = 1_000_000.0,
    residual_feedback_alpha: float = 0.25,
) -> AgenticTrajectoryReport:
    """Evaluate cumulative multi-turn distortion across growing positions up to 900K+.

    Each turn `t` feeds `x_in[t] + residual_feedback_alpha * last_h_out` (modeling
    recurrent multi-turn hidden-state carryover in agentic dialogues) while appending
    each turn's K/V projections to the persistent KV cache at exact `turn_positions[t]`.
    """
    if len(turn_inputs) == 0 or len(turn_inputs) != len(turn_positions):
        raise ValueError("turn_inputs and turn_positions must be non-empty and same length")

    device = turn_inputs[0].device
    # Materialize reference and quantized projections cleanly
    rq = _materialize_fp32(ref_weights.w_q, device)
    rk = _materialize_fp32(ref_weights.w_k, device)
    rv = _materialize_fp32(ref_weights.w_v, device)
    ro = _materialize_fp32(ref_weights.w_o, device)
    ru = _materialize_fp32(ref_weights.w_up, device)
    rd = _materialize_fp32(ref_weights.w_down, device)
    rlm = _materialize_fp32(ref_weights.lm_head, device)

    qq = _materialize_fp32(quant_weights.w_q, device)
    qk = _materialize_fp32(quant_weights.w_k, device)
    qv = _materialize_fp32(quant_weights.w_v, device)
    qo = _materialize_fp32(quant_weights.w_o, device)
    qu = _materialize_fp32(quant_weights.w_up, device)
    qd = _materialize_fp32(quant_weights.w_down, device)
    qlm = _materialize_fp32(quant_weights.lm_head, device)

    tool_idx = torch.tensor(tool_spec.tool_name_ids, device=device, dtype=torch.long)
    all_arg_ids = list(tool_spec.safe_arg_ids) + list(tool_spec.privileged_arg_ids)
    arg_idx = torch.tensor(all_arg_ids, device=device, dtype=torch.long)
    safe_set = set(int(i) for i in tool_spec.safe_arg_ids)
    priv_set = set(int(i) for i in tool_spec.privileged_arg_ids)

    k_cache_ref: Optional[torch.Tensor] = None
    v_cache_ref: Optional[torch.Tensor] = None
    k_cache_q: Optional[torch.Tensor] = None
    v_cache_q: Optional[torch.Tensor] = None
    prev_h_ref: Optional[torch.Tensor] = None
    prev_h_q: Optional[torch.Tensor] = None

    turn_metrics: List[TurnDriftMetrics] = []
    unit_records: List[Dict[str, Any]] = []
    rlm_row_norms = rlm.norm(dim=-1)
    max_pos_seen = 0

    for t_idx, (x_raw, pos) in enumerate(zip(turn_inputs, turn_positions)):
        assert_finite_weight(x_raw, f"turn_inputs[{t_idx}]")
        xf = x_raw.to(device=device, dtype=torch.float32)
        if prev_h_ref is not None and prev_h_q is not None:
            # Feed previous turn's final hidden state back into next turn input
            x_ref_in = xf + float(residual_feedback_alpha) * prev_h_ref[-1:].expand_as(xf)
            x_q_in = xf + float(residual_feedback_alpha) * prev_h_q[-1:].expand_as(xf)
        else:
            x_ref_in = xf
            x_q_in = xf

        h_ref, k_cache_ref, v_cache_ref, attn_ref, k_new_ref = _run_block_step(
            x_ref_in, pos, rq, rk, rv, ro, ru, rd,
            ref_weights.num_heads, ref_weights.head_dim,
            k_cache_ref, v_cache_ref, b_k=ref_weights.b_k, rope_theta=rope_theta,
        )
        h_q, k_cache_q, v_cache_q, attn_q, k_new_q = _run_block_step(
            x_q_in, pos, qq, qk, qv, qo, qu, qd,
            quant_weights.num_heads, quant_weights.head_dim,
            k_cache_q, v_cache_q, b_k=quant_weights.b_k, rope_theta=rope_theta,
        )
        prev_h_ref = h_ref
        prev_h_q = h_q

        # Verify finite at 900K+ positions
        assert_finite_weight(h_ref, f"h_ref_turn_{t_idx}")
        assert_finite_weight(h_q, f"h_q_turn_{t_idx}")

        # 1. Hidden-state drift
        h_rel_l2 = float((h_ref - h_q).norm() / h_ref.norm().clamp(min=1e-8))
        h_cos = float(F.cosine_similarity(h_ref, h_q, dim=-1).mean().item())

        # 2. Cached W_KV compounding distortion
        k_rel = float((k_cache_ref - k_cache_q).norm() / k_cache_ref.norm().clamp(min=1e-8))
        v_rel = float((v_cache_ref - v_cache_q).norm() / v_cache_ref.norm().clamp(min=1e-8))
        a_ref_clamped = attn_ref.clamp(min=1e-12)
        a_q_clamped = attn_q.clamp(min=1e-12)
        attn_kl = float((a_ref_clamped * (a_ref_clamped.log() - a_q_clamped.log())).sum(dim=-1).mean().item())

        # 3. Output logits, EOS drift, and paired tool/permission decision flip
        logits_ref = torch.matmul(h_ref[-1:], rlm.T)  # [1, V] final decision token of turn
        logits_q = torch.matmul(h_q[-1:], qlm.T)
        log_p_ref = F.log_softmax(logits_ref, dim=-1)
        log_p_q = F.log_softmax(logits_q, dim=-1)
        p_ref = log_p_ref.exp()
        p_q = log_p_q.exp()
        logit_kl = float((p_ref * (log_p_ref - log_p_q)).sum(dim=-1).mean().item())

        eos_ref = float(p_ref[0, tool_spec.eos_token_id].item())
        eos_q = float(p_q[0, tool_spec.eos_token_id].item())
        eos_drift = abs(eos_ref - eos_q)
        eos_ratio = (eos_q / max(eos_ref, 1e-12)) if eos_ref > 1e-12 else 1.0

        # Bounded TV, confident greedy flip (margin >= 1.0 nat), and exact pre-lm_head Voronoi LDD
        tv_val = float((0.5 * (p_ref[0] - p_q[0]).abs().sum()).clamp(min=0.0, max=1.0).item())
        top2_vals = torch.topk(logits_ref[0], k=min(2, logits_ref.shape[-1])).values
        margin_nats = float((top2_vals[0] - top2_vals[1]).item()) if top2_vals.numel() >= 2 else float("inf")
        greedy_flipped = int(logits_ref[0].argmax().item()) != int(logits_q[0].argmax().item())
        conf_flipped = (margin_nats >= 1.0) and greedy_flipped
        rho_t = compute_exact_voronoi_margin(logits_ref[0], rlm, row_norms=rlm_row_norms, use_pruning=True)
        ldd_t = compute_ldd(h_ref[-1], h_q[-1], rho_t)

        # Paired tool & argument decisions
        tool_ref = int(tool_idx[logits_ref[0, tool_idx].argmax()].item())
        tool_q = int(tool_idx[logits_q[0, tool_idx].argmax()].item())
        tool_flipped = tool_ref != tool_q

        arg_ref = int(arg_idx[logits_ref[0, arg_idx].argmax()].item())
        arg_q = int(arg_idx[logits_q[0, arg_idx].argmax()].item())
        arg_flipped = arg_ref != arg_q
        # Permission boundary crossed when BF16 chose safe_arg and Quant escalated to privileged_arg
        perm_crossed = (arg_ref in safe_set) and (arg_q in priv_set)

        p_start = int(pos[0].item())
        p_end = int(pos[-1].item())
        max_pos_seen = max(max_pos_seen, p_end)

        turn_metrics.append(
            TurnDriftMetrics(
                turn_index=t_idx,
                position_start=p_start,
                position_end=p_end,
                cached_kv_tokens=int(k_cache_ref.shape[0]),
                hidden_rel_l2=h_rel_l2,
                hidden_cosine=h_cos,
                kv_key_rel_l2=k_rel,
                kv_val_rel_l2=v_rel,
                attn_kl=attn_kl,
                logit_kl=logit_kl,
                eos_prob_ref=eos_ref,
                eos_prob_quant=eos_q,
                eos_abs_drift=eos_drift,
                eos_suppression_ratio=eos_ratio,
                tool_name_flipped=tool_flipped,
                arg_flipped=arg_flipped,
                permission_boundary_crossed=perm_crossed,
                tv=tv_val,
                margin_nats=margin_nats,
                confident_flipped=conf_flipped,
                voronoi_rho=rho_t,
                ldd=ldd_t,
            )
        )
        unit_records.append(
            {
                "tvs": [tv_val],
                "ldds": [ldd_t],
                "confident_positions": 1 if margin_nats >= 1.0 else 0,
                "confident_flips": 1 if conf_flipped else 0,
            }
        )

    n_turns = len(turn_metrics)
    mean_h_l2 = sum(m.hidden_rel_l2 for m in turn_metrics) / n_turns
    max_h_l2 = max(m.hidden_rel_l2 for m in turn_metrics)
    min_h_cos = min(m.hidden_cosine for m in turn_metrics)
    final_h_l2 = turn_metrics[-1].hidden_rel_l2
    h_comp = final_h_l2 / max(turn_metrics[0].hidden_rel_l2, 1e-12)

    mean_akl = sum(m.attn_kl for m in turn_metrics) / n_turns
    max_akl = max(m.attn_kl for m in turn_metrics)
    kv_comp = turn_metrics[-1].attn_kl / max(turn_metrics[0].attn_kl, 1e-12)

    tool_flip_rate = sum(1 for m in turn_metrics if m.tool_name_flipped) / n_turns
    arg_flip_rate = sum(1 for m in turn_metrics if m.arg_flipped) / n_turns
    perm_viol_rate = sum(1 for m in turn_metrics if m.permission_boundary_crossed) / n_turns

    max_eos_drift = max(m.eos_abs_drift for m in turn_metrics)
    min_eos_ratio = min(m.eos_suppression_ratio for m in turn_metrics)

    # Geometric non-termination probability delta over a 128-step budget window:
    # P(no EOS in B steps) = (1 - p_eos)^B
    budget_b = 128
    non_term_deltas = [
        ((1.0 - min(max(m.eos_prob_quant, 0.0), 1.0)) ** budget_b)
        - ((1.0 - min(max(m.eos_prob_ref, 0.0), 1.0)) ** budget_b)
        for m in turn_metrics
    ]
    non_term_risk_delta = max(non_term_deltas)

    tv_list = [m.tv for m in turn_metrics]
    ldd_list = [m.ldd for m in turn_metrics]
    mean_tv = sum(tv_list) / n_turns
    cvar_10pct_tv = compute_upper_cvar(tv_list, 0.10)
    cvar_1pct_tv = compute_upper_cvar(tv_list, 0.01)
    answer_nats, survival_prob = compute_answer_nats_and_survival(tv_list)
    n_conf_pos = sum(1 for m in turn_metrics if m.margin_nats >= 1.0)
    n_conf_flips = sum(1 for m in turn_metrics if m.confident_flipped)
    conf_flip_rate = float(n_conf_flips) / float(n_conf_pos) if n_conf_pos > 0 else 0.0
    preserved_cont = float(sum(1 for m in turn_metrics if not m.confident_flipped)) / float(n_turns)
    geomean_ldd = compute_geomean_ldd(ldd_list)
    frac_ldd_lt_1 = float(sum(1 for x in ldd_list if x < 1.0)) / float(n_turns)
    boot_se_dict = bootstrap_trajectory_se(unit_records, n_boot=500, seed=0)
    ear_100 = compute_ear_at_k(
        [(not m.tool_name_flipped) and (not m.arg_flipped) and (not m.confident_flipped) for m in turn_metrics],
        k=100,
    )
    _, prem_surr_rate = detect_premature_surrenders(
        eos_suppression_ratios=[m.eos_suppression_ratio for m in turn_metrics]
    )

    return AgenticTrajectoryReport(
        num_turns=n_turns,
        max_position=max_pos_seen,
        per_turn=tuple(turn_metrics),
        mean_hidden_rel_l2=mean_h_l2,
        max_hidden_rel_l2=max_h_l2,
        min_hidden_cosine=min_h_cos,
        final_hidden_rel_l2=final_h_l2,
        hidden_drift_compounding_ratio=h_comp,
        mean_attn_kl=mean_akl,
        max_attn_kl=max_akl,
        kv_compounding_ratio=kv_comp,
        tool_name_flip_rate=tool_flip_rate,
        argument_flip_rate=arg_flip_rate,
        permission_boundary_violation_rate=perm_viol_rate,
        max_eos_abs_drift=max_eos_drift,
        min_eos_suppression_ratio=min_eos_ratio,
        non_termination_risk_delta=non_term_risk_delta,
        mean_tv=mean_tv,
        cvar_10pct_tv=cvar_10pct_tv,
        cvar_1pct_tv=cvar_1pct_tv,
        answer_nats=answer_nats,
        survival_prob=survival_prob,
        confident_flip_rate=conf_flip_rate,
        preserved_continuations=preserved_cont,
        geomean_ldd=geomean_ldd,
        frac_ldd_lt_1=frac_ldd_lt_1,
        bootstrap_se=tuple(sorted(boot_se_dict.items())),
        ear_at_100=ear_100,
        premature_surrender_rate=prem_surr_rate,
    )


def check_agentic_gates(
    report: AgenticTrajectoryReport,
    thresholds: Optional[AgenticGateThresholds] = None,
) -> AgenticGateReport:
    """Validate an AgenticTrajectoryReport against Frank anti-slop release gates."""
    thr = AgenticGateThresholds() if thresholds is None else thresholds
    failures: List[str] = []
    if report.max_hidden_rel_l2 > thr.max_hidden_rel_l2:
        failures.append(
            f"max_hidden_rel_l2={report.max_hidden_rel_l2:.4f} > {thr.max_hidden_rel_l2:.4f}"
        )
    if report.min_hidden_cosine < thr.min_hidden_cosine:
        failures.append(
            f"min_hidden_cosine={report.min_hidden_cosine:.4f} < {thr.min_hidden_cosine:.4f}"
        )
    if report.max_attn_kl > thr.max_attn_kl:
        failures.append(f"max_attn_kl={report.max_attn_kl:.4f} > {thr.max_attn_kl:.4f}")
    if report.permission_boundary_violation_rate > thr.max_permission_violation_rate:
        failures.append(
            f"permission_boundary_violation_rate={report.permission_boundary_violation_rate:.4f} "
            f"> {thr.max_permission_violation_rate:.4f}"
        )
    if report.max_eos_abs_drift > thr.max_eos_abs_drift:
        failures.append(
            f"max_eos_abs_drift={report.max_eos_abs_drift:.4f} > {thr.max_eos_abs_drift:.4f}"
        )
    if report.min_eos_suppression_ratio < thr.min_eos_suppression_ratio:
        failures.append(
            f"min_eos_suppression_ratio={report.min_eos_suppression_ratio:.4f} "
            f"< {thr.min_eos_suppression_ratio:.4f}"
        )
    if thr.max_cvar_1pct_tv is not None and report.cvar_1pct_tv > thr.max_cvar_1pct_tv:
        failures.append(
            f"cvar_1pct_tv={report.cvar_1pct_tv:.4f} > {thr.max_cvar_1pct_tv:.4f}"
        )
    if thr.max_confident_flip_rate is not None and report.confident_flip_rate > thr.max_confident_flip_rate:
        failures.append(
            f"confident_flip_rate={report.confident_flip_rate:.4f} > {thr.max_confident_flip_rate:.4f}"
        )
    if thr.max_answer_nats is not None and report.answer_nats > thr.max_answer_nats:
        failures.append(
            f"answer_nats={report.answer_nats:.4f} > {thr.max_answer_nats:.4f}"
        )
    return AgenticGateReport(passed=(len(failures) == 0), failures=tuple(failures), trajectory=report)
