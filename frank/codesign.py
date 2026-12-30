"""Frank Co-Design Hooks for ManifoldKV and UniSpec.

Implements:
  1. Exact mathematical RoPE-free R_v / R_v^T absorption into W_V and W_O
     (deleting 2 of 4 online ManifoldKV rotation GEMMs/layer while pre-whitening
     W_V and W_O prior to quantization), with explicit rejection of illegal
     pre-RoPE R_q / R_k folding (Law 1).
  2. Exact MLA Q in O(d_c) (e.g., O(512)) weight absorption into W_DKV, W_UK, W_UV
     (with optional kv_a_layernorm weight folding), deleting 100% of online MLA
     latent rotations.
  3. Exact k_proj.bias preservation & peak-channel extraction for ManifoldKV's
     dual-band DC anchor `c_fast` (Qwen2.5 bias=+316 guard, Law 5).
  4. Unified (Weights, KV-Cache, GDN-State) VRAM budget allocator respecting
     Law 2 (no Mode-C for high-batch dense), Law 5 (no sub-FP8 GDN state, FP32
     routers, unquantized UniSpec drafter), and the iso-memory reasoning law.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import torch

from .laws import (
    NonCompositionLawError,
    FrankMode,
    assert_finite_weight,
)


def random_haar_orthogonal(
    dim: int,
    seed: int = 42,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic Haar-distributed orthogonal matrix Q in O(dim) via QR decomposition."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    a = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs.unsqueeze(0)
    return q.to(device=device, dtype=dtype)


def assert_orthogonal(q: torch.Tensor, name: str = "Q", atol: float = 1e-4) -> None:
    """Verify Q is finite, square 2D (or batched 3D [H, D, D]), and orthogonal."""
    assert_finite_weight(q, name)
    if q.ndim not in (2, 3) or q.shape[-1] != q.shape[-2]:
        raise ValueError(f"{name} must be square [D, D] or [H, D, D], got {tuple(q.shape)}")
    qf = q.to(torch.float64)
    eye = torch.eye(qf.shape[-1], device=qf.device, dtype=torch.float64)
    if qf.ndim == 2:
        err = (qf.T @ qf - eye).abs().max().item()
    else:
        err = (torch.matmul(qf.transpose(-1, -2), qf) - eye).abs().max().item()
    if err > atol:
        raise ValueError(f"{name} is not orthogonal: max|Q^T Q - I| = {err:.3e} > {atol:.3e}")


def validate_absorption_target(proj_name: str, has_rope: bool) -> None:
    """Explicitly reject illegal pre-RoPE R_q / R_k folding (Law 1)."""
    lname = proj_name.lower()
    is_qk = any(tok in lname for tok in ("q_proj", "k_proj", "w_q", "w_k", "query", "key"))
    if has_rope and is_qk:
        raise NonCompositionLawError(
            1,
            "NO_GLOBAL_HADAMARD_INTO_NVFP4",
            f"Illegal pre-RoPE rotation absorption into {proj_name!r}: RoPE is applied "
            "between W_Q/W_K and ManifoldKV's post-RoPE R_q/R_k, and RoPE does not "
            "commute with general orthogonal transforms.",
        )


def absorb_qk_rotation(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    r_q: torch.Tensor,
    r_k: torch.Tensor,
    has_rope: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Guardrail entry point: rejects pre-RoPE R_q/R_k absorption into W_Q/W_K."""
    if has_rope:
        validate_absorption_target("q_proj/k_proj", has_rope=True)
    # Only legal if explicitly RoPE-free (e.g., NoPE layer)
    assert_finite_weight(w_q, "w_q")
    assert_finite_weight(w_k, "w_k")
    assert_orthogonal(r_q, "r_q")
    assert_orthogonal(r_k, "r_k")
    d = r_q.shape[-1]
    if w_q.shape[0] % d != 0 or w_k.shape[0] % d != 0:
        raise ValueError("W_Q/W_K row count must be a multiple of head_dim")
    h_q = w_q.shape[0] // d
    h_k = w_k.shape[0] // d
    wq_new = torch.matmul(r_q.to(torch.float64).T, w_q.to(torch.float64).reshape(h_q, d, -1)).reshape_as(w_q)
    wk_new = torch.matmul(r_k.to(torch.float64).T, w_k.to(torch.float64).reshape(h_k, d, -1)).reshape_as(w_k)
    return wq_new.to(w_q.dtype), wk_new.to(w_k.dtype)


@dataclass
class AbsorbedVOWeights:
    """RoPE-free W_V / W_O weights with ManifoldKV R_v / R_v^T absorbed offline."""

    w_v_absorbed: torch.Tensor
    w_o_absorbed: torch.Tensor
    b_v_absorbed: Optional[torch.Tensor]
    deleted_online_gemms_per_layer: int = 2


def absorb_rv_into_wv_wo(
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    r_v: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: Optional[int] = None,
    b_v: Optional[torch.Tensor] = None,
) -> AbsorbedVOWeights:
    """Absorb ManifoldKV's RoPE-free orthogonal R_v into W_V and R_v^T into W_O.

    Math (PyTorch linear convention Y = X @ W.T):
      - Original: V_h = X @ W_V_h^T, V_rot_h = V_h @ R_v,
                  O_rot_h = Attn_h @ V_rot_h = O_h @ R_v,
                  Y = sum_h (O_rot_h @ R_v^T) @ W_O_h^T.
      - Absorbed: W_V_h' = R_v^T @ W_V_h   => X @ (W_V_h')^T = V_h @ R_v = V_rot_h
                  b_V_h' = R_v^T @ b_V_h
                  W_O_h' = W_O_h @ R_v     => O_rot_h @ (W_O_h')^T = O_h @ R_v @ R_v^T @ W_O_h^T = Y_h.
    Supports both MHA and GQA (num_q_heads % num_kv_heads == 0), and either
    shared R_v [D_h, D_h] or per-KV-head R_v [H_kv, D_h, D_h].
    """
    assert_finite_weight(w_v, "w_v")
    assert_finite_weight(w_o, "w_o")
    assert_orthogonal(r_v, "r_v")
    if w_v.ndim != 2 or w_o.ndim != 2:
        raise ValueError("w_v and w_o must be 2D matrices")

    h_q = int(num_q_heads)
    h_kv = h_q if num_kv_heads is None else int(num_kv_heads)
    if h_q <= 0 or h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"Invalid head counts: num_q_heads={h_q}, num_kv_heads={h_kv}")

    d_h = r_v.shape[-1]
    if w_v.shape[0] != h_kv * d_h:
        raise ValueError(f"w_v rows ({w_v.shape[0]}) != num_kv_heads * head_dim ({h_kv * d_h})")
    if w_o.shape[1] != h_q * d_h:
        raise ValueError(f"w_o cols ({w_o.shape[1]}) != num_q_heads * head_dim ({h_q * d_h})")

    rv64 = r_v.to(device=w_v.device, dtype=torch.float64)
    if rv64.ndim == 2:
        rv_kv = rv64.unsqueeze(0).expand(h_kv, d_h, d_h)
    else:
        if rv64.shape[0] != h_kv:
            raise ValueError(f"Per-head r_v batch ({rv64.shape[0]}) != num_kv_heads ({h_kv})")
        rv_kv = rv64

    # W_V_h' = R_v_h^T @ W_V_h
    wv_blocks = w_v.to(torch.float64).reshape(h_kv, d_h, w_v.shape[1])
    wv_new = torch.matmul(rv_kv.transpose(-1, -2), wv_blocks).reshape_as(w_v)

    bv_new: Optional[torch.Tensor] = None
    if b_v is not None:
        assert_finite_weight(b_v, "b_v")
        if b_v.shape != (h_kv * d_h,):
            raise ValueError(f"b_v shape {tuple(b_v.shape)} != ({h_kv * d_h},)")
        bv_blocks = b_v.to(torch.float64).reshape(h_kv, d_h, 1)
        bv_new = torch.matmul(rv_kv.transpose(-1, -2), bv_blocks).reshape_as(b_v).to(b_v.dtype)

    # Expand KV-head rotations to Q-heads for GQA: repeat_interleave(h_q // h_kv)
    gqa_rep = h_q // h_kv
    rv_q = rv_kv.repeat_interleave(gqa_rep, dim=0)  # [H_q, D_h, D_h]

    # W_O_h' = W_O_h @ R_v_{kv(h)}
    d_model = w_o.shape[0]
    wo_blocks = w_o.to(torch.float64).reshape(d_model, h_q, d_h).transpose(0, 1)  # [H_q, D_model, D_h]
    wo_new = torch.matmul(wo_blocks, rv_q).transpose(0, 1).reshape(d_model, h_q * d_h)

    return AbsorbedVOWeights(
        w_v_absorbed=wv_new.to(w_v.dtype).contiguous(),
        w_o_absorbed=wo_new.to(w_o.dtype).contiguous(),
        b_v_absorbed=bv_new,
        deleted_online_gemms_per_layer=2,
    )


@dataclass
class AbsorbedMLAWeights:
    """MLA projections with orthogonal Q in O(d_c) absorbed offline (0 online latent rotations)."""

    w_dkv_absorbed: torch.Tensor
    w_uk_absorbed: torch.Tensor
    w_uv_absorbed: torch.Tensor
    b_dkv_absorbed: Optional[torch.Tensor]
    kv_a_layernorm_weight_new: Optional[torch.Tensor]
    deleted_online_latent_rotations_pct: float = 100.0


def absorb_mla_latent_rotation(
    w_dkv: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    q_latent: torch.Tensor,
    kv_a_layernorm_weight: Optional[torch.Tensor] = None,
    b_dkv: Optional[torch.Tensor] = None,
) -> AbsorbedMLAWeights:
    """Absorb ManifoldKV-MLA orthogonal Q in O(d_c) (e.g., d_c=512) into W_DKV, W_UK, W_UV.

    Math:
      - Latent: c = X @ W_DKV^T (+ b_DKV).
      - Optional RMSNorm: c_norm = RMSNorm(c) * gamma.
        Since ||c Q||_2 == ||c||_2 for orthogonal Q, folding gamma into W_UK, W_UV
        first makes RMSNorm(c Q) == RMSNorm(c) Q exact!
      - Absorbed:
          W_DKV' = Q^T @ W_DKV   => X @ (W_DKV')^T = c Q = c_rot
          W_UK'  = (W_UK * gamma) @ Q => c_rot @ (W_UK')^T = (c * gamma) @ W_UK^T = K_nope
          W_UV'  = (W_UV * gamma) @ Q => c_rot @ (W_UV')^T = (c * gamma) @ W_UV^T = V
      Deletes 100% of online MLA latent rotations.
    """
    assert_finite_weight(w_dkv, "w_dkv")
    assert_finite_weight(w_uk, "w_uk")
    assert_finite_weight(w_uv, "w_uv")
    assert_orthogonal(q_latent, "q_latent")
    if q_latent.ndim != 2:
        raise ValueError(f"q_latent must be 2D [d_c, d_c], got {tuple(q_latent.shape)}")

    d_c = q_latent.shape[0]
    if w_dkv.ndim != 2 or w_dkv.shape[0] != d_c:
        raise ValueError(f"w_dkv must have shape [{d_c}, D_model], got {tuple(w_dkv.shape)}")
    if w_uk.ndim != 2 or w_uk.shape[1] != d_c:
        raise ValueError(f"w_uk must have shape [H*d_nope, {d_c}], got {tuple(w_uk.shape)}")
    if w_uv.ndim != 2 or w_uv.shape[1] != d_c:
        raise ValueError(f"w_uv must have shape [H*d_v, {d_c}], got {tuple(w_uv.shape)}")

    q64 = q_latent.to(device=w_dkv.device, dtype=torch.float64)
    w_dkv64 = w_dkv.to(torch.float64)
    w_uk64 = w_uk.to(torch.float64)
    w_uv64 = w_uv.to(torch.float64)

    ln_new: Optional[torch.Tensor] = None
    if kv_a_layernorm_weight is not None:
        assert_finite_weight(kv_a_layernorm_weight, "kv_a_layernorm_weight")
        if kv_a_layernorm_weight.shape != (d_c,):
            raise ValueError(
                f"kv_a_layernorm_weight must have shape ({d_c},), got {tuple(kv_a_layernorm_weight.shape)}"
            )
        gamma64 = kv_a_layernorm_weight.to(device=w_dkv.device, dtype=torch.float64).unsqueeze(0)
        w_uk64 = w_uk64 * gamma64
        w_uv64 = w_uv64 * gamma64
        ln_new = torch.ones_like(kv_a_layernorm_weight)

    w_dkv_new = torch.matmul(q64.T, w_dkv64).to(w_dkv.dtype).contiguous()
    w_uk_new = torch.matmul(w_uk64, q64).to(w_uk.dtype).contiguous()
    w_uv_new = torch.matmul(w_uv64, q64).to(w_uv.dtype).contiguous()

    b_dkv_new: Optional[torch.Tensor] = None
    if b_dkv is not None:
        assert_finite_weight(b_dkv, "b_dkv")
        if b_dkv.shape != (d_c,):
            raise ValueError(f"b_dkv shape {tuple(b_dkv.shape)} != ({d_c},)")
        b_dkv_new = torch.matmul(q64.T, b_dkv.to(torch.float64)).to(b_dkv.dtype).contiguous()

    return AbsorbedMLAWeights(
        w_dkv_absorbed=w_dkv_new,
        w_uk_absorbed=w_uk_new,
        w_uv_absorbed=w_uv_new,
        b_dkv_absorbed=b_dkv_new,
        kv_a_layernorm_weight_new=ln_new,
    )


# =============================================================================
# k_proj.bias Metadata Contract for ManifoldKV c_fast
# =============================================================================


@dataclass
class KProjBiasMetadata:
    """Exact preserved k_proj.bias and peak-channel map for ManifoldKV c_fast."""

    bias_fp32: torch.Tensor              # [H_kv * D_h] float32 (exact preserved)
    bias_fp16: torch.Tensor              # [H_kv * D_h] float16
    num_kv_heads: int
    head_dim: int
    peak_channel_indices: Tuple[int, ...]     # Flat indices exceeding threshold (e.g. bias=+316)
    peak_magnitudes: Tuple[float, ...]
    c_fast_anchor_channels: Dict[int, Tuple[int, ...]]  # head_idx -> local channel indices
    per_head_max_abs: Tuple[float, ...]
    dtype_contract: str = "fp32"


def extract_k_proj_bias_for_manifold_kv(
    k_proj_bias: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    peak_threshold: float = 10.0,
    top_k_per_head: int = 4,
) -> KProjBiasMetadata:
    """Preserve k_proj.bias exact (Law 5) and extract ManifoldKV `c_fast` DC anchor channels."""
    assert_finite_weight(k_proj_bias, "k_proj_bias")
    if k_proj_bias.ndim != 1 or k_proj_bias.numel() != num_kv_heads * head_dim:
        raise ValueError(
            f"k_proj_bias must be 1D of length {num_kv_heads * head_dim}, got {tuple(k_proj_bias.shape)}"
        )
    if top_k_per_head <= 0 or top_k_per_head > head_dim:
        raise ValueError(f"top_k_per_head must be in [1, {head_dim}], got {top_k_per_head}")

    b32 = k_proj_bias.detach().to(torch.float32).contiguous()
    # Clamp only if exceeding FP16 max for the FP16 view; keep exact FP32 primary
    fp16_max = float(torch.finfo(torch.float16).max)
    b16 = b32.clamp(-fp16_max, fp16_max).to(torch.float16).contiguous()

    abs_b = b32.abs()
    over_thr = torch.nonzero(abs_b >= float(peak_threshold), as_tuple=False).squeeze(-1)
    if over_thr.numel() > 0:
        order = torch.argsort(abs_b[over_thr], descending=True)
        peak_idx = tuple(int(i) for i in over_thr[order].tolist())
        peak_mag = tuple(float(abs_b[i].item()) for i in peak_idx)
    else:
        peak_idx = ()
        peak_mag = ()

    per_head = abs_b.reshape(num_kv_heads, head_dim)
    c_fast: Dict[int, Tuple[int, ...]] = {}
    head_max: List[float] = []
    for h in range(num_kv_heads):
        h_vals = per_head[h]
        head_max.append(float(h_vals.max().item()))
        # Combine all channels exceeding peak_threshold with top_k_per_head
        top_vals, top_idx = torch.topk(h_vals, k=top_k_per_head)
        chosen = list(int(i) for i in top_idx.tolist())
        extra = torch.nonzero(h_vals >= float(peak_threshold), as_tuple=False).squeeze(-1).tolist()
        for ch in extra:
            if int(ch) not in chosen:
                chosen.append(int(ch))
        c_fast[h] = tuple(chosen)

    return KProjBiasMetadata(
        bias_fp32=b32,
        bias_fp16=b16,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        peak_channel_indices=peak_idx,
        peak_magnitudes=peak_mag,
        c_fast_anchor_channels=c_fast,
        per_head_max_abs=tuple(head_max),
    )


# =============================================================================
# Unified (Weights, KV-Cache, GDN-State) VRAM Budget Allocator
# =============================================================================


@dataclass(frozen=True)
class ModelMemorySpec:
    """Architecture footprint parameters for joint (W, KV, GDN-State) allocation."""

    dense_params: int
    hot_moe_params: int = 0
    cold_moe_params: int = 0
    vocab_size: int = 152064
    hidden_size: int = 5120
    num_attn_layers: int = 40
    num_kv_heads: int = 8
    head_dim: int = 128
    num_gdn_layers: int = 0
    gdn_state_elems_per_layer: int = 0  # per sequence element count in recurrent state
    router_params: int = 0
    unispec_drafter_bytes: int = 100 * 1024 * 1024  # ~100 MB BF16 (never crushed below FP8)
    is_reasoning_model: bool = True
    is_blackwell: bool = False


@dataclass(frozen=True)
class UnifiedVRAMPlan:
    """Jointly optimal (Weights, KV, GDN-State) configuration under a hard VRAM cap."""

    feasible: bool
    vram_budget_bytes: int
    total_allocated_bytes: int
    headroom_bytes: int
    dense_mode: str
    cold_moe_mode: str
    vocab_mode: str
    manifold_kv_preset: str
    gdn_state_dtype: str
    weight_bytes: int
    vocab_bytes: int
    kv_cache_bytes: int
    gdn_state_bytes: int
    fixed_overhead_bytes: int


# Exact ManifoldKV bytes per head per token at D=128 (scaled linearly with head_dim/128)
_MANIFOLD_KV_BPH_D128: Dict[str, Tuple[float, float]] = {
    # preset: (bytes_per_head_per_token_at_D128, quality_penalty)
    "bf16": (512.0, 0.000),            # 2 * 128 * 2B (K+V)
    "manifold_5b": (164.0, 0.001),     # ~3.12x
    "manifold_4b": (136.0, 0.003),     # ~3.76x
    "manifold_4b2b": (108.0, 0.008),   # 4.7407x headline preset
    "manifold_s4d_2b": (76.0, 0.020),  # 6.74x ultra-long context
}


def allocate_unified_vram_budget(
    vram_budget_bytes: int,
    spec: ModelMemorySpec,
    batch_size: int = 1,
    context_len: int = 32768,
    activation_headroom_bytes: int = 1024 * 1024 * 1024,
) -> UnifiedVRAMPlan:
    """Solve the joint (Weights, KV, GDN-State) knapsack under `vram_budget_bytes`.

    Enforces:
      - Law 2: dense weights never use Mode-C at batch_size >= 32 (and reasoning models
        prioritize compressing KV + lm_head before dropping dense weights below 4-bit).
      - Law 5: GDN recurrent state strictly in {bf16, fp8_ef} (never < FP8), routers FP32,
        UniSpec drafter unquantized.
    """
    if vram_budget_bytes <= 0 or batch_size <= 0 or context_len <= 0:
        raise ValueError("vram_budget_bytes, batch_size, and context_len must be positive")

    router_bytes = spec.router_params * 4  # FP32 strictly (Law 5)
    fixed_bytes = router_bytes + spec.unispec_drafter_bytes + activation_headroom_bytes

    # Candidate dense/hot weight tiers: (name, bpw, penalty)
    dense_candidates: List[Tuple[str, float, float]] = [
        ("FP8_BLK128", 8.002, 0.000),
        ("MODE_N_NVFP4" if spec.is_blackwell else "MODE_N_INT4_G128", 4.50 if spec.is_blackwell else 4.125, 0.004),
        ("MODE_M_MXFP4_H32", 4.25, 0.006),
    ]
    # Mode-C 3.5 bpw for dense is ONLY legal at low batch (<32) per Law 2
    if batch_size < 32:
        dense_candidates.append(("MODE_C_3.50BPW", 3.50, 0.035 if spec.is_reasoning_model else 0.020))

    # Candidate cold-MoE tiers
    cold_candidates: List[Tuple[str, float, float]] = [
        ("MODE_N_NVFP4" if spec.is_blackwell else "MODE_N_INT4_G128", 4.50 if spec.is_blackwell else 4.125, 0.002),
        ("MODE_C_3.00BPW", 3.00, 0.006),
        ("MODE_C_2.50BPW", 2.50, 0.012),
    ] if spec.cold_moe_params > 0 else [("NONE", 0.0, 0.0)]

    # Candidate lm_head/vocab tiers
    bf16_vocab = spec.vocab_size * spec.hidden_size * 2
    t0 = min(spec.vocab_size, 8192)
    t1 = min(spec.vocab_size - t0, 32768)
    t2 = max(0, spec.vocab_size - t0 - t1)
    zipf_vocab_bytes = (
        t0 * (spec.hidden_size + 4)
        + int(t1 * spec.hidden_size * 4.50 / 8.0)
        + int(t2 * spec.hidden_size * 3.00 / 8.0)
        + spec.vocab_size * 8
    )
    vocab_candidates: List[Tuple[str, int, float]] = [
        ("BF16", bf16_vocab, 0.000),
        ("FP8", spec.vocab_size * (spec.hidden_size + 4), 0.001),
        ("ZIPF_MCKP", zipf_vocab_bytes, 0.003),
    ]

    # Candidate GDN state tiers (STRICTLY bf16 or fp8_ef per Law 5!)
    gdn_candidates: List[Tuple[str, int, float]] = (
        [
            ("bf16", 2, 0.000),
            ("fp8_ef", 1, 0.005),
        ]
        if spec.num_gdn_layers > 0 and spec.gdn_state_elems_per_layer > 0
        else [("none", 0, 0.0)]
    )

    kv_scale = float(spec.head_dim) / 128.0
    best_plan: Optional[UnifiedVRAMPlan] = None
    best_penalty = float("inf")
    smallest_plan: Optional[UnifiedVRAMPlan] = None
    smallest_total = float("inf")

    for d_name, d_bpw, d_pen in dense_candidates:
        dense_b = int(math.ceil((spec.dense_params + spec.hot_moe_params) * d_bpw / 8.0))
        for c_name, c_bpw, c_pen in cold_candidates:
            cold_b = int(math.ceil(spec.cold_moe_params * c_bpw / 8.0))
            w_bytes = dense_b + cold_b
            for v_name, v_bytes, v_pen in vocab_candidates:
                for kv_name, (bph_128, kv_pen) in _MANIFOLD_KV_BPH_D128.items():
                    kv_bytes = int(
                        math.ceil(
                            batch_size
                            * context_len
                            * spec.num_attn_layers
                            * spec.num_kv_heads
                            * bph_128
                            * kv_scale
                        )
                    )
                    for g_name, g_bpe, g_pen in gdn_candidates:
                        g_bytes = (
                            batch_size * spec.num_gdn_layers * spec.gdn_state_elems_per_layer * g_bpe
                        )
                        total = w_bytes + v_bytes + kv_bytes + g_bytes + fixed_bytes
                        penalty = d_pen + c_pen + v_pen + kv_pen + g_pen
                        plan = UnifiedVRAMPlan(
                            feasible=(total <= vram_budget_bytes),
                            vram_budget_bytes=vram_budget_bytes,
                            total_allocated_bytes=total,
                            headroom_bytes=vram_budget_bytes - total,
                            dense_mode=d_name,
                            cold_moe_mode=c_name,
                            vocab_mode=v_name,
                            manifold_kv_preset=kv_name,
                            gdn_state_dtype=g_name,
                            weight_bytes=w_bytes,
                            vocab_bytes=v_bytes,
                            kv_cache_bytes=kv_bytes,
                            gdn_state_bytes=g_bytes,
                            fixed_overhead_bytes=fixed_bytes,
                        )
                        if total < smallest_total:
                            smallest_total = total
                            smallest_plan = plan
                        if total <= vram_budget_bytes:
                            # Tie-break equal penalty by lower memory usage
                            if (penalty < best_penalty - 1e-12) or (
                                abs(penalty - best_penalty) <= 1e-12
                                and best_plan is not None
                                and total < best_plan.total_allocated_bytes
                            ):
                                best_penalty = penalty
                                best_plan = plan

    if best_plan is not None:
        return best_plan
    assert smallest_plan is not None
    return smallest_plan
