"""Frank2 (`FRK2`) Composable Configuration & Non-Composition Validation.

All methods are strictly zero-data / zero-Hessian / zero-training and toggleable
via `Frank2Config` flags so any orthogonal stack (`Base -> +M1 -> +M1+M2 -> ...`)
can be ablated cleanly at exact matched effective bpw.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from typing import Any, Dict, Optional

from ..laws import NonCompositionLawError

VALID_BASE_CODECS = frozenset({
    "mode_c_v2",        # Block-local H_32/dyadic + UE4M3 or u4_affine micro-scale + Lloyd-Max
    "mode_c_v2_preset", # Direct Mode-C v2 preset via n16 in {128, 130, 132, 148, 150}
    "gs_e8",            # Gain-Shape Nested Voronoi E_8 / q E_8 stateless lattice codec
    "gs_bw16",          # Gain-Shape 16D Barnes-Wall Nested Voronoi Λ_16 / q Λ_16 stateless codec
    "vr_bw16",          # Row-parallel entropy-coded uniform s * Λ_16 (continuous rate, zero row-split!)
})

VALID_ROTATIONS = frozenset({
    "none",
    "h32",
    "h64",
    "h128",
    "h256",
    "h_full",
    "two_sided_h32",
    "two_sided_h64",
    "two_sided_bf64",   # R6-2: 2-stage global stride-butterfly (D_1 H_64) P_stride (D_2 H_64)
    "asym_h64_r128",    # R7-5: local left H_64 + wide right H_128 (0 bpw)
    "asym_h64_r256",    # R7-5: local left H_64 + wide right H_256 (0 bpw)
    "asym_h64_rbf64",   # R7-5: local left H_64 + right-only 2-stage bf64 (0 bpw)
    "asym_h32_r256",    # R10-3: narrower local left H_32 + wide right H_256 (0 bpw)
    "asym_h32_r512",    # R10-3: narrower local left H_32 + wide right H_512 (0 bpw)
    "kronecker_h2d",
})

VALID_SCALE_FORMATS = frozenset({
    "ue4m3",
    "u4_affine",
    "fp16",
    "e8m0",
})

VALID_QUANTIZERS = frozenset({
    "lloyd_max_gaussian",
    "lloyd_max_empirical",
    "uniform",
    "gs_e8",
    "gs_bw16",
    "vr_bw16",
    "e8_lattice",
    "d4_lattice",
    "d8_lattice",
    "mixed_radix",
    "trellis_stateless",
})

VALID_ALLOCATION_MODES = frozenset({
    "functional_rel",   # R4-8 scale-invariant equal-functional-perturbation water-filling
    "legacy_energy",    # Batch 1 raw energy weighted MCKP
})

VALID_AUX_DTYPES = frozenset({
    "fp16",
    "bf16",
    "fp32",
    "int8",
    "fp8",
})


@dataclass(frozen=True)
class Frank2Config:
    """Modular, toggleable configuration for Frank2 zero-data quantization pipelines."""

    # --- Rate & Base Codec ---
    target_bpw: float = 3.0
    base_codec: str = "mode_c_v2"
    n16: Optional[int] = None  # Explicit Mode-C v2 preset (128/130/132/148/150) when match_target_bpw=False
    bits: float = 3.0          # Base payload bits (1.58, 2.0, 3.0, 4.0) when not matching target_bpw
    group_size: int = 64       # Scale group size (multiple of 32 for H_32 alignment)
    scale_format: str = "ue4m3"
    match_target_bpw: bool = True  # Exact matched-bpw row-split adapter to hit target_bpw honestly
    align_4kib: bool = False       # Optional 4 KiB O_DIRECT slab padding (counted honestly in ledger)

    # --- Stage 1: Zero-Data Structural Pre-Transforms (before rotation; Law 10) ---
    enable_moe_shared_mean: bool = False
    moe_shared_mean_dtype: str = "bf16"
    enable_moe_aligned_subspace: bool = False  # R2-4: MoE permutation-invariant U_shared + V_e (E >= 8)
    moe_subspace_rank: int = 64
    enable_ruiz_equilibration: bool = False
    ruiz_iters: int = 6
    ruiz_p: float = 0.5
    ruiz_scale_dtype: str = "fp16"
    enable_channel_centering: bool = False
    auto_gate_precond: bool = False     # R3-6: RD auto-gating for A2 (c_fp16) & B5 (mu_fp16)
    auto_gate_centering: bool = False   # R7-4: RD auto-gate B5 (mu_fp16) ONLY, keeping A2 Ruiz ALWAYS ON!

    # --- Stage 2: Orthogonal Decorrelation / Rotation ---
    rotation: str = "h32"
    rotation_seed: int = 0
    row_norm_p: float = 1.0                # R9-1: damped pre-row norm exponent in (0, 1] (0 bpw row water-fill)
    enable_subband_klt: bool = False       # R8-1: RD-gated 64x64 Subband-KLT replacing right rotation

    # --- Stage 3: Residual Decomposition (Low-Rank SVD / Sparse Outliers) ---
    enable_lowrank_residual: bool = False
    lowrank_rank: int = 0
    lowrank_dtype: str = "bf16"
    enable_sparse_outliers: bool = False
    sparse_outlier_frac: float = 0.0

    # --- Stage 4: Core Quantizer / Lattice / Scale Refinement / Post-Quant ---
    quantizer: str = "lloyd_max_gaussian"
    scale_opt_iters: int = 2
    clip_ratio: float = 1.0
    norm_preserve_beta: float = 0.0  # D4: row-L2 variance restoration exponent in [0, 1]
    selective_d4: bool = False       # R5-4: beta=1.0 on direct-parent conv & residual writers, norm_preserve_beta elsewhere
    enable_affine_row_polish: bool = False  # R9-2+R9-4: exact 0-byte post-quant (r_fp16*, mu_fp16*) zero-DC polish (replaces D4, Law 11)
    gs_e8_tier: Optional[str] = None  # Explicit GS-E8 or GS-BW16 tier name when match_target_bpw=False
    enable_energy_row_split: bool = False  # R2-12: energy-sorted row-tier split before within-band H_bL
    enable_proxy_ldlq: bool = False        # R3-5 / R6-1: rotated-basis block-16/8 H_rot LDLQ (0 bpw runtime)
    proxy_ldlq_mode: str = "ruiz_only"     # "ruiz_only" (R6-1, assumption-free) | "graph_salience" (R3-5)
    ldlq_damp: float = 0.01
    vr_context_split: bool = True          # R7-1: VR-BW16 v2 4-table T_ee/T_oo/T_eo/T_tail (P >= 100k)
    vr_delta_row_lens: bool = True         # R7-4: VR-BW16 uint8 delta row_byte_lens + 4B base
    vr_bayes_centroids: bool = False       # R8-3: VR-BW16 32-byte exact Bayes/MMSE recon_mag[|p|]

    # --- Stage 5: Model-Level Zero-Data Allocation, Invariances & Spine Guards ---
    enable_zero_data_allocation: bool = False
    allocation_mode: str = "functional_rel"  # "functional_rel" (R4-8) | "legacy_energy"
    alloc_param_exp: float = 0.25            # R4-8 parameter exponent alpha in [0, 1]
    alloc_use_pr: bool = False               # R8-5: spectral participation ratio PR(W) sensitivity
    enable_norm_fold_ruiz: bool = False      # R7-4b: joint Law-7-safe norm-folding of c_fp16 (0 bpw)
    enable_v_o_head_rot: bool = False        # R10-2: per-KV-head Q_h = H_{d_h} D_h on W_v <-> W_o (0 bpw)
    enable_chain_balance: bool = False       # R6-7 + R2-1: exact 0-bpw W_up<->W_down, W_v<->W_o, rotate_half Q<->K
    enable_qres_conjugation: bool = False    # R2-2: pure Pre-RMSNorm offline Q_res conjugation (0 bpw)
    enable_softmax_temp_restore: bool = False  # R7-8: unweighted causal per-head softmax-temp tau_h (0 bpw)
    enable_cross_proj_absorb: bool = False   # R4-6: W_v->W_o + Stein W_g/u->W_down (0 bpw)
    enable_stein_drift_cancel: bool = False  # R3-4: Stein W_down mean-drift bias cancel
    stein_alpha: float = 0.5
    protect_law5_spine: bool = True
    quantize_embeddings: bool = False
    quantize_lm_head: bool = False
    quantize_conv: bool = False

    # --- Extensible Hyperparameter Bag (for rapid Optimizer sweeps) ---
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_frank2_config(self)

    def with_updates(self, **kwargs: Any) -> "Frank2Config":
        """Return a new validated Frank2Config with specified overrides."""
        return replace(self, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def champion(
        cls,
        target_bpw: float = 3.0,
        *,
        protect_law5_spine: bool = True,
    ) -> "Frank2Config":
        """Verified zero-data Frank2 Champion stack (Laws 1-12 compliant).

        Uses rate-aware verified optima from cross-architecture ablations:
        - `>= 2.75 bpw`: VR-BW16 v2 (4-table ctx4 + uint8 delta + 32B Bayes centroids) +
          auto-gated B5 + Ruiz(p=0.30) + row_norm_p=0.85 + asym_h64_r256 + chain balance +
          zero-DC affine row polish + selective D4 + continuous R4-8 water-filling.
        - `< 2.75 bpw`: VR-BW16 v2 (4-table ctx4 + uint8 delta) + B5 + Ruiz(p=0.50) +
          row_norm_p=1.0 + two_sided_h64 + chain balance + selective D4 + continuous R4-8 WF.
        """
        bpw = float(target_bpw)
        high_rate = bpw >= 2.75
        return cls(
            target_bpw=bpw,
            base_codec="vr_bw16",
            quantizer="vr_bw16",
            vr_context_split=True,
            vr_delta_row_lens=True,
            vr_bayes_centroids=high_rate,
            enable_moe_shared_mean=True,
            enable_ruiz_equilibration=True,
            ruiz_iters=6,
            ruiz_p=0.30 if high_rate else 0.50,
            row_norm_p=0.85 if high_rate else 1.0,
            enable_channel_centering=True,
            auto_gate_centering=high_rate,
            rotation="asym_h64_r256" if high_rate else "two_sided_h64",
            norm_preserve_beta=0.5,
            selective_d4=True,
            enable_affine_row_polish=high_rate,
            enable_chain_balance=True,
            enable_zero_data_allocation=True,
            allocation_mode="functional_rel",
            alloc_param_exp=0.25,
            match_target_bpw=True,
            protect_law5_spine=bool(protect_law5_spine),
        )

    @classmethod
    def mode_c_v2_baseline(
        cls,
        target_bpw: float = 3.0,
        *,
        group_size: int = 64,
        match_target_bpw: bool = True,
        align_4kib: bool = False,
        protect_law5_spine: bool = True,
    ) -> "Frank2Config":
        """Canonical Mode-C v2 exact matched-bpw baseline config."""
        return cls(
            target_bpw=float(target_bpw),
            base_codec="mode_c_v2",
            group_size=int(group_size),
            match_target_bpw=bool(match_target_bpw),
            align_4kib=bool(align_4kib),
            rotation="h32",
            quantizer="lloyd_max_gaussian",
            protect_law5_spine=bool(protect_law5_spine),
        )

    @classmethod
    def mode_c_v2_preset(
        cls,
        n16: int = 148,
        *,
        align_4kib: bool = False,
        protect_law5_spine: bool = True,
    ) -> "Frank2Config":
        """Pure Mode-C v2 fixed preset (`n16` in {128, 130, 132, 148, 150}) without row splitting."""
        from ..mode_c import MODE_C_V2_SPECS

        if int(n16) not in MODE_C_V2_SPECS:
            raise ValueError(f"n16 must be in {sorted(MODE_C_V2_SPECS)}, got {n16}")
        spec = MODE_C_V2_SPECS[int(n16)]
        return cls(
            target_bpw=float(spec["bpw"]),
            base_codec="mode_c_v2_preset",
            n16=int(n16),
            bits=float(spec["bits"]),
            group_size=int(spec["group_size"]),
            match_target_bpw=False,
            align_4kib=bool(align_4kib),
            rotation="h32",
            quantizer="lloyd_max_gaussian",
            protect_law5_spine=bool(protect_law5_spine),
        )


def validate_frank2_config(cfg: Frank2Config) -> None:
    """Validate `Frank2Config` against Frank2 invariants (including Laws 1, 2, 5, 8, 10)."""
    if not math.isfinite(cfg.target_bpw) or cfg.target_bpw <= 0.0:
        raise ValueError(f"target_bpw must be finite and > 0, got {cfg.target_bpw}")
    if cfg.base_codec not in VALID_BASE_CODECS:
        raise ValueError(f"Unknown base_codec={cfg.base_codec!r}; valid={sorted(VALID_BASE_CODECS)}")
    if cfg.rotation not in VALID_ROTATIONS:
        raise ValueError(f"Unknown rotation={cfg.rotation!r}; valid={sorted(VALID_ROTATIONS)}")
    if cfg.scale_format not in VALID_SCALE_FORMATS:
        raise ValueError(f"Unknown scale_format={cfg.scale_format!r}; valid={sorted(VALID_SCALE_FORMATS)}")
    if cfg.quantizer not in VALID_QUANTIZERS:
        raise ValueError(f"Unknown quantizer={cfg.quantizer!r}; valid={sorted(VALID_QUANTIZERS)}")
    if cfg.group_size <= 0 or (cfg.group_size % 8 != 0):
        raise ValueError(f"group_size must be a positive multiple of 8, got {cfg.group_size}")
    if cfg.quantize_conv:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            "quantize_conv=True is forbidden: Frank2 targets 2D linear and 3D MoE weights only; "
            "Conv1d/2d/3d layers remain protected.",
        )
    if cfg.scale_opt_iters < 0:
        raise ValueError(f"scale_opt_iters must be >= 0, got {cfg.scale_opt_iters}")
    if not (0.0 < cfg.clip_ratio <= 1.0):
        raise ValueError(f"clip_ratio must be in (0, 1], got {cfg.clip_ratio}")
    if cfg.moe_shared_mean_dtype not in VALID_AUX_DTYPES:
        raise ValueError(f"moe_shared_mean_dtype must be in {sorted(VALID_AUX_DTYPES)}")
    if cfg.ruiz_scale_dtype not in VALID_AUX_DTYPES:
        raise ValueError(f"ruiz_scale_dtype must be in {sorted(VALID_AUX_DTYPES)}")
    if cfg.lowrank_dtype not in VALID_AUX_DTYPES:
        raise ValueError(f"lowrank_dtype must be in {sorted(VALID_AUX_DTYPES)}")
    if cfg.lowrank_rank < 0:
        raise ValueError(f"lowrank_rank must be >= 0, got {cfg.lowrank_rank}")
    if not (0.0 <= cfg.sparse_outlier_frac < 0.5):
        raise ValueError(f"sparse_outlier_frac must be in [0, 0.5), got {cfg.sparse_outlier_frac}")
    if cfg.ruiz_iters < 0:
        raise ValueError(f"ruiz_iters must be >= 0, got {cfg.ruiz_iters}")
    if not (0.0 <= cfg.ruiz_p <= 1.0):
        raise ValueError(f"ruiz_p must be in [0, 1], got {cfg.ruiz_p}")
    if not (0.0 <= cfg.row_norm_p <= 1.0):
        raise ValueError(f"row_norm_p must be in [0, 1], got {cfg.row_norm_p}")
    if not (0.0 <= cfg.norm_preserve_beta <= 1.5):
        raise ValueError(f"norm_preserve_beta must be in [0, 1.5], got {cfg.norm_preserve_beta}")
    if cfg.allocation_mode not in VALID_ALLOCATION_MODES:
        raise ValueError(f"allocation_mode must be in {sorted(VALID_ALLOCATION_MODES)}, got {cfg.allocation_mode!r}")
    if not (0.0 <= cfg.alloc_param_exp <= 1.0):
        raise ValueError(f"alloc_param_exp must be in [0, 1], got {cfg.alloc_param_exp}")
    if cfg.ldlq_damp <= 0.0:
        raise ValueError(f"ldlq_damp must be > 0, got {cfg.ldlq_damp}")
    if cfg.proxy_ldlq_mode not in ("ruiz_only", "graph_salience"):
        raise ValueError(f"proxy_ldlq_mode must be 'ruiz_only' or 'graph_salience', got {cfg.proxy_ldlq_mode!r}")
    if cfg.moe_subspace_rank < 0:
        raise ValueError(f"moe_subspace_rank must be >= 0, got {cfg.moe_subspace_rank}")
    if not (0.0 <= cfg.stein_alpha <= 1.5):
        raise ValueError(f"stein_alpha must be in [0, 1.5], got {cfg.stein_alpha}")

    # Law 10 (Guard #4 & #430 Guard #3): bf64 right-butterfly couples across 64-blocks -> cannot compose with block-LDLQ!
    if cfg.rotation in ("two_sided_bf64", "asym_h64_rbf64") and cfg.enable_proxy_ldlq:
        raise NonCompositionLawError(
            10,
            "NO_CANCELLING_TRANSFORMS",
            f"rotation={cfg.rotation!r} mixes across 64-blocks via P_stride and cannot compose "
            "with 64x64 block-local enable_proxy_ldlq=True (use rotation='two_sided_h64').",
        )

    if cfg.enable_subband_klt and cfg.enable_proxy_ldlq:
        raise NonCompositionLawError(
            10,
            "NO_CANCELLING_TRANSFORMS",
            "enable_subband_klt=True replaces right-side H_64 with empirical Q_sub and cannot compose "
            "with block-Hadamard enable_proxy_ldlq=True.",
        )

    # Law 10: disallow stacking global Hadamard on top of fixed Mode-C v2 preset H_32
    if cfg.base_codec == "mode_c_v2_preset" and cfg.rotation != "h32":
        raise NonCompositionLawError(
            10,
            "NO_CANCELLING_TRANSFORMS",
            f"base_codec='mode_c_v2_preset' has built-in block-local H_32; "
            f"cannot compose with rotation={cfg.rotation!r}.",
        )
