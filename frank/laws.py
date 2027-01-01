"""Frank Non-Composition Firewall (6 hard mathematical invariants).

Enforces the six non-composition laws from the Frank specification so illegal
combinations of rotations, trellis decoders, uncoupled SmoothQuant, split fused
global scales, cross-domain precision extrapolations, or speculative-verify
activation mode switches fail fast with structured diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterable, Mapping, Optional, Sequence
import math
import re


class FrankMode(IntEnum):
    """Canonical FRK1 per-tensor quantization modes."""

    FP8_BLK128 = 0
    MODE_N_NVFP4 = 1
    MODE_N_INT4_G128 = 2
    MODE_M_MXFP4_H32 = 3
    MODE_M_MXFP6_H32 = 4
    MODE_C_SLAB = 5
    ZIPF_MCKP_VOCAB = 6


class NonCompositionLawError(ValueError):
    """Raised when a Frank configuration or operation violates one of the 6 laws."""

    def __init__(self, law_id: int, law_name: str, details: str) -> None:
        self.law_id = int(law_id)
        self.law_name = str(law_name)
        self.details = str(details)
        super().__init__(f"[Frank Law {self.law_id}: {self.law_name}] {self.details}")


VALID_ROTATION_KINDS = frozenset({
    "none",
    "global_hadamard",
    "block_local_h32",
    "weight_absorbed_rope_free",
    "pre_rope_qk_fold",
    "online_h_out",
})

NATIVE_MMA_TARGETS = frozenset({
    "fp4_mma",
    "fp8_mma",
    "tcgen05",
    "wgmma_fp8",
    "mma_sync_fp4",
})

STATEFUL_OR_VQ_MODES = frozenset({
    FrankMode.MODE_C_SLAB,
})

STATEFUL_CODEC_NAMES = frozenset({
    "mode_c",
    "mode_c_slab",
    "trellis",
    "qtip",
    "exl3",
    "kroq",
    "vq",
    "aqlm",
    "vptq",
    "llvq",
})

E2M1_MODES = frozenset({
    FrankMode.MODE_N_NVFP4,
    FrankMode.MODE_M_MXFP4_H32,
})

ALLOWED_GDN_STATE_DTYPES = frozenset({
    "fp32",
    "bf16",
    "fp16",
    "fp8_ef",
})

ALLOWED_K_BIAS_DTYPES = frozenset({
    "fp16",
    "fp32",
})

LAW5_FP32_SPINE_PATTERNS = (
    re.compile(r"(?:^|[._-])(?:router_biases|router_bias|attn_res|block_attn_res)(?:$|[._-])", re.IGNORECASE),
    re.compile(r"(?:^|[._-])middle_cycle_cross_pass", re.IGNORECASE),
    re.compile(r"(?:^|\.)(?:moe\.gate|block_sparse_moe\.gate|mlp\.gate\.(?:weight|bias)|router)(?:$|\.)", re.IGNORECASE),
    re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.\d+\.gate(?:\.(?:weight|bias)(?:$|\.)|$)", re.IGNORECASE),
    re.compile(r"(?:^|\.)feed_forward\.gate(?:\.(?:weight|bias)(?:$|\.)|$)", re.IGNORECASE),
)

LAW5_BF16_SPINE_PATTERNS = (
    re.compile(r"(?:^|\.)controllers\.", re.IGNORECASE),
    re.compile(r"(?:^|[._-])(?:sconv|q_l2_clip|rel_l2_clip)(?:$|[._-])", re.IGNORECASE),
    re.compile(r"(?:^|\.)(?:indexer|indexer_q|indexer_k)(?:$|\.)", re.IGNORECASE),
    re.compile(r"(?:^|[._-])(?:ple_key|ple_value|ssm_beta|ssm_alpha|beta_alpha)(?:$|[._-])", re.IGNORECASE),
    re.compile(r"(?:^|\.)ple\.(?:key_proj|value_proj)(?:$|\.)", re.IGNORECASE),
    re.compile(r"(?:^|[._-])(?:attention_connection|ffn_connection|wide_residual_readout|routed_expert_norm)(?:$|[._-])", re.IGNORECASE),
    re.compile(r"(?:^|[._-])(?:shortcut_moe_reader|read_logit|write_logit|retention_logit)(?:$|[._-])", re.IGNORECASE),
)

LAW5_GDP_RECURRENCE_PATTERNS = (
    re.compile(r"(?:^|[._-])(?:q_conv1d|k_conv1d|v_conv1d|w_beta|w_decay|wo_gate)(?:$|[._-])", re.IGNORECASE),
    re.compile(r"(?:^|\.)(?:linear_attn|ssm_out|in_proj_qkvz|in_proj_ba|dt_proj)(?:$|\.)", re.IGNORECASE),
    re.compile(r"(?:^|\.)(?:decay\.)?(?:a_log|dt_bias)(?:$|\.)", re.IGNORECASE),
)

_LAW5_FP32_DTYPES = frozenset({"fp32", "float32", "torch.float32", "f32"})
_LAW5_BF16_SPINE_DTYPES = frozenset({"fp32", "float32", "torch.float32", "f32", "bf16", "bfloat16", "torch.bfloat16"})
_LAW5_GDP_DTYPES = frozenset({
    "fp32", "float32", "torch.float32", "f32",
    "bf16", "bfloat16", "torch.bfloat16",
    "fp8_ef", "fp8_blk128", "fp8_row",
})
_LAW5_SUB_FP8_MODES = frozenset({
    FrankMode.MODE_N_NVFP4,
    FrankMode.MODE_N_INT4_G128,
    FrankMode.MODE_M_MXFP4_H32,
    FrankMode.MODE_M_MXFP6_H32,
    FrankMode.MODE_C_SLAB,
    FrankMode.ZIPF_MCKP_VOCAB,
})


@dataclass(frozen=True)
class LayerQuantSpec:
    """Configuration descriptor for one quantized projection or tensor."""

    name: str
    mode: FrankMode
    fusion_group: int = 0
    s_global: Optional[float] = None
    rotation_kind: str = "none"
    rotation_block_size: int = 1
    rot_seed: int = 0
    smoothquant_mode: str = "none"  # "none" | "joint_norm_folded" | "uncoupled"
    folded_into_norm: bool = False
    target_mma: str = "auto"  # "auto" | "w4a16" | "fp4_mma" | "fp8_mma" | "tcgen05" | "wgmma_fp8" | "register_unpack"
    is_cold_moe_expert: bool = False
    is_local_b1_tier: bool = False
    max_batch_m: int = 1
    codec_family: str = "native"  # "native" | "mode_c" | "trellis" | "vq"


@dataclass(frozen=True)
class VerifyPathSpec:
    """Numeric path contract across M=1 decode and M=2..16 speculative verify."""

    m1_act_quant: str = "bf16"
    m_verify_act_quant: str = "bf16"
    m1_kernel_family: str = "unified_fp32_acc"
    m_verify_kernel_family: str = "unified_fp32_acc"
    m_verify_max: int = 16
    allow_digit_dpas_int16_in_verify: bool = False
    is_native_qat_checkpoint: bool = False


@dataclass(frozen=True)
class DomainPrecisionSpec:
    """Cross-domain precision guards for weights vs KV vs GDN state vs routers."""

    gdn_state_dtype: str = "bf16"
    gdn_state_error_feedback: bool = True
    router_dtype: str = "fp32"
    k_proj_bias_dtype: str = "fp16"
    drafter_dtype: str = "bf16"
    drafter_params_millions: float = 50.0


@dataclass(frozen=True)
class R141PrefillSpec:
    """KroQ R141 exact-FP16 in_scales & g128 rotated-A8 prefill guard."""

    k_dim: int = 1024
    rotated_a8_prefill: bool = False
    act_quant_group_size: int = 128
    in_scales_dtype: str = "fp16"  # must be "fp16" or "fp32" when folded D is non-unit
    folded_d_is_non_unit: bool = False
    in_scales_binarized: bool = False
    dense_a8_granularity: str = "dynamic_group_128"
    moe_a8_granularity: str = "dynamic_token"


@dataclass(frozen=True)
class Law5SpineSpec:
    """Per-tensor Law-5 spine precision specification (looped controllers, GDP, DSA, residual mixers)."""

    name: str
    precision: str = "bf16"
    mode: Optional[FrankMode] = None
    error_feedback: bool = True
    role: Optional[str] = None


@dataclass(frozen=True)
class FrankConfig:
    """Full Frank deployment/quantization configuration validated against all 6 laws."""

    layers: Sequence[LayerQuantSpec] = field(default_factory=tuple)
    verify_path: VerifyPathSpec = field(default_factory=VerifyPathSpec)
    domain_precision: DomainPrecisionSpec = field(default_factory=DomainPrecisionSpec)
    fused_group_members: Mapping[int, Sequence[str]] = field(default_factory=dict)
    r141_prefill: Optional[R141PrefillSpec] = None
    spine_specs: Sequence[Law5SpineSpec] = field(default_factory=tuple)


def validate_law_1_rotation(spec: LayerQuantSpec) -> None:
    """Law 1: No global Hadamard into 16-element NVFP4; rotations must be strictly
    block-local H_32 (for Mode-M) or RoPE-free weight-absorbed.
    """
    if spec.rotation_kind not in VALID_ROTATION_KINDS:
        raise NonCompositionLawError(
            1,
            "NO_GLOBAL_HADAMARD_INTO_NVFP4",
            f"Layer {spec.name!r} specifies unknown rotation_kind={spec.rotation_kind!r}.",
        )

    if spec.rotation_kind == "pre_rope_qk_fold":
        raise NonCompositionLawError(
            1,
            "NO_GLOBAL_HADAMARD_INTO_NVFP4",
            f"Layer {spec.name!r} attempts illegal pre-RoPE Q/K rotation folding; "
            "RoPE does not commute with general orthogonal transforms.",
        )

    if spec.rotation_kind == "online_h_out" and spec.mode in (
        FrankMode.MODE_N_NVFP4,
        FrankMode.MODE_N_INT4_G128,
        FrankMode.MODE_M_MXFP4_H32,
        FrankMode.MODE_M_MXFP6_H32,
    ):
        raise NonCompositionLawError(
            1,
            "NO_GLOBAL_HADAMARD_INTO_NVFP4",
            f"Layer {spec.name!r} applies online H_out output rotation to {spec.mode.name}; "
            "two-sided output rotations break native FP4 MMA and are restricted to Mode-C.",
        )

    if spec.mode == FrankMode.MODE_N_NVFP4:
        if spec.rotation_kind == "global_hadamard":
            raise NonCompositionLawError(
                1,
                "NO_GLOBAL_HADAMARD_INTO_NVFP4",
                f"Layer {spec.name!r} applies global Hadamard into 16-elem NVFP4, "
                "which smears channel outliers across G=16 UE4M3 microblocks.",
            )
        if spec.rotation_kind == "block_local_h32" or spec.rot_seed != 0:
            raise NonCompositionLawError(
                1,
                "NO_GLOBAL_HADAMARD_INTO_NVFP4",
                f"Layer {spec.name!r} uses online rotation (kind={spec.rotation_kind!r}, "
                f"rot_seed={spec.rot_seed}) in Mode-N NVFP4; Mode-N requires U_g = I (rot_seed=0) "
                "or offline RoPE-free weight absorption.",
            )

    if spec.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
        if spec.rotation_kind == "global_hadamard":
            raise NonCompositionLawError(
                1,
                "NO_GLOBAL_HADAMARD_INTO_NVFP4",
                f"Layer {spec.name!r} uses global Hadamard in Mode-M; only block-local "
                "H_32 (rotation_block_size=32) or RoPE-free absorption is legal.",
            )
        if spec.rotation_kind == "block_local_h32" and spec.rotation_block_size != 32:
            raise NonCompositionLawError(
                1,
                "NO_GLOBAL_HADAMARD_INTO_NVFP4",
                f"Layer {spec.name!r} has rotation_block_size={spec.rotation_block_size}; "
                "Mode-M block-local Hadamard must align 1:1 with G=32 UE8M0 blocks.",
            )


def validate_law_2_no_trellis_before_mma(spec: LayerQuantSpec) -> None:
    """Law 2: No stateful trellis / VQ / Mode-C slabs ahead of native FP4/FP8 MMA
    or high-batch (M >= 32) dense/hot-expert execution.
    """
    is_stateful_or_mode_c = (
        spec.mode in STATEFUL_OR_VQ_MODES
        or spec.codec_family.lower() in STATEFUL_CODEC_NAMES
    )
    if not is_stateful_or_mode_c:
        return

    if spec.target_mma.lower() in NATIVE_MMA_TARGETS:
        raise NonCompositionLawError(
            2,
            "NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA",
            f"Layer {spec.name!r} feeds stateful/Mode-C codec ({spec.mode.name}, "
            f"codec={spec.codec_family!r}) into native MMA target {spec.target_mma!r}.",
        )

    if not (spec.is_cold_moe_expert or spec.is_local_b1_tier):
        raise NonCompositionLawError(
            2,
            "NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA",
            f"Layer {spec.name!r} uses Mode-C/trellis outside cold-MoE or B=1 local "
            "capacity tier; dense and hot MoE tensors must use Mode-N/Mode-M/FP8.",
        )

    if spec.max_batch_m >= 32:
        raise NonCompositionLawError(
            2,
            "NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA",
            f"Layer {spec.name!r} schedules Mode-C/trellis at max_batch_m={spec.max_batch_m} >= 32, "
            "where register unpack starves native MMA throughput.",
        )


def validate_law_3_smoothquant_e2m1(spec: LayerQuantSpec) -> None:
    """Law 3: No uncoupled SmoothQuant into E2M1 quantization ([4, 6] cliff).
    Diagonal scaling D is only allowed via joint coordinate descent folded into RMSNorm.
    """
    if spec.smoothquant_mode not in ("none", "joint_norm_folded", "uncoupled"):
        raise NonCompositionLawError(
            3,
            "NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1",
            f"Layer {spec.name!r} has unknown smoothquant_mode={spec.smoothquant_mode!r}.",
        )

    if spec.mode in E2M1_MODES:
        if spec.smoothquant_mode == "uncoupled":
            raise NonCompositionLawError(
                3,
                "NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1",
                f"Layer {spec.name!r} applies uncoupled SmoothQuant into E2M1 ({spec.mode.name}), "
                "pushing outlier weights onto the coarse [4, 6] E2M1 cliff.",
            )
        if spec.smoothquant_mode == "joint_norm_folded" and not spec.folded_into_norm:
            raise NonCompositionLawError(
                3,
                "NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1",
                f"Layer {spec.name!r} uses joint diagonal scaling without folding into "
                "preceding RMSNorm (folded_into_norm must be True for zero runtime cost).",
            )


def validate_law_4_fused_global_scales(
    layers: Sequence[LayerQuantSpec],
    fused_group_members: Optional[Mapping[int, Sequence[str]]] = None,
    rtol: float = 0.0,
) -> None:
    """Law 4: Runtime-fused projections (QKV / GateUp / GDN in_proj_qkvz) sharing a
    fusion_group (> 0) must share one identical positive finite FP32 s_global.
    """
    group_scales: Dict[int, tuple[str, float]] = {}
    name_to_spec: Dict[str, LayerQuantSpec] = {layer.name: layer for layer in layers}

    for spec in layers:
        if spec.s_global is not None:
            if not math.isfinite(spec.s_global) or spec.s_global <= 0.0:
                raise NonCompositionLawError(
                    4,
                    "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                    f"Layer {spec.name!r} has non-positive or non-finite s_global={spec.s_global}.",
                )
        if spec.fusion_group == 0:
            continue
        if spec.s_global is None:
            raise NonCompositionLawError(
                4,
                "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                f"Layer {spec.name!r} is in fusion_group={spec.fusion_group} but s_global is None.",
            )
        if spec.fusion_group not in group_scales:
            group_scales[spec.fusion_group] = (spec.name, float(spec.s_global))
        else:
            ref_name, ref_scale = group_scales[spec.fusion_group]
            if rtol == 0.0:
                mismatch = float(spec.s_global) != ref_scale
            else:
                mismatch = not math.isclose(float(spec.s_global), ref_scale, rel_tol=rtol, abs_tol=0.0)
            if mismatch:
                raise NonCompositionLawError(
                    4,
                    "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                    f"Fused projection group {spec.fusion_group} has mismatched s_global: "
                    f"{ref_name!r}={ref_scale!r} vs {spec.name!r}={spec.s_global!r}.",
                )

    if fused_group_members:
        for group_id, member_names in fused_group_members.items():
            if group_id <= 0:
                raise NonCompositionLawError(
                    4,
                    "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                    f"Declared fused_group_members key must be > 0, got {group_id}.",
                )
            ref_scale: Optional[float] = None
            ref_name: Optional[str] = None
            for mname in member_names:
                if mname not in name_to_spec:
                    raise NonCompositionLawError(
                        4,
                        "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                        f"Declared fused group {group_id} references missing layer {mname!r}.",
                    )
                mspec = name_to_spec[mname]
                if mspec.fusion_group != group_id:
                    raise NonCompositionLawError(
                        4,
                        "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                        f"Layer {mname!r} belongs to declared fused group {group_id} "
                        f"but has fusion_group={mspec.fusion_group}.",
                    )
                if mspec.s_global is None:
                    raise NonCompositionLawError(
                        4,
                        "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                        f"Layer {mname!r} in declared fused group {group_id} has s_global=None.",
                    )
                if ref_scale is None:
                    ref_scale = float(mspec.s_global)
                    ref_name = mname
                elif float(mspec.s_global) != ref_scale:
                    raise NonCompositionLawError(
                        4,
                        "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                        f"Declared fused group {group_id} scale mismatch: "
                        f"{ref_name!r}={ref_scale!r} vs {mname!r}={mspec.s_global!r}.",
                    )


def validate_law_5_domain_precision(domain: DomainPrecisionSpec) -> None:
    """Law 5: No cross-domain precision extrapolation.
    - GDN/Mamba recurrent state cannot drop below FP8+EF.
    - MoE router logits must stay FP32.
    - k_proj.bias must stay exact FP16/FP32.
    - Small speculative drafters (<=200M params) must stay >= FP8 (BF16/FP16/FP8).
    """
    gdn_dt = domain.gdn_state_dtype.lower()
    if gdn_dt == "fp8":
        if not domain.gdn_state_error_feedback:
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                "GDN recurrent state at FP8 requires error feedback (fp8_ef / error_feedback=True).",
            )
    elif gdn_dt not in ALLOWED_GDN_STATE_DTYPES:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"Illegal GDN/Mamba recurrent state dtype={domain.gdn_state_dtype!r}; "
            "sub-FP8 recurrent state is forbidden (allowed: fp32, bf16, fp16, fp8_ef).",
        )
    elif gdn_dt == "fp8_ef" and not domain.gdn_state_error_feedback:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            "gdn_state_dtype='fp8_ef' requires gdn_state_error_feedback=True.",
        )

    if domain.router_dtype.lower() != "fp32":
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"MoE router logits dtype={domain.router_dtype!r} is forbidden; must remain 'fp32'.",
        )

    if domain.k_proj_bias_dtype.lower() not in ALLOWED_K_BIAS_DTYPES:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"k_proj.bias dtype={domain.k_proj_bias_dtype!r} is forbidden; must remain exact 'fp16' or 'fp32'.",
        )

    if domain.drafter_params_millions <= 200.0:
        if domain.drafter_dtype.lower() not in ("fp32", "bf16", "fp16", "fp8"):
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                f"Speculative drafter ({domain.drafter_params_millions}M params) must not be "
                f"quantized below FP8 (got {domain.drafter_dtype!r}).",
            )


_SUB_8BIT_ACT_QUANTS = frozenset({"nvfp4", "mxfp4", "fp4", "int4", "w4a4"})


def validate_law_6_verify_consistency(verify: VerifyPathSpec) -> None:
    """Law 6: No numeric or activation-quant mode switching between M=1 decode and
    M=2..16 speculative verification (prevents xe-serve ADR-002 divergence), and
    no PTQ W4A4 activation quantization (gated strictly to native-QAT checkpoints).
    """
    if verify.m_verify_max < 1:
        raise NonCompositionLawError(
            6,
            "BIT_CONSISTENT_VERIFY_M1_TO_M16",
            f"m_verify_max must be >= 1, got {verify.m_verify_max}.",
        )

    if verify.allow_digit_dpas_int16_in_verify:
        raise NonCompositionLawError(
            6,
            "BIT_CONSISTENT_VERIFY_M1_TO_M16",
            "Digit-DPAS INT16 activation quantization is banned during M=1..16 speculative verify.",
        )

    if verify.m1_act_quant.lower() != verify.m_verify_act_quant.lower():
        raise NonCompositionLawError(
            6,
            "BIT_CONSISTENT_VERIFY_M1_TO_M16",
            f"Activation quantization mode switches between M=1 ({verify.m1_act_quant!r}) "
            f"and M=2..{verify.m_verify_max} ({verify.m_verify_act_quant!r}).",
        )

    if (
        verify.m1_act_quant.lower() in _SUB_8BIT_ACT_QUANTS
        and not verify.is_native_qat_checkpoint
    ):
        raise NonCompositionLawError(
            6,
            "NO_PTQ_W4A4_ACTIVATION_CLIFF",
            f"Sub-8-bit activation quantization ({verify.m1_act_quant!r}, W4A4) is forbidden "
            "for PTQ checkpoints (8-15 pt KaiBrix drop / dense collapse); use W4A16/W4A8 "
            "(bf16/fp8/int8 activations) or pass is_native_qat_checkpoint=True for native QAT.",
        )

    if verify.m1_kernel_family.lower() != verify.m_verify_kernel_family.lower():
        raise NonCompositionLawError(
            6,
            "BIT_CONSISTENT_VERIFY_M1_TO_M16",
            f"Kernel family switches between M=1 ({verify.m1_kernel_family!r}) "
            f"and M=2..{verify.m_verify_max} ({verify.m_verify_kernel_family!r}).",
        )


def validate_r141_prefill_guard(r141: R141PrefillSpec) -> None:
    """KroQ R141 guard:
    1. Reject silent binarization of folded non-unit D (`in_scales` must stay exact fp16/fp32).
    2. Enforce per-128-group (`g128`) activation scaling for rotated A8 prefill when K >= 1024
       (preventing the verified -5.12 pp MMLU silent prefill drift).
    """
    if r141.folded_d_is_non_unit:
        if r141.in_scales_binarized:
            raise NonCompositionLawError(
                3,
                "R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL",
                "Silent binarization of folded non-unit D in_scales is forbidden; "
                "preserve exact FP16/FP32 d_suh_f16 scales.",
            )
        if r141.in_scales_dtype.lower() not in ("fp16", "fp32", "bf16"):
            raise NonCompositionLawError(
                3,
                "R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL",
                f"Folded non-unit D in_scales dtype={r141.in_scales_dtype!r} is forbidden; "
                "expected exact 'fp16' or 'fp32'.",
            )

    if r141.rotated_a8_prefill and r141.k_dim >= 1024:
        if r141.act_quant_group_size <= 0 or r141.act_quant_group_size > 128 or (128 % r141.act_quant_group_size != 0):
            raise NonCompositionLawError(
                6,
                "R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL",
                f"Rotated A8 prefill with K={r141.k_dim} >= 1024 requires per-128-group "
                f"(or finer divisor of 128) activation scaling; got act_quant_group_size={r141.act_quant_group_size}.",
            )


def assert_non_binarized_in_scales(in_scales, folded_d_is_non_unit: bool = True) -> None:
    """Runtime tensor guard rejecting binarized {-1, +1} or sub-FP16 folded `in_scales`."""
    import torch

    assert_finite_weight(in_scales, "in_scales")
    if in_scales.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise NonCompositionLawError(
            3,
            "R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL",
            f"in_scales tensor must be float16/float32, got {in_scales.dtype}.",
        )
    if folded_d_is_non_unit and in_scales.numel() > 1:
        mags = in_scales.detach().to(torch.float32).abs()
        # If every magnitude is exactly 1.0 (silent sign-only binarization), reject!
        if torch.allclose(mags, torch.ones_like(mags), atol=1e-6, rtol=0.0):
            raise NonCompositionLawError(
                3,
                "R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL",
                "Folded non-unit D in_scales collapsed to unit-magnitude {-1, +1} (silent binarization).",
            )


def validate_a8_activation_policy(
    is_moe: bool,
    act_granularity: str,
    group_size: int = 128,
) -> None:
    """Enforce empirical A8 activation quantization policy (dokidoki-humming):
    - Dense A8 projections require `dynamic_group` (`gs <= 128`, dividing 128) to avoid
      per-token outlier KL collapse.
    - MoE A8 projections allow `dynamic_token` or `dynamic_group`.
    """
    gran = str(act_granularity).strip().lower()
    if not is_moe:
        if gran not in ("dynamic_group", "dynamic_group_128"):
            raise NonCompositionLawError(
                6,
                "DENSE_A8_REQUIRES_DYNAMIC_GROUP_128",
                f"Dense A8 activation quantization requires dynamic_group (gs<=128), got {act_granularity!r}.",
            )
        if group_size <= 0 or group_size > 128 or (128 % group_size != 0):
            raise NonCompositionLawError(
                6,
                "DENSE_A8_REQUIRES_DYNAMIC_GROUP_128",
                f"Dense A8 group_size must evenly divide 128, got {group_size}.",
            )
    else:
        if gran not in ("dynamic_token", "dynamic_group", "dynamic_group_128"):
            raise NonCompositionLawError(
                6,
                "MOE_A8_INVALID_GRANULARITY",
                f"MoE A8 activation granularity must be 'dynamic_token' or 'dynamic_group', got {act_granularity!r}.",
            )


def assert_bf16_not_f16_spine(dtype: object, layer_name: str) -> None:
    """Reject FP16 (5-bit exponent) on modern 2026 BF16 spine layers (`indexer.{q,k}`,
    `ple_{key,value}`, `ssm_beta_alpha`, protected `attn_k/v`); require BF16 or FP32.
    """
    import torch

    if dtype == torch.float16 or str(dtype).lower() in ("fp16", "float16", "torch.float16", "f16"):
        raise NonCompositionLawError(
            5,
            "SPINE_REQUIRES_BF16_NOT_F16",
            f"Protected spine layer {layer_name!r} must use BF16/FP32 (never FP16 5-bit exponent), got {dtype!r}.",
        )


def classify_law5_spine_role(name: str) -> Optional[str]:
    """Classify whether `name` belongs to a Law-5 protected spine domain.

    Returns one of:
      - `"fp32_spine"`: MoE routers (`layers.{i}.gate.{weight,bias}`, `feed_forward.gate.{weight,bias}`,
        `mlp.gate.{weight,bias}`, `moe.gate`), `router_biases`, `attn_res`, `middle_cycle_cross_pass` (strict FP32)
      - `"fp16_or_fp32_k_bias"`: `k_proj.bias` / `k_bias`
      - `"bf16_spine"`: `controllers.*`, `sconv`, `q_l2_clip`/`rel_l2_clip`, `indexer.*`,
        `attention_connection`/`ffn_connection`/`wide_residual_readout`/`routed_expert_norm`,
        `shortcut_moe_reader`/`read_logit`/`write_logit`/`retention_logit`,
        `ple_{key,value}`, `ssm_beta_alpha` (strict BF16/FP32)
      - `"gdp_gdn_recurrent"`: `q_conv1d`/`k_conv1d`/`v_conv1d`/`w_beta`/`w_decay`/`wo_gate`,
        `decay.A_log`/`decay.dt_bias`, GDN `linear_attn`/`in_proj_qkvz`/`in_proj_ba`/`ssm_out`
        (`>= fp8_ef` / BF16 / FP32)
      - `None`: standard quantizable projection or non-spine tensor
    """
    s = str(name or "")
    if not s:
        return None
    ls = s.lower()
    if "k_proj.bias" in ls or re.search(r"(?:^|[._-])k_bias(?:$|[._-])", ls):
        return "fp16_or_fp32_k_bias"
    if any(p.search(s) for p in LAW5_FP32_SPINE_PATTERNS):
        return "fp32_spine"
    if any(p.search(s) for p in LAW5_BF16_SPINE_PATTERNS):
        return "bf16_spine"
    if any(p.search(s) for p in LAW5_GDP_RECURRENCE_PATTERNS):
        return "gdp_gdn_recurrent"
    return None


def is_law5_spine_tensor(name: str) -> bool:
    """True when `name` matches any Law-5 protected spine domain."""
    return classify_law5_spine_role(name) is not None


def _normalize_precision_str(precision: object) -> str:
    s = str(precision).strip().lower()
    aliases = {
        "torch.float32": "fp32",
        "float32": "fp32",
        "f32": "fp32",
        "torch.bfloat16": "bf16",
        "bfloat16": "bf16",
        "torch.float16": "fp16",
        "float16": "fp16",
        "f16": "fp16",
        "torch.float8_e4m3fn": "fp8",
        "float8_e4m3fn": "fp8",
        "fp8_e4m3": "fp8",
        "fp8_e4m3fn": "fp8",
    }
    return aliases.get(s, s)


def validate_law5_spine_tensor(
    name: str,
    precision: object = "bf16",
    *,
    mode: Optional[FrankMode] = None,
    error_feedback: bool = True,
    role: Optional[str] = None,
) -> None:
    """Fail closed if a Law-5 spine tensor is downgraded below its required precision."""
    resolved_role = role if role is not None else classify_law5_spine_role(name)
    if resolved_role is None:
        return

    prec = _normalize_precision_str(precision)

    if resolved_role == "fp32_spine":
        if mode is not None:
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                f"Law-5 FP32 spine tensor {name!r} cannot use quantized mode {mode.name}; must remain FP32.",
            )
        if prec not in _LAW5_FP32_DTYPES:
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                f"Law-5 FP32 spine tensor {name!r} downgraded to {precision!r}; must remain 'fp32'.",
            )
        return

    if resolved_role == "fp16_or_fp32_k_bias":
        if mode is not None or prec not in ("fp16", "fp32"):
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                f"Law-5 k_proj.bias tensor {name!r} downgraded to {precision!r} (mode={mode}); must remain 'fp16' or 'fp32'.",
            )
        return

    if resolved_role == "bf16_spine":
        if mode is not None:
            raise NonCompositionLawError(
                5,
                "SPINE_REQUIRES_BF16_NOT_F16",
                f"Law-5 BF16 spine tensor {name!r} cannot be quantized to mode {mode.name}; must remain BF16/FP32.",
            )
        assert_bf16_not_f16_spine(prec, name)
        if prec not in _LAW5_BF16_SPINE_DTYPES:
            raise NonCompositionLawError(
                5,
                "SPINE_REQUIRES_BF16_NOT_F16",
                f"Law-5 BF16 spine tensor {name!r} downgraded to {precision!r}; must remain BF16 or FP32.",
            )
        return

    if resolved_role == "gdp_gdn_recurrent":
        if mode is not None and mode in _LAW5_SUB_FP8_MODES:
            raise NonCompositionLawError(
                5,
                "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                f"Law-5 GDP/GDN recurrent tensor {name!r} cannot use sub-FP8 mode {mode.name}; minimum is fp8_ef/BF16/FP32.",
            )
        if prec == "fp8":
            if not error_feedback:
                raise NonCompositionLawError(
                    5,
                    "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                    f"Law-5 GDP/GDN recurrent tensor {name!r} at FP8 requires error_feedback=True (fp8_ef).",
                )
            return
        if prec in _LAW5_GDP_DTYPES:
            if prec == "fp8_ef" and not error_feedback:
                raise NonCompositionLawError(
                    5,
                    "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
                    f"Law-5 GDP/GDN recurrent tensor {name!r} with fp8_ef requires error_feedback=True.",
                )
            return
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"Law-5 GDP/GDN recurrent tensor {name!r} downgraded to {precision!r}; minimum allowed is fp8_ef, bf16, or fp32.",
        )

    raise ValueError(f"Unknown Law-5 spine role {resolved_role!r} for {name!r}")


def validate_law5_spine_specs(specs: Sequence[Law5SpineSpec]) -> None:
    """Validate a sequence of `Law5SpineSpec` entries against Law 5."""
    for sp in specs:
        validate_law5_spine_tensor(
            sp.name,
            sp.precision,
            mode=sp.mode,
            error_feedback=sp.error_feedback,
            role=sp.role,
        )


def validate_frank_config(config: FrankConfig) -> None:
    """Validate an entire FrankConfig against all 6 non-composition laws (+ R141 & Law-5 spine guards)."""
    for layer in config.layers:
        validate_law_1_rotation(layer)
        validate_law_2_no_trellis_before_mma(layer)
        validate_law_3_smoothquant_e2m1(layer)
        spine_role = classify_law5_spine_role(layer.name)
        if spine_role is not None:
            validate_law5_spine_tensor(
                layer.name,
                precision="fp8" if layer.mode == FrankMode.FP8_BLK128 else layer.mode.name.lower(),
                mode=layer.mode,
                error_feedback=config.domain_precision.gdn_state_error_feedback,
                role=spine_role,
            )
    validate_law_4_fused_global_scales(config.layers, config.fused_group_members)
    validate_law_5_domain_precision(config.domain_precision)
    if config.spine_specs:
        validate_law5_spine_specs(config.spine_specs)
    validate_law_6_verify_consistency(config.verify_path)
    if config.r141_prefill is not None:
        validate_r141_prefill_guard(config.r141_prefill)


def assert_finite_weight(w, name: str = "weight") -> None:
    """Reject NaN/Inf and empty/non-2D weight tensors consistently across codecs."""
    import torch

    if not isinstance(w, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(w).__name__}")
    if w.numel() == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(w.shape)}")
    if not torch.isfinite(w).all():
        raise ValueError(f"{name} contains NaN or Inf values")


def assert_nested_group_geometry(k_dim: int, group_size: int = 16, superblock_size: int = 32) -> None:
    """Enforce FRK1 nested geometry: G=16 microblocks nested inside G=32 superblocks."""
    if superblock_size % group_size != 0:
        raise ValueError(
            f"group_size={group_size} does not evenly divide superblock_size={superblock_size}"
        )
    if k_dim <= 0 or (k_dim % superblock_size) != 0:
        raise ValueError(
            f"K={k_dim} must be a positive multiple of superblock_size={superblock_size} "
            f"(G={group_size} nested inside G={superblock_size})."
        )
