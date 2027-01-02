"""VRAM-Tier Downward-Only Quantization Ladder Solver (v2) for Frank (FRK1) + ManifoldKV.

Architectural Principle (strictly downward-only from the `nl` ceiling):
  - `nl` (`near-lossless`) is the STRICT top ceiling of Frank's quant ladder. Every rung
    steps strictly monotonically DOWN in bpw/VRAM from `nl`. Above `nl`, official FP8
    checkpoints already own the 8-bit slot.
  - Primary downward quantization ladder steps through pure-VRAM quantized tiers BEFORE
    considering any CPU weight offloading:
      `nl` (~4.9-5.7 bpw) -> `compact` (~3.3-3.9 bpw) -> `q2` (~2.0-2.8 bpw) -> `q2-xs` (~1.5-2.3 bpw).
  - Each deduplicated artifact (`nl/`, `compact/`, `q2/`, `q2-xs/`) has a single fixed
    `effective_gpu_bpw` derived from its full LM core payload & parameters (invariant across
    GPU VRAM brackets).
  - Lower VRAM brackets (`16 / 12 / 8 GB`, and `32 GB` for 95B `Mistral 5 Nano`) stay
    100% IN VRAM at full GPU speed; host/CPU offload is reserved for genuinely host-resident
    tables (`Qwen4` GateRQ 4-bit Engram/PLE via `FRANK_HOST_MMAP_PLE=1`) or explicit fallback
    when a model physically exceeds GPU VRAM even at `q2-xs`.

Exact VRAM Budget Ledger (enforcing `usable_vram = gpu_memory_utilization * vram_gb`):
    W_gpu(artifact, lm_head_mode, offload_embed, moe_cache_frac, cpu_offload_layers)
      + Comp_gpu(svd_rank)
      + V_gpu(offload_vision)          # BF16 (nl/compact) or NVFP4 linear (q2/q2-xs)
      + E_gpu(offload_engram_ple)      # GateRQ 4-bit host-mmap -> 0 B GPU
      + KV_gpu(B, ctx, kv_mode)        # exact full-attn + SWA-capped min(ctx, sliding_window)
      + GDN_gpu(B)                     # Law-5 BF16 recurrent state
      + D_gpu(unispec_drafter)
      + WS_gpu(B)                      # in-pool activation/CUDA-graph scratchpad
      <= gpu_memory_utilization * VRAM_bytes

Downward pure-VRAM priority order:
  1. Host-resident Engram/PLE (`FRANK_HOST_MMAP_PLE=1`) + pure-VRAM weight tiers with ALL LM
     weights and embeddings IN VRAM (`o_emb=False`): `nl -> compact -> q2 -> q2-xs`.
  2. Architecture-aware legal KV stepping:
     - Low-H_kv (<= 2) dense/SWA models (e.g. Muse-30B): `bf16 -> fp8` ONLY by default!
       Never default below `fp8` KV (sub-FP8 KV causes severe quality cliffs on H_kv <= 2).
     - Hybrid GDN/QSA MoE or H_kv > 2 models (e.g. Qwen4): `bf16 -> fp8 -> manifold_4b4b
       -> manifold_4b3b`.
  3. Optional vision offload (`--language-model-only`) before stepping down weight bpw, and
     untied `embed_tokens` offload only if no pure-VRAM tier fits with `o_emb=False`.
  4. Explicit runtime offload fallback ONLY when a model physically exceeds VRAM even at
     `q2-xs` (e.g. 95B `Mistral 5 Nano` on <= 24 GB via `--expert-vram-slots --moe-cpu-cold auto`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import functools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GIB = 1024 ** 3
MIB = 1024 ** 2

# Exact effective bytes-per-parameter (verified directly against real FRK1 headers).
BYTES_PER_PARAM: Dict[str, float] = {
    "fp32": 4.0000,
    "bf16": 2.0000,
    "fp8": 1.0020,         # FP8 E4M3 payload (1.0) + FP32 row scales + 4KiB align
    "mxfp6": 0.7850,       # 6b payload + 8b UE8M0 / 32 (6.25 bpw) + align
    "nvfp4": 0.5628,       # 4b E2M1 + 8b E4M3 / 16 (4.50 bpw = 0.5625) + align
    "mxfp4": 0.5320,       # 4b E2M1 + 8b UE8M0 / 32 (4.25 bpw = 0.53125) + align
    "int4": 0.5160,        # 4b uint4b8 + FP16 / 128 (4.125 bpw) + align
    "mode_c_n150": 0.4075, # 3.260 bpw Mode-C v2 H_32 3b G=32
    "mode_c_n148": 0.3919, # 3.135 bpw Mode-C v2 H_32 3b G=64
    "mode_c_n132": 0.2825, # 2.260 bpw Mode-C v2 H_32 2b G=32
    "mode_c_n130": 0.2669, # 2.135 bpw Mode-C v2 H_32 2b G=64
    "mode_c_n128": 0.2200, # 1.760 bpw Mode-C v2 H_32 1.58b ternary G=64
    "mode_c_n48": 0.3760,  # 3.008 bpw Mode-C 0x3600 slab (exact measured)
    "mode_c_n44": 0.3450,  # 2.758 bpw Mode-C 0x3600 slab (exact measured)
    "mode_c_n42": 0.3294,  # 2.635 bpw Mode-C 0x3600 slab
    "mode_c_n40": 0.3137,  # 2.510 bpw Mode-C 0x3600 slab
    "mode_c_n36": 0.2825,  # 2.260 bpw Mode-C 0x3600 slab
    "mode_c_n34": 0.2669,  # 2.135 bpw Mode-C 0x3600 slab
    "mode_c_n32": 0.2512,  # 2.010 bpw Mode-C 0x3600 slab
    "mode_c_n28": 0.2200,  # 1.760 bpw Mode-C 0x3600 slab
    "mode_c_n24": 0.1888,  # 1.510 bpw Mode-C 0x3600 slab
    "engram_4bit": 0.5157, # GateRQ 4-bit row-quantized Engram/PLE (host mmap)
}

# KV cache presets ordered from highest fidelity to highest compression.
# Tuple: (name, k_bits, v_bits, scale_and_sink_overhead, quality_rank, needs_manifold_kv)
KV_MODES: Tuple[Tuple[str, float, float, float, float, bool], ...] = (
    ("bf16", 16.0, 16.0, 0.00, 1.00, False),
    ("fp8", 8.0, 8.0, 0.02, 0.96, False),
    ("manifold_4b4b", 4.0, 4.0, 0.06, 0.93, True),
    ("manifold_4b3b", 4.0, 3.0, 0.06, 0.90, True),
    ("manifold_3b3b", 3.0, 3.0, 0.07, 0.85, True),
    ("manifold_4b2b", 4.0, 2.0, 0.07, 0.78, True),
    ("manifold_s4d_2b2b", 2.0, 2.0, 0.10, 0.68, True),
)

DEFAULT_VRAM_TIERS_GB: Tuple[float, ...] = (48.0, 32.0, 24.0, 16.0, 12.0, 8.0)
DEFAULT_SERVE_BRACKETS_GB: Tuple[float, ...] = (32.0, 24.0, 16.0, 12.0, 8.0)
DEFAULT_VRAM_TIERS_LARGE: Tuple[float, ...] = (64.0, 48.0, 32.0, 24.0, 16.0, 12.0)
LARGE_MODEL_CORE_PARAMS_THRESHOLD: int = 40_000_000_000
ARTIFACT_DEDUP_MIN_SAVINGS_GIB: float = 2.5
VALID_LM_HEAD_MODES: Tuple[str, ...] = ("zipf_native", "vllm_bf16_dequant")


@dataclass(frozen=True)
class ModelArchitectureProfile:
    """Exact parameter & KV geometry needed to solve VRAM-tier recipes without loading weights."""

    name: str
    model_type: str
    num_layers: int
    num_full_attn_layers: int
    num_gdn_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    max_context: int
    tie_word_embeddings: bool = False
    # Exact parameter breakdown (in number of scalar parameters)
    attn_params: int = 0
    spine_fp8_params: int = 0      # GDN/linear_attn + shared experts + L0/last edge MLP + mHC FP8
    spine_bf16_params: int = 0     # norms + BF16 spine/indexer/mHC + small biases
    interior_mlp_params: int = 0   # dense interior MLP OR routed MoE experts (L1..L-1)
    lm_head_params: int = 0
    embed_tokens_params: int = 0   # 0 if tied with lm_head
    engram_ple_params: int = 0     # Engram / PLE lookup tables (host-mmap eligible!)
    vision_params: int = 0         # Vision tower + projector (CPU-offloadable, BF16!)
    is_moe: bool = False
    num_experts: int = 0
    # Compensator geometry: linear count, average (N + K), and effective rank scale (e.g. 0.625 for 64/32 split)
    compensable_linear_count: int = 0
    compensable_avg_n_plus_k: int = 0
    # Optional MLA compressed KV latent dimension (kv_lora_rank + qk_rope_head_dim); 0 = standard GQA
    mla_latent_dim: int = 0
    # Recurrent GDN/SSM state elements per layer per sequence
    gdn_state_elems_per_layer: int = 0
    # Sliding-window attention (SWA) geometry (KV capped at min(ctx, sliding_window))
    num_swa_layers: int = 0
    sliding_window: int = 0
    # Optional FP32 spine params (e.g. Law-5 FP32 MoE routers)
    spine_fp32_params: int = 0
    # Effective mixed-rank multiplier for SVD compensators (down_proj=r, other MLPs=r/2 -> ~0.625)
    compensator_rank_scale: float = 1.0
    # Number of sensitive/edge 3D MoE layers kept in NVFP4 under `compact` layer-wise hybrid MoE
    compact_nvfp4_layers: int = 2

    @property
    def total_params(self) -> int:
        return (
            self.attn_params
            + self.spine_fp8_params
            + self.spine_bf16_params
            + self.spine_fp32_params
            + self.interior_mlp_params
            + self.lm_head_params
            + self.embed_tokens_params
            + self.engram_ple_params
            + self.vision_params
        )

    @property
    def lm_core_params(self) -> int:
        """All non-vision, non-Engram/PLE language model parameters."""
        return (
            self.attn_params
            + self.spine_fp8_params
            + self.spine_bf16_params
            + self.spine_fp32_params
            + self.interior_mlp_params
            + self.lm_head_params
            + self.embed_tokens_params
        )


def is_low_hkv_dense_or_swa(profile: ModelArchitectureProfile) -> bool:
    """True for dense/SWA models with <= 2 KV heads (e.g. Muse-30B), where <FP8 KV suffers severe cliffs."""
    return (not profile.is_moe) and (profile.num_kv_heads <= 2) and (profile.mla_latent_dim == 0)


def default_target_ctx(profile: ModelArchitectureProfile, vram_gb: float) -> int:
    """Practical default context length: min(max_context, 65536), or 32768 on <= 12 GB."""
    cap = 32768 if float(vram_gb) <= 12.0 else 65536
    return max(1, min(int(profile.max_context), cap))


def profile_from_hf_config(
    cfg: Mapping[str, Any],
    *,
    name: Optional[str] = None,
) -> ModelArchitectureProfile:
    """Derive exact parameter & KV geometry (including SWA/GDN/PLE/vision/Inkling2/NemoChonk) from HF config or Mistral params.json."""
    if "hybrid_layer_pattern" in cfg and "gdp" in cfg and isinstance(cfg.get("residual"), Mapping):
        from .arch_adapters import MistralParamsAdapter

        cfg = MistralParamsAdapter.to_hf_config_dict(cfg)

    text_cfg = cfg.get("text_config", cfg)
    vision_cfg = cfg.get("vision_config")

    model_type = str(text_cfg.get("model_type", cfg.get("model_type", "unknown"))).lower()
    if model_type in ("nemochonk", "nemochonk_text", "mistral_5_nano"):
        num_layers = int(text_cfg.get("num_blocks", text_cfg.get("num_hidden_layers", 40)))
        hidden_size = int(text_cfg.get("hidden_size", 3072))
        num_q_heads = int(text_cfg.get("num_attention_heads", 16))
        num_kv_heads = int(text_cfg.get("num_key_value_heads", 1))
        head_dim = int(text_cfg.get("head_dim", 256))
        vocab_size = int(text_cfg.get("vocab_size", 262144))
        max_ctx = int(text_cfg.get("max_position_embeddings", 262144) or 262144)
        tie_emb = bool(text_cfg.get("tie_word_embeddings", False))
        num_gdn_layers = int(text_cfg.get("num_gdp_layers", 32))
        num_full_attn_layers = int(text_cfg.get("num_dsa_layers", 8))
        num_moe_layers = int(text_cfg.get("num_moe_layers", 28))
        num_dense_layers = int(text_cfg.get("num_dense_ffn_layers", 4))
        num_experts = int(text_cfg.get("num_experts", text_cfg.get("moe_num_experts", 512)))
        exp_latent = int(text_cfg.get("moe_expert_latent_dim", 768))
        exp_hidden = int(text_cfg.get("moe_expert_hidden_dim", 4096))
        inter_size = int(text_cfg.get("intermediate_size", 12288))
        n_res = int(text_cfg.get("wide_residual_num_streams", 3))
        gdp_qk_h = int(text_cfg.get("gdp_n_qk_heads", 24))
        gdp_v_h = int(text_cfg.get("gdp_n_v_heads", 24))
        gdp_qk_d = int(text_cfg.get("gdp_qk_head_dim", 128))
        gdp_v_d = int(text_cfg.get("gdp_v_head_dim", 64))
        gdp_hh = int(text_cfg.get("gdp_num_householder", 3))
        gdp_q_dim = gdp_qk_h * gdp_qk_d
        gdp_k_dim = gdp_qk_h * gdp_hh * gdp_qk_d
        gdp_v_dim = gdp_v_h * gdp_hh * gdp_v_d
        gdp_out_dim = gdp_v_h * gdp_v_d
        gdp_params = num_gdn_layers * (
            (gdp_q_dim + gdp_k_dim + gdp_v_dim + 2 * gdp_out_dim + gdp_v_h + gdp_v_h * gdp_hh) * hidden_size
        )
        attn_params = num_full_attn_layers * (2 * num_q_heads * head_dim + 2 * num_kv_heads * head_dim) * hidden_size
        per_moe_routed = num_experts * (2 * exp_hidden * exp_latent)
        mtp_layers = int(text_cfg.get("mtp_num_hidden_layers", 0) or 0)
        l0_routed = per_moe_routed if num_moe_layers >= 1 else 0
        shared_params = (num_moe_layers + mtp_layers) * (2 * exp_hidden * hidden_size)
        dense_params = num_dense_layers * (2 * inter_size * hidden_size)
        routed_proj_params = (num_moe_layers + mtp_layers) * (2 * exp_latent * hidden_size)
        spine_fp8_params = gdp_params + shared_params + dense_params + routed_proj_params + l0_routed
        interior_mlp_params = max(0, (num_moe_layers - 1 + mtp_layers) * per_moe_routed)
        spine_fp32_params = (num_moe_layers + mtp_layers) * num_experts * hidden_size
        dsa_nh = int(text_cfg.get("dsa_n_heads", 32) or 32)
        dsa_hd = int(text_cfg.get("dsa_head_dim", 128) or 128)
        spine_bf16_params = (
            num_layers * 8 * hidden_size
            + num_full_attn_layers * (dsa_nh * dsa_hd + dsa_hd + dsa_nh) * hidden_size
            + num_layers * 6 * n_res
        )
        vision_params = 0
        if isinstance(vision_cfg, Mapping) and vision_cfg:
            v_h = int(vision_cfg.get("hidden_size", 1024) or 1024)
            v_i = int(vision_cfg.get("intermediate_size", v_h * 4) or (v_h * 4))
            v_l = int(vision_cfg.get("num_hidden_layers", vision_cfg.get("depth", 30)) or 30)
            vision_params = v_l * (4 * v_h * v_h + 2 * v_h * v_i)
        return ModelArchitectureProfile(
            name=name or str(cfg.get("_name_or_path", "Mistral-5-Nano")),
            model_type="nemochonk",
            num_layers=num_layers,
            num_full_attn_layers=num_full_attn_layers,
            num_gdn_layers=num_gdn_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            max_context=max_ctx,
            tie_word_embeddings=tie_emb,
            attn_params=attn_params,
            spine_fp8_params=spine_fp8_params,
            spine_bf16_params=spine_bf16_params,
            spine_fp32_params=spine_fp32_params,
            interior_mlp_params=interior_mlp_params,
            lm_head_params=vocab_size * hidden_size,
            embed_tokens_params=0 if tie_emb else vocab_size * hidden_size,
            engram_ple_params=0,
            vision_params=vision_params,
            is_moe=True,
            num_experts=num_experts,
            gdn_state_elems_per_layer=gdp_v_h * gdp_qk_d * gdp_v_d,
            compact_nvfp4_layers=2,
        )

    num_layers = int(text_cfg.get("num_hidden_layers", cfg.get("num_hidden_layers", 32)))
    hidden_size = int(text_cfg.get("hidden_size", cfg.get("hidden_size", 4096)))
    num_q_heads = int(text_cfg.get("num_attention_heads", cfg.get("num_attention_heads", 32)))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", cfg.get("num_key_value_heads", num_q_heads)))
    head_dim = int(text_cfg.get("head_dim", cfg.get("head_dim", hidden_size // max(1, num_q_heads))))
    vocab_size = int(text_cfg.get("vocab_size", cfg.get("vocab_size", 151936)))
    max_ctx = int(
        text_cfg.get("max_position_embeddings", text_cfg.get("model_max_length", cfg.get("max_position_embeddings", 131072)))
        or 131072
    )
    tie_emb = bool(text_cfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))
    sliding_window = int(text_cfg.get("sliding_window", text_cfg.get("sliding_window_size", cfg.get("sliding_window", 0))) or 0)

    if model_type in ("inkling2_loop", "inkling2_loop_text"):
        local_ids = text_cfg.get("local_layer_ids") or []
        num_swa_layers = len(local_ids) if isinstance(local_ids, list) and local_ids else max(0, num_layers - max(1, num_layers // 6))
        num_full_attn_layers = max(0, num_layers - num_swa_layers)
        num_gdn_layers = 0
        d_rel = int(text_cfg.get("d_rel", 16) or 16)
        q_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        attn_params = num_layers * (2 * q_dim + 2 * kv_dim + q_dim + num_q_heads * d_rel) * hidden_size
        num_experts = int(text_cfg.get("n_routed_experts", text_cfg.get("num_experts", 128)) or 128)
        inter_size = int(text_cfg.get("intermediate_size", 1152))
        per_layer_routed = 3 * num_experts * inter_size * hidden_size
        l0_protected = per_layer_routed if num_layers >= 1 else 0
        interior_mlp_params = max(0, (num_layers - 1) * per_layer_routed)
        loop_cfg = text_cfg.get("loop_config", {}) or {}
        c_start = int(loop_cfg.get("core_start", 6) or 6)
        c_end = int(loop_cfg.get("core_end", 18) or 18)
        gate_rank = int(loop_cfg.get("gate_rank", 64) or 64)
        n_loop_layers = max(0, min(num_layers, c_end) - max(0, c_start))
        ctrl_params = n_loop_layers * 4 * (gate_rank * 2 * hidden_size + 2 * hidden_size * gate_rank)
        spine_bf16_params = ctrl_params + num_layers * 8 * hidden_size
        spine_fp32_params = num_layers * num_experts * hidden_size + num_layers * 2 * hidden_size
        vision_params = 0
        if isinstance(vision_cfg, Mapping) and vision_cfg:
            v_h = int(vision_cfg.get("hidden_size", 1024) or 1024)
            v_i = int(round(v_h * float(vision_cfg.get("mlp_ratio", 4.0) or 4.0)))
            v_l = int(vision_cfg.get("num_hidden_layers", 23) or 23)
            proj_h = int(vision_cfg.get("projection_hidden_dim", 4096) or 4096)
            vision_params = v_l * (4 * v_h * v_h + 2 * v_h * v_i) + v_h * proj_h + proj_h * hidden_size
        return ModelArchitectureProfile(
            name=name or str(cfg.get("_name_or_path", "Inkling-2-Mini")),
            model_type="inkling2_loop",
            num_layers=num_layers,
            num_full_attn_layers=num_full_attn_layers,
            num_gdn_layers=0,
            hidden_size=hidden_size,
            num_attention_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            max_context=max_ctx,
            tie_word_embeddings=tie_emb,
            attn_params=attn_params,
            spine_fp8_params=l0_protected,
            spine_bf16_params=spine_bf16_params,
            spine_fp32_params=spine_fp32_params,
            interior_mlp_params=interior_mlp_params,
            lm_head_params=vocab_size * hidden_size,
            embed_tokens_params=0 if tie_emb else vocab_size * hidden_size,
            engram_ple_params=0,
            vision_params=vision_params,
            is_moe=True,
            num_experts=num_experts,
            num_swa_layers=num_swa_layers,
            sliding_window=sliding_window,
            compact_nvfp4_layers=3,
        )

    # Exact layer split: linear/GDN vs sliding-window attention (SWA) vs full softmax attention
    layer_types = text_cfg.get("layer_types")
    num_gdn_layers = 0
    num_swa_layers = 0
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        for lt in layer_types:
            lts = str(lt).lower()
            if any(k in lts for k in ("linear", "gdn", "deltanet", "mamba", "ssm")):
                num_gdn_layers += 1
            elif any(k in lts for k in ("sliding", "local", "swa")):
                num_swa_layers += 1
        num_full_attn_layers = max(0, num_layers - num_gdn_layers - num_swa_layers)
    else:
        full_interval = int(text_cfg.get("full_attention_interval", 0) or 0)
        swa_pattern = int(text_cfg.get("sliding_window_pattern", 0) or 0)
        use_swa = bool(text_cfg.get("use_sliding_window", False))
        if full_interval > 1 and any(k in model_type for k in ("qwen4", "gdn", "mamba", "jamba")):
            num_full_attn_layers = max(1, num_layers // full_interval)
            num_gdn_layers = num_layers - num_full_attn_layers
        elif sliding_window > 0 and swa_pattern > 1:
            num_full_attn_layers = max(1, num_layers // swa_pattern)
            num_swa_layers = num_layers - num_full_attn_layers
        elif sliding_window > 0 and use_swa:
            max_w_layers = int(text_cfg.get("max_window_layers", num_layers) or num_layers)
            num_swa_layers = max(0, min(num_layers, num_layers - max_w_layers))
            if num_swa_layers == 0:
                num_swa_layers = num_layers
            num_full_attn_layers = num_layers - num_swa_layers
        else:
            num_full_attn_layers = num_layers

    num_softmax_attn_layers = num_full_attn_layers + num_swa_layers

    # Attention projections across ALL softmax attention layers (full + SWA)
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    is_muse = "muse" in model_type
    has_q_gate_in_qproj = (
        bool(text_cfg.get("attn_output_gate", False))
        or ("qwen4" in model_type)
    )
    q_mult = 2 if has_q_gate_in_qproj else 1
    attn_per_layer = (q_mult * q_dim + 2 * kv_dim + q_dim) * hidden_size
    attn_params = num_softmax_attn_layers * attn_per_layer

    # GDN / linear-attention projections (protected FP8 spine, Law 5)
    gdn_k_heads = int(text_cfg.get("linear_num_key_heads", num_q_heads) or num_q_heads)
    gdn_v_heads = int(text_cfg.get("linear_num_value_heads", gdn_k_heads) or gdn_k_heads)
    gdn_k_dim = int(text_cfg.get("linear_key_head_dim", head_dim) or head_dim)
    gdn_v_dim = int(text_cfg.get("linear_value_head_dim", head_dim) or head_dim)
    gdn_qkv_dim = 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
    gdn_out_dim = gdn_v_heads * gdn_v_dim
    gdn_per_layer = (gdn_qkv_dim + gdn_out_dim + gdn_out_dim) * hidden_size + 2 * gdn_v_heads * hidden_size
    gdn_params = num_gdn_layers * gdn_per_layer
    gdn_state_elems = gdn_v_heads * gdn_k_dim * gdn_v_dim if num_gdn_layers > 0 else 0

    # Hyper-connection / mHC + indexer spine params (e.g. Qwen4)
    hc_count = int(text_cfg.get("hc_count", 0) or 0)
    hc_lowrank = int(text_cfg.get("hc_lowrank", 0) or 0)
    hc_fp8_params = 0
    hc_bf16_params = 0
    if hc_count > 0 and hc_lowrank > 0:
        # Per layer (attn + mlp): projections of size (hc_count * H) -> hc_lowrank and small mixers
        hc_fp8_params = num_layers * 2 * (hc_count * hidden_size * hc_lowrank + hc_lowrank * hc_count * hidden_size // 4)
        hc_bf16_params = num_layers * 4 * hc_count * hc_lowrank

    indexer_n_heads = int(text_cfg.get("indexer_n_heads", 0) or 0)
    indexer_head_dim = int(text_cfg.get("indexer_head_dim", 0) or 0)
    indexer_bf16_params = 0
    if indexer_n_heads > 0 and indexer_head_dim > 0:
        indexer_bf16_params = num_full_attn_layers * (2 * indexer_n_heads * indexer_head_dim + indexer_head_dim) * hidden_size

    # Dense MLP vs MoE routed + shared experts
    num_experts = int(
        text_cfg.get("num_experts", text_cfg.get("num_local_experts", text_cfg.get("n_routed_experts", 0))) or 0
    )
    is_moe = num_experts > 1
    inter_size = int(text_cfg.get("intermediate_size", hidden_size * 4))
    moe_inter = int(text_cfg.get("moe_intermediate_size", inter_size) or inter_size)
    shared_inter = int(text_cfg.get("shared_expert_intermediate_size", 0) or 0)

    spine_fp32_params = 0
    comp_rank_scale = 1.0
    if is_moe:
        per_layer_routed = 3 * num_experts * moe_inter * hidden_size
        per_layer_shared = 3 * shared_inter * hidden_size
        mtp_layers = int(text_cfg.get("mtp_num_hidden_layers", 0) or 0)
        # Law-5 spine: full L0 routed experts + all shared experts + GDN + mHC stay FP8
        l0_protected = per_layer_routed if num_layers >= 1 else 0
        interior_mlp_params = max(0, (num_layers - 1 + mtp_layers) * per_layer_routed)
        spine_fp8_params = gdn_params + (num_layers + mtp_layers) * per_layer_shared + l0_protected + hc_fp8_params
        spine_fp32_params = (num_layers + mtp_layers) * num_experts * hidden_size  # Law-5 FP32 routers
        comp_count = 0
        comp_avg_nk = 0
    else:
        # Muse-Glimmer has an extra `self_attn.output_gate_proj` (q_dim x H) quantized alongside MLP
        extra_gate_per_layer = (q_dim * hidden_size) if is_muse else 0
        per_layer_mlp = 3 * inter_size * hidden_size + extra_gate_per_layer
        edge_layers = min(2, num_layers)
        interior_layers = max(0, num_layers - edge_layers)
        spine_fp8_params = gdn_params + edge_layers * per_layer_mlp + hc_fp8_params
        interior_mlp_params = interior_layers * per_layer_mlp
        if is_muse:
            comp_count = interior_layers * 4
            comp_avg_nk = (3 * (hidden_size + inter_size) + (hidden_size + q_dim)) // 4
            comp_rank_scale = 0.625  # down_proj=r, gate/up/output_gate=r/2
        else:
            comp_count = interior_layers * 3
            comp_avg_nk = hidden_size + inter_size
            comp_rank_scale = 2.0 / 3.0  # down_proj=r, gate/up=r/2

    # Norms + BF16 spine/biases
    spine_bf16_params = num_layers * 4 * hidden_size + 2 * hidden_size + hc_bf16_params + indexer_bf16_params

    # Vocab / lm_head
    lm_head_params = vocab_size * hidden_size
    embed_tokens_params = 0 if tie_emb else vocab_size * hidden_size

    # Engram / PLE lookup tables (e.g. Qwen4 ngram_vocab_size_base=10M * ple_embed_dim=2048 = 20.48B params)
    engram_ple_params = 0
    ngram_vocab_base = int(text_cfg.get("ngram_vocab_size_base", 0) or 0)
    ngram_vocab = int(
        text_cfg.get("ngram_vocab_size", text_cfg.get("engram_vocab_size", text_cfg.get("ple_vocab_size", 0))) or 0
    )
    ngram_dim = int(
        text_cfg.get(
            "ple_embed_dim",
            text_cfg.get("ngram_embedding_dim", text_cfg.get("engram_dim", text_cfg.get("ple_dim", hidden_size))),
        )
        or hidden_size
    )
    if ngram_vocab_base > 0:
        engram_ple_params = ngram_vocab_base * ngram_dim
    elif ngram_vocab > 0:
        ngram_shards = int(text_cfg.get("num_ngram_shards", text_cfg.get("ngram_num_shards", 1)) or 1)
        engram_ple_params = ngram_vocab * ngram_dim * max(1, ngram_shards)
    elif "qwen4" in model_type and int(text_cfg.get("ngram_table_size", 0) or 0) > 0:
        engram_ple_params = int(text_cfg["ngram_table_size"]) * ngram_dim

    # Vision tower / encoder parameter estimate (standard 2-MLP ViT blocks + spatial merger/projector)
    vision_params = 0
    if isinstance(vision_cfg, Mapping) and vision_cfg:
        v_h = int(vision_cfg.get("hidden_size", 1152) or 1152)
        v_i = int(vision_cfg.get("intermediate_size", v_h * 4) or (v_h * 4))
        v_l = int(vision_cfg.get("depth", vision_cfg.get("num_hidden_layers", 27)) or 27)
        merge = int(vision_cfg.get("spatial_merge_size", vision_cfg.get("merge_size", 2)) or 2)
        proj_h = int(cfg.get("projector_hidden_size", v_h * merge * merge) or (v_h * merge * merge))
        proj_params = (v_h * merge * merge) * proj_h + proj_h * hidden_size
        vision_params = v_l * (4 * v_h * v_h + 2 * v_h * v_i) + proj_params

    # MLA compressed KV latent dimension (DeepSeek-V2/V3/R1)
    kv_lora_rank = int(text_cfg.get("kv_lora_rank", 0) or 0)
    qk_rope_dim = int(text_cfg.get("qk_rope_head_dim", 0) or 0)
    mla_latent_dim = (kv_lora_rank + qk_rope_dim) if kv_lora_rank > 0 else 0

    return ModelArchitectureProfile(
        name=name or str(cfg.get("_name_or_path", model_type)),
        model_type=model_type,
        num_layers=num_layers,
        num_full_attn_layers=num_full_attn_layers,
        num_gdn_layers=num_gdn_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_context=max_ctx,
        tie_word_embeddings=tie_emb,
        attn_params=attn_params,
        spine_fp8_params=spine_fp8_params,
        spine_bf16_params=spine_bf16_params,
        spine_fp32_params=spine_fp32_params,
        interior_mlp_params=interior_mlp_params,
        lm_head_params=lm_head_params,
        embed_tokens_params=embed_tokens_params,
        engram_ple_params=engram_ple_params,
        vision_params=vision_params,
        is_moe=is_moe,
        num_experts=num_experts,
        compensable_linear_count=comp_count,
        compensable_avg_n_plus_k=comp_avg_nk,
        compensator_rank_scale=comp_rank_scale,
        mla_latent_dim=mla_latent_dim,
        gdn_state_elems_per_layer=gdn_state_elems,
        num_swa_layers=num_swa_layers,
        sliding_window=sliding_window,
        compact_nvfp4_layers=(2 if is_moe else 0),
    )


_BUILTIN_PROFILE_ALIASES: Dict[str, str] = {
    "qwen/qwen4-35b-a3b": "qwen4-35b-a3b",
    "darioooooo0o/qwen4-35b-a3b-frank": "qwen4-35b-a3b",
    "muse-glimmer-1.5-30b": "muse-glimmer-30b",
    "glimmer-1.5-30b": "muse-glimmer-30b",
    "meta-models/muse-glimmer-1.5-30b": "muse-glimmer-30b",
    "darioooooo0o/muse-glimmer-1.5-30b-frank": "muse-glimmer-30b",
    "inkling2-mini": "inkling-2-mini",
    "thinkingmachines/inkling-2-mini": "inkling-2-mini",
    "darioooooo0o/inkling-2-mini-frank": "inkling-2-mini",
    "nemochonk-nano-95b-a7b-preview": "mistral-5-nano",
    "mistralai/nemochonk-nano-95b-a7b-preview": "mistral-5-nano",
    "darioooooo0o/mistral-5-nano-frank": "mistral-5-nano",
}

_RECEIPT_FILENAMES: Dict[str, str] = {
    "qwen4-35b-a3b": "qwen4_35b_a3b_frank_receipt.json",
    "muse-glimmer-30b": "muse_glimmer_30b_frank_receipt.json",
    "inkling-2-mini": "inkling2_mini_frank_receipt.json",
    "mistral-5-nano": "mistral_5_nano_frank_receipt.json",
}


@functools.lru_cache(maxsize=1)
def _load_verified_receipt_tables() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load verified `results/*_frank_receipt.json` tier byte accounting once per process."""
    res_dir = Path(__file__).resolve().parents[1] / "results"
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not res_dir.is_dir():
        return out
    for slug, fname in _RECEIPT_FILENAMES.items():
        rpath = res_dir / fname
        if not rpath.is_file():
            continue
        try:
            data = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        tiers_out: Dict[str, Dict[str, Any]] = {}
        for t in data.get("tiers", []):
            tname = str(t.get("tier", ""))
            ba = t.get("byte_accounting") or {}
            if not tname or "total_counted_bytes" not in ba or "effective_bpw" not in ba:
                continue
            tiers_out[tname] = {
                "total_counted_bytes": int(ba["total_counted_bytes"]),
                "effective_bpw": float(ba["effective_bpw"]),
                "logical_params": int(ba.get("logical_params", 0) or 0),
                "no_emb_gb": float((t.get("kindex_estimate") or {}).get("no_emb_gb", 0.0) or 0.0),
            }
        if tiers_out:
            out[slug] = tiers_out
    return out


def _canonical_flagship_slug(profile: ModelArchitectureProfile) -> Optional[str]:
    """Map full flagship profiles (>=20B core) to canonical receipt slugs; skip synthetic test configs."""
    if profile.lm_core_params < 20_000_000_000:
        return None
    mt = profile.model_type.lower()
    nm = profile.name.strip().rstrip("/").lower()
    if mt == "qwen4_moe" or "qwen4-35b-a3b" in nm:
        return "qwen4-35b-a3b"
    if mt == "muse_glimmer" or "muse-glimmer" in nm or "glimmer-1.5-30b" in nm:
        return "muse-glimmer-30b"
    if mt == "inkling2_loop" or "inkling-2-mini" in nm or "inkling2-mini" in nm:
        return "inkling-2-mini"
    if mt in ("nemochonk", "nemochonk_text", "mistral_5_nano") or "mistral-5-nano" in nm or "nemochonk" in nm:
        return "mistral-5-nano"
    return None


def _get_verified_receipt_tier(
    profile: ModelArchitectureProfile,
    artifact_name: str,
) -> Optional[Dict[str, Any]]:
    slug = _canonical_flagship_slug(profile)
    if slug is None:
        return None
    return _load_verified_receipt_tables().get(slug, {}).get(artifact_name)


def load_model_profile(model_or_config: str | Path | Mapping[str, Any]) -> ModelArchitectureProfile:
    """Load a `ModelArchitectureProfile` from a config dict, local dir (config.json or params.json), built-in key/alias, or HF repo ID."""
    if isinstance(model_or_config, ModelArchitectureProfile):
        return model_or_config
    if isinstance(model_or_config, Mapping):
        return profile_from_hf_config(model_or_config)
    s = str(model_or_config).strip()
    s_key = s.rstrip("/").lower()
    p = Path(s)
    if not p.exists():
        if s_key in BUILTIN_MODEL_PROFILES:
            return BUILTIN_MODEL_PROFILES[s_key]
        if s_key in _BUILTIN_PROFILE_ALIASES:
            return BUILTIN_MODEL_PROFILES[_BUILTIN_PROFILE_ALIASES[s_key]]
    if p.is_dir():
        if (p / "params.json").is_file() and not (p / "config.json").is_file():
            from .arch_adapters import MistralParamsAdapter

            cfg = MistralParamsAdapter.to_hf_config_dict(p / "params.json")
            return profile_from_hf_config(cfg, name=p.name)
        if (p / "config.json").is_file():
            cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
            return profile_from_hf_config(cfg, name=p.name)
        if (p / "params.json").is_file():
            from .arch_adapters import MistralParamsAdapter

            cfg = MistralParamsAdapter.to_hf_config_dict(p / "params.json")
            return profile_from_hf_config(cfg, name=p.name)
    if p.is_file() and p.suffix == ".json":
        cfg = json.loads(p.read_text(encoding="utf-8"))
        return profile_from_hf_config(cfg, name=p.parent.name or p.stem)
    # Fallback: fetch config.json (or params.json for Mistral native checkpoints) from HuggingFace Hub
    from huggingface_hub import hf_hub_download

    try:
        cfg_path = hf_hub_download(repo_id=s, filename="config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        return profile_from_hf_config(cfg, name=s)
    except Exception:
        from .arch_adapters import MistralParamsAdapter

        params_path = hf_hub_download(repo_id=s, filename="params.json")
        cfg = MistralParamsAdapter.to_hf_config_dict(params_path)
        return profile_from_hf_config(cfg, name=s)


# Built-in exact profiles reconciled directly against live `nl/model.frk1` headers.
BUILTIN_MODEL_PROFILES: Dict[str, ModelArchitectureProfile] = {
    "qwen4-35b-a3b": ModelArchitectureProfile(
        name="Qwen/Qwen4-35B-A3B",
        model_type="qwen4_moe",
        num_layers=40,
        num_full_attn_layers=10,
        num_swa_layers=0,
        sliding_window=0,
        num_gdn_layers=30,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        max_context=1048576,
        tie_word_embeddings=False,
        # Exact `nl/model.frk1` Law-5 spine + attn = 2.83 GiB:
        #   attn_fp8 (0.280G) + L0_moe_fp8 (1.002G) + gdn_fp8 (0.943G) + mHC_fp8 (0.331G)
        #   + shared_fp8 (0.121G) + fp32_router (0.080G) + bf16_spine (0.075G)
        attn_params=299_892_736,
        spine_fp8_params=1_073_741_824 + 1_010_600_000 + 352_300_000 + 129_000_000,
        spine_fp32_params=21_495_808,
        spine_bf16_params=40_200_000,
        # Exact 39.5L routed MoE = 31.9438B params -> 16.734 GiB NVFP4
        interior_mlp_params=31_943_819_264,
        lm_head_params=248320 * 2048,          # 0.509B -> 0.282 GiB Zipf / 0.947 GiB BF16
        embed_tokens_params=248320 * 2048,     # 0.509B -> 0.947 GiB BF16
        engram_ple_params=20_480_500_000,      # 128 shards -> 9.835 GiB GateRQ 4-bit host-mmap
        vision_params=446_600_000,             # 0.447B -> 0.832 GiB BF16
        is_moe=True,
        num_experts=256,
        compensable_linear_count=0,
        compensable_avg_n_plus_k=0,
        compensator_rank_scale=1.0,
        gdn_state_elems_per_layer=32 * 128 * 128,
        compact_nvfp4_layers=2,
    ),
    "muse-glimmer-30b": ModelArchitectureProfile(
        name="Muse-Glimmer-1.5-30B",
        model_type="muse_glimmer",
        num_layers=52,
        num_full_attn_layers=13,
        num_swa_layers=39,
        sliding_window=2048,
        num_gdn_layers=0,
        hidden_size=6656,
        num_attention_heads=32,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=202048,
        max_context=1048576,
        tie_word_embeddings=False,
        # Exact `nl/model.frk1` core = 25.165B (15.112 GiB w/ 200 BF16 SVD-64/32):
        #   52L Q/K/V/O FP8 (3.013B, 2.808G) + L0/L51 edge MLP+out_gate FP8 (0.852B, 0.794G)
        #   + 50L interior MLP+out_gate NVFP4 (21.299B, 11.158G) + norms (0.001B, 0.003G)
        attn_params=52 * (4096 + 256 + 256 + 4096) * 6656,
        spine_fp8_params=2 * (3 * 19968 + 4096) * 6656,
        spine_bf16_params=52 * 4 * 6656 + 6656,
        spine_fp32_params=0,
        interior_mlp_params=50 * (3 * 19968 + 4096) * 6656,
        lm_head_params=202048 * 6656,          # 1.345B -> 0.750 GiB Zipf / 2.505 GiB BF16
        embed_tokens_params=202048 * 6656,     # 1.345B -> 2.505 GiB BF16
        engram_ple_params=0,
        vision_params=1_921_800_000,           # 1.922B -> 3.580 GiB BF16
        is_moe=False,
        num_experts=0,
        compensable_linear_count=200,
        compensable_avg_n_plus_k=23450,        # 200 * 64 * 0.625 * 23450 * 2 = 0.3494 GiB exact!
        compensator_rank_scale=0.625,
        gdn_state_elems_per_layer=0,
        compact_nvfp4_layers=0,
    ),
    "inkling-2-mini": ModelArchitectureProfile(
        name="thinkingmachines/Inkling-2-Mini",
        model_type="inkling2_loop",
        num_layers=24,
        num_full_attn_layers=4,
        num_swa_layers=20,
        sliding_window=1024,
        num_gdn_layers=0,
        hidden_size=2304,
        num_attention_heads=24,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=201024,
        max_context=1048576,
        tie_word_embeddings=False,
        attn_params=644_087_808,
        spine_fp8_params=1_019_215_872,         # L0 MoE Law-5 spine
        spine_bf16_params=38_555_136,           # 3x loop controllers + norms + sconv + router weights
        spine_fp32_params=242_688,              # attn_res + middle_cycle_cross_pass + gate.bias
        interior_mlp_params=23_441_965_056,     # 23L x 128 experts MoE
        lm_head_params=201024 * 2304,
        embed_tokens_params=201024 * 2304,
        engram_ple_params=0,
        vision_params=318_256_128,
        is_moe=True,
        num_experts=128,
        compensable_linear_count=0,
        compensable_avg_n_plus_k=0,
        compensator_rank_scale=1.0,
        gdn_state_elems_per_layer=0,
        compact_nvfp4_layers=3,
    ),
    "mistral-5-nano": ModelArchitectureProfile(
        name="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        model_type="nemochonk",
        num_layers=40,
        num_full_attn_layers=8,
        num_swa_layers=0,
        sliding_window=0,
        num_gdn_layers=32,
        hidden_size=3072,
        num_attention_heads=16,
        num_kv_heads=1,
        head_dim=256,
        vocab_size=262144,
        max_context=262144,
        tie_word_embeddings=False,
        attn_params=213_909_504,
        # 32L GDP (1.972B) + 29L shared experts (0.730B) + 4L dense (0.302B) + 29L routed proj (0.137B) + L0 MoE (3.221B)
        spine_fp8_params=6_362_234_880,
        spine_bf16_params=80_000_000,
        spine_fp32_params=45_613_056,
        # 27 interior MoE layers + 1 MTP MoE layer x 512 experts
        interior_mlp_params=28 * 512 * 2 * 4096 * 768,
        lm_head_params=262144 * 3072,
        embed_tokens_params=262144 * 3072,
        engram_ple_params=0,
        vision_params=450_000_000,
        is_moe=True,
        num_experts=512,
        compensable_linear_count=0,
        compensable_avg_n_plus_k=0,
        compensator_rank_scale=1.0,
        gdn_state_elems_per_layer=24 * 128 * 64,
        compact_nvfp4_layers=2,
    ),
}


def _kv_bytes_per_tok_layer(profile: ModelArchitectureProfile, kv_mode: str) -> float:
    kv_spec = next((x for x in KV_MODES if x[0] == kv_mode), None)
    if kv_spec is None:
        raise ValueError(f"Unknown kv_mode {kv_mode!r}; expected one of {[x[0] for x in KV_MODES]}")
    _, k_bits, v_bits, overhead, _, _ = kv_spec
    if profile.mla_latent_dim > 0:
        avg_bits = 0.5 * (k_bits + v_bits)
        return profile.mla_latent_dim * (avg_bits / 8.0) * (1.0 + overhead)
    return profile.num_kv_heads * profile.head_dim * ((k_bits + v_bits) / 8.0) * (1.0 + overhead)


def compute_kv_cache_bytes(
    profile: ModelArchitectureProfile,
    context_len: int,
    kv_mode: str,
    batch_size: int = 1,
) -> int:
    """Exact KV cache byte footprint across full-attention AND SWA-capped layers."""
    ctx = max(1, int(context_len))
    b_per_tok_layer = _kv_bytes_per_tok_layer(profile, kv_mode)
    full_layer_tokens = ctx * max(0, int(profile.num_full_attn_layers))
    if profile.num_swa_layers > 0:
        swa_ctx = min(ctx, int(profile.sliding_window)) if profile.sliding_window > 0 else ctx
        swa_layer_tokens = swa_ctx * int(profile.num_swa_layers)
    else:
        swa_layer_tokens = 0
    total_layer_tokens = full_layer_tokens + swa_layer_tokens
    return int(round(max(1, int(batch_size)) * total_layer_tokens * b_per_tok_layer))


def compute_gdn_state_bytes(profile: ModelArchitectureProfile, batch_size: int = 1) -> int:
    """Exact Law-5 BF16 recurrent state bytes for GDN/SSM layers (independent of context length)."""
    if profile.num_gdn_layers <= 0 or profile.gdn_state_elems_per_layer <= 0:
        return 0
    return int(max(1, int(batch_size)) * profile.num_gdn_layers * profile.gdn_state_elems_per_layer * 2)


def _in_pool_workspace_bytes(batch_size: int) -> int:
    """Activation + CUDA-graph scratchpad inside vLLM's `gpu_memory_utilization` pool.

    Driver/CUDA-context/allocator fragmentation is already accounted for by the
    `(1 - gpu_memory_utilization) * vram_gb` reserve (e.g. 10% under default 0.90).
    """
    ws_gib = 0.25 + 0.08 * max(0, int(batch_size) - 1)
    return int(round(ws_gib * GIB))


def compute_lm_head_bytes(
    profile: ModelArchitectureProfile,
    lm_head_policy: str = "no_mode_c_tail",
    lm_head_mode: str = "zipf_native",
) -> int:
    """Exact GPU byte footprint of `lm_head` under native Zipf-MCKP vs BF16 dequant."""
    if lm_head_mode not in VALID_LM_HEAD_MODES:
        raise ValueError(f"Unknown lm_head_mode {lm_head_mode!r}; expected one of {VALID_LM_HEAD_MODES}")
    if profile.lm_head_params <= 0:
        return 0
    if lm_head_mode == "vllm_bf16_dequant":
        return int(round(profile.lm_head_params * BYTES_PER_PARAM["bf16"]))

    v = max(1, int(profile.vocab_size))
    h = max(1, int(profile.lm_head_params // v))
    if lm_head_policy == "fp8_all":
        return int(round(profile.lm_head_params * BYTES_PER_PARAM["fp8"]))
    if lm_head_policy == "zipf_compact":
        t0 = min(v, min(4096, max(16, v // 8)))
        t1 = min(v - t0, min(16384, v // 4))
        t2 = max(0, v - t0 - t1)
        payload = (
            t0 * h * BYTES_PER_PARAM["fp8"]
            + t1 * h * BYTES_PER_PARAM["int4"]
            + t2 * h * BYTES_PER_PARAM["mode_c_n44"]
        )
        return int(round(payload + v * 4))
    # Default `no_mode_c_tail` (used by both `nl` and `compact`): Tier-0 FP8 + Tier-1 NVFP4 + perm
    t0 = min(v, min(16384, max(32, v // 2)))
    t1 = max(0, v - t0)
    payload = t0 * h * BYTES_PER_PARAM["fp8"] + t1 * h * BYTES_PER_PARAM["nvfp4"]
    return int(round(payload + v * 4))


@dataclass(frozen=True)
class _WeightRegime:
    name: str
    artifact_name: str
    preset: str
    base_mode: str
    attn_precision: str
    interior_codec_moe: str
    interior_codec_dense: str
    spine_codec: str
    lm_head_policy: str
    allow_cold_mode_c: bool
    cold_mode_c_n16_moe: int
    cold_mode_c_n16_dense: int
    quality_score: float
    marlin_pure: bool
    requires_compact_kernel: bool
    compact_nvfp4_layers_cap: Optional[int] = None
    quantize_embed_vision: bool = False
    dense_edge_codec: str = "fp8"
    dense_attn_codec: Optional[str] = None
    dense_embed_codec: Optional[str] = None
    dense_lm_head_policy: Optional[str] = None


# Strictly downward-only regimes from the `nl` ceiling (ZERO upward FP8/lossless-max regimes!).
_WEIGHT_REGIMES: Tuple[_WeightRegime, ...] = (
    _WeightRegime(
        name="nl",
        artifact_name="nl",
        preset="near-lossless",
        base_mode="nvfp4",
        attn_precision="fp8",
        interior_codec_moe="nvfp4",
        interior_codec_dense="nvfp4",
        spine_codec="fp8",
        lm_head_policy="no_mode_c_tail",
        allow_cold_mode_c=False,
        cold_mode_c_n16_moe=48,
        cold_mode_c_n16_dense=48,
        quality_score=0.960,
        marlin_pure=True,
        requires_compact_kernel=False,
    ),
    _WeightRegime(
        name="compact",
        artifact_name="compact",
        preset="compact",
        base_mode="nvfp4",
        attn_precision="fp8",
        interior_codec_moe="mode_c_n44",
        interior_codec_dense="mode_c_n148",
        spine_codec="fp8",
        lm_head_policy="no_mode_c_tail",
        allow_cold_mode_c=True,
        cold_mode_c_n16_moe=44,
        cold_mode_c_n16_dense=148,
        quality_score=0.900,
        marlin_pure=False,
        requires_compact_kernel=True,
        quantize_embed_vision=True,
    ),
    _WeightRegime(
        name="q2",
        artifact_name="q2",
        preset="q2",
        base_mode="nvfp4",
        attn_precision="nvfp4",
        interior_codec_moe="mode_c_n130",
        interior_codec_dense="mode_c_n130",
        spine_codec="fp8",
        lm_head_policy="no_mode_c_tail",
        allow_cold_mode_c=True,
        cold_mode_c_n16_moe=130,
        cold_mode_c_n16_dense=130,
        quality_score=0.830,
        marlin_pure=False,
        requires_compact_kernel=True,
        compact_nvfp4_layers_cap=1,
        quantize_embed_vision=True,
        dense_edge_codec="nvfp4",
        dense_attn_codec="fp8",
    ),
    _WeightRegime(
        name="q2-xs",
        artifact_name="q2-xs",
        preset="q2-xs",
        base_mode="nvfp4",
        attn_precision="nvfp4",
        interior_codec_moe="mode_c_n128",
        interior_codec_dense="mode_c_n130",
        spine_codec="nvfp4",
        lm_head_policy="no_mode_c_tail",
        allow_cold_mode_c=True,
        cold_mode_c_n16_moe=128,
        cold_mode_c_n16_dense=130,
        quality_score=0.785,
        marlin_pure=False,
        requires_compact_kernel=True,
        compact_nvfp4_layers_cap=0,
        quantize_embed_vision=True,
        dense_edge_codec="nvfp4",
        dense_attn_codec="nvfp4",
        dense_embed_codec="mode_c_n130",
        dense_lm_head_policy="no_mode_c_tail",
    ),
)


@dataclass
class VRAMTierRecipe:
    """Exact VRAM-bucketed downward quantization + KV + offload recipe for one target GPU tier."""

    tier_label: str
    vram_gb: float
    model_name: str
    feasible: bool
    # Resolved Frank quantize recipe (strictly downward from `nl`)
    regime_name: str
    artifact_name: str
    preset: str
    base_mode: str
    attn_precision: str
    allow_cold_mode_c: bool
    cold_mode_c_n16: int
    compensator_rank: int
    fisher_fp8_frac: float
    promoted_fp8_layers: List[int]
    marlin_pure: bool
    serve_speed_tier: str
    lm_head_policy: str
    lm_head_mode: str
    # Exact offloading policy
    offload_engram_ple: bool
    offload_vision: bool
    offload_embed_tokens: bool
    cold_moe_cpu_offload_frac: float
    moe_cache_frac: float
    moe_cache_slots: int
    cpu_offload_layers: int
    # Exact context & KV policy
    kv_cache_dtype: str
    uses_manifold_kv: bool
    batch_size: int
    target_ctx: int
    default_ctx: int
    achieved_ctx: int
    max_ctx_manifold: int
    max_ctx_manifold_kv_dtype: str
    ctx_coverage_pct: float
    # Exact VRAM ledger (GiB)
    gpu_memory_utilization: float
    usable_vram_gib: float
    weights_gpu_gib: float
    compensators_gpu_gib: float
    vision_gpu_gib: float
    ple_gpu_gib: float
    ple_host_gib: float
    kv_cache_gib: float
    gdn_state_gib: float
    drafter_gpu_gib: float
    runtime_headroom_gib: float
    total_gpu_gib: float
    free_margin_gib: float
    effective_gpu_bpw: float
    quality_score: float
    shippable_only: bool
    kl_gate_required: bool
    quantize_cmd: str
    serve_cmd: str
    xe_serve_cmd: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_u_shape_fp8_layers(num_layers: int, frac: float, *, always_include_l0: bool = True) -> List[int]:
    """Select deterministic edge-prioritized layer indices `[0, 1, L-1, ...]` (kept for API compat)."""
    n = max(0, int(num_layers))
    if n == 0:
        return []
    k = int(round(max(0.0, min(1.0, float(frac))) * n))
    if always_include_l0:
        k = max(1, k)
    k = min(n, k)
    order: List[int] = [0]
    lo, hi = 1, n - 1
    while lo <= hi:
        order.append(lo)
        lo += 1
        if lo <= hi:
            order.append(hi)
            hi -= 1
    return sorted(order[:k])


def _compensator_bytes(profile: ModelArchitectureProfile, rank: int) -> int:
    if rank <= 0 or profile.compensable_linear_count <= 0 or profile.compensable_avg_n_plus_k <= 0:
        return 0
    eff_r = float(rank) * float(profile.compensator_rank_scale)
    # BF16 A[r, K] + B[N, r] => eff_r * (N + K) * 2 bytes per compensated linear
    return int(round(profile.compensable_linear_count * eff_r * profile.compensable_avg_n_plus_k * 2.0))


def _resolve_compact_regime_for_profile(profile: ModelArchitectureProfile, regime: _WeightRegime) -> _WeightRegime:
    """For >=40B MoE models (e.g. Mistral 5 Nano 95B), tune `compact/` to n16=40 (48 GB pure-VRAM)
    and `q2/` to n16=28 (32 GB pure-VRAM), leaving <=35B MoEs on their default rungs.
    """
    if (
        regime.name == "compact"
        and profile.is_moe
        and profile.lm_core_params >= LARGE_MODEL_CORE_PARAMS_THRESHOLD
    ):
        return _WeightRegime(
            name=regime.name,
            artifact_name=regime.artifact_name,
            preset=regime.preset,
            base_mode=regime.base_mode,
            attn_precision=regime.attn_precision,
            interior_codec_moe="mode_c_n148",
            interior_codec_dense=regime.interior_codec_dense,
            spine_codec=regime.spine_codec,
            lm_head_policy=regime.lm_head_policy,
            allow_cold_mode_c=regime.allow_cold_mode_c,
            cold_mode_c_n16_moe=148,
            cold_mode_c_n16_dense=regime.cold_mode_c_n16_dense,
            quality_score=regime.quality_score,
            marlin_pure=regime.marlin_pure,
            requires_compact_kernel=regime.requires_compact_kernel,
            compact_nvfp4_layers_cap=1,
            quantize_embed_vision=True,
            dense_edge_codec=regime.dense_edge_codec,
            dense_attn_codec=regime.dense_attn_codec,
        )
    if (
        regime.name in ("q2", "q2-xs")
        and profile.is_moe
        and profile.lm_core_params >= LARGE_MODEL_CORE_PARAMS_THRESHOLD
    ):
        return _WeightRegime(
            name=regime.name,
            artifact_name=regime.artifact_name,
            preset=regime.preset,
            base_mode=regime.base_mode,
            attn_precision=regime.attn_precision,
            interior_codec_moe="mode_c_n130",
            interior_codec_dense=regime.interior_codec_dense,
            spine_codec=regime.spine_codec,
            lm_head_policy=regime.lm_head_policy,
            allow_cold_mode_c=regime.allow_cold_mode_c,
            cold_mode_c_n16_moe=130,
            cold_mode_c_n16_dense=regime.cold_mode_c_n16_dense,
            quality_score=regime.quality_score,
            marlin_pure=regime.marlin_pure,
            requires_compact_kernel=regime.requires_compact_kernel,
            compact_nvfp4_layers_cap=0,
            quantize_embed_vision=True,
            dense_edge_codec=regime.dense_edge_codec,
            dense_attn_codec=regime.dense_attn_codec,
        )
    return regime


def _interior_codec_bpp(profile: ModelArchitectureProfile, regime: _WeightRegime) -> float:
    """Effective bytes-per-parameter for interior MLP / routed MoE layers under `regime`."""
    regime = _resolve_compact_regime_for_profile(profile, regime)
    if profile.is_moe:
        codec = regime.interior_codec_moe
        if codec.startswith("mode_c"):
            # Layer-wise hybrid 3D MoE: `compact_nvfp4_layers` stay NVFP4 + remaining layers Mode-C
            routed_layers = max(1.0, float(profile.num_layers) - 0.5)
            cap = (
                profile.compact_nvfp4_layers
                if regime.compact_nvfp4_layers_cap is None
                else min(int(profile.compact_nvfp4_layers), int(regime.compact_nvfp4_layers_cap))
            )
            nv_layers = min(max(0, int(cap)), max(0, int(profile.num_layers) - 2))
            nv_frac = min(0.5, float(nv_layers) / routed_layers)
            return nv_frac * BYTES_PER_PARAM["nvfp4"] + (1.0 - nv_frac) * BYTES_PER_PARAM[codec]
        return BYTES_PER_PARAM[codec]
    return BYTES_PER_PARAM[regime.interior_codec_dense]


def _compute_gpu_weight_bytes(
    profile: ModelArchitectureProfile,
    regime: _WeightRegime,
    *,
    offload_engram_ple: bool,
    offload_vision: bool,
    offload_embed_tokens: bool,
    lm_head_mode: str = "zipf_native",
    cold_moe_cpu_offload_frac: float = 0.0,
    cpu_offload_layers: int = 0,
    compensator_rank: int = 0,
) -> Tuple[int, int, int, int, int]:
    """Return `(lm_weights_gpu, comp_gpu, vision_gpu, ple_gpu, ple_host)` in exact bytes."""
    regime = _resolve_compact_regime_for_profile(profile, regime)
    eff_int_bpp = _interior_codec_bpp(profile, regime)
    gpu_int_frac = 1.0 - max(0.0, min(0.95, float(cold_moe_cpu_offload_frac))) if profile.is_moe else 1.0

    attn_codec = (
        regime.dense_attn_codec
        if (not profile.is_moe and regime.dense_attn_codec is not None)
        else regime.attn_precision
    )
    attn_bpp = BYTES_PER_PARAM.get(attn_codec, BYTES_PER_PARAM[regime.base_mode])
    attn_b = int(round(profile.attn_params * attn_bpp))
    spine_fp8_codec = (
        regime.dense_edge_codec
        if (not profile.is_moe and profile.num_gdn_layers == 0)
        else regime.spine_codec
    )
    spine_b = (
        int(round(profile.spine_fp8_params * BYTES_PER_PARAM[spine_fp8_codec]))
        + int(round(profile.spine_bf16_params * BYTES_PER_PARAM["bf16"]))
        + int(round(profile.spine_fp32_params * BYTES_PER_PARAM["fp32"]))
    )
    interior_b = int(round(profile.interior_mlp_params * eff_int_bpp * gpu_int_frac))
    lm_head_pol = (
        regime.dense_lm_head_policy
        if (not profile.is_moe and regime.dense_lm_head_policy is not None)
        else regime.lm_head_policy
    )
    lm_head_b = compute_lm_head_bytes(profile, lm_head_pol, lm_head_mode=lm_head_mode)
    if (not profile.is_moe) and regime.dense_embed_codec is not None:
        embed_bpp = BYTES_PER_PARAM[regime.dense_embed_codec]
    else:
        embed_bpp = BYTES_PER_PARAM["nvfp4"] if regime.quantize_embed_vision else BYTES_PER_PARAM["bf16"]
    embed_b = 0 if offload_embed_tokens else int(round(profile.embed_tokens_params * embed_bpp))
    comp_gpu = _compensator_bytes(profile, compensator_rank)

    # Dense runtime layer CPU offload (`FRANK_CPU_OFFLOAD_LAYERS`): offloads whole decoder layers
    # (attn + interior MLP + edge MLP + layer compensators), keeping lm_head & final norm resident.
    if (not profile.is_moe) and cpu_offload_layers > 0 and profile.num_layers > 0:
        off_l = max(0, min(profile.num_layers - 1, int(cpu_offload_layers)))
        keep_frac = float(profile.num_layers - off_l) / float(profile.num_layers)
        layer_body_b = attn_b + spine_b + interior_b
        lm_weights_gpu = int(round(layer_body_b * keep_frac)) + lm_head_b + embed_b
        comp_gpu = int(round(comp_gpu * keep_frac))
    else:
        lm_weights_gpu = attn_b + spine_b + interior_b + lm_head_b + embed_b

    vis_bpp = BYTES_PER_PARAM["nvfp4"] if regime.quantize_embed_vision else BYTES_PER_PARAM["bf16"]
    vision_gpu = 0 if offload_vision else int(round(profile.vision_params * vis_bpp))
    ple_total = int(round(profile.engram_ple_params * BYTES_PER_PARAM["engram_4bit"]))
    ple_gpu = 0 if offload_engram_ple else ple_total
    ple_host = ple_total if offload_engram_ple else 0

    # Reconcile all 4 flagship models against verified `results/*_frank_receipt.json` totals
    # so `weights_gpu_gib + vision_gpu_gib + compensators_gpu_gib + ple_host_gib == total_counted_bytes`
    # matches published HF `model.frk1` files cleanly with zero under-estimation.
    slug = _canonical_flagship_slug(profile)
    if (
        slug in ("inkling-2-mini", "muse-glimmer-30b", "mistral-5-nano", "qwen4-35b-a3b")
        and lm_head_mode == "zipf_native"
        and cpu_offload_layers == 0
    ):
        rec_tier = _get_verified_receipt_tier(profile, regime.artifact_name)
        if rec_tier is not None:
            rec_total = int(rec_tier["total_counted_bytes"])
            can_comp_rank = (
                (16 if regime.name == "q2-xs" else 64)
                if (not profile.is_moe and profile.compensable_linear_count > 0)
                else 0
            )
            full_lm = attn_b + spine_b + int(round(profile.interior_mlp_params * eff_int_bpp)) + lm_head_b + int(round(profile.embed_tokens_params * embed_bpp))
            full_comp = _compensator_bytes(profile, can_comp_rank)
            full_vis = int(round(profile.vision_params * vis_bpp))
            non_ple_target = max(0, rec_total - ple_total)
            delta = non_ple_target - (full_lm + full_comp + full_vis)
            if slug == "mistral-5-nano" and regime.name == "nl" and delta > 0:
                # Reconcile full-artifact residual across LM and BF16 vision so `vis->off` yields ~56.05 GiB LM-only (64GB fit).
                lm_bump = int(round(0.375 * GIB))
                vis_bump = delta - lm_bump
                if not offload_vision:
                    vision_gpu = max(0, vision_gpu + vis_bump)
                lm_weights_gpu = max(0, lm_weights_gpu + lm_bump)
            else:
                # Attribute residual proportionally to the quantized core payload so offload / MoE cache remain consistent
                lm_weights_gpu = max(0, lm_weights_gpu + int(round(delta * gpu_int_frac)))

    return lm_weights_gpu, comp_gpu, vision_gpu, ple_gpu, ple_host


def _max_ctx_that_fits(
    profile: ModelArchitectureProfile,
    free_kv_bytes: int,
    kv_mode: str,
    batch_size: int,
    cap_ctx: int,
) -> int:
    """Exact maximum context fitting `free_kv_bytes`, accounting for SWA piecewise-linear cap."""
    cap = max(1, int(cap_ctx))
    if free_kv_bytes <= 0:
        return 0
    b_per_tok_layer = _kv_bytes_per_tok_layer(profile, kv_mode) * max(1, int(batch_size))
    if b_per_tok_layer <= 0.0:
        return cap

    n_full = max(0, int(profile.num_full_attn_layers))
    n_swa = max(0, int(profile.num_swa_layers))
    sw = int(profile.sliding_window) if n_swa > 0 else 0

    if n_full == 0 and n_swa == 0:
        return cap

    if n_swa > 0 and sw > 0:
        # Compare against exact rounded `compute_kv_cache_bytes` at the sliding window boundary
        bytes_at_sw = compute_kv_cache_bytes(profile, sw, kv_mode, batch_size=batch_size)
        if free_kv_bytes >= bytes_at_sw:
            if n_full == 0:
                raw_ctx = cap
            else:
                swa_fixed = n_swa * sw * b_per_tok_layer
                raw_ctx = int((free_kv_bytes - swa_fixed) / (n_full * b_per_tok_layer))
        else:
            raw_ctx = int(free_kv_bytes / ((n_full + n_swa) * b_per_tok_layer))
    else:
        raw_ctx = int(free_kv_bytes / (max(1, n_full + n_swa) * b_per_tok_layer))

    raw_ctx = min(cap, max(0, raw_ctx))
    if cap >= 1024 and raw_ctx >= 1024:
        raw_ctx = (raw_ctx // 1024) * 1024
    # Exact safety check against rounding
    while raw_ctx > 0 and compute_kv_cache_bytes(profile, raw_ctx, kv_mode, batch_size=batch_size) > free_kv_bytes:
        raw_ctx = max(0, raw_ctx - (1024 if raw_ctx >= 2048 else 1))
    return raw_ctx


def _legal_kv_pool(profile: ModelArchitectureProfile, *, allow_manifold_kv: bool) -> List[Tuple[str, float, float, float, float, bool]]:
    """Architecture-aware default KV candidate pool.

    - Low-H_kv (<= 2) dense/SWA models (e.g. Muse-30B): strictly `bf16` and `fp8` ONLY!
    - Hybrid GDN/QSA MoE or H_kv > 2 models: `bf16 -> fp8 -> manifold_4b4b -> manifold_4b3b`
      (when `allow_manifold_kv=True`).
    """
    if is_low_hkv_dense_or_swa(profile) or not allow_manifold_kv:
        return [k for k in KV_MODES if k[0] in ("bf16", "fp8")]
    return [k for k in KV_MODES if k[0] in ("bf16", "fp8", "manifold_4b4b", "manifold_4b3b")]


def _compact_savings_gib(
    profile: ModelArchitectureProfile,
    *,
    lm_head_mode: str,
) -> float:
    """Exact GPU weight GiB saved by stepping down from `nl` to `compact` (LM-only, emb->CPU)."""
    nl_reg, cmp_reg = _WEIGHT_REGIMES[0], _WEIGHT_REGIMES[1]
    rank = 64 if (not profile.is_moe and profile.compensable_linear_count > 0) else 0
    nl_w, nl_c, _, _, _ = _compute_gpu_weight_bytes(
        profile,
        nl_reg,
        offload_engram_ple=(profile.engram_ple_params > 0),
        offload_vision=(profile.vision_params > 0),
        offload_embed_tokens=(profile.embed_tokens_params > 0),
        lm_head_mode=lm_head_mode,
        compensator_rank=rank,
    )
    cmp_w, cmp_c, _, _, _ = _compute_gpu_weight_bytes(
        profile,
        cmp_reg,
        offload_engram_ple=(profile.engram_ple_params > 0),
        offload_vision=(profile.vision_params > 0),
        offload_embed_tokens=(profile.embed_tokens_params > 0),
        lm_head_mode=lm_head_mode,
        compensator_rank=rank,
    )
    return float((nl_w + nl_c) - (cmp_w + cmp_c)) / float(GIB)


def _nl_lm_core_gib(profile: ModelArchitectureProfile, *, lm_head_mode: str = "zipf_native") -> float:
    nl_reg = _WEIGHT_REGIMES[0]
    rank = 64 if (not profile.is_moe and profile.compensable_linear_count > 0) else 0
    nl_w, nl_c, _, _, _ = _compute_gpu_weight_bytes(
        profile,
        nl_reg,
        offload_engram_ple=(profile.engram_ple_params > 0),
        offload_vision=(profile.vision_params > 0),
        offload_embed_tokens=(profile.embed_tokens_params > 0),
        lm_head_mode=lm_head_mode,
        compensator_rank=rank,
    )
    return float(nl_w + nl_c) / float(GIB)


def plan_vram_tier(
    profile: ModelArchitectureProfile,
    vram_gb: float,
    *,
    target_ctx: Optional[int] = None,
    min_ctx_ratio: float = 0.75,
    min_ctx_floor: int = 8192,
    batch_size: int = 1,
    allow_manifold_kv: bool = True,
    offload_engram_ple: Optional[bool] = None,
    offload_vision: Optional[bool] = None,
    allow_embed_offload: bool = True,
    allow_cold_moe_cpu_offload: bool = True,
    allow_dense_cpu_offload: bool = True,
    marlin_only: bool = True,
    unispec_drafter_mb: float = 48.0,
    runtime_headroom_gib: Optional[float] = None,
    gpu_memory_utilization: float = 0.90,
    lm_head_mode: str = "zipf_native",
    shippable_only: bool = False,
    compact_min_savings_gib: Optional[float] = None,
) -> VRAMTierRecipe:
    """Solve the downward-only Frank + ManifoldKV + offload recipe for one GPU VRAM bracket.

    Every feasible recipe strictly satisfies `total_gpu_gib <= gpu_memory_utilization * vram_gb`
    and never promotes weights above the `nl` (`near-lossless`) ceiling.
    """
    if not (0.1 <= float(gpu_memory_utilization) <= 1.0):
        raise ValueError(f"gpu_memory_utilization must be in [0.1, 1.0], got {gpu_memory_utilization!r}")
    if lm_head_mode not in VALID_LM_HEAD_MODES:
        raise ValueError(f"Unknown lm_head_mode {lm_head_mode!r}; expected one of {VALID_LM_HEAD_MODES}")

    vram_f = float(vram_gb)
    usable_vram_bytes = int(round(vram_f * float(gpu_memory_utilization) * GIB))
    def_ctx = default_target_ctx(profile, vram_f)
    req_ctx = def_ctx if target_ctx is None else max(1, min(int(target_ctx), int(profile.max_context)))
    eff_min_ctx = min(req_ctx, max(1, int(min_ctx_floor)))
    min_goal_ctx = min(req_ctx, max(eff_min_ctx, int(round(req_ctx * float(min_ctx_ratio)))))

    ws_b = (
        int(round(float(runtime_headroom_gib) * GIB))
        if runtime_headroom_gib is not None
        else _in_pool_workspace_bytes(batch_size)
    )
    gdn_b = compute_gdn_state_bytes(profile, batch_size=batch_size)
    drafter_b = int(round(float(unispec_drafter_mb) * MIB))
    fixed_overhead_b = ws_b + gdn_b + drafter_b

    kv_pool = _legal_kv_pool(profile, allow_manifold_kv=allow_manifold_kv)

    # 0-KL offload options (ordered preferred first)
    ple_opts = (
        [bool(offload_engram_ple)]
        if offload_engram_ple is not None
        else ([True] if profile.engram_ple_params > 0 else [False])
    )
    vis_opts = (
        [bool(offload_vision)]
        if offload_vision is not None
        else ([False, True] if profile.vision_params > 0 else [False])
    )
    emb_opts = [False, True] if (allow_embed_offload and profile.embed_tokens_params > 0) else [False]

    nl_reg, compact_reg, q2_reg, q2_xs_reg = _WEIGHT_REGIMES[0], _WEIGHT_REGIMES[1], _WEIGHT_REGIMES[2], _WEIGHT_REGIMES[3]
    compact_saves = _compact_savings_gib(profile, lm_head_mode=lm_head_mode)
    if compact_min_savings_gib is None:
        nl_core_gib = _nl_lm_core_gib(profile, lm_head_mode=lm_head_mode)
        eff_min_savings = 0.9 if nl_core_gib < 15.0 else ARTIFACT_DEDUP_MIN_SAVINGS_GIB
    else:
        eff_min_savings = float(compact_min_savings_gib)
    # Compact is eligible when `shippable_only=False` and it saves >= threshold;
    # Q2 / Q2-XS pure-VRAM tiers are always eligible when `shippable_only=False` so lower VRAM
    # brackets step down in bpw BEFORE ever falling back to CPU/MoE offload.
    compact_eligible = (not shippable_only) and (compact_saves >= eff_min_savings)
    q2_eligible = not shippable_only
    eligible_regimes: List[_WeightRegime] = [nl_reg]
    if compact_eligible:
        eligible_regimes.append(compact_reg)
    if q2_eligible:
        eligible_regimes.extend([q2_reg, q2_xs_reg])
    receipt_tiers = _load_verified_receipt_tables().get(_canonical_flagship_slug(profile) or "", None)
    if receipt_tiers is not None:
        eligible_regimes = [r for r in eligible_regimes if r.artifact_name in receipt_tiers] or [nl_reg]

    def _pick_comp_rank(reg: _WeightRegime, max_budget: int) -> Tuple[int, int]:
        if profile.is_moe or profile.compensable_linear_count <= 0:
            return 0, 0
        cands = (16,) if reg.name == "q2-xs" else (64, 32, 16)
        for r_cand in cands:
            cb = _compensator_bytes(profile, r_cand)
            if cb <= max(0, max_budget):
                return r_cand, cb
        return 0, 0

    def _search_pure_vram(
        reg: _WeightRegime,
        *,
        cand_emb_opts: Optional[Sequence[bool]] = None,
    ) -> Optional[Tuple[Any, ...]]:
        best_score = -1e9
        found: Optional[Tuple[Any, ...]] = None
        use_emb_opts = list(emb_opts) if cand_emb_opts is None else [x for x in cand_emb_opts if x in emb_opts]
        if not use_emb_opts:
            return None
        for o_ple in ple_opts:
            for o_vis in vis_opts:
                for o_emb in use_emb_opts:
                    lm_base, _, vis_b, ple_b, ple_host_b = _compute_gpu_weight_bytes(
                        profile,
                        reg,
                        offload_engram_ple=o_ple,
                        offload_vision=o_vis,
                        offload_embed_tokens=o_emb,
                        lm_head_mode=lm_head_mode,
                        compensator_rank=0,
                    )
                    static_no_comp = lm_base + vis_b + ple_b + fixed_overhead_b
                    if static_no_comp >= usable_vram_bytes:
                        continue
                    for kv_name, _, _, _, kv_q, uses_mkv in kv_pool:
                        # Prefer keeping full SVD rank=64 on dense models BEFORE shrinking KV!
                        comp_rank, comp_b = _pick_comp_rank(reg, usable_vram_bytes - static_no_comp)
                        free_for_kv = usable_vram_bytes - (static_no_comp + comp_b)
                        achieved_ctx = _max_ctx_that_fits(profile, free_for_kv, kv_name, batch_size, req_ctx)
                        if achieved_ctx < eff_min_ctx and comp_rank > 0:
                            # Fallback: try smaller SVD rank if needed to meet min_ctx
                            for r_try in (32, 16, 0):
                                if r_try >= comp_rank:
                                    continue
                                cb_try = _compensator_bytes(profile, r_try)
                                c_try = _max_ctx_that_fits(
                                    profile, usable_vram_bytes - static_no_comp - cb_try, kv_name, batch_size, req_ctx
                                )
                                if c_try >= eff_min_ctx:
                                    comp_rank, comp_b, achieved_ctx = r_try, cb_try, c_try
                                    break
                        if achieved_ctx < eff_min_ctx:
                            continue
                        kv_b = compute_kv_cache_bytes(profile, achieved_ctx, kv_name, batch_size=batch_size)
                        total_gpu = static_no_comp + comp_b + kv_b
                        if total_gpu > usable_vram_bytes:
                            continue

                        ctx_cov = achieved_ctx / float(max(1, req_ctx))
                        ctx_bonus = (
                            10.0 if achieved_ctx >= req_ctx
                            else (5.0 * ctx_cov if achieved_ctx >= min_goal_ctx else 1.5 * ctx_cov)
                        )
                        # Strongly prefer keeping full SVD-64/32 on dense models (-27.6% KL for 0.35 GiB)
                        svd_bonus = 1.2 * (comp_rank / 64.0) if (not profile.is_moe and profile.compensable_linear_count > 0) else 0.0
                        # Prefer higher-precision KV (`bf16 > fp8 > 4b4b > 4b3b`)
                        kv_score = 0.80 * kv_q
                        # Prefer min-KL downward offload order: PLE->host (0-KL) -> vision->off -> embed->CPU
                        offload_tiebreak = (
                            (0.01 if o_ple else 0.0)
                            + (-0.02 if o_vis else 0.0)
                            + (-0.04 if o_emb else 0.0)
                        )
                        score = ctx_bonus + 4.0 * reg.quality_score + svd_bonus + kv_score + offload_tiebreak
                        if score > best_score:
                            best_score = score
                            found = (
                                reg,
                                kv_name,
                                uses_mkv,
                                o_ple,
                                o_vis,
                                o_emb,
                                0.0,       # cold_moe_cpu_offload_frac
                                0,         # cpu_offload_layers
                                comp_rank,
                                achieved_ctx,
                                lm_base,
                                comp_b,
                                vis_b,
                                ple_b,
                                ple_host_b,
                                kv_b,
                                total_gpu,
                                min(1.0, reg.quality_score),
                            )
        return found

    # Step 1 & Step 2: Strictly downward pure-VRAM ladder (`nl -> compact -> q2 -> q2-xs`).
    # On < 16 GB brackets (12 GB / 8 GB), try ALL eligible regimes with 100% of weights &
    # embeddings IN VRAM (`o_emb=False`) BEFORE ever allowing CPU `embed_tokens` offload!
    best_cfg = None
    if vram_f < 16.0:
        for cand_reg in eligible_regimes:
            best_cfg = _search_pure_vram(cand_reg, cand_emb_opts=(False,))
            if best_cfg is not None:
                break
        if best_cfg is None and True in emb_opts:
            for cand_reg in eligible_regimes:
                best_cfg = _search_pure_vram(cand_reg, cand_emb_opts=(True,))
                if best_cfg is not None:
                    break
    else:
        for cand_reg in eligible_regimes:
            best_cfg = _search_pure_vram(cand_reg, cand_emb_opts=emb_opts)
            if best_cfg is not None:
                break

    # Step 3: Explicit fallback offload ONLY when the model physically exceeds VRAM even at
    # the lowest eligible quantization tier (`q2-xs`, or `nl` when `shippable_only=True`).
    if best_cfg is None and profile.is_moe and allow_cold_moe_cpu_offload:
        reg_off = eligible_regimes[-1]
        o_ple = ple_opts[0] if len(ple_opts) == 1 else (profile.engram_ple_params > 0)
        o_vis = vis_opts[-1]  # offload vision first
        o_emb = emb_opts[-1]  # offload untied embed_tokens first
        lm_full, _, vis_b, ple_b, ple_host_b = _compute_gpu_weight_bytes(
            profile,
            reg_off,
            offload_engram_ple=o_ple,
            offload_vision=o_vis,
            offload_embed_tokens=o_emb,
            lm_head_mode=lm_head_mode,
            cold_moe_cpu_offload_frac=0.0,
        )
        lm_zero, _, _, _, _ = _compute_gpu_weight_bytes(
            profile,
            reg_off,
            offload_engram_ple=o_ple,
            offload_vision=o_vis,
            offload_embed_tokens=o_emb,
            lm_head_mode=lm_head_mode,
            cold_moe_cpu_offload_frac=1.0,
        )
        # Note: `_compute_gpu_weight_bytes` clamps `cold_moe_cpu_offload_frac` at 0.95 -> compute exact routed_total_b
        routed_total_b = int(round(profile.interior_mlp_params * _interior_codec_bpp(profile, reg_off)))
        non_routed_b = lm_full - routed_total_b

        best_off_score = -1e9
        for kv_name, _, _, _, kv_q, uses_mkv in kv_pool:
            kv_b = compute_kv_cache_bytes(profile, req_ctx, kv_name, batch_size=batch_size)
            free_for_routed = usable_vram_bytes - (non_routed_b + vis_b + ple_b + fixed_overhead_b + kv_b)
            if free_for_routed <= 0 or routed_total_b <= 0:
                continue
            raw_cache_frac = min(0.95, float(free_for_routed) / float(routed_total_b))
            # Snap down to clean 5% increments (or exact slot step if < 10%)
            if raw_cache_frac >= 0.10:
                cache_frac = math.floor(raw_cache_frac * 20.0) / 20.0
            else:
                cache_frac = math.floor(raw_cache_frac * 100.0) / 100.0
            if cache_frac <= 0.0:
                continue
            off_frac = round(1.0 - cache_frac, 4)
            lm_b = non_routed_b + int(round(routed_total_b * cache_frac))
            total_gpu = lm_b + vis_b + ple_b + fixed_overhead_b + kv_b
            if total_gpu > usable_vram_bytes:
                continue
            # Maximize GPU hot-expert cache residency first, then KV quality
            score = 5.0 * cache_frac + 0.40 * kv_q
            if score > best_off_score:
                best_off_score = score
                best_cfg = (
                    reg_off,
                    kv_name,
                    uses_mkv,
                    o_ple,
                    o_vis,
                    o_emb,
                    off_frac,
                    0,
                    0,
                    req_ctx,
                    lm_b,
                    0,
                    vis_b,
                    ple_b,
                    ple_host_b,
                    kv_b,
                    total_gpu,
                    round(reg_off.quality_score, 4),
                )

    if best_cfg is None and (not profile.is_moe) and allow_dense_cpu_offload and profile.num_layers > 1:
        reg_off = eligible_regimes[-1]
        o_ple = ple_opts[0] if len(ple_opts) == 1 else (profile.engram_ple_params > 0)
        o_vis = vis_opts[-1]
        o_emb = emb_opts[-1]
        comp_rank = (16 if reg_off.name == "q2-xs" else 64) if profile.compensable_linear_count > 0 else 0
        best_dense_score = -1e9
        for kv_name, _, _, _, kv_q, uses_mkv in kv_pool:
            kv_b = compute_kv_cache_bytes(profile, req_ctx, kv_name, batch_size=batch_size)
            # Find minimum integer offloaded layers that fit within usable_vram_bytes
            for off_l in range(1, profile.num_layers):
                lm_b, comp_b, vis_b, ple_b, ple_host_b = _compute_gpu_weight_bytes(
                    profile,
                    reg_off,
                    offload_engram_ple=o_ple,
                    offload_vision=o_vis,
                    offload_embed_tokens=o_emb,
                    lm_head_mode=lm_head_mode,
                    cpu_offload_layers=off_l,
                    compensator_rank=comp_rank,
                )
                total_gpu = lm_b + comp_b + vis_b + ple_b + fixed_overhead_b + kv_b
                if total_gpu <= usable_vram_bytes:
                    keep_frac = float(profile.num_layers - off_l) / float(profile.num_layers)
                    score = 5.0 * keep_frac + 0.40 * kv_q
                    if score > best_dense_score:
                        best_dense_score = score
                        best_cfg = (
                            reg_off,
                            kv_name,
                            uses_mkv,
                            o_ple,
                            o_vis,
                            o_emb,
                            0.0,
                            off_l,
                            comp_rank,
                            req_ctx,
                            lm_b,
                            comp_b,
                            vis_b,
                            ple_b,
                            ple_host_b,
                            kv_b,
                            total_gpu,
                            round(reg_off.quality_score, 4),
                        )
                    break

    tier_label = f"{int(vram_f)}GB" if vram_f.is_integer() else f"{vram_f:g}GB"

    if best_cfg is None:
        return VRAMTierRecipe(
            tier_label=tier_label,
            vram_gb=vram_f,
            model_name=profile.name,
            feasible=False,
            regime_name="infeasible",
            artifact_name="nl",
            preset="near-lossless",
            base_mode="nvfp4",
            attn_precision="fp8",
            allow_cold_mode_c=False,
            cold_mode_c_n16=48,
            compensator_rank=0,
            fisher_fp8_frac=0.0,
            promoted_fp8_layers=[],
            marlin_pure=False,
            serve_speed_tier="infeasible",
            lm_head_policy="no_mode_c_tail",
            lm_head_mode=lm_head_mode,
            offload_engram_ple=profile.engram_ple_params > 0,
            offload_vision=profile.vision_params > 0,
            offload_embed_tokens=profile.embed_tokens_params > 0,
            cold_moe_cpu_offload_frac=1.0 if profile.is_moe else 0.0,
            moe_cache_frac=0.0 if profile.is_moe else 1.0,
            moe_cache_slots=0,
            cpu_offload_layers=profile.num_layers if not profile.is_moe else 0,
            kv_cache_dtype=kv_pool[-1][0],
            uses_manifold_kv=kv_pool[-1][5],
            batch_size=int(batch_size),
            target_ctx=req_ctx,
            default_ctx=def_ctx,
            achieved_ctx=0,
            max_ctx_manifold=0,
            max_ctx_manifold_kv_dtype=kv_pool[-1][0],
            ctx_coverage_pct=0.0,
            gpu_memory_utilization=float(gpu_memory_utilization),
            usable_vram_gib=round(usable_vram_bytes / GIB, 3),
            weights_gpu_gib=0.0,
            compensators_gpu_gib=0.0,
            vision_gpu_gib=0.0,
            ple_gpu_gib=0.0,
            ple_host_gib=round(profile.engram_ple_params * BYTES_PER_PARAM["engram_4bit"] / GIB, 3),
            kv_cache_gib=0.0,
            gdn_state_gib=round(gdn_b / GIB, 3),
            drafter_gpu_gib=round(drafter_b / GIB, 3),
            runtime_headroom_gib=round(ws_b / GIB, 3),
            total_gpu_gib=0.0,
            free_margin_gib=0.0,
            effective_gpu_bpw=0.0,
            quality_score=0.0,
            shippable_only=bool(shippable_only),
            kl_gate_required=False,
            quantize_cmd="",
            serve_cmd="",
            xe_serve_cmd="",
            notes=[f"Model exceeds {tier_label} usable VRAM ({usable_vram_bytes / GIB:.2f} GiB @ {gpu_memory_utilization:.2f})"],
        )

    (
        reg,
        kv_name,
        uses_mkv,
        o_ple,
        o_vis,
        o_emb,
        moe_off,
        dense_off_layers,
        comp_rank,
        achieved_ctx,
        lm_final,
        comp_final,
        vis_final,
        ple_final,
        ple_host_final,
        kv_b,
        total_gpu,
        q_score,
    ) = best_cfg

    # Compute `max_ctx_manifold`: maximum resident context up to `profile.max_context`
    # with ManifoldKV (`manifold_4b4b` when `allow_manifold_kv=True`, else `fp8`).
    static_b = lm_final + comp_final + vis_final + ple_final + fixed_overhead_b
    free_for_max_kv = max(0, usable_vram_bytes - static_b)
    max_mkv_dtype = "manifold_4b4b" if allow_manifold_kv else "fp8"
    max_ctx_manifold = _max_ctx_that_fits(
        profile, free_for_max_kv, max_mkv_dtype, batch_size, int(profile.max_context)
    )
    max_ctx_manifold = max(int(achieved_ctx), int(max_ctx_manifold))

    moe_cache_frac = round(1.0 - float(moe_off), 4) if profile.is_moe else 1.0
    moe_cache_slots = (
        max(1, int(round(moe_cache_frac * profile.num_experts)))
        if (profile.is_moe and moe_off > 0.0 and profile.num_experts > 0)
        else 0
    )

    # Fixed per-artifact `effective_gpu_bpw` derived from the full LM core payload & parameters
    # so the SAME artifact (`nl/`, `compact/`, `q2/`, `q2-xs/`) never changes bpw across GPU columns!
    art_comp_rank = (
        (32 if reg.name == "q2-xs" else 64)
        if (not profile.is_moe and profile.compensable_linear_count > 0)
        else 0
    )
    art_lm_b, art_comp_b, _, _, _ = _compute_gpu_weight_bytes(
        profile,
        reg,
        offload_engram_ple=(profile.engram_ple_params > 0),
        offload_vision=(profile.vision_params > 0),
        offload_embed_tokens=False,
        lm_head_mode=lm_head_mode,
        cold_moe_cpu_offload_frac=0.0,
        cpu_offload_layers=0,
        compensator_rank=art_comp_rank,
    )
    eff_reg = _resolve_compact_regime_for_profile(profile, reg)
    rec_tier = _get_verified_receipt_tier(profile, reg.artifact_name)
    if rec_tier is not None:
        eff_bpw = float(rec_tier["effective_bpw"])
    else:
        eff_bpw = ((art_lm_b + art_comp_b) * 8.0) / float(max(1, profile.lm_core_params))
    eff_n16 = eff_reg.cold_mode_c_n16_moe if profile.is_moe else eff_reg.cold_mode_c_n16_dense

    # Promoted FP8 layers are ONLY the fixed Law-5 spine (never upward FP8 promotion above `nl`)
    if profile.is_moe:
        promoted_layers = [0] if profile.num_layers >= 1 else []
    else:
        promoted_layers = (
            [0, profile.num_layers - 1]
            if profile.num_layers >= 3
            else ([0] if profile.num_layers >= 1 else [])
        )

    # Construct ready-to-run CLI commands pointing at the deduplicated artifact folder (`nl` or `compact` / `q2` / `q2-xs`)
    is_nemochonk = profile.model_type in ("nemochonk", "nemochonk_text", "mistral_5_nano")
    slug = (
        "Mistral-5-Nano"
        if (is_nemochonk or profile.name.strip().lower().endswith("nemochonk-nano-95b-a7b-preview"))
        else profile.name.split("/")[-1]
    )
    artifact_dir = f"./{slug}-Frank/{reg.artifact_name}"
    eff_cmd_attn = (
        eff_reg.dense_attn_codec
        if (not profile.is_moe and eff_reg.dense_attn_codec is not None)
        else eff_reg.attn_precision
    )
    if eff_cmd_attn.startswith("mode_c"):
        eff_cmd_attn = "mode_c"
    q_parts = [
        f"frank quantize {profile.name}",
        f"--out {artifact_dir}",
        f"--preset {eff_reg.preset}",
        f"--attn-precision {eff_cmd_attn}",
        f"--mode-n {eff_reg.base_mode}",
    ]
    if reg.allow_cold_mode_c:
        q_parts.append("--allow-cold-mode-c")
    if comp_rank > 0:
        q_parts.append(f"--compensator-rank {comp_rank}")

    env_prefix: List[str] = []
    if o_ple and profile.engram_ple_params > 0:
        env_prefix.append("FRANK_HOST_MMAP_PLE=1")
    if o_emb and profile.embed_tokens_params > 0:
        env_prefix.append("FRANK_OFFLOAD_EMBED_TOKENS=1")
    if profile.is_moe and moe_off > 0.0:
        env_prefix.append(f"FRANK_MOE_CACHE_FRAC={moe_cache_frac:.2f}")
    if (not profile.is_moe) and dense_off_layers > 0:
        env_prefix.append(f"FRANK_CPU_OFFLOAD_LAYERS={dense_off_layers}")

    s_parts = env_prefix + [
        f"vllm serve {artifact_dir}",
        "--quantization frank",
        "--load-format frank",
        f"--gpu-memory-utilization {gpu_memory_utilization:g}",
        f"--max-model-len {achieved_ctx}",
    ]
    if o_vis and profile.vision_params > 0:
        s_parts.append("--language-model-only")
    if kv_name != "bf16":
        s_parts.append(f"--kv-cache-dtype {kv_name}")

    xe_parts = [
        "xe-serve",
        f"--model {artifact_dir}",
        f"--max-seq {achieved_ctx}",
    ]
    if kv_name != "bf16":
        if profile.model_type in ("muse_glimmer", "muse_glimmer_text"):
            # `xe-serve` does not support `--kv-quant fp8` for Muse-Glimmer (bf16 or int4 only).
            xe_kv_val: Optional[str] = "int4" if kv_name == "int4" else None
        else:
            xe_kv_map = {
                "fp8": "int8",
                "manifold_4b4b": "manifold_4b",
                "manifold_4b3b": "manifold_3b",
                "manifold_3b3b": "manifold_3b",
                "manifold_4b2b": "manifold_4b_s4d2b",
                "manifold_s4d_2b2b": "manifold_s4d2b",
            }
            xe_kv_val = xe_kv_map.get(kv_name, kv_name)
        if xe_kv_val is not None:
            xe_parts.append(f"--kv-quant {xe_kv_val}")
    if profile.is_moe and moe_cache_slots > 0:
        if is_nemochonk:
            routed_total_gib = (profile.interior_mlp_params * _interior_codec_bpp(profile, reg)) / float(GIB)
            cold_host_gib = routed_total_gib * float(moe_off)
            # Cap host MoE buffer strictly below 62 GiB host RAM (leaving headroom for OS/runtime)
            moe_host_gb = max(4, min(48, int(math.ceil(cold_host_gib + 2.0))))
            xe_parts.append(f"--expert-vram-slots {moe_cache_slots} --moe-cpu-cold auto --moe-host-gb {moe_host_gb}")
        else:
            xe_parts.append(f"--moe-cache-slots {moe_cache_slots}")
    if (not profile.is_moe) and dense_off_layers > 0:
        xe_parts.append(f"--cpu-offload-layers {dense_off_layers}")
    if o_vis and profile.vision_params > 0:
        xe_parts.append("--no-vision")

    notes: List[str] = []
    if o_ple and profile.engram_ple_params > 0:
        notes.append(f"Engram/PLE host-mmap 4-bit ({ple_host_final / GIB:.2f} GiB host, 0 GiB GPU)")
    if o_vis and profile.vision_params > 0:
        notes.append("Vision encoder offloaded (--language-model-only)")
    if o_emb and profile.embed_tokens_params > 0:
        notes.append("Untied embed_tokens CPU-offloaded (FRANK_OFFLOAD_EMBED_TOKENS=1)")
    if comp_rank > 0:
        notes.append(f"X-weighted BF16 SVD compensators rank={comp_rank} ({comp_final / MIB:.0f} MiB)")
    if is_low_hkv_dense_or_swa(profile):
        notes.append(f"Low-H_kv ({profile.num_kv_heads}) KV floor enforced: default kv >= fp8 (ManifoldKV 4b4b opt-in up to {max_ctx_manifold // 1024}k)")
    if reg.requires_compact_kernel:
        notes.append("Stage-2 KL-gated Mode-C 0x3600 artifact (verify L4 KL gate before shipping)")
    if profile.is_moe and moe_off > 0.0:
        notes.append(
            f"MoE hot-expert cache: {int(round(moe_cache_frac * 100))}% GPU ({moe_cache_slots}/{profile.num_experts} slots), "
            f"{int(round(moe_off * 100))}% pinned host RAM (0 weight KL loss vs {reg.artifact_name})"
        )
    if (not profile.is_moe) and dense_off_layers > 0:
        notes.append(
            f"Dense hybrid CPU layer offload: {dense_off_layers}/{profile.num_layers} layers on CPU "
            f"(honest floor; never ships <3.0 bpw dense weights)"
        )

    if profile.is_moe and moe_off > 0.0:
        speed_tier = "hybrid_moe_cache"
    elif (not profile.is_moe) and dense_off_layers > 0:
        speed_tier = "hybrid_cpu_offload"
    elif reg.marlin_pure:
        speed_tier = "marlin_100pct"
    elif reg.name in ("q2", "q2-xs"):
        speed_tier = "q2_mode_c"
    else:
        speed_tier = "compact_mode_c"

    return VRAMTierRecipe(
        tier_label=tier_label,
        vram_gb=vram_f,
        model_name=profile.name,
        feasible=True,
        regime_name=reg.name,
        artifact_name=reg.artifact_name,
        preset=eff_reg.preset,
        base_mode=eff_reg.base_mode,
        attn_precision=eff_cmd_attn,
        allow_cold_mode_c=reg.allow_cold_mode_c,
        cold_mode_c_n16=eff_n16,
        compensator_rank=int(comp_rank),
        fisher_fp8_frac=0.0,
        promoted_fp8_layers=promoted_layers,
        marlin_pure=bool(reg.marlin_pure),
        serve_speed_tier=speed_tier,
        lm_head_policy=eff_reg.dense_lm_head_policy if (not profile.is_moe and eff_reg.dense_lm_head_policy is not None) else eff_reg.lm_head_policy,
        lm_head_mode=lm_head_mode,
        offload_engram_ple=bool(o_ple),
        offload_vision=bool(o_vis),
        offload_embed_tokens=bool(o_emb),
        cold_moe_cpu_offload_frac=float(moe_off),
        moe_cache_frac=float(moe_cache_frac),
        moe_cache_slots=int(moe_cache_slots),
        cpu_offload_layers=int(dense_off_layers),
        kv_cache_dtype=kv_name,
        uses_manifold_kv=bool(uses_mkv),
        batch_size=int(batch_size),
        target_ctx=int(req_ctx),
        default_ctx=int(def_ctx),
        achieved_ctx=int(achieved_ctx),
        max_ctx_manifold=int(max_ctx_manifold),
        max_ctx_manifold_kv_dtype=max_mkv_dtype,
        ctx_coverage_pct=round(100.0 * achieved_ctx / float(max(1, req_ctx)), 1),
        gpu_memory_utilization=float(gpu_memory_utilization),
        usable_vram_gib=round(usable_vram_bytes / GIB, 3),
        weights_gpu_gib=round(lm_final / GIB, 3),
        compensators_gpu_gib=round(comp_final / GIB, 3),
        vision_gpu_gib=round(vis_final / GIB, 3),
        ple_gpu_gib=round(ple_final / GIB, 3),
        ple_host_gib=round(ple_host_final / GIB, 3),
        kv_cache_gib=round(kv_b / GIB, 3),
        gdn_state_gib=round(gdn_b / GIB, 3),
        drafter_gpu_gib=round(drafter_b / GIB, 3),
        runtime_headroom_gib=round(ws_b / GIB, 3),
        total_gpu_gib=round(total_gpu / GIB, 3),
        free_margin_gib=round((usable_vram_bytes - total_gpu) / GIB, 3),
        effective_gpu_bpw=round(eff_bpw, 4),
        quality_score=round(q_score, 4),
        shippable_only=bool(shippable_only),
        kl_gate_required=bool(reg.requires_compact_kernel),
        quantize_cmd=" ".join(q_parts),
        serve_cmd=" ".join(s_parts),
        xe_serve_cmd=" ".join(xe_parts),
        notes=notes,
    )


def build_vram_ladder(
    model_or_profile: str | Path | Mapping[str, Any] | ModelArchitectureProfile,
    *,
    vram_tiers_gb: Optional[Sequence[float]] = None,
    target_ctx: Optional[int] = None,
    min_ctx_ratio: float = 0.75,
    min_ctx_floor: int = 8192,
    batch_size: int = 1,
    allow_manifold_kv: bool = True,
    offload_engram_ple: Optional[bool] = None,
    offload_vision: Optional[bool] = None,
    allow_embed_offload: bool = True,
    allow_cold_moe_cpu_offload: bool = True,
    allow_dense_cpu_offload: bool = True,
    marlin_only: bool = True,
    unispec_drafter_mb: float = 48.0,
    gpu_memory_utilization: float = 0.90,
    lm_head_mode: str = "zipf_native",
    shippable_only: bool = False,
    compact_min_savings_gib: Optional[float] = None,
) -> List[VRAMTierRecipe]:
    """Generate an ordered strictly-downward VRAM ladder across GPU memory tiers."""
    profile = load_model_profile(model_or_profile)
    raw_tiers = (
        vram_tiers_gb
        if vram_tiers_gb is not None
        else (DEFAULT_VRAM_TIERS_LARGE if profile.lm_core_params >= LARGE_MODEL_CORE_PARAMS_THRESHOLD else DEFAULT_VRAM_TIERS_GB)
    )
    tiers = sorted({float(g) for g in raw_tiers}, reverse=True)
    return [
        plan_vram_tier(
            profile,
            vram_gb=g,
            target_ctx=target_ctx,
            min_ctx_ratio=min_ctx_ratio,
            min_ctx_floor=min_ctx_floor,
            batch_size=batch_size,
            allow_manifold_kv=allow_manifold_kv,
            offload_engram_ple=offload_engram_ple,
            offload_vision=offload_vision,
            allow_embed_offload=allow_embed_offload,
            allow_cold_moe_cpu_offload=allow_cold_moe_cpu_offload,
            allow_dense_cpu_offload=allow_dense_cpu_offload,
            marlin_only=marlin_only,
            unispec_drafter_mb=unispec_drafter_mb,
            gpu_memory_utilization=gpu_memory_utilization,
            lm_head_mode=lm_head_mode,
            shippable_only=shippable_only,
            compact_min_savings_gib=compact_min_savings_gib,
        )
        for g in tiers
    ]


def deduplicate_ladder_artifacts(recipes: Sequence[VRAMTierRecipe]) -> List[VRAMTierRecipe]:
    """Return ONLY distinct downward weight artifacts (`nl`, `compact`, `q2`, `q2-xs`)."""
    seen: Dict[str, VRAMTierRecipe] = {}
    order = ("nl", "compact", "q2", "q2-xs")
    for r in recipes:
        if not r.feasible:
            continue
        art = r.artifact_name
        if art not in seen:
            seen[art] = r
        else:
            # Prefer the highest-VRAM non-offloaded canonical recipe for each artifact
            prev = seen[art]
            if (prev.cold_moe_cpu_offload_frac > 0 or prev.cpu_offload_layers > 0) and (
                r.cold_moe_cpu_offload_frac == 0 and r.cpu_offload_layers == 0
            ):
                seen[art] = r
    out: List[VRAMTierRecipe] = []
    for k in order:
        if k in seen:
            out.append(seen[k])
    for k, v in seen.items():
        if k not in order:
            out.append(v)
    return out


def build_serve_matrix(
    model_or_profile: str | Path | Mapping[str, Any] | ModelArchitectureProfile,
    *,
    brackets_gb: Optional[Sequence[float]] = None,
    gpu_memory_utilization: float = 0.90,
    lm_head_mode: str = "zipf_native",
    shippable_only: bool = False,
    batch_size: int = 1,
    allow_manifold_kv: bool = True,
    compact_min_savings_gib: Optional[float] = None,
) -> List[VRAMTierRecipe]:
    """Build the canonical Serve Matrix (`32GB+ / 24 / 16 / 12 / 8 GB`, or `64GB+ / 48 / 32 / 24 / 16 / 12 GB` for >=40B models)."""
    profile = load_model_profile(model_or_profile)
    eff_brackets = (
        brackets_gb
        if brackets_gb is not None
        else (DEFAULT_VRAM_TIERS_LARGE if profile.lm_core_params >= LARGE_MODEL_CORE_PARAMS_THRESHOLD else DEFAULT_SERVE_BRACKETS_GB)
    )
    return build_vram_ladder(
        profile,
        vram_tiers_gb=eff_brackets,
        batch_size=batch_size,
        allow_manifold_kv=allow_manifold_kv,
        gpu_memory_utilization=gpu_memory_utilization,
        lm_head_mode=lm_head_mode,
        shippable_only=shippable_only,
        compact_min_savings_gib=compact_min_savings_gib,
    )


def _format_offload_tags(r: VRAMTierRecipe) -> str:
    tags: List[str] = []
    if r.offload_engram_ple:
        tags.append(f"PLE->host({r.ple_host_gib:.2f}G)")
    if r.offload_vision:
        tags.append("vis->off")
    if r.offload_embed_tokens:
        tags.append("emb->CPU")
    if r.cold_moe_cpu_offload_frac > 0:
        tags.append(f"moe_cache={int(round(r.moe_cache_frac * 100))}%({r.moe_cache_slots}s)")
    if r.cpu_offload_layers > 0:
        tags.append(f"cpu_offload_layers={r.cpu_offload_layers}")
    return ",".join(tags) if tags else "all-gpu"


def format_serve_matrix(recipes: Sequence[VRAMTierRecipe]) -> str:
    """Render the deduplicated artifacts + 5-Bracket Serve Matrix with vLLM & xe-serve one-liners."""
    if not recipes:
        return "(empty serve matrix)"
    r0 = recipes[0]
    artifacts = deduplicate_ladder_artifacts(recipes)
    art_list = ", ".join(f"{a.artifact_name}/ ({a.preset})" for a in artifacts) or "none"
    lines = [
        f"Frank Downward Quant Ladder & Serve Matrix: {r0.model_name}",
        f"  util={r0.gpu_memory_utilization:.2f} | lm_head={r0.lm_head_mode} | shippable_only={r0.shippable_only} | B={r0.batch_size}",
        f"  Distinct HF artifacts ({len(artifacts)}): {art_list}",
    ]
    for r in recipes:
        bracket = f"{r.tier_label}+" if r.vram_gb >= 32.0 and r.vram_gb == max(x.vram_gb for x in recipes) else r.tier_label
        if not r.feasible:
            lines.append(f"  {bracket:>5s} | INFEASIBLE ({'; '.join(r.notes)})")
            continue
        off_s = _format_offload_tags(r)
        svd_s = f"+svd{r.compensator_rank}" if r.compensator_rank > 0 else ""
        w_tot = r.weights_gpu_gib + r.compensators_gpu_gib + r.vision_gpu_gib + r.ple_gpu_gib
        max_ctx_k = f"{r.max_ctx_manifold // 1024}k" if r.max_ctx_manifold >= 1024 else str(r.max_ctx_manifold)
        def_ctx_k = f"{r.achieved_ctx // 1024}k" if r.achieved_ctx >= 1024 else str(r.achieved_ctx)
        lines.append(
            f"  {bracket:>5s} | {r.artifact_name}{svd_s} ({r.effective_gpu_bpw:.2f}bpw, {r.serve_speed_tier}) "
            f"| ctx={def_ctx_k} ({r.kv_cache_dtype} {r.kv_cache_gib:.2f}G, max_mkv={max_ctx_k}) "
            f"| GPU={r.total_gpu_gib:.2f}/{r.usable_vram_gib:.2f}G (W={w_tot:.2f}G) "
            f"| {off_s}"
        )
        lines.append(f"        vllm:     {r.serve_cmd}")
        lines.append(f"        xe-serve: {r.xe_serve_cmd}")
    return "\n".join(lines)


def format_vram_ladder(recipes: Sequence[VRAMTierRecipe]) -> str:
    """Format a compact plain-text summary of a downward VRAM ladder + deduplicated artifacts."""
    if not recipes:
        return "(empty ladder)"
    r0 = recipes[0]
    artifacts = deduplicate_ladder_artifacts(recipes)
    art_summary = ", ".join(f"{a.artifact_name}/" for a in artifacts) or "none"
    lines = [
        f"Frank VRAM-Tier Quant Ladder: {r0.model_name} "
        f"(util={r0.gpu_memory_utilization:.2f}, lm_head={r0.lm_head_mode}, shippable_only={r0.shippable_only}, B={r0.batch_size})",
        f"  Artifacts ({len(artifacts)}): {art_summary}",
    ]
    for r in recipes:
        if not r.feasible:
            lines.append(f"  {r.tier_label:>4s} | INFEASIBLE ({'; '.join(r.notes)})")
            continue
        off_s = _format_offload_tags(r)
        svd_s = f"+svd{r.compensator_rank}" if r.compensator_rank > 0 else ""
        w_tot = r.weights_gpu_gib + r.compensators_gpu_gib + r.vision_gpu_gib + r.ple_gpu_gib
        ctx_k = f"{r.achieved_ctx // 1024}k" if r.achieved_ctx >= 1024 else str(r.achieved_ctx)
        max_k = f"{r.max_ctx_manifold // 1024}k" if r.max_ctx_manifold >= 1024 else str(r.max_ctx_manifold)
        lines.append(
            f"  {r.tier_label:>4s} | {r.artifact_name}{svd_s} ({r.effective_gpu_bpw:.2f}bpw, {r.serve_speed_tier}) "
            f"| ctx={ctx_k} ({r.kv_cache_dtype} {r.kv_cache_gib:.2f}G, max_mkv={max_k}) "
            f"| GPU={r.total_gpu_gib:.2f}/{r.usable_vram_gib:.2f}G (W={w_tot:.2f}G) "
            f"| {off_s}"
        )
    return "\n".join(lines)


def render_hf_ladder_card(
    recipe: VRAMTierRecipe,
    *,
    repo_id: str,
    base_model_id: str,
    all_tiers: Optional[Sequence[VRAMTierRecipe]] = None,
    revision: Optional[str] = None,
) -> str:
    """Render a clean HuggingFace model card (`README.md`) for a deduplicated downward artifact."""
    tier_sub = revision or recipe.artifact_name
    local_dir = f"./{recipe.model_name.split('/')[-1]}-Frank"
    serve_line = recipe.serve_cmd
    xe_line = recipe.xe_serve_cmd
    lines = [
        "---",
        f"base_model: {base_model_id}",
        "base_model_relation: quantized",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "  - frank",
        "  - frk1",
        "  - quantization",
        "  - vllm",
        f"  - frank-{recipe.artifact_name}",
        "license: apache-2.0",
        "---",
        "",
        f"# {repo_id.split('/')[-1]} — `{tier_sub}/`",
        "",
        f"Pre-quantized **Frank (FRK1)** `{recipe.artifact_name}` build of `{base_model_id}` "
        f"targeting **{recipe.tier_label} VRAM** (`{recipe.usable_vram_gib:.2f} GiB` usable @ "
        f"`{recipe.gpu_memory_utilization:.2f}`) with **{recipe.achieved_ctx:,}-token** default context "
        f"(up to **{recipe.max_ctx_manifold:,}** with `{recipe.max_ctx_manifold_kv_dtype}`).",
        "",
        "## VRAM Budget Ledger",
        f"- **Target GPU:** `{recipe.tier_label}` (`{recipe.total_gpu_gib:.2f} / {recipe.usable_vram_gib:.2f} GiB` usable, `{recipe.free_margin_gib:.2f} GiB` free)",
        f"- **Artifact / Regime:** `{recipe.artifact_name}/` (`{recipe.preset}`, `{recipe.effective_gpu_bpw:.2f} bpw`, `{recipe.serve_speed_tier}`)",
        f"- **Weights on GPU:** `{recipe.weights_gpu_gib:.2f} GiB` + SVD compensators `{recipe.compensators_gpu_gib:.2f} GiB` (rank `{recipe.compensator_rank}`, `lm_head={recipe.lm_head_mode}`)",
        f"- **KV Cache:** `{recipe.kv_cache_gib:.2f} GiB` (`{recipe.kv_cache_dtype}` @ `{recipe.achieved_ctx:,}` tokens, `B={recipe.batch_size}`; max ManifoldKV `{recipe.max_ctx_manifold:,}`)",
        f"- **Offloading:** PLE host-mmap=`{recipe.offload_engram_ple}` (`{recipe.ple_host_gib:.2f} GiB` host), Vision offloaded=`{recipe.offload_vision}`, Embed CPU=`{recipe.offload_embed_tokens}`, MoE cache=`{int(round(recipe.moe_cache_frac * 100))}%`, Dense CPU offload layers=`{recipe.cpu_offload_layers}`",
        "",
        "## Download & Serve",
        "",
        "```bash",
        "pip install git+https://github.com/riceharvest/frank.git",
        f"hf download {repo_id} --include \"config.json\" --include \"{tier_sub}/*\" --local-dir {local_dir}",
        serve_line,
        f"# Intel Arc (xe-serve):",
        xe_line,
        "```",
        "",
    ]
    if all_tiers:
        lines.append("## 5-Bracket Serve Matrix")
        lines.append("")
        lines.append("```text")
        lines.append(format_serve_matrix(all_tiers))
        lines.append("```")
        lines.append("")
    lines.extend(
        [
            "## Stack & Links",
            "- **Frank (weights):** https://github.com/riceharvest/frank",
            "- **ManifoldKV (KV cache):** https://github.com/riceharvest/manifold-kv",
            "- **UniSpec (speculative decoding):** https://github.com/riceharvest/unispec",
            "- **Author:** [@imdariotoo](https://x.com/imdariotoo)",
            "",
        ]
    )
    return "\n".join(lines)


def build_hf_ladder_release(
    model_or_path: str | Path,
    out_root: str | Path,
    *,
    vram_tiers_gb: Optional[Sequence[float]] = None,
    target_ctx: Optional[int] = None,
    calib_mode: str = "online",
    calib_data: Optional[str | Path] = None,
    calib_cache: Optional[str | Path] = None,
    push_hf_prefix: Optional[str] = None,
    push_hf_repo: Optional[str] = None,
    cleanup_after_upload: bool = False,
    single_pass: Optional[bool] = None,
    device: str = "auto",
    dtype: Any = None,
    gpu_memory_utilization: float = 0.90,
    lm_head_mode: str = "zipf_native",
    shippable_only: bool = False,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Quantize ONLY distinct downward weight artifacts (`nl/`, `compact/`, `q2/`, `q2-xs/` when eligible).

    Never duplicates identical weight folders across GPU brackets that differ only by
    runtime flags (KV dtype, `--language-model-only`, `FRANK_OFFLOAD_EMBED_TOKENS`, `moe-cache`).
    """
    import shutil
    import tempfile
    import torch
    from .hf_quantize import quantize_hf_model, quantize_hf_model_multi_tier

    eff_dtype = torch.bfloat16 if dtype is None else dtype
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    eff_tiers = (
        vram_tiers_gb
        if vram_tiers_gb is not None
        else (
            DEFAULT_VRAM_TIERS_LARGE
            if load_model_profile(model_or_path).lm_core_params >= LARGE_MODEL_CORE_PARAMS_THRESHOLD
            else DEFAULT_SERVE_BRACKETS_GB
        )
    )
    all_recipes = build_vram_ladder(
        model_or_path,
        vram_tiers_gb=eff_tiers,
        target_ctx=target_ctx,
        gpu_memory_utilization=gpu_memory_utilization,
        lm_head_mode=lm_head_mode,
        shippable_only=shippable_only,
    )
    artifacts = deduplicate_ladder_artifacts(all_recipes)
    slug = str(model_or_path).rstrip("/").split("/")[-1]
    results: List[Dict[str, Any]] = []

    api = None
    if push_hf_repo or push_hf_prefix:
        from huggingface_hub import HfApi

        api = HfApi()
        if push_hf_repo:
            api.create_repo(repo_id=push_hf_repo, repo_type="model", exist_ok=True)

    def _requires_streaming_path(src: Any) -> bool:
        try:
            src_p = Path(src)
            if not src_p.is_dir():
                return load_model_profile(src).model_type in ("inkling2_loop", "nemochonk", "nemochonk_text", "mistral_5_nano")
            from .arch_adapters import is_mistral_params_dir
            from .hf_quantize import SafetensorsShardReader, _detect_native_quant_from_safetensors

            if is_mistral_params_dir(src_p):
                return True
            if load_model_profile(src_p).model_type in ("inkling2_loop", "nemochonk", "nemochonk_text", "mistral_5_nano"):
                return True
            reader_chk = SafetensorsShardReader(src_p)
            nq_chk = _detect_native_quant_from_safetensors(src_p, None, reader_chk)
            return (
                bool(nq_chk.is_native_fp4_qat)
                or bool(nq_chk.is_mixed_prequantized)
                or any(f in ("nvfp4", "mxfp4", "mxfp8") for f in (nq_chk.source_formats or ()))
            )
        except Exception:
            return False

    use_single_pass = (
        bool(single_pass)
        if single_pass is not None
        else (len(artifacts) > 1 and not cleanup_after_upload and not _requires_streaming_path(model_or_path))
    )

    tmp_cache_ctx = None
    eff_calib_cache = Path(calib_cache) if calib_cache is not None else None
    if eff_calib_cache is None and len(artifacts) > 1 and not use_single_pass:
        tmp_cache_ctx = tempfile.TemporaryDirectory(prefix="frank_calib_cache_")
        eff_calib_cache = Path(tmp_cache_ctx.name)

    try:
        reports_by_art: Dict[str, Any] = {}
        if use_single_pass and artifacts:
            tier_specs = [
                {
                    "tier_label": rec.artifact_name,
                    "out_dir": root / rec.artifact_name,
                    "recipe": rec,
                }
                for rec in artifacts
            ]
            reports_by_art = quantize_hf_model_multi_tier(
                model_or_path,
                tier_specs,
                calib_mode=calib_mode,
                calib_data=calib_data,
                calib_cache=eff_calib_cache,
                device=device,
                dtype=eff_dtype,
                verbose=verbose,
            )

        for rec in artifacts:
            art_name = rec.artifact_name
            art_dir = root / art_name
            if art_name in reports_by_art:
                rep = reports_by_art[art_name]
            else:
                rep = quantize_hf_model(
                    model_or_path,
                    art_dir,
                    preset=rec.preset,
                    mode=rec.base_mode,
                    attn_precision=rec.attn_precision,
                    allow_cold_mode_c=rec.allow_cold_mode_c,
                    cold_mode_c_n16=rec.cold_mode_c_n16,
                    compensator_rank=rec.compensator_rank,
                    calib_mode=calib_mode,
                    calib_data=calib_data,
                    calib_cache=eff_calib_cache,
                    device=device,
                    dtype=eff_dtype,
                    streaming=True,
                    verbose=verbose,
                )
            repo_id = push_hf_repo or (
                f"{push_hf_prefix}-{art_name}" if push_hf_prefix else f"{slug}-Frank-{art_name}"
            )
            rev = art_name if push_hf_repo else "main"
            card = render_hf_ladder_card(
                rec,
                repo_id=repo_id,
                base_model_id=str(model_or_path),
                all_tiers=all_recipes,
                revision=(art_name if push_hf_repo else None),
            )
            (art_dir / "README.md").write_text(card, encoding="utf-8")
            uploaded_url = None
            if api is not None:
                if push_hf_repo:
                    api.upload_folder(
                        folder_path=str(art_dir),
                        path_in_repo=art_name,
                        repo_id=repo_id,
                        repo_type="model",
                        revision="main",
                        commit_message=f"Add Frank {art_name} artifact ({rec.preset}, {rep.byte_report.effective_bpw:.2f} bpw)",
                    )
                    uploaded_url = f"https://huggingface.co/{repo_id}/tree/main/{art_name}"
                else:
                    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
                    api.upload_folder(folder_path=str(art_dir), repo_id=repo_id, repo_type="model")
                    uploaded_url = f"https://huggingface.co/{repo_id}"
                if cleanup_after_upload:
                    shutil.rmtree(art_dir, ignore_errors=True)
            results.append(
                {
                    "artifact": art_name,
                    "tier": rec.tier_label,
                    "branch": rev,
                    "feasible": True,
                    "out_dir": str(art_dir),
                    "effective_bpw": round(rep.byte_report.effective_bpw, 4),
                    "total_counted_bytes": rep.byte_report.total_counted_bytes,
                    "repo_id": repo_id,
                    "uploaded_url": uploaded_url,
                }
            )
    finally:
        if tmp_cache_ctx is not None:
            tmp_cache_ctx.cleanup()
    return results
