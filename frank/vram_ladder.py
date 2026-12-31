"""VRAM-Tier Quantization Ladder Solver for Frank (FRK1) + ManifoldKV + Offloading.

Instead of coarse fixed-bpw ladders (Q4/Q5/Q6) that leave users guessing whether a model
plus full context actually fits their GPU, this module solves the exact joint VRAM budget:

    W_gpu(regime, comp_rank, fisher_mxfp6_frac)
      + V_gpu(offload_vision)
      + E_gpu(offload_engram_ple, offload_embed)
      + KV_gpu(batch_size, ctx, kv_mode)
      + GDN_gpu(batch_size)
      + D_gpu(unispec_drafter)
      + H_runtime(vram_gb, batch_size)
      <= VRAM_bytes

Design priorities (highest quality per GPU byte):
  1. Offload zero/near-zero-latency sparse tables FIRST:
     - Engram / PLE tables (`ngram_embedding.shard_*`, e.g. 40.96 GB BF16 -> 10.24 GB 4-bit
       GateRQ host-mmap = 0 B GPU VRAM, O(1) row gather/token).
     - Vision tower / encoder (`--language-model-only` or CPU vision prefill = 0 B GPU VRAM
       during decode).
     - Untied input `embed_tokens` (1-row gather/token) on tight tiers.
  2. Never starve context: target >= 1x max model context (or >= min_ctx_ratio, default 0.75x)
     by stepping KV cache cleanly (`bf16 -> fp8 -> manifold_4b4b -> manifold_4b3b -> manifold_3b3b
     -> manifold_s4d_2b2b`) BEFORE degrading sensitive weight layers.
  3. Spend every remaining GPU megabyte on the highest KL-per-MB upgrades:
     - Protected spine (L0, last layer, shared expert, GDN/routers)
     - Attention FP8 / MXFP6
     - Interior NVFP4 + X-weighted BF16 SVD compensators (`rank = 16..128`)
     - Fisher-top `down_proj` / interior MXFP6 elevation (`fisher_mxfp6_frac`)
     - Higher-precision KV cache / GPU-resident vision if headroom remains
  4. Cold MoE expert CPU offload is strictly a last resort when even `Mode-C` + compact KV
     cannot fit the VRAM tier (reported transparently with `cold_moe_cpu_offload_frac`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GIB = 1024 ** 3
MIB = 1024 ** 2

# Exact effective bytes-per-parameter (including scales & alignment) for Frank weight codecs.
BYTES_PER_PARAM: Dict[str, float] = {
    "bf16": 2.0000,
    "fp8": 1.0080,         # FP8 E4M3 payload (1.0) + FP32 row scales (~0.004) + align
    "mxfp6": 0.7850,       # 6b payload + 8b UE8M0 / 32 (6.25 bpw = 0.78125) + align
    "nvfp4": 0.5660,       # 4b E2M1 + 8b E4M3 / 16 (4.50 bpw = 0.5625) + align
    "mxfp4": 0.5350,       # 4b E2M1 + 8b UE8M0 / 32 (4.25 bpw = 0.53125) + align
    "int4": 0.5200,        # 4b uint4b8 + FP16 / 128 (4.125 bpw = 0.5156) + align
    "mode_c_n48": 0.3780,  # 3.00 bpw Mode-C 0x3600 slab
    "mode_c_n44": 0.3470,  # 2.75 bpw Mode-C 0x3600 slab
    "engram_4bit": 0.5200, # GateRQ 4-bit row-quantized Engram/PLE (host mmap)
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

DEFAULT_VRAM_TIERS_GB: Tuple[float, ...] = (96.0, 80.0, 64.0, 48.0, 32.0, 24.0, 16.0, 12.0, 8.0)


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
    spine_fp8_params: int = 0      # GDN/linear_attn + shared experts + L0/last edge MLP
    spine_bf16_params: int = 0     # norms + FP32/BF16 routers + small biases
    interior_mlp_params: int = 0   # dense interior MLP OR routed MoE experts (L1..L-2)
    lm_head_params: int = 0
    embed_tokens_params: int = 0   # 0 if tied with lm_head
    engram_ple_params: int = 0     # Engram / PLE lookup tables (host-mmap eligible!)
    vision_params: int = 0         # Vision tower + projector (CPU-offloadable!)
    is_moe: bool = False
    num_experts: int = 0
    # Compensator geometry: average (N + K) across compensable linear layers and layer count
    compensable_linear_count: int = 0
    compensable_avg_n_plus_k: int = 0
    # Optional MLA compressed KV latent dimension (kv_lora_rank + qk_rope_head_dim); 0 = standard GQA
    mla_latent_dim: int = 0
    # Recurrent GDN/SSM state elements per layer per sequence
    gdn_state_elems_per_layer: int = 0

    @property
    def total_params(self) -> int:
        return (
            self.attn_params
            + self.spine_fp8_params
            + self.spine_bf16_params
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
            + self.interior_mlp_params
            + self.lm_head_params
            + self.embed_tokens_params
        )


def profile_from_hf_config(
    cfg: Mapping[str, Any],
    *,
    name: Optional[str] = None,
) -> ModelArchitectureProfile:
    """Derive exact parameter & KV geometry from any HuggingFace `config.json` dict."""
    text_cfg = cfg.get("text_config", cfg)
    vision_cfg = cfg.get("vision_config")

    model_type = str(text_cfg.get("model_type", cfg.get("model_type", "unknown"))).lower()
    num_layers = int(text_cfg.get("num_hidden_layers", cfg.get("num_hidden_layers", 32)))
    hidden_size = int(text_cfg.get("hidden_size", cfg.get("hidden_size", 4096)))
    num_q_heads = int(text_cfg.get("num_attention_heads", cfg.get("num_attention_heads", 32)))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", cfg.get("num_key_value_heads", num_q_heads)))
    head_dim = int(text_cfg.get("head_dim", cfg.get("head_dim", hidden_size // max(1, num_q_heads))))
    vocab_size = int(text_cfg.get("vocab_size", cfg.get("vocab_size", 151936)))
    max_ctx = int(
        text_cfg.get("max_position_embeddings", cfg.get("max_position_embeddings", 131072))
        or 131072
    )
    tie_emb = bool(text_cfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))

    # Hybrid GDN / linear attention vs full softmax attention layer split
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        num_gdn_layers = sum(
            1 for lt in layer_types if any(k in str(lt).lower() for k in ("linear", "gdn", "deltanet", "mamba", "ssm"))
        )
        num_full_attn_layers = num_layers - num_gdn_layers
    else:
        full_interval = int(text_cfg.get("full_attention_interval", 0) or 0)
        if full_interval > 1:
            num_full_attn_layers = max(1, num_layers // full_interval)
            num_gdn_layers = num_layers - num_full_attn_layers
        else:
            num_full_attn_layers = num_layers
            num_gdn_layers = 0

    # Attention projections per full-attention layer (Q, K, V, O + optional attn gate)
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    has_attn_gate = bool(text_cfg.get("attn_output_gate", False)) or ("qwen3_5" in model_type or "qwen4" in model_type or "muse" in model_type)
    q_mult = 2 if has_attn_gate else 1
    attn_per_layer = (q_mult * q_dim + 2 * kv_dim + q_dim) * hidden_size
    attn_params = num_full_attn_layers * attn_per_layer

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

    # Dense MLP vs MoE routed + shared experts
    num_experts = int(
        text_cfg.get("num_experts", text_cfg.get("num_local_experts", text_cfg.get("n_routed_experts", 0))) or 0
    )
    is_moe = num_experts > 1
    inter_size = int(text_cfg.get("intermediate_size", hidden_size * 4))
    moe_inter = int(text_cfg.get("moe_intermediate_size", inter_size) or inter_size)
    shared_inter = int(text_cfg.get("shared_expert_intermediate_size", 0) or 0)

    if is_moe:
        per_layer_routed = 3 * num_experts * moe_inter * hidden_size
        per_layer_shared = 3 * shared_inter * hidden_size
        # Layer 0 routed gate_up_proj (2/3 of L0 routed) + all shared experts stay protected FP8 spine
        l0_protected = (2 * num_experts * moe_inter * hidden_size) if num_layers >= 1 else 0
        l0_down = (num_experts * moe_inter * hidden_size) if num_layers >= 1 else 0
        interior_mlp_params = max(0, (num_layers - 1) * per_layer_routed) + l0_down
        spine_fp8_params = gdn_params + num_layers * per_layer_shared + l0_protected
        router_params = num_layers * num_experts * hidden_size
        # Attention + shared experts are already FP8 under near-lossless, so dense SVD count is 0 for MoE;
        # leftover VRAM promotes sensitive MoE layers to FP8-row / higher KV precision instead.
        comp_count = 0
        comp_avg_nk = 0
    else:
        per_layer_mlp = 3 * inter_size * hidden_size
        edge_layers = min(2, num_layers)
        interior_layers = max(0, num_layers - edge_layers)
        spine_fp8_params = gdn_params + edge_layers * per_layer_mlp
        interior_mlp_params = interior_layers * per_layer_mlp
        router_params = 0
        comp_count = interior_layers * 3 + num_full_attn_layers * 2
        comp_avg_nk = hidden_size + inter_size

    # Norms + routers + biases
    spine_bf16_params = router_params + num_layers * 4 * hidden_size + 2 * hidden_size

    # Vocab / lm_head
    lm_head_params = vocab_size * hidden_size
    embed_tokens_params = 0 if tie_emb else vocab_size * hidden_size

    # Engram / PLE lookup tables (e.g. Qwen4 ngram_vocab_size_base=10M * ple_embed_dim=2048 = 20.48B params!)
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

    # Vision tower / encoder parameter estimate
    vision_params = 0
    if isinstance(vision_cfg, Mapping) and vision_cfg:
        v_h = int(vision_cfg.get("hidden_size", 1152) or 1152)
        v_i = int(vision_cfg.get("intermediate_size", v_h * 4) or (v_h * 4))
        v_l = int(vision_cfg.get("depth", vision_cfg.get("num_hidden_layers", 27)) or 27)
        vision_params = v_l * (4 * v_h * v_h + 3 * v_h * v_i) + 2 * v_h * hidden_size

    # MLA compressed KV latent dimension (DeepSeek-V2/V3/R1)
    kv_lora_rank = int(text_cfg.get("kv_lora_rank", 0) or 0)
    qk_rope_dim = int(text_cfg.get("qk_rope_head_dim", 0) or 0)
    mla_latent_dim = (kv_lora_rank + qk_rope_dim) if kv_lora_rank > 0 else 0

    return ModelArchitectureProfile(
        name=name or str(cfg.get("_name_or_path", model_type)),
        model_type=model_type,
        num_layers=num_layers,
        num_full_attn_layers=max(1, num_full_attn_layers),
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
        interior_mlp_params=interior_mlp_params,
        lm_head_params=lm_head_params,
        embed_tokens_params=embed_tokens_params,
        engram_ple_params=engram_ple_params,
        vision_params=vision_params,
        is_moe=is_moe,
        num_experts=num_experts,
        compensable_linear_count=comp_count,
        compensable_avg_n_plus_k=comp_avg_nk,
        mla_latent_dim=mla_latent_dim,
        gdn_state_elems_per_layer=gdn_state_elems,
    )


def load_model_profile(model_or_config: str | Path | Mapping[str, Any]) -> ModelArchitectureProfile:
    """Load a `ModelArchitectureProfile` from a config dict, local dir/config.json, built-in key, or HF repo ID."""
    if isinstance(model_or_config, ModelArchitectureProfile):
        return model_or_config
    if isinstance(model_or_config, Mapping):
        return profile_from_hf_config(model_or_config)
    s = str(model_or_config).strip()
    if s.lower() in BUILTIN_MODEL_PROFILES:
        return BUILTIN_MODEL_PROFILES[s.lower()]
    p = Path(s)
    if p.is_dir() and (p / "config.json").is_file():
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        return profile_from_hf_config(cfg, name=p.name)
    if p.is_file() and p.suffix == ".json":
        cfg = json.loads(p.read_text(encoding="utf-8"))
        return profile_from_hf_config(cfg, name=p.parent.name or p.stem)
    # Fallback: fetch config.json from HuggingFace Hub (tiny <20 KB JSON, no weights!)
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo_id=s, filename="config.json")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    return profile_from_hf_config(cfg, name=s)


# Built-in exact profiles verified against real checkpoints (for instant offline planning / demos).
BUILTIN_MODEL_PROFILES: Dict[str, ModelArchitectureProfile] = {
    "qwen4-35b-a3b": ModelArchitectureProfile(
        name="Qwen/Qwen4-35B-A3B",
        model_type="qwen4_moe",
        num_layers=40,
        num_full_attn_layers=10,
        num_gdn_layers=30,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        max_context=262144,
        tie_word_embeddings=False,
        attn_params=10 * (4096 * 2 + 2 * 512 + 4096) * 2048,
        spine_fp8_params=30 * (12288 * 2048) + 40 * (3 * 512 * 2048) + (2 * 256 * 512 * 2048),
        spine_bf16_params=40 * 256 * 2048 + 40 * 4 * 2048,
        interior_mlp_params=39 * (3 * 256 * 512 * 2048) + (256 * 512 * 2048),
        lm_head_params=248320 * 2048,
        embed_tokens_params=248320 * 2048,
        engram_ple_params=20_480_000_000,  # 128 shards * 40.96 GB BF16 -> 10.24 GB 4-bit GateRQ host-mmap
        vision_params=450_000_000,
        is_moe=True,
        num_experts=256,
        # Attention + shared experts are already FP8 under near-lossless, so dense SVD count is 0 for MoE;
        # leftover VRAM promotes sensitive MoE layers (L1..L4, last) to FP8-row / higher KV precision instead!
        compensable_linear_count=0,
        compensable_avg_n_plus_k=0,
        gdn_state_elems_per_layer=32 * 128 * 128,
    ),
    "muse-glimmer-30b": ModelArchitectureProfile(
        name="Muse-Glimmer-1.5-30B",
        model_type="muse_glimmer",
        num_layers=60,
        num_full_attn_layers=12,
        num_gdn_layers=48,
        hidden_size=5120,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=262144,
        max_context=262144,
        tie_word_embeddings=True,
        attn_params=12 * (4096 * 2 + 2 * 1024 + 4096) * 5120,
        spine_fp8_params=48 * (10240 * 5120) + 2 * (3 * 22528 * 5120),
        spine_bf16_params=60 * 4 * 5120,
        interior_mlp_params=58 * (3 * 22528 * 5120),  # Matches verified 25.2B no_emb (16.23 GB @ 5.16 bpw)
        lm_head_params=262144 * 5120,
        embed_tokens_params=0,
        engram_ple_params=0,
        vision_params=1_100_000_000,
        is_moe=False,
        num_experts=0,
        compensable_linear_count=200,
        compensable_avg_n_plus_k=27648,
        gdn_state_elems_per_layer=32 * 128 * 128,
    ),
}


def compute_kv_cache_bytes(
    profile: ModelArchitectureProfile,
    context_len: int,
    kv_mode: str,
    batch_size: int = 1,
) -> int:
    """Exact KV cache byte footprint across full-attention layers for a given `(ctx, kv_mode, B)`."""
    kv_spec = next((x for x in KV_MODES if x[0] == kv_mode), None)
    if kv_spec is None:
        raise ValueError(f"Unknown kv_mode {kv_mode!r}; expected one of {[x[0] for x in KV_MODES]}")
    _, k_bits, v_bits, overhead, _, _ = kv_spec
    if profile.mla_latent_dim > 0:
        # MLA caches one compressed latent vector per token per layer (avg bitwidth of K/V)
        avg_bits = 0.5 * (k_bits + v_bits)
        bytes_per_tok_layer = profile.mla_latent_dim * (avg_bits / 8.0) * (1.0 + overhead)
    else:
        bytes_per_tok_layer = (
            profile.num_kv_heads * profile.head_dim * ((k_bits + v_bits) / 8.0) * (1.0 + overhead)
        )
    return int(round(batch_size * max(1, int(context_len)) * profile.num_full_attn_layers * bytes_per_tok_layer))


def compute_gdn_state_bytes(profile: ModelArchitectureProfile, batch_size: int = 1) -> int:
    """Exact Law-5 BF16 recurrent state bytes for GDN/SSM layers (independent of context length)."""
    if profile.num_gdn_layers <= 0 or profile.gdn_state_elems_per_layer <= 0:
        return 0
    return int(batch_size * profile.num_gdn_layers * profile.gdn_state_elems_per_layer * 2)


def _runtime_headroom_bytes(vram_gb: float, batch_size: int) -> int:
    """CUDA context + PyTorch allocator fragmentation + CUDA-graph + Marlin/activation workspace."""
    base_gib = max(1.15, min(3.5, 0.075 * float(vram_gb)))
    act_gib = 0.25 + 0.08 * max(0, int(batch_size) - 1)
    return int(round((base_gib + act_gib) * GIB))


@dataclass(frozen=True)
class _WeightRegime:
    name: str
    preset: str
    base_mode: str
    attn_precision: str
    interior_codec: str
    spine_codec: str
    lm_head_policy: str
    lm_head_bpp: float
    allow_cold_mode_c: bool
    cold_mode_c_n16: int
    quality_score: float
    marlin_pure: bool = True


# Ordered from highest fidelity to highest compression.
# Marlin-pure regimes run 100% on stock vLLM CUDA Marlin PTX (NVFP4/MXFP4/FP8-row);
# Triton MXFP6 / Mode-C regimes are kept opt-in or tight-tier fallback.
_WEIGHT_REGIMES: Tuple[_WeightRegime, ...] = (
    _WeightRegime("fp8-full", "lossless-max", "fp8", "bf16", "fp8", "fp8", "fp8_all", 1.008, False, 48, 0.996, True),
    _WeightRegime("fp8-row-marlin", "lossless-max", "fp8", "fp8", "fp8", "fp8", "fp8_all", 1.008, False, 48, 0.990, True),
    _WeightRegime("lossless-max", "lossless-max", "mxfp6", "bf16", "mxfp6", "fp8", "fp8_all", 1.008, False, 48, 0.982, False),
    _WeightRegime("near-lossless-marlin", "near-lossless", "nvfp4", "fp8", "nvfp4", "fp8", "no_mode_c_tail", 0.780, False, 48, 0.955, True),
    _WeightRegime("balanced-mxfp4-marlin", "balanced", "mxfp4", "fp8", "mxfp4", "fp8", "no_mode_c_tail", 0.780, False, 48, 0.915, True),
    _WeightRegime("balanced-mode-c-48", "balanced", "nvfp4", "fp8", "mode_c_n48", "fp8", "no_mode_c_tail", 0.780, True, 48, 0.855, False),
    _WeightRegime("max-compress-mode-c-44", "max-compress", "mxfp4", "same", "mode_c_n44", "fp8", "zipf_compact", 0.580, True, 44, 0.790, False),
)


@dataclass
class VRAMTierRecipe:
    """Exact VRAM-bucketed quantization + KV + offload recipe for one target GPU tier."""

    tier_label: str
    vram_gb: float
    model_name: str
    feasible: bool
    # Resolved Frank quantize recipe
    regime_name: str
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
    # Exact offloading policy
    offload_engram_ple: bool
    offload_vision: bool
    offload_embed_tokens: bool
    cold_moe_cpu_offload_frac: float
    # Exact context & KV policy
    kv_cache_dtype: str
    uses_manifold_kv: bool
    batch_size: int
    target_ctx: int
    achieved_ctx: int
    ctx_coverage_pct: float
    # Exact VRAM ledger (GiB)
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
    quantize_cmd: str
    serve_cmd: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_u_shape_fp8_layers(num_layers: int, frac: float, *, always_include_l0: bool = True) -> List[int]:
    """Select deterministic edge-prioritized layer indices `[0, 1, L-1, 2, L-2, ...]` for FP8 promotion."""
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
    # BF16 A[r, K] + B[N, r] => r * (N + K) * 2 bytes per compensated linear
    return int(profile.compensable_linear_count * int(rank) * profile.compensable_avg_n_plus_k * 2)


def _compute_gpu_weight_bytes(
    profile: ModelArchitectureProfile,
    regime: _WeightRegime,
    *,
    offload_engram_ple: bool,
    offload_vision: bool,
    offload_embed_tokens: bool,
    cold_moe_cpu_offload_frac: float = 0.0,
    fisher_fp8_frac: float = 0.0,
    compensator_rank: int = 0,
) -> Tuple[int, int, int, int, int]:
    """Return `(lm_weights_gpu, comp_gpu, vision_gpu, ple_gpu, ple_host)` in exact bytes."""
    interior_codec = regime.interior_codec
    if interior_codec.startswith("mode_c") and not profile.is_moe:
        interior_codec = "mxfp4"

    if profile.is_moe and interior_codec.startswith("mode_c"):
        base_int_bpp = 0.25 * BYTES_PER_PARAM["nvfp4"] + 0.75 * BYTES_PER_PARAM[interior_codec]
    else:
        base_int_bpp = BYTES_PER_PARAM[interior_codec]

    # Fisher-top elevation promotes the most sensitive interior layers straight to FP8-row (100% Marlin PTX!)
    f_frac = max(0.0, min(1.0, float(fisher_fp8_frac)))
    promo_bpp = BYTES_PER_PARAM["fp8"] if regime.marlin_pure else BYTES_PER_PARAM["mxfp6"]
    eff_int_bpp = (1.0 - f_frac) * base_int_bpp + f_frac * max(base_int_bpp, promo_bpp)

    gpu_int_frac = 1.0 - max(0.0, min(0.85, float(cold_moe_cpu_offload_frac))) if profile.is_moe else 1.0

    attn_bpp = BYTES_PER_PARAM.get(regime.attn_precision, BYTES_PER_PARAM[regime.base_mode])
    attn_b = int(round(profile.attn_params * attn_bpp))
    spine_b = int(round(profile.spine_fp8_params * BYTES_PER_PARAM[regime.spine_codec])) + int(
        round(profile.spine_bf16_params * BYTES_PER_PARAM["bf16"])
    )
    interior_b = int(round(profile.interior_mlp_params * eff_int_bpp * gpu_int_frac))
    lm_head_b = int(round(profile.lm_head_params * regime.lm_head_bpp))
    embed_b = 0 if offload_embed_tokens else int(round(profile.embed_tokens_params * BYTES_PER_PARAM["fp8"]))

    lm_weights_gpu = attn_b + spine_b + interior_b + lm_head_b + embed_b
    comp_gpu = _compensator_bytes(profile, compensator_rank) if interior_codec in ("nvfp4", "mxfp4", "int4") else 0
    vision_gpu = 0 if offload_vision else int(round(profile.vision_params * BYTES_PER_PARAM["fp8"]))
    ple_total = int(round(profile.engram_ple_params * BYTES_PER_PARAM["engram_4bit"]))
    ple_gpu = 0 if offload_engram_ple else ple_total
    ple_host = ple_total if offload_engram_ple else 0
    return lm_weights_gpu, comp_gpu, vision_gpu, ple_gpu, ple_host


def _max_ctx_that_fits(
    profile: ModelArchitectureProfile,
    free_kv_bytes: int,
    kv_mode: str,
    batch_size: int,
    cap_ctx: int,
) -> int:
    if free_kv_bytes <= 0:
        return 0
    step = 1024 if cap_ctx >= 1024 else max(1, int(cap_ctx))
    b_per_step = compute_kv_cache_bytes(profile, step, kv_mode, batch_size=batch_size)
    if b_per_step <= 0:
        return int(cap_ctx)
    max_c = int((free_kv_bytes // b_per_step) * step)
    return min(int(cap_ctx), max(0, max_c))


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
    marlin_only: bool = True,
    unispec_drafter_mb: float = 48.0,
    runtime_headroom_gib: Optional[float] = None,
) -> VRAMTierRecipe:
    """Solve the highest-quality Frank + ManifoldKV + offload recipe for one exact GPU VRAM tier.

    By default (`marlin_only=True`), prioritizes 100% CUDA Marlin PTX regimes (`FP8-row`,
    `NVFP4 + BF16 SVD + Fisher-top FP8-row`, `MXFP4`) so serving speed stays near HBM-bandwidth
    parity, falling back to non-Marlin `Mode-C` only when no Marlin-pure regime fits the VRAM tier.
    """
    vram_bytes = int(round(float(vram_gb) * GIB))
    req_ctx = int(profile.max_context if target_ctx is None else min(int(target_ctx), profile.max_context))
    eff_min_ctx = min(req_ctx, max(1, int(min_ctx_floor)))
    min_goal_ctx = min(req_ctx, max(eff_min_ctx, int(round(req_ctx * float(min_ctx_ratio)))))
    headroom_b = (
        int(round(float(runtime_headroom_gib) * GIB))
        if runtime_headroom_gib is not None
        else _runtime_headroom_bytes(vram_gb, batch_size)
    )
    gdn_b = compute_gdn_state_bytes(profile, batch_size=batch_size)
    drafter_b = int(round(float(unispec_drafter_mb) * MIB))
    fixed_overhead_b = headroom_b + gdn_b + drafter_b

    kv_candidates_all = [k for k in KV_MODES if allow_manifold_kv or not k[5]]
    # For optimal serving quality (marlin_only=True), avoid crushing KV to 2b2b on long context;
    # only allow 2b2b when falling back to ultra-tight non-Marlin / Mode-C tiers.
    kv_candidates_clean = [k for k in kv_candidates_all if k[0] != "manifold_s4d_2b2b"] or kv_candidates_all
    kv_candidates = kv_candidates_all
    ple_opts = (
        [bool(offload_engram_ple)]
        if offload_engram_ple is not None
        else ([True, False] if profile.engram_ple_params > 0 else [False])
    )
    vis_opts = (
        [bool(offload_vision)]
        if offload_vision is not None
        else ([False, True] if profile.vision_params > 0 else [False])
    )
    emb_opts = [False, True] if (allow_embed_offload and profile.embed_tokens_params > 0) else [False]

    def _search(regimes: Sequence[_WeightRegime], kv_pool: Sequence[Tuple[str, float, float, float, float, bool]]) -> Optional[Tuple[Any, ...]]:
        best_score = -1e9
        found: Optional[Tuple[Any, ...]] = None
        for reg in regimes:
            if reg.interior_codec.startswith("mode_c") and not profile.is_moe:
                continue
            for o_ple in ple_opts:
                for o_vis in vis_opts:
                    for o_emb in emb_opts:
                        lm_b, _, vis_b, ple_b, ple_host_b = _compute_gpu_weight_bytes(
                            profile,
                            reg,
                            offload_engram_ple=o_ple,
                            offload_vision=o_vis,
                            offload_embed_tokens=o_emb,
                            cold_moe_cpu_offload_frac=0.0,
                        )
                        static_b = lm_b + vis_b + ple_b + fixed_overhead_b
                        if static_b >= vram_bytes:
                            continue
                        free_for_kv = vram_bytes - static_b
                        for kv_name, _, _, _, kv_q, uses_mkv in kv_pool:
                            achieved_ctx = _max_ctx_that_fits(profile, free_for_kv, kv_name, batch_size, req_ctx)
                            if achieved_ctx < eff_min_ctx:
                                continue
                            kv_b = compute_kv_cache_bytes(profile, achieved_ctx, kv_name, batch_size=batch_size)
                            leftover = vram_bytes - (static_b + kv_b)
                            if leftover < 0:
                                continue

                            # Cap BF16 SVD compensator at rank=64 (past rank=64 returns flatten;
                            # spend remaining bytes promoting high-error layers to Marlin FP8-row!)
                            comp_rank = 0
                            comp_b = 0
                            if reg.interior_codec in ("nvfp4", "mxfp4", "int4") and profile.compensable_linear_count > 0:
                                for r_cand in (64, 32, 16):
                                    cb = _compensator_bytes(profile, r_cand)
                                    if cb <= max(0, leftover - min(256 * MIB, int(0.02 * vram_bytes))):
                                        comp_rank = r_cand
                                        comp_b = cb
                                        break
                            rem_after_comp = leftover - comp_b

                            fisher_frac = 0.0
                            promo_bpp = BYTES_PER_PARAM["fp8"] if reg.marlin_pure else BYTES_PER_PARAM["mxfp6"]
                            if reg.interior_codec in ("nvfp4", "mxfp4", "int4") and profile.interior_mlp_params > 0:
                                delta_bpp = promo_bpp - BYTES_PER_PARAM[reg.interior_codec]
                                if delta_bpp > 0:
                                    full_upgrade_b = profile.interior_mlp_params * delta_bpp
                                    usable = max(0, rem_after_comp - min(256 * MIB, int(0.02 * vram_bytes)))
                                    fisher_frac = round(min(0.85, usable / max(1.0, full_upgrade_b)), 2)
                                    if fisher_frac < 0.05:
                                        fisher_frac = 0.0

                            lm_final, comp_final, vis_final, ple_final, ple_host_final = _compute_gpu_weight_bytes(
                                profile,
                                reg,
                                offload_engram_ple=o_ple,
                                offload_vision=o_vis,
                                offload_embed_tokens=o_emb,
                                fisher_fp8_frac=fisher_frac,
                                compensator_rank=comp_rank,
                            )
                            total_gpu = lm_final + comp_final + vis_final + ple_final + kv_b + fixed_overhead_b
                            if total_gpu > vram_bytes:
                                continue

                            # Concave marginal-KL utility for Frank weight upgrades:
                            #   - The worst 10-30% of layers drive the majority of KL; promoting them to Marlin FP8-row
                            #     beats tiny KV differences (FP8 vs manifold_4b4b KV < 0.4 mnat) and GPU-resident vision!
                            #   - Strictly monotonic KV preference: BF16 > FP8 > 4b4b > 4b3b >> 3b3b > 2b2b.
                            ctx_cov = achieved_ctx / float(max(1, req_ctx))
                            ctx_bonus = 10.0 if achieved_ctx >= req_ctx else (5.0 * ctx_cov if achieved_ctx >= min_goal_ctx else 1.5 * ctx_cov)
                            svd_bonus = 0.015 * (min(comp_rank, 64) / 64.0) ** 0.7 if comp_rank > 0 else 0.0
                            fp8_bonus = 0.036 * (fisher_frac ** 0.72) if fisher_frac > 0 else 0.0
                            if reg.interior_codec == "fp8":
                                kv_eff = kv_q
                                kv_w = 0.55
                            else:
                                kv_eff = {"bf16": 0.964, "fp8": 0.960, "manifold_4b4b": 0.948, "manifold_4b3b": 0.935}.get(kv_name, kv_q)
                                kv_w = 0.25
                            kv_penalty = 0.0 if kv_q >= 0.90 else (0.35 if kv_q >= 0.85 else 0.55)
                            kv_score = kv_w * kv_eff - kv_penalty
                            offload_tiebreak = (
                                (-0.002 if o_ple else 0.0)
                                + (-0.004 if o_vis else 0.0)
                                + (-0.003 if o_emb else 0.0)
                            )
                            score = ctx_bonus + 4.0 * (reg.quality_score + svd_bonus + fp8_bonus) + kv_score + offload_tiebreak

                            if score > best_score:
                                best_score = score
                                found = (
                                    reg,
                                    kv_name,
                                    uses_mkv,
                                    o_ple,
                                    o_vis,
                                    o_emb,
                                    0.0,
                                    comp_rank,
                                    fisher_frac,
                                    achieved_ctx,
                                    lm_final,
                                    comp_final,
                                    vis_final,
                                    ple_final,
                                    ple_host_final,
                                    kv_b,
                                    total_gpu,
                                    min(1.0, reg.quality_score + svd_bonus + fp8_bonus),
                                )
        return found

    if marlin_only:
        best_cfg = _search([r for r in _WEIGHT_REGIMES if r.marlin_pure], kv_candidates_clean)
        if best_cfg is None:
            best_cfg = _search([r for r in _WEIGHT_REGIMES if r.marlin_pure], kv_candidates_all)
        if best_cfg is None:
            best_cfg = _search([r for r in _WEIGHT_REGIMES if not r.marlin_pure], kv_candidates_clean)
        if best_cfg is None:
            best_cfg = _search([r for r in _WEIGHT_REGIMES if not r.marlin_pure], kv_candidates_all)
    else:
        best_cfg = _search(_WEIGHT_REGIMES, kv_candidates_all)

    # Last-resort fallback for MoE models on ultra-tight VRAM (e.g. 12 GB / 16 GB): cold MoE expert CPU offload
    if best_cfg is None and profile.is_moe and allow_cold_moe_cpu_offload:
        reg = _WEIGHT_REGIMES[-1]  # max-compress Mode-C
        kv_name, _, _, _, kv_q, uses_mkv = kv_candidates[-1]
        o_ple = profile.engram_ple_params > 0
        o_vis = profile.vision_params > 0
        o_emb = profile.embed_tokens_params > 0
        for off_frac in (0.20, 0.35, 0.50, 0.65, 0.80):
            lm_b, comp_b, vis_b, ple_b, ple_host_b = _compute_gpu_weight_bytes(
                profile,
                reg,
                offload_engram_ple=o_ple,
                offload_vision=o_vis,
                offload_embed_tokens=o_emb,
                cold_moe_cpu_offload_frac=off_frac,
            )
            static_b = lm_b + vis_b + ple_b + fixed_overhead_b
            if static_b >= vram_bytes:
                continue
            achieved_ctx = _max_ctx_that_fits(profile, vram_bytes - static_b, kv_name, batch_size, req_ctx)
            if achieved_ctx >= eff_min_ctx:
                kv_b = compute_kv_cache_bytes(profile, achieved_ctx, kv_name, batch_size=batch_size)
                total_gpu = static_b + kv_b
                best_cfg = (
                    reg,
                    kv_name,
                    uses_mkv,
                    o_ple,
                    o_vis,
                    o_emb,
                    off_frac,
                    0,
                    0.0,
                    achieved_ctx,
                    lm_b,
                    comp_b,
                    vis_b,
                    ple_b,
                    ple_host_b,
                    kv_b,
                    total_gpu,
                    max(0.50, reg.quality_score - 0.15 * off_frac),
                )
                break

    tier_label = f"{int(vram_gb)}GB" if float(vram_gb).is_integer() else f"{vram_gb:g}GB"

    if best_cfg is None:
        return VRAMTierRecipe(
            tier_label=tier_label,
            vram_gb=float(vram_gb),
            model_name=profile.name,
            feasible=False,
            regime_name="infeasible",
            preset="max-compress",
            base_mode="mxfp4",
            attn_precision="same",
            allow_cold_mode_c=profile.is_moe,
            cold_mode_c_n16=44,
            compensator_rank=0,
            fisher_fp8_frac=0.0,
            promoted_fp8_layers=[],
            marlin_pure=False,
            serve_speed_tier="infeasible",
            lm_head_policy="zipf_compact",
            offload_engram_ple=profile.engram_ple_params > 0,
            offload_vision=profile.vision_params > 0,
            offload_embed_tokens=profile.embed_tokens_params > 0,
            cold_moe_cpu_offload_frac=1.0 if profile.is_moe else 0.0,
            kv_cache_dtype=kv_candidates[-1][0],
            uses_manifold_kv=kv_candidates[-1][5],
            batch_size=int(batch_size),
            target_ctx=req_ctx,
            achieved_ctx=0,
            ctx_coverage_pct=0.0,
            weights_gpu_gib=0.0,
            compensators_gpu_gib=0.0,
            vision_gpu_gib=0.0,
            ple_gpu_gib=0.0,
            ple_host_gib=round(profile.engram_ple_params * BYTES_PER_PARAM["engram_4bit"] / GIB, 3),
            kv_cache_gib=0.0,
            gdn_state_gib=round(gdn_b / GIB, 3),
            drafter_gpu_gib=round(drafter_b / GIB, 3),
            runtime_headroom_gib=round(headroom_b / GIB, 3),
            total_gpu_gib=0.0,
            free_margin_gib=0.0,
            effective_gpu_bpw=0.0,
            quality_score=0.0,
            quantize_cmd="",
            serve_cmd="",
            notes=[f"Model exceeds {tier_label} even at max-compress + {min_ctx_floor} ctx"],
        )

    (
        reg,
        kv_name,
        uses_mkv,
        o_ple,
        o_vis,
        o_emb,
        moe_off,
        comp_rank,
        fisher_frac,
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

    gpu_resident_params = max(
        1,
        profile.lm_core_params
        - (profile.embed_tokens_params if o_emb else 0)
        - int(round(profile.interior_mlp_params * moe_off)),
    )
    eff_bpw = ((lm_final + comp_final) * 8.0) / float(gpu_resident_params)

    # Construct ready-to-run CLI commands
    slug = profile.name.split("/")[-1]
    out_dir = f"./{slug}-Frank-{tier_label}"
    q_parts = [
        f"frank quantize {profile.name}",
        f"--out {out_dir}",
        f"--target-vram {int(vram_gb) if float(vram_gb).is_integer() else vram_gb}",
        f"--target-ctx {achieved_ctx}",
        f"--preset {reg.preset}",
        f"--attn-precision {reg.attn_precision}",
    ]
    if reg.base_mode in ("mxfp4", "mxfp6", "fp8"):
        q_parts.append(f"--mode-m {reg.base_mode}")
    elif reg.base_mode in ("nvfp4", "int4"):
        q_parts.append(f"--mode-n {reg.base_mode}")
    if reg.allow_cold_mode_c:
        q_parts.append("--allow-cold-mode-c")
    if o_vis:
        q_parts.append("--offload-vision")

    s_parts = [
        f"vllm serve {out_dir}",
        "--quantization frank",
        "--load-format frank",
        f"--max-model-len {achieved_ctx}",
    ]
    if o_vis and profile.vision_params > 0:
        s_parts.append("--language-model-only")
    if kv_name != "bf16":
        s_parts.append(f"--kv-cache-dtype {kv_name}")
    if o_ple and profile.engram_ple_params > 0:
        s_parts.insert(0, "FRANK_HOST_MMAP_PLE=1")
    if o_emb and profile.embed_tokens_params > 0:
        s_parts.insert(0, "FRANK_OFFLOAD_EMBED_TOKENS=1")

    notes: List[str] = []
    if o_ple and profile.engram_ple_params > 0:
        notes.append(f"Engram/PLE host-mmap 4-bit ({ple_host_final / GIB:.2f} GiB host, 0 GiB GPU)")
    if o_vis and profile.vision_params > 0:
        notes.append("Vision encoder offloaded (--language-model-only)")
    if o_emb and profile.embed_tokens_params > 0:
        notes.append("Untied embed_tokens CPU-offloaded (FRANK_OFFLOAD_EMBED_TOKENS=1)")
    if comp_rank > 0:
        notes.append(f"X-weighted BF16 SVD compensators rank={comp_rank} ({comp_final / MIB:.0f} MiB)")
    if fisher_frac > 0:
        promo_lbl = "FP8-row (Marlin PTX)" if reg.marlin_pure else "MXFP6"
        notes.append(f"Fisher-top {int(round(fisher_frac * 100))}% interior elevated to {promo_lbl}")
    if moe_off > 0:
        notes.append(f"LAST RESORT: {int(round(moe_off * 100))}% cold MoE experts CPU-offloaded (PCIe decode penalty)")

    promoted_layers = (
        list(range(profile.num_layers))
        if reg.interior_codec == "fp8"
        else select_u_shape_fp8_layers(
            profile.num_layers,
            fisher_frac,
            always_include_l0=(reg.preset in ("lossless-max", "near-lossless")),
        )
    )
    if moe_off > 0:
        speed_tier = "cpu_moe_offload_slow"
    elif reg.marlin_pure:
        speed_tier = "marlin_100pct"
    elif reg.allow_cold_mode_c:
        speed_tier = "gpu_active_expert_mode_c"
    else:
        speed_tier = "mixed_fallback"

    return VRAMTierRecipe(
        tier_label=tier_label,
        vram_gb=float(vram_gb),
        model_name=profile.name,
        feasible=True,
        regime_name=reg.name,
        preset=reg.preset,
        base_mode=reg.base_mode,
        attn_precision=reg.attn_precision,
        allow_cold_mode_c=reg.allow_cold_mode_c,
        cold_mode_c_n16=reg.cold_mode_c_n16,
        compensator_rank=int(comp_rank),
        fisher_fp8_frac=float(fisher_frac),
        promoted_fp8_layers=promoted_layers,
        marlin_pure=bool(reg.marlin_pure),
        serve_speed_tier=speed_tier,
        lm_head_policy=reg.lm_head_policy,
        offload_engram_ple=bool(o_ple),
        offload_vision=bool(o_vis),
        offload_embed_tokens=bool(o_emb),
        cold_moe_cpu_offload_frac=float(moe_off),
        kv_cache_dtype=kv_name,
        uses_manifold_kv=bool(uses_mkv),
        batch_size=int(batch_size),
        target_ctx=req_ctx,
        achieved_ctx=int(achieved_ctx),
        ctx_coverage_pct=round(100.0 * achieved_ctx / float(max(1, req_ctx)), 1),
        weights_gpu_gib=round(lm_final / GIB, 3),
        compensators_gpu_gib=round(comp_final / GIB, 3),
        vision_gpu_gib=round(vis_final / GIB, 3),
        ple_gpu_gib=round(ple_final / GIB, 3),
        ple_host_gib=round(ple_host_final / GIB, 3),
        kv_cache_gib=round(kv_b / GIB, 3),
        gdn_state_gib=round(gdn_b / GIB, 3),
        drafter_gpu_gib=round(drafter_b / GIB, 3),
        runtime_headroom_gib=round(headroom_b / GIB, 3),
        total_gpu_gib=round(total_gpu / GIB, 3),
        free_margin_gib=round((vram_bytes - total_gpu) / GIB, 3),
        effective_gpu_bpw=round(eff_bpw, 3),
        quality_score=round(q_score, 4),
        quantize_cmd=" ".join(q_parts),
        serve_cmd=" ".join(s_parts),
        notes=notes,
    )


def build_vram_ladder(
    model_or_profile: str | Path | Mapping[str, Any] | ModelArchitectureProfile,
    *,
    vram_tiers_gb: Sequence[float] = DEFAULT_VRAM_TIERS_GB,
    target_ctx: Optional[int] = None,
    min_ctx_ratio: float = 0.75,
    min_ctx_floor: int = 8192,
    batch_size: int = 1,
    allow_manifold_kv: bool = True,
    offload_engram_ple: Optional[bool] = None,
    offload_vision: Optional[bool] = None,
    allow_embed_offload: bool = True,
    allow_cold_moe_cpu_offload: bool = True,
    marlin_only: bool = True,
    unispec_drafter_mb: float = 48.0,
) -> List[VRAMTierRecipe]:
    """Generate an ordered quality-maximizing VRAM ladder across GPU memory tiers."""
    profile = load_model_profile(model_or_profile)
    tiers = sorted({float(g) for g in vram_tiers_gb}, reverse=True)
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
            marlin_only=marlin_only,
            unispec_drafter_mb=unispec_drafter_mb,
        )
        for g in tiers
    ]


def format_vram_ladder(recipes: Sequence[VRAMTierRecipe]) -> str:
    """Format a compact plain-text summary of a VRAM ladder."""
    if not recipes:
        return "(empty ladder)"
    r0 = recipes[0]
    lines = [
        f"Frank VRAM-Tier Quant Ladder: {r0.model_name} (target_ctx={r0.target_ctx:,}, B={r0.batch_size})",
    ]
    for r in recipes:
        if not r.feasible:
            lines.append(f"  {r.tier_label:>4s} | INFEASIBLE ({'; '.join(r.notes)})")
            continue
        off_tags = []
        if r.offload_engram_ple:
            off_tags.append(f"PLE->host({r.ple_host_gib:.1f}G)")
        if r.offload_vision:
            off_tags.append("vis->off")
        if r.offload_embed_tokens:
            off_tags.append("emb->cpu")
        if r.cold_moe_cpu_offload_frac > 0:
            off_tags.append(f"moe_off={int(round(r.cold_moe_cpu_offload_frac*100))}%")
        off_s = ",".join(off_tags) if off_tags else "all-gpu"
        svd_s = f"+svd{r.compensator_rank}" if r.compensator_rank > 0 else ""
        promo_lbl = "fp8" if r.marlin_pure else "mx6"
        fp8_s = f"+{promo_lbl}({int(round(r.fisher_fp8_frac*100))}%)" if r.fisher_fp8_frac > 0 else ""
        lines.append(
            f"  {r.tier_label:>4s} | {r.regime_name}{svd_s}{fp8_s} ({r.effective_gpu_bpw:.2f}bpw) "
            f"| ctx={r.achieved_ctx // 1024}k/{r.target_ctx // 1024}k ({r.kv_cache_dtype} {r.kv_cache_gib:.2f}G) "
            f"| GPU={r.total_gpu_gib:.2f}/{r.vram_gb:g}G (W={r.weights_gpu_gib + r.compensators_gpu_gib:.2f}G) "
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
    """Render a clean HuggingFace model card (`README.md`) for one pre-quantized VRAM-tier repo/folder."""
    tier_sub = revision or recipe.tier_label.lower()
    local_dir = f"./{recipe.model_name.split('/')[-1]}-Frank-{recipe.tier_label}"
    serve_line = recipe.serve_cmd.replace(local_dir, local_dir)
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
        f"  - vram-{recipe.tier_label.lower()}",
        "license: apache-2.0",
        "---",
        "",
        f"# {repo_id.split('/')[-1]} — `{tier_sub}/`",
        "",
        f"Pre-quantized **Frank (FRK1)** build of `{base_model_id}` optimized specifically for **{recipe.tier_label} VRAM** GPUs with **{recipe.achieved_ctx:,}-token** resident context (`{recipe.ctx_coverage_pct:.0f}%` of max context).",
        "",
        "## VRAM Budget Ledger",
        f"- **Target GPU:** `{recipe.tier_label}` (`{recipe.total_gpu_gib:.2f} GiB` allocated / `{recipe.free_margin_gib:.2f} GiB` headroom)",
        f"- **Regime:** `{recipe.regime_name}` (`{recipe.effective_gpu_bpw:.2f} bpw` GPU-resident, speed tier `{recipe.serve_speed_tier}`)",
        f"- **Weights on GPU:** `{recipe.weights_gpu_gib:.2f} GiB` + SVD compensators `{recipe.compensators_gpu_gib:.2f} GiB` (rank `{recipe.compensator_rank}`, `{len(recipe.promoted_fp8_layers)}` FP8-promoted layers)",
        f"- **KV Cache:** `{recipe.kv_cache_gib:.2f} GiB` (`{recipe.kv_cache_dtype}` at `{recipe.achieved_ctx:,}` tokens, `B={recipe.batch_size}`)",
        f"- **Offloading:** Engram/PLE host-mmap=`{recipe.offload_engram_ple}` (`{recipe.ple_host_gib:.2f} GiB` host / `0 GiB` GPU), Vision offloaded=`{recipe.offload_vision}`, Untied embed CPU=`{recipe.offload_embed_tokens}`",
        "",
        "## Download & Serve in Stock vLLM",
        "",
        "```bash",
        "pip install git+https://github.com/riceharvest/frank.git",
        f"hf download {repo_id} --include \"config.json\" --include \"{tier_sub}/*\" --local-dir {local_dir}",
        serve_line.replace(local_dir, f"{local_dir}/{tier_sub}"),
        "```",
        "",
    ]
    if all_tiers:
        lines.append("## Full VRAM Ladder (All Folders on `main`)")
        lines.append("")
        lines.append("```text")
        lines.append(format_vram_ladder(all_tiers))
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
    vram_tiers_gb: Sequence[float] = (48.0, 32.0, 24.0, 16.0),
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
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Quantize every feasible VRAM tier, generate HF cards, and optionally upload & cleanup.

    When `single_pass=True` (default whenever `len(feasible) > 1` and `not cleanup_after_upload`),
    runs calibration & layer sensitivity ranking ONCE and streams the BF16 checkpoint ONCE while
    deduplicating shared quantized tensors (PLE shards, spine, attention, matching MoE/MLP codecs)
    across all tiers simultaneously! When `cleanup_after_upload=True`, still reuses a shared
    `calib_cache` so sensitivity ranking + calibration run only ONCE across all tiers.
    """
    import shutil
    import tempfile
    import torch
    from .hf_quantize import quantize_hf_model, quantize_hf_model_multi_tier

    eff_dtype = torch.bfloat16 if dtype is None else dtype
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    recipes = build_vram_ladder(model_or_path, vram_tiers_gb=vram_tiers_gb, target_ctx=target_ctx)
    slug = str(model_or_path).rstrip("/").split("/")[-1]
    results: List[Dict[str, Any]] = []

    api = None
    if push_hf_repo or push_hf_prefix:
        from huggingface_hub import HfApi

        api = HfApi()
        if push_hf_repo:
            api.create_repo(repo_id=push_hf_repo, repo_type="model", exist_ok=True)

    feasible_recs = [r for r in recipes if r.feasible]
    use_single_pass = (
        bool(single_pass)
        if single_pass is not None
        else (len(feasible_recs) > 1 and not cleanup_after_upload)
    )

    tmp_cache_ctx = None
    eff_calib_cache = Path(calib_cache) if calib_cache is not None else None
    if eff_calib_cache is None and len(feasible_recs) > 1 and not use_single_pass:
        tmp_cache_ctx = tempfile.TemporaryDirectory(prefix="frank_calib_cache_")
        eff_calib_cache = Path(tmp_cache_ctx.name)

    try:
        reports_by_tier: Dict[str, Any] = {}
        if use_single_pass and feasible_recs:
            tier_specs = [
                {
                    "tier_label": rec.tier_label,
                    "out_dir": root / f"{slug}-Frank-{rec.tier_label}",
                    "recipe": rec,
                }
                for rec in feasible_recs
            ]
            reports_by_tier = quantize_hf_model_multi_tier(
                model_or_path,
                tier_specs,
                calib_mode=calib_mode,
                calib_data=calib_data,
                calib_cache=eff_calib_cache,
                device=device,
                dtype=eff_dtype,
                verbose=verbose,
            )

        for rec in recipes:
            if not rec.feasible:
                results.append({"tier": rec.tier_label, "feasible": False, "notes": rec.notes})
                continue
            branch_name = rec.tier_label.lower()
            tier_dir = root / f"{slug}-Frank-{rec.tier_label}"
            if rec.tier_label in reports_by_tier:
                rep = reports_by_tier[rec.tier_label]
            else:
                rep = quantize_hf_model(
                    model_or_path,
                    tier_dir,
                    target_vram_gb=rec.vram_gb,
                    target_ctx=rec.achieved_ctx,
                    calib_mode=calib_mode,
                    calib_data=calib_data,
                    calib_cache=eff_calib_cache,
                    device=device,
                    dtype=eff_dtype,
                    streaming=True,
                    verbose=verbose,
                )
            repo_id = push_hf_repo or (
                f"{push_hf_prefix}-{rec.tier_label}" if push_hf_prefix else f"{slug}-Frank-{rec.tier_label}"
            )
            rev = branch_name if push_hf_repo else "main"
            card = render_hf_ladder_card(
                rec,
                repo_id=repo_id,
                base_model_id=str(model_or_path),
                all_tiers=recipes,
                revision=(branch_name if push_hf_repo else None),
            )
            (tier_dir / "README.md").write_text(card, encoding="utf-8")
            uploaded_url = None
            if api is not None:
                if push_hf_repo:
                    api.upload_folder(
                        folder_path=str(tier_dir),
                        path_in_repo=branch_name,
                        repo_id=repo_id,
                        repo_type="model",
                        revision="main",
                        commit_message=f"Add Frank {rec.tier_label} VRAM tier ({rec.regime_name}, {rep.byte_report.effective_bpw:.2f} bpw)",
                    )
                    uploaded_url = f"https://huggingface.co/{repo_id}/tree/main/{branch_name}"
                else:
                    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
                    api.upload_folder(folder_path=str(tier_dir), repo_id=repo_id, repo_type="model")
                    uploaded_url = f"https://huggingface.co/{repo_id}"
                if cleanup_after_upload:
                    shutil.rmtree(tier_dir, ignore_errors=True)
            results.append(
                {
                    "tier": rec.tier_label,
                    "branch": rev,
                    "feasible": True,
                    "out_dir": str(tier_dir),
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
