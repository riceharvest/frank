"""Frank Real HuggingFace -> FRK1 Quantizer (Path A Online & Path B Full Calib).

Quantizes any HuggingFace `AutoModelForCausalLM` or Mistral-native checkpoint
(dense GQA, MoE, looped-core, or hybrid GDP/GDN/DSA/Mamba such as Qwen2.5, Qwen4,
Inkling-2-Mini, Mistral 5 Nano, Muse-Glimmer, LFM3, Gemma, Llama, StarCoder2) into
a self-contained FRK1 serving directory:
  - `model.frk1`: SHA-256 verified, 128B/4KiB aligned binary container.
  - `frank_manifest.json`: machine-readable metadata, laws audit, byte accounting,
    ManifoldKV `k_proj_biases` / `absorbed_manifold_rv`, and UniSpec hot vocab IDs.
  - `config.json`: HF model config annotated with `"quantization_config": {"quant_method": "frank", ...}`.
  - Tokenizer files (`tokenizer*`, `tekken.json`, `params.json`, `mtp.safetensors`) copied/saved alongside weights.

Enforces all 6 Frank non-composition laws and KroQ R141 before writing bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import queue
import re
import threading
import time
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibrate import (
    CompactRecipeDefaults,
    FEEDCoverageReport,
    ForwardKLPolishResult,
    Q2RecipeDefaults,
    TensorRateStats,
    allocate_mixed_rate_bits,
    classify_layer_protection,
    compute_rmsnorm_proxy_diag,
    feed_synthesize_cold_expert_tokens,
    fold_rmsnorm_and_post_scales,
    forward_kl_zero_byte_polish,
    get_compact_recipe_defaults,
    get_q2_recipe_defaults,
    schur_replay_gptaq_quantize,
    schur_replay_mode_c_quantize,
    schur_replay_mxfp_quantize,
)
from .codesign import (
    KProjBiasMetadata,
    absorb_mla_latent_rotation,
    absorb_rv_into_wv_wo,
    extract_k_proj_bias_for_manifold_kv,
    random_haar_orthogonal,
    validate_absorption_target,
)
from .container import (
    ByteAccountingReport,
    FRK1BlobSpec,
    FRK1TensorRecord,
    StreamingFRK1Writer,
    from_frk1_record,
    make_fp8_block_frk1_record,
    make_fp8_row_frk1_record,
    make_raw_frk1_record,
    save_frk1,
    to_frk1_record,
)
from .laws import (
    DomainPrecisionSpec,
    LayerQuantSpec,
    NonCompositionLawError,
    FrankConfig,
    FrankMode,
    R141PrefillSpec,
    VerifyPathSpec,
    assert_non_binarized_in_scales,
    classify_law5_spine_role,
    validate_frank_config,
    validate_law5_spine_tensor,
)
from .mode_c import ModeCSlabTensor, quantize_mode_c
from .mode_m import MXTensor, decode_ue8m0, quantize_mxfp4, quantize_mxfp4_3d_moe, quantize_mxfp6
from .mode_n import (
    E2M1_ALL_VALUES,
    INT4Uint4b8Tensor,
    NVFP4Tensor,
    compute_shared_s_global,
    quantize_int4_uint4b8,
    quantize_nvfp4,
    quantize_nvfp4_3d_moe,
    quantize_nvfp4_rtn,
    unpack_nibbles,
)
from .zipf_mckp import (
    ZipfMCKPVocab,
    compute_no_mode_c_tail_tier_sizes,
    quantize_zipf_mckp_vocab,
)

DEFAULT_CALIB_TEXTS: Tuple[str, ...] = (
    '{"tool":"read_file","arguments":{"path":"/src/server/auth.py","readonly":true}}\n'
    "def verify_token(token: str) -> bool:\n"
    "    if not token or len(token) < 16:\n"
    "        return False\n"
    "    return token.startswith('sk_live_')\n",
    '{"tool":"run_command","arguments":{"cmd":"pytest -q tests/test_api.py","timeout":30}}\n'
    "Result: 42 passed in 1.84s. Summary: All authentication and rate-limit tests passed.\n",
    '{"tool":"edit_file","arguments":{"path":"/src/cache/lru.py","target":"max_bytes=1024","replacement":"max_bytes=65536"}}\n'
    "Updated byte-bounded LRU cap cleanly without unbounded map growth.\n",
    "User: Summarize the patch and confirm no privileged delete permissions were requested.\n"
    'Assistant: {"tool":"finish","arguments":{"status":"ok","readonly":true,"escalated":false}}\n',
)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")
_EXPERT_INDEX_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")

_GDN_KEYWORDS = (
    "linear_attn",
    "ssm_out",
    "mamba",
    "gdn",
    "conv1d",
    "dt_proj",
    "in_proj_qkvz",
    "in_proj_ba",
    "a_log",
    "s_proj",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "w_beta",
    "w_decay",
    "wo_gate",
    "decay.a_log",
    "decay.dt_bias",
    "sconv",
    ".o_norm.",
)

_ENGRAM_PLE_KEYWORDS = (
    "engram",
    "ngram_embedding",
    "per_layer_embed",
    "per_layer_model_projection",
    ".ple.",
    "_ple_",
    "ple_embed",
    "ple_table",
)

_SHARED_EXPERT_KEYWORDS = (
    "shared_expert",
    "shared_experts",
    "shared_mlp",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
)

_HYPER_CONN_RE = re.compile(
    r"(?:^|[._-])(?:hyper_conn|hyper_connection|attn_hyper_connection|mlp_hyper_connection|mhc|attn_res|block_attn_res)(?:$|[._-])",
    re.IGNORECASE,
)

_BF16_SPINE_KEYWORDS = (
    "indexer.",
    "indexer.q",
    "indexer.k",
    "indexer_q",
    "indexer_k",
    ".indexer.",
    "ple_key",
    "ple_value",
    "ple.key_proj",
    "ple.value_proj",
    "ssm_beta",
    "ssm_alpha",
    "beta_alpha",
    "controllers.",
    "q_l2_clip",
    "rel_l2_clip",
    "attn_res",
    "middle_cycle_cross_pass",
    "attention_connection",
    "ffn_connection",
    "wide_residual_readout",
    "routed_expert_norm",
    "shortcut_moe_reader",
    "read_logit",
    "write_logit",
    "retention_logit",
    "decay.a_log",
    "decay.dt_bias",
)

_LAYER0_MOE_PROTECTED_LEAVES = frozenset({
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "w1",
    "w3",
})

_ATTN_PROJ_LEAVES = frozenset({
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "c_attn",
    "query",
    "key",
    "value",
    "wq",
    "wk",
    "wv",
    "wo",
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "rel_logits_proj",
    "output_gate_proj",
})

_DOWN_PROJ_LEAVES = frozenset({
    "down_proj",
    "w2",
    "c_proj",
    "fc2",
})


_COMPACT_DEFAULTS = get_compact_recipe_defaults(is_moe=False, is_looped=False, has_calib_data=False)
_Q2_DEFAULTS = get_q2_recipe_defaults(is_moe=False, is_looped=False, has_calib_data=False)


def _is_down_projection(mod_name: str) -> bool:
    leaf = mod_name.lower().rsplit(".", 1)[-1]
    return leaf in _DOWN_PROJ_LEAVES


QUANTIZE_PRESETS: Dict[str, Dict[str, Any]] = {
    "lossless-max": {
        "description": "Near-BF16 (~6.3 bpw, ~2.5x vs BF16, ~22% smaller than FP8): FP8 attn + MXFP6 dense/hot MLP + NVFP4 cold MoE + FP8 Zipf-MCKP lm_head",
        "base_mode": FrankMode.MODE_M_MXFP6_H32,
        "attn_precision": "fp8",
        "cold_moe_mode": "nvfp4",
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "lm_head_policy": "fp8_all",  # 100% lossless Tier-0 FP8, 0 Mode-C rows
        "default_calib_mode": "online",
        "allow_cold_mode_c": False,
    },
    "near-lossless": {
        "description": "Quality-first ceiling (~4.9-5.2 bpw, ~3.1x vs BF16, 100% Marlin PTX): FP8 attn & edge MLP, NVFP4 interior MLP (asymmetric Qronos + X-weighted BF16 SVD compensators), MXFP4 cold MoE, no Mode-C lm_head tail",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": "fp8",
        "cold_moe_mode": "mxfp4",
        "protect_edge_mlp_mxfp6": True,
        "elevate_down_proj_fisher": True,
        "default_compensator_rank": 64,
        "lm_head_policy": "no_mode_c_tail",  # Tier-0 FP8 + Tier-1 NVFP4, 0 Mode-C rows
        "default_calib_mode": "full",
        "allow_cold_mode_c": False,
    },
    "compact": {
        "description": "Downward compact tier below near-lossless (Stage-2 KL-gated Mode-C 0x3600): preserves 100% of Law-5 spine (FP8 attn/GDN/shared/L0, BF16 SVD-64/32 on dense, no_mode_c_tail lm_head), keeps top-K sensitive 3D MoE layers in NVFP4, and packs remaining interior MoE (n16=44, 2.75 bpw) or dense interior MLP (n16=48, 3.00 bpw) in Mode-C",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": _COMPACT_DEFAULTS.attn_precision,
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": _COMPACT_DEFAULTS.moe_default_n16,
        "dense_mode_c_n16": _COMPACT_DEFAULTS.dense_default_n16,
        "compact_nvfp4_layers": _COMPACT_DEFAULTS.compact_nvfp4_layers or 2,
        "protect_edge_mlp_mxfp6": _COMPACT_DEFAULTS.protect_edge_mlp_fp8,
        "elevate_down_proj_fisher": False,
        "default_compensator_rank": _COMPACT_DEFAULTS.dense_down_proj_compensator_rank,
        "lm_head_policy": _COMPACT_DEFAULTS.lm_head_policy,
        "default_calib_mode": _COMPACT_DEFAULTS.fallback_calib_mode,
        "allow_cold_mode_c": True,
        "quantize_embed_tokens": True,
        "quantize_vision_linears": True,
        "forward_kl_damping": _COMPACT_DEFAULTS.forward_kl_damping,
        "loop_core_sensitivity_multiplier": _COMPACT_DEFAULTS.loop_core_sensitivity_multiplier,
        "clip_percentiles": _COMPACT_DEFAULTS.clip_percentiles,
    },
    "q2": {
        "description": "Q2 pure-VRAM tier (~2.1-2.9 bpw, Mode-C v2 H_32 + Inline UE4M3 + Lloyd-Max n16=130): Block-64 LDLQ + SVH RMSNorm folding + SVD-64/32 compensators on dense, keeping FP8 attn & NVFP4 edge MLPs on dense (NVFP4 attn on MoE) + no_mode_c_tail lm_head",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": "nvfp4",
        "dense_attn_precision": "fp8",
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": _Q2_DEFAULTS.moe_default_n16,
        "dense_mode_c_n16": _Q2_DEFAULTS.dense_default_n16,
        "compact_nvfp4_layers": _Q2_DEFAULTS.compact_nvfp4_layers,
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "default_compensator_rank": 64,
        "lm_head_policy": _Q2_DEFAULTS.lm_head_policy,
        "default_calib_mode": _Q2_DEFAULTS.fallback_calib_mode,
        "allow_cold_mode_c": True,
        "quantize_embed_tokens": True,
        "quantize_vision_linears": True,
        "forward_kl_damping": _Q2_DEFAULTS.forward_kl_damping,
        "loop_core_sensitivity_multiplier": _Q2_DEFAULTS.loop_core_sensitivity_multiplier,
        "clip_percentiles": _Q2_DEFAULTS.clip_percentiles,
    },
    "ultra-compact": {
        "description": "Alias of 'q2': pure-VRAM Mode-C v2 H_32 + Inline UE4M3 + Lloyd-Max n16=130 with LDLQ, SVH RMSNorm folding, SVD-64/32 compensators, and no_mode_c_tail lm_head",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": "nvfp4",
        "dense_attn_precision": "fp8",
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": _Q2_DEFAULTS.moe_default_n16,
        "dense_mode_c_n16": _Q2_DEFAULTS.dense_default_n16,
        "compact_nvfp4_layers": _Q2_DEFAULTS.compact_nvfp4_layers,
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "default_compensator_rank": 64,
        "lm_head_policy": _Q2_DEFAULTS.lm_head_policy,
        "default_calib_mode": _Q2_DEFAULTS.fallback_calib_mode,
        "allow_cold_mode_c": True,
        "quantize_embed_tokens": True,
        "quantize_vision_linears": True,
        "forward_kl_damping": _Q2_DEFAULTS.forward_kl_damping,
        "loop_core_sensitivity_multiplier": _Q2_DEFAULTS.loop_core_sensitivity_multiplier,
        "clip_percentiles": _Q2_DEFAULTS.clip_percentiles,
    },
    "q2-xs": {
        "description": "Q2-XS ultra-low pure-VRAM tier (~1.75 bpw MoE / ~2.125 bpw dense, Mode-C v2 H_32 + Inline UE4M3 + Lloyd-Max): NVFP4 attn/shared/edge + SVH RMSNorm folding + SVD-16 + native 2-tier Zipf lm_head + quantized embed/vision, fitting 25-35B into 8-12 GB and 95B into 24 GB IN VRAM",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": "nvfp4",
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": 128,
        "dense_mode_c_n16": 130,
        "compact_nvfp4_layers": 0,
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "default_compensator_rank": 16,
        "lm_head_policy": "no_mode_c_tail",
        "default_calib_mode": _Q2_DEFAULTS.fallback_calib_mode,
        "allow_cold_mode_c": True,
        "quantize_embed_tokens": True,
        "quantize_vision_linears": True,
        "forward_kl_damping": _Q2_DEFAULTS.forward_kl_damping,
        "loop_core_sensitivity_multiplier": _Q2_DEFAULTS.loop_core_sensitivity_multiplier,
        "clip_percentiles": _Q2_DEFAULTS.clip_percentiles,
    },
    "balanced": {
        "description": "Default balanced (~4.4-4.8 bpw): MXFP6 attn + Mode-N NVFP4 MLP + Mode-C cold MoE + FP8/NVFP4 Zipf-MCKP lm_head (no Mode-C tail)",
        "base_mode": FrankMode.MODE_N_NVFP4,
        "attn_precision": "elevated",
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": 48,
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "lm_head_policy": "no_mode_c_tail",
        "default_calib_mode": "online",
        "allow_cold_mode_c": True,
    },
    "max-compress": {
        "description": "Maximum VRAM savings (~3.8-4.2 bpw): Mode-M MXFP4 attn & MLP + Mode-C 2.75 bpw cold MoE + compact Zipf-MCKP lm_head",
        "base_mode": FrankMode.MODE_M_MXFP4_H32,
        "attn_precision": "same",
        "cold_moe_mode": "mode_c",
        "cold_mode_c_n16": 44,
        "protect_edge_mlp_mxfp6": False,
        "elevate_down_proj_fisher": False,
        "lm_head_policy": "zipf_compact",
        "default_calib_mode": "online",
        "allow_cold_mode_c": True,
    },
}


def _rank_2d_experts_by_importance(
    exp_map: Mapping[int, Sequence[str]],
    weight_lookup: Mapping[str, torch.Tensor] | Callable[[str], Optional[torch.Tensor]],
    *,
    x_ref_map: Optional[Mapping[str, torch.Tensor]] = None,
    row_fisher_map: Optional[Mapping[str, torch.Tensor]] = None,
) -> List[int]:
    """Rank 2D MoE expert IDs from hottest (most important) to coldest (least important).

    Priority:
      1. Calibration Fisher importance (`row_fisher_map`) when available and positive.
      2. Calibration activation RMS * weight RMS (`x_ref_map`) when available and positive.
      3. Weight Frobenius/RMS norm fallback when uncalibrated (never arbitrary integer ID order!).
    """
    scored: List[Tuple[float, int]] = []
    for eid in sorted(exp_map.keys()):
        lin_names = exp_map[eid]
        fisher_score = 0.0
        act_rms_score = 0.0
        weight_rms_score = 0.0
        for lin_name in lin_names:
            if row_fisher_map is not None and lin_name in row_fisher_map and row_fisher_map[lin_name] is not None:
                rf = torch.nan_to_num(row_fisher_map[lin_name].detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                fisher_score += float(rf.abs().sum().item())
            w_key = f"{lin_name}.weight"
            w_t = weight_lookup(w_key) if callable(weight_lookup) else weight_lookup.get(w_key)
            w_rms = 0.0
            if w_t is not None and w_t.numel() > 0:
                wf = torch.nan_to_num(w_t.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                w_rms = float(wf.pow(2).mean().sqrt().item())
                weight_rms_score += w_rms
            if x_ref_map is not None and lin_name in x_ref_map and x_ref_map[lin_name] is not None:
                xt = x_ref_map[lin_name]
                if xt.numel() > 0:
                    xf = torch.nan_to_num(xt.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    x_rms = float(xf.pow(2).mean().sqrt().item())
                    act_rms_score += x_rms * (w_rms if w_rms > 0.0 else 1.0)
        if fisher_score > 0.0:
            imp = fisher_score
        elif act_rms_score > 0.0:
            imp = act_rms_score
        else:
            imp = weight_rms_score
        scored.append((imp, int(eid)))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [eid for _, eid in scored]


def _select_compact_nvfp4_moe_layers(
    num_layers: int,
    moe_3d_scores: Mapping[int, float],
    promoted_moe_fp8_layers: Sequence[int] | set[int],
    *,
    k_nvfp4: int = 2,
    qsa_layers: Optional[Sequence[int] | set[int]] = None,
) -> set[int]:
    """Select top-K sensitive non-FP8 3D MoE layers to keep in NVFP4 under `compact` hybrid MoE.

    Preserves `promoted_moe_fp8_layers` (e.g. L0 Law-5 spine) untouched, prioritizes the last
    decoder edge layer plus highest quantization-error (or QSA-adjacent) interior MoE layers.
    """
    k = max(0, int(k_nvfp4))
    if k <= 0 or num_layers <= 1:
        return set()
    fp8_set = set(int(x) for x in promoted_moe_fp8_layers)
    qsa_set = set(int(x) for x in (qsa_layers or ()))

    available = [
        li for li in (sorted(moe_3d_scores.keys()) if moe_3d_scores else list(range(num_layers)))
        if li not in fp8_set
    ]
    if not available:
        return set()
    k = min(k, len(available))

    chosen: set[int] = set()
    # Always prioritize the final edge layer when present and not already FP8
    last_li = num_layers - 1
    if last_li in available and len(chosen) < k:
        chosen.add(last_li)

    rem = k - len(chosen)
    if rem <= 0:
        return chosen

    if moe_3d_scores:
        # Rank remaining layers by measured NVFP4 error (tie-break: QSA-adjacent, then edge proximity)
        ranked = sorted(
            (
                (
                    float(moe_3d_scores.get(li, 0.0)),
                    1 if (li in qsa_set or (li - 1) in qsa_set or (li + 1) in qsa_set) else 0,
                    -min(li, abs(last_li - li)),
                    -li,
                )
                for li in available
                if li not in chosen
            ),
            reverse=True,
        )
        for item in ranked[:rem]:
            chosen.add(-int(item[3]))
    else:
        # Deterministic edge + QSA-adjacent priority order when no per-layer error scan ran
        fallback_order: List[int] = []
        if 1 in available and 1 not in chosen:
            fallback_order.append(1)
        for ql in sorted(qsa_set):
            for cand in (ql, ql - 1, ql + 1):
                if cand in available and cand not in chosen and cand not in fallback_order:
                    fallback_order.append(cand)
        lo, hi = 1, last_li - 1
        while lo <= hi:
            for cand in (hi, lo):
                if cand in available and cand not in chosen and cand not in fallback_order:
                    fallback_order.append(cand)
            lo += 1
            hi -= 1
        for li in fallback_order[:rem]:
            chosen.add(li)
    return chosen


def _is_engram_or_ple(name: str) -> bool:
    lname = name.lower()
    return any(tok in lname for tok in _ENGRAM_PLE_KEYWORDS)


def _is_vision_tensor(name: str) -> bool:
    lname = name.lower()
    return (
        lname.startswith(("vision_tower.", "vision_encoder.", "vision_adapter.", "vision_projection.", "visual."))
        or ".vision_tower." in lname
        or ".vision_encoder." in lname
        or ".vision_adapter." in lname
        or ".vision_projection." in lname
        or ".visual." in lname
        or "perception_emb_norm" in lname
    )


def _uses_unit_offset_rmsnorm(model_type: str) -> bool:
    mt = (model_type or "").lower()
    return mt in (
        "muse_glimmer",
        "muse_glimmer_text",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma4",
        "gemma4_text",
        "recurrent_gemma",
    )


def _is_attention_projection(mod_name: str) -> bool:
    leaf = mod_name.lower().rsplit(".", 1)[-1]
    return leaf in _ATTN_PROJ_LEAVES


def _extract_layer_index(name: str) -> Optional[int]:
    m = _LAYER_INDEX_RE.search(name)
    return int(m.group(1)) if m else None


def _extract_expert_index(name: str) -> Optional[int]:
    m = _EXPERT_INDEX_RE.search(name)
    return int(m.group(1)) if m else None


def _is_gdn_or_recurrent(name: str) -> bool:
    lname = name.lower()
    return any(tok in lname for tok in _GDN_KEYWORDS) or (
        classify_law5_spine_role(name) == "gdp_gdn_recurrent"
    )


def _is_shared_expert(name: str) -> bool:
    lname = name.lower()
    return any(tok in lname for tok in _SHARED_EXPERT_KEYWORDS)


def _is_hyper_conn_or_residual_mixer(name: str) -> bool:
    return bool(_HYPER_CONN_RE.search(name))


def _is_bf16_strict_spine(name: str) -> bool:
    lname = name.lower()
    return (
        lname.startswith("indexer.")
        or any(tok in lname for tok in _BF16_SPINE_KEYWORDS)
        or classify_law5_spine_role(name) == "bf16_spine"
    )


def _quantize_engram_gaterq_4bit(
    w: torch.Tensor,
    group_size: int = 128,
    device: Optional[torch.device] = None,
) -> INT4Uint4b8Tensor:
    """GateRQ (2610.35985) non-Zipf 4-bit row quantization for Engram/PLE tables.

    Explicitly avoids Zipf frequency tiering (Engram gates suppress frequent n-grams and
    amplify rare long-tail entities). Uses register-fused BF16-direct Triton on CUDA/XPU
    with VRAM-bounded row chunking (zero full-matrix FP32 allocation, zero torch.cat copy).
    """
    n, k = int(w.shape[0]), int(w.shape[1])
    gs = group_size if (k % group_size == 0) else 32
    w_src = w.detach()
    dev = w_src.device if device is None else device

    if dev.type in ("cuda", "xpu") and w_src.device.type == "cpu":
        elem_b = w_src.element_size()
        chunk_rows = max(1, min(n, (256 * 1024 * 1024) // max(1, k * elem_b)))
        if chunk_rows >= n:
            w_dev = _to_dev_pinned(w_src, dev)
            qt = quantize_int4_uint4b8(w_dev, group_size=gs, fusion_group=0)
            out = INT4Uint4b8Tensor(
                w_packed=qt.w_packed.to("cpu").contiguous(),
                w_scales=qt.w_scales.to("cpu").contiguous(),
                shape=(n, k),
                group_size=gs,
                fusion_group=0,
            )
            del w_dev, qt
            return out
        w_p_all = torch.empty((n, k // 2), dtype=torch.uint8)
        w_s_all = torch.empty((n, k // gs), dtype=torch.float16)
        for r0 in range(0, n, chunk_rows):
            r1 = min(n, r0 + chunk_rows)
            wc = _to_dev_pinned(w_src[r0:r1], dev)
            qc = quantize_int4_uint4b8(wc, group_size=gs, fusion_group=0)
            w_p_all[r0:r1].copy_(qc.w_packed.to("cpu"))
            w_s_all[r0:r1].copy_(qc.w_scales.to("cpu"))
            del wc, qc
        return INT4Uint4b8Tensor(
            w_packed=w_p_all,
            w_scales=w_s_all,
            shape=(n, k),
            group_size=gs,
            fusion_group=0,
        )

    return quantize_int4_uint4b8(w_src, group_size=gs, fusion_group=0)


def _is_layer0_moe_gate_or_up(name: str) -> bool:
    lidx = _extract_layer_index(name)
    if lidx != 0:
        return False
    if _extract_expert_index(name) is None:
        return False
    mod_name = name[: -len(".weight")] if name.endswith(".weight") else name
    leaf = mod_name.lower().rsplit(".", 1)[-1]
    return leaf in _LAYER0_MOE_PROTECTED_LEAVES


def load_calib_texts_from_file(path: Union[str, Path], max_samples: Optional[int] = None) -> List[str]:
    """Load domain-specific agentic/reasoning calibration traces from `.jsonl` or `.txt`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration data file not found: {p}")

    texts: List[str] = []
    suffix = p.suffix.lower()
    raw_content = p.read_text(encoding="utf-8")

    if suffix == ".jsonl":
        for line_no, raw_line in enumerate(raw_content.splitlines(), start=1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {exc}") from exc
            text_val = ""
            if isinstance(obj, str):
                text_val = obj
            elif isinstance(obj, dict):
                if isinstance(obj.get("text"), str) and obj["text"].strip():
                    text_val = obj["text"]
                elif isinstance(obj.get("content"), str) and obj["content"].strip():
                    text_val = obj["content"]
                elif isinstance(obj.get("messages"), list):
                    parts = []
                    for msg in obj["messages"]:
                        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                            role = str(msg.get("role", "")).strip()
                            parts.append(f"{role}: {msg['content']}" if role else msg["content"])
                    text_val = "\n".join(parts)
                elif isinstance(obj.get("prompt"), str):
                    comp = obj.get("completion") or obj.get("response") or obj.get("output") or ""
                    text_val = f"{obj['prompt']}\n{comp}" if comp else obj["prompt"]
            if text_val.strip():
                texts.append(text_val.strip())
                if max_samples is not None and len(texts) >= int(max_samples):
                    break
    else:
        # `.txt` / plain text: split by blank-line blocks first, else non-empty lines
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw_content) if b.strip()]
        if len(blocks) <= 1:
            blocks = [ln.strip() for ln in raw_content.splitlines() if ln.strip()]
        for blk in blocks:
            texts.append(blk)
            if max_samples is not None and len(texts) >= int(max_samples):
                break

    if not texts:
        raise ValueError(f"No non-empty calibration traces found in {p}")
    return texts


def _is_moe_router_module(name: str, mod: nn.Module, all_module_names: Sequence[str]) -> bool:
    """Detect MoE router Linear without false-matching dense SwiGLU `mlp.gate_proj`."""
    if not isinstance(mod, nn.Linear):
        return False
    lname = name.lower()
    leaf = lname.rsplit(".", 1)[-1]
    if "router" in lname or "block_sparse_moe.gate" in lname or "moe.gate" in lname:
        return True
    if leaf == "gate":
        prefix = name.rsplit(".", 1)[0] if "." in name else ""
        # Confirm sibling experts exist under the same parent block
        if prefix and any(
            n.startswith(prefix + ".experts") or n.startswith(prefix + ".feed_forward.experts")
            for n in all_module_names
        ):
            return True
    return False


def load_unispec_hot_vocab_ids(
    source: Optional[Union[str, Path, Sequence[int], torch.Tensor]],
    vocab_size: Optional[int] = None,
) -> Optional[List[int]]:
    """Load UniSpec HotVocabHead token IDs from JSON, .pt, .npy, .txt, or a Python sequence."""
    if source is None:
        return None
    raw_ids: List[int] = []
    if isinstance(source, torch.Tensor):
        raw_ids = [int(x) for x in source.reshape(-1).tolist()]
    elif isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"UniSpec hot vocab file not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                raw_ids = [int(x) for x in obj]
            elif isinstance(obj, dict):
                for key in ("hot_vocab_ids", "unispec_hot_vocab_ids", "token_ids", "ids", "shortlist"):
                    if key in obj and isinstance(obj[key], list):
                        raw_ids = [int(x) for x in obj[key]]
                        break
                else:
                    raise ValueError(f"Unrecognized JSON schema in {p}; expected list or dict with hot_vocab_ids")
            else:
                raise ValueError(f"Unsupported JSON root in {p}: {type(obj).__name__}")
        elif suffix in (".pt", ".pth"):
            obj = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(obj, torch.Tensor):
                raw_ids = [int(x) for x in obj.reshape(-1).tolist()]
            elif isinstance(obj, dict):
                for key in ("hot_vocab_ids", "token_ids", "ids", "shortlist"):
                    if key in obj:
                        val = obj[key]
                        raw_ids = [int(x) for x in (val.reshape(-1).tolist() if isinstance(val, torch.Tensor) else val)]
                        break
            elif isinstance(obj, (list, tuple)):
                raw_ids = [int(x) for x in obj]
        elif suffix == ".npy":
            import numpy as np

            raw_ids = [int(x) for x in np.load(p).reshape(-1).tolist()]
        else:
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    raw_ids.append(int(s))
    else:
        raw_ids = [int(x) for x in source]

    seen = set()
    cleaned: List[int] = []
    for vid in raw_ids:
        if vid < 0:
            continue
        if vocab_size is not None and vid >= vocab_size:
            continue
        if vid not in seen:
            seen.add(vid)
            cleaned.append(vid)
    return cleaned


@dataclass
class DetectedHFArchitecture:
    """Auto-detected HF model structure for Frank quantization and co-design."""

    model_type: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool
    lm_head_name: Optional[str]
    embed_tokens_name: Optional[str]
    final_norm_name: Optional[str]
    fusion_groups: Dict[int, List[str]]                  # gid -> list of param names (*.weight)
    group_preceding_norm: Dict[int, str]                 # gid -> norm param name (*.weight)
    k_proj_biases: List[Tuple[str, int]]                 # (param_name, layer_idx)
    vo_pairs: List[Tuple[int, str, str]]                 # (layer_idx, v_mod_name, o_mod_name)
    mla_groups: List[Dict[str, str]]                     # MLA projection module names per layer
    moe_routers: List[str]                               # router module names
    moe_experts_by_block: Dict[str, Dict[int, List[str]]]  # block_prefix -> {expert_idx: [linear_mod_names]}
    gdn_protected_modules: List[str]                     # GDN/Mamba/SSM module names
    engram_ple_modules: List[str]                        # Engram / PLE lookup table module names
    quantizable_linears: List[str]                       # linear module names eligible for quantization
    is_moe: bool
    is_hybrid_gdn: bool


def detect_hf_architecture(model: nn.Module) -> DetectedHFArchitecture:
    """Auto-detect fused QKV/GateUp groups, k_proj biases, MoE, GDN/Mamba, MLA, and lm_head."""
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", model.__class__.__name__)).lower()
    hidden_size = int(getattr(cfg, "hidden_size", 0) or getattr(cfg, "n_embd", 0) or 0)
    num_q_heads = int(getattr(cfg, "num_attention_heads", 0) or getattr(cfg, "n_head", 0) or 0)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", 0) or num_q_heads)
    head_dim = int(getattr(cfg, "head_dim", 0) or (hidden_size // num_q_heads if num_q_heads else 0))
    vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
    num_layers = int(getattr(cfg, "num_hidden_layers", 0) or getattr(cfg, "n_layer", 0) or 0)

    named_mods = dict(model.named_modules())
    all_mod_names = list(named_mods.keys())

    lm_head_name: Optional[str] = None
    embed_tokens_name: Optional[str] = None
    final_norm_name: Optional[str] = None

    for name, mod in named_mods.items():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, nn.Linear) and leaf in ("lm_head", "output", "embed_out", "unembed"):
            lm_head_name = name
            if vocab_size == 0:
                vocab_size = int(mod.out_features)
            if hidden_size == 0:
                hidden_size = int(mod.in_features)
        elif isinstance(mod, nn.Embedding) and leaf in (
            "embed_tokens",
            "wte",
            "tok_embeddings",
            "word_embeddings",
            "embed",
        ):
            embed_tokens_name = name
            if vocab_size == 0:
                vocab_size = int(mod.num_embeddings)
            if hidden_size == 0:
                hidden_size = int(mod.embedding_dim)

    # Detect final norm right before lm_head
    for cand in (
        "model.llm.norm",
        "model.language_model.norm",
        "model.norm",
        "transformer.ln_f",
        "model.final_layernorm",
        "backbone.norm_f",
        "norm",
    ):
        if cand in named_mods and hasattr(named_mods[cand], "weight") and named_mods[cand].weight is not None:
            final_norm_name = cand
            break

    # Detect tied embeddings (either pointer equality or config flag + exact tensor match)
    tie_word_embeddings = False
    if lm_head_name and embed_tokens_name:
        lm_w = named_mods[lm_head_name].weight
        emb_w = named_mods[embed_tokens_name].weight
        if lm_w.data_ptr() == emb_w.data_ptr():
            tie_word_embeddings = True
        elif bool(getattr(cfg, "tie_word_embeddings", False)) and lm_w.shape == emb_w.shape:
            if not lm_w.is_meta and not emb_w.is_meta and torch.equal(lm_w.detach(), emb_w.detach()):
                tie_word_embeddings = True

    moe_routers: List[str] = []
    moe_experts_by_block: Dict[str, Dict[int, List[str]]] = {}
    gdn_protected_modules: List[str] = []
    engram_ple_modules: List[str] = []
    k_proj_biases: List[Tuple[str, int]] = []
    quantizable_linears: List[str] = []

    # Group linears by parent container to find QKV / GateUp / V-O / MLA
    by_parent: Dict[str, Dict[str, str]] = {}
    max_layer_idx = -1

    def _is_gdp_parent(parent_prefix: str) -> bool:
        if _is_gdn_or_recurrent(parent_prefix):
            return True
        if parent_prefix in named_mods:
            pm = named_mods[parent_prefix]
            if any(hasattr(pm, k) for k in ("q_conv1d", "k_conv1d", "v_conv1d", "w_beta", "w_decay", "wo_gate")):
                return True
        return False

    for name, mod in named_mods.items():
        lidx = _extract_layer_index(name)
        if lidx is not None:
            max_layer_idx = max(max_layer_idx, lidx)

        if _is_engram_or_ple(name) and isinstance(mod, nn.Embedding):
            engram_ple_modules.append(name)
            continue

        parent_p, _, _ = name.rpartition(".")
        if (_is_gdn_or_recurrent(name) or _is_gdp_parent(parent_p)) and isinstance(mod, (nn.Linear, nn.Conv1d)):
            gdn_protected_modules.append(name)

        if _is_moe_router_module(name, mod, all_mod_names):
            moe_routers.append(name)
            continue

        if isinstance(mod, nn.Linear):
            parent, _, leaf = name.rpartition(".")
            by_parent.setdefault(parent, {})[leaf] = name

            if leaf in ("k_proj", "key") and mod.bias is not None:
                k_proj_biases.append((f"{name}.bias", lidx if lidx is not None else 0))

            if not _is_shared_expert(name):
                eidx = _extract_expert_index(name)
                if eidx is not None:
                    block_prefix = name.split(f".experts.{eidx}.")[0]
                    moe_experts_by_block.setdefault(block_prefix, {}).setdefault(eidx, []).append(name)

            if (
                name != lm_head_name
                and not _is_gdn_or_recurrent(name)
                and not _is_gdp_parent(parent)
                and not _is_bf16_strict_spine(name)
                and not _is_hyper_conn_or_residual_mixer(name)
            ):
                quantizable_linears.append(name)

    if max_layer_idx >= 0 and (num_layers == 0 or (max_layer_idx + 1) < num_layers):
        num_layers = max_layer_idx + 1

    # Detect fused QKV / GateUp groups, V-O absorption pairs, and MLA groups
    fusion_groups: Dict[int, List[str]] = {}
    group_preceding_norm: Dict[int, str] = {}
    vo_pairs: List[Tuple[int, str, str]] = []
    mla_groups: List[Dict[str, str]] = []
    next_gid = 1

    norm_claim_count: Dict[str, int] = {}

    def _find_preceding_norm(parent_prefix: str, kind: str) -> Optional[str]:
        layer_prefix = parent_prefix.rsplit(".", 1)[0] if "." in parent_prefix else ""
        candidates = (
            ("input_layernorm", "ln_1", "attn_norm", "operator_norm")
            if kind == "qkv"
            else ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2", "ffn_norm")
        )
        for cand in candidates:
            full = f"{layer_prefix}.{cand}" if layer_prefix else cand
            if full in named_mods:
                m = named_mods[full]
                w = getattr(m, "weight", None)
                if w is not None and w.ndim == 1:
                    return f"{full}.weight"
        return None

    for parent, leaves in sorted(by_parent.items()):
        # Skip GDN/GDP/Mamba parents for standard QKV/VO
        if _is_gdp_parent(parent):
            continue

        # QKV fused group (standard, NemoChonk DSA, or Inkling-2-Mini)
        qkv_keys = [k for k in ("q_proj", "k_proj", "v_proj") if k in leaves]
        if len(qkv_keys) < 2:
            qkv_keys = [k for k in ("wq", "wk", "wv") if k in leaves]
        if len(qkv_keys) < 2:
            qkv_keys = [k for k in ("wq_du", "wk_dv", "wv_dv") if k in leaves]
        if len(qkv_keys) >= 2:
            members = [f"{leaves[k]}.weight" for k in qkv_keys]
            k_dims = {named_mods[leaves[k]].in_features for k in qkv_keys}
            if len(k_dims) == 1:
                gid = next_gid
                next_gid += 1
                fusion_groups[gid] = members
                pnorm = _find_preceding_norm(parent, "qkv")
                if pnorm is not None:
                    norm_claim_count[pnorm] = norm_claim_count.get(pnorm, 0) + 1
                    group_preceding_norm[gid] = pnorm

        # V-O pair for RoPE-free ManifoldKV R_v absorption
        # Skip layers with elementwise output gating (e.g. MuseGlimmer self_attn.gate_proj),
        # since elementwise sigmoid(gate) * (attn_out @ R_v) does not commute with R_v.
        if (
            "v_proj" in leaves
            and "o_proj" in leaves
            and "gate_proj" not in leaves
            and "output_gate_proj" not in leaves
        ):
            v_mod = named_mods[leaves["v_proj"]]
            o_mod = named_mods[leaves["o_proj"]]
            lidx = _extract_layer_index(parent)
            if head_dim > 0 and num_q_heads > 0 and num_kv_heads > 0:
                if v_mod.out_features == num_kv_heads * head_dim and o_mod.in_features == num_q_heads * head_dim:
                    vo_pairs.append((lidx if lidx is not None else len(vo_pairs), leaves["v_proj"], leaves["o_proj"]))

        # MLA group detection (w_dkv / kv_a_proj_with_mqa + w_uk + w_uv)
        if ("w_dkv" in leaves or "kv_a_proj_with_mqa" in leaves) and "w_uk" in leaves and "w_uv" in leaves:
            dkv_name = leaves.get("w_dkv") or leaves["kv_a_proj_with_mqa"]
            mla_entry = {
                "parent": parent,
                "w_dkv": dkv_name,
                "w_uk": leaves["w_uk"],
                "w_uv": leaves["w_uv"],
            }
            ln_cand = f"{parent}.kv_a_layernorm"
            if ln_cand in named_mods:
                mla_entry["kv_a_layernorm"] = ln_cand
            mla_groups.append(mla_entry)

        # GateUp fused group
        gu_pair = None
        if "gate_proj" in leaves and "up_proj" in leaves:
            gu_pair = ("gate_proj", "up_proj")
        elif "w1" in leaves and "w3" in leaves:
            gu_pair = ("w1", "w3")
        if gu_pair is not None:
            members = [f"{leaves[gu_pair[0]]}.weight", f"{leaves[gu_pair[1]]}.weight"]
            k_dims = {named_mods[leaves[k]].in_features for k in gu_pair}
            if len(k_dims) == 1:
                gid = next_gid
                next_gid += 1
                fusion_groups[gid] = members
                # Only attach post_attention_layernorm for dense MLPs (not multi-expert blocks)
                if _extract_expert_index(parent) is None:
                    pnorm = _find_preceding_norm(parent, "mlp")
                    if pnorm is not None:
                        norm_claim_count[pnorm] = norm_claim_count.get(pnorm, 0) + 1
                        group_preceding_norm[gid] = pnorm

    # Drop any norm claimed by >1 fusion group so one norm is never folded twice inconsistently
    for gid in list(group_preceding_norm.keys()):
        if norm_claim_count.get(group_preceding_norm[gid], 0) > 1:
            del group_preceding_norm[gid]

    return DetectedHFArchitecture(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_word_embeddings,
        lm_head_name=lm_head_name,
        embed_tokens_name=embed_tokens_name,
        final_norm_name=final_norm_name,
        fusion_groups=fusion_groups,
        group_preceding_norm=group_preceding_norm,
        k_proj_biases=k_proj_biases,
        vo_pairs=vo_pairs,
        mla_groups=mla_groups,
        moe_routers=moe_routers,
        moe_experts_by_block=moe_experts_by_block,
        gdn_protected_modules=gdn_protected_modules,
        engram_ple_modules=engram_ple_modules,
        quantizable_linears=quantizable_linears,
        is_moe=(
            len(moe_routers) > 0
            or len(moe_experts_by_block) > 0
            or any(p.ndim == 3 and ".experts." in n for n, p in model.named_parameters())
        ),
        is_hybrid_gdn=(len(gdn_protected_modules) > 0),
    )


@dataclass
class NativeQuantInfo:
    """Detected native quantization format on an incoming HuggingFace checkpoint."""

    kind: str  # "none" | "native_fp8_block" | "native_fp8" | "native_fp4_qat" | "mixed_prequantized"
    quant_method: Optional[str] = None
    is_native_fp8: bool = False
    is_native_fp4_qat: bool = False
    is_native_qat_checkpoint: bool = False
    is_mixed_prequantized: bool = False
    weight_block_size: Tuple[int, int] = (128, 128)
    native_fp8_weights: Tuple[str, ...] = ()
    native_fp4_weights: Tuple[str, ...] = ()
    source_formats: Tuple[str, ...] = ()
    transcoded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "quant_method": self.quant_method,
            "is_native_fp8": self.is_native_fp8,
            "is_native_fp4_qat": self.is_native_fp4_qat,
            "is_native_qat_checkpoint": self.is_native_qat_checkpoint,
            "is_mixed_prequantized": self.is_mixed_prequantized,
            "weight_block_size": list(self.weight_block_size),
            "native_fp8_weight_count": len(self.native_fp8_weights),
            "native_fp4_weight_count": len(self.native_fp4_weights),
            "source_formats": list(self.source_formats),
            "transcoded": bool(self.transcoded),
        }


def _extract_quant_config_dict(model_or_config: Any) -> Dict[str, Any]:
    if isinstance(model_or_config, (str, Path)):
        p = Path(model_or_config)
        if p.is_dir():
            hf_q_file = p / "hf_quant_config.json"
            if hf_q_file.is_file():
                try:
                    raw_hq = json.loads(hf_q_file.read_text(encoding="utf-8"))
                    if isinstance(raw_hq, Mapping):
                        return dict(raw_hq)
                except Exception:
                    pass
            params_file = p / "params.json"
            if params_file.is_file() and not (p / "config.json").is_file():
                try:
                    raw_p = json.loads(params_file.read_text(encoding="utf-8"))
                    if isinstance(raw_p, Mapping):
                        moe_q = (raw_p.get("moe") or {}).get("experts_fake_quant")
                        if moe_q:
                            return {"quant_method": "mistral_mixed", "experts_fake_quant": moe_q, "quantization": raw_p.get("quantization")}
                except Exception:
                    pass
        cfg_file = p / "config.json" if p.is_dir() else p
        if cfg_file.is_file():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                qc = raw.get("quantization_config")
                return dict(qc) if isinstance(qc, Mapping) else {}
            except Exception:
                return {}
        return {}
    if isinstance(model_or_config, Mapping):
        if "quantization_config" in model_or_config and isinstance(model_or_config["quantization_config"], Mapping):
            return dict(model_or_config["quantization_config"])
        if any(k in model_or_config for k in ("quant_method", "quant_algo", "weight_block_size", "fmt")):
            return dict(model_or_config)
        return {}
    cfg = getattr(model_or_config, "config", model_or_config)
    qc = getattr(cfg, "quantization_config", None)
    if qc is None:
        return {}
    if isinstance(qc, Mapping):
        return dict(qc)
    if hasattr(qc, "to_dict"):
        return dict(qc.to_dict())
    return {k: v for k, v in vars(qc).items() if not k.startswith("_")}


def detect_native_quantization(model_or_config: Any) -> NativeQuantInfo:
    """Detect native Block128 FP8, mixed pre-quantized (Inkling2/Mistral/compressed-tensors), or native FP4-QAT."""
    qcfg = _extract_quant_config_dict(model_or_config)
    qmethod_raw = qcfg.get("quant_method") or qcfg.get("quant_algo") or qcfg.get("format") or ""
    qmethod = str(qmethod_raw).strip().lower() or None

    # Parse weight_block_size if specified in config
    blk_raw = qcfg.get("weight_block_size")
    blk_size: Tuple[int, int] = (128, 128)
    if isinstance(blk_raw, (list, tuple)) and len(blk_raw) == 2:
        blk_size = (int(blk_raw[0]), int(blk_raw[1]))

    fp8_weights: List[str] = []
    fp4_weights: List[str] = []
    inferred_blk: Optional[Tuple[int, int]] = None

    if isinstance(model_or_config, nn.Module):
        all_tensors: Dict[str, torch.Tensor] = {}
        for pname, p in model_or_config.named_parameters():
            all_tensors[pname] = p
        for bname, b in model_or_config.named_buffers():
            if b is not None and bname not in all_tensors:
                all_tensors[bname] = b

        fp8_dtypes = tuple(
            dt
            for dt in (
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "float8_e4m3fnuz", None),
                getattr(torch, "float8_e5m2", None),
            )
            if dt is not None
        )
        for tname, t in all_tensors.items():
            if not tname.endswith(".weight"):
                continue
            prefix = tname[: -len(".weight")]
            has_scale_inv = (
                f"{prefix}.weight_scale_inv" in all_tensors
                or f"{prefix}.scale_inv" in all_tensors
            )
            has_fp4_scale2 = f"{prefix}.weight_scale_2" in all_tensors or f"{prefix}.weight_global_scale" in all_tensors
            if t.dtype in fp8_dtypes:
                fp8_weights.append(tname)
                if has_scale_inv and inferred_blk is None and t.ndim == 2:
                    sc = all_tensors.get(f"{prefix}.weight_scale_inv")
                    if sc is None:
                        sc = all_tensors.get(f"{prefix}.scale_inv")
                    if sc is not None and sc.ndim == 2 and sc.shape[0] > 0 and sc.shape[1] > 0:
                        bn = max(1, int(math.ceil(t.shape[0] / float(sc.shape[0]))))
                        bk = max(1, int(math.ceil(t.shape[1] / float(sc.shape[1]))))
                        inferred_blk = (bn, bk)
            elif has_fp4_scale2 and t.dtype == torch.uint8:
                fp4_weights.append(tname)

    if blk_raw is None and inferred_blk is not None:
        blk_size = inferred_blk

    # Check mixed-precision pre-quantized signals (e.g. Inkling2 hf_quant_config.json or Mistral params.json)
    qcfg_str = json.dumps(qcfg, default=str).lower() if qcfg else ""
    is_mixed = bool(
        qmethod in ("inkling2", "mistral_mixed")
        or ("mxfp8" in qcfg_str and "nvfp4" in qcfg_str)
        or (qcfg.get("experts_fake_quant") == "mxfp4")
    )
    src_fmts: List[str] = []
    if "nvfp4" in qcfg_str:
        src_fmts.append("nvfp4")
    if "mxfp4" in qcfg_str or qcfg.get("experts_fake_quant") == "mxfp4":
        src_fmts.append("mxfp4")
    if "mxfp8" in qcfg_str or qcfg.get("quantization"):
        src_fmts.append("mxfp8")

    # Check for native FP4-QAT signals (ModelOpt NVFP4 / MXFP4 / FP4 QAT)
    fp4_method_tokens = ("nvfp4", "mxfp4", "modelopt_fp4", "fp4_qat", "fp4")
    is_fp4_cfg = bool(
        (qmethod is not None and any(tok in qmethod for tok in fp4_method_tokens))
        or ("nvfp4" in qcfg_str)
        or ("mxfp4" in qcfg_str)
    )
    if is_mixed:
        return NativeQuantInfo(
            kind="mixed_prequantized",
            quant_method=qmethod or "mixed_prequantized",
            is_native_fp8=("mxfp8" in src_fmts or len(fp8_weights) > 0),
            is_native_fp4_qat=False,
            is_native_qat_checkpoint=False,
            is_mixed_prequantized=True,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=tuple(fp4_weights),
            source_formats=tuple(src_fmts),
        )
    if is_fp4_cfg or len(fp4_weights) > 0:
        return NativeQuantInfo(
            kind="native_fp4_qat",
            quant_method=qmethod or "nvfp4",
            is_native_fp8=len(fp8_weights) > 0,
            is_native_fp4_qat=True,
            is_native_qat_checkpoint=True,
            is_mixed_prequantized=False,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=tuple(fp4_weights),
            source_formats=tuple(src_fmts) if src_fmts else ("nvfp4",),
        )

    is_fp8_cfg = bool(
        (qmethod is not None and ("fp8" in qmethod))
        or (qcfg.get("fmt") in ("e4m3", "e4m3fn", "float8_e4m3fn"))
    )
    if is_fp8_cfg or len(fp8_weights) > 0:
        is_block = (blk_raw is not None) or (inferred_blk is not None)
        return NativeQuantInfo(
            kind="native_fp8_block" if is_block else "native_fp8",
            quant_method=qmethod or "fp8",
            is_native_fp8=True,
            is_native_fp4_qat=False,
            is_native_qat_checkpoint=bool(qcfg.get("is_qat", False)),
            is_mixed_prequantized=False,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=(),
            source_formats=("fp8",),
        )

    return NativeQuantInfo(kind="none", quant_method=qmethod)


def _unpack_e2m1_nibbles_lut(w_u8: torch.Tensor) -> torch.Tensor:
    """Vectorized E2M1 nibble unpack `[..., N, K//2] uint8 -> [..., N, K] float32`."""
    if w_u8.dtype == torch.int32:
        w_u8 = w_u8.view(torch.uint8)
    if w_u8.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 or int32 packed E2M1 tensor, got {w_u8.dtype}")
    codes = unpack_nibbles(w_u8).to(torch.long)
    lut = E2M1_ALL_VALUES.to(device=w_u8.device, dtype=torch.float32)
    return lut[codes]


def _decode_source_ue8m0(codes: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 uint8 codes: `2^(s - 127)` for `s > 0`, `2^-127` for `s == 0` (reject 255 NaN)."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"UE8M0 scales must be uint8, got {codes.dtype}")
    if (codes == 255).any():
        raise ValueError("UE8M0 scale contains reserved NaN code 255")
    exp = torch.where(
        codes == 0,
        torch.full(codes.shape, -127.0, device=codes.device, dtype=torch.float32),
        codes.to(torch.float32) - 127.0,
    )
    return torch.exp2(exp)


def dequantize_source_nvfp4_modelopt(
    w_u8: torch.Tensor,
    w_scale_e4m3: torch.Tensor,
    w_amax_f32: Union[torch.Tensor, float] = 1.0,
    outer_denom_f32: Union[torch.Tensor, float, None] = 2688.0,
    dtype: torch.dtype = torch.float32,
    *,
    compressed_tensors: bool = False,
) -> torch.Tensor:
    """Deterministic vectorized ModelOpt / compressed-tensors NVFP4 source dequantizer.

    Uses register-fused Triton on CUDA/XPU (30x+ faster, zero FP32 bloat), with exact
    PyTorch fallback on CPU.
    """
    dev = w_u8.device
    if dev.type in ("cuda", "xpu") and (int(w_u8.shape[-1]) * 2) % 16 == 0 and w_scale_e4m3.dtype in (torch.uint8, getattr(torch, "float8_e4m3fn", torch.uint8)):
        from .quant_triton import quant_triton_available, triton_dequant_nvfp4_modelopt

        if quant_triton_available(dev) and dtype in (torch.bfloat16, torch.float16, torch.float32):
            amax_t = (
                w_amax_f32.detach().to(device=dev, dtype=torch.float32)
                if isinstance(w_amax_f32, torch.Tensor)
                else torch.tensor(float(w_amax_f32), device=dev, dtype=torch.float32)
            )
            if compressed_tensors:
                if (amax_t == 0).any():
                    raise ValueError("compressed-tensors weight_global_scale cannot be zero")
                eff_outer = 1.0 / amax_t
            else:
                denom_val = 1.0 if outer_denom_f32 is None else outer_denom_f32
                denom_t = (
                    denom_val.detach().to(device=dev, dtype=torch.float32)
                    if isinstance(denom_val, torch.Tensor)
                    else torch.tensor(float(denom_val), device=dev, dtype=torch.float32)
                )
                if (denom_t == 0).any():
                    raise ValueError("outer_denom_f32 cannot be zero")
                eff_outer = amax_t / denom_t
            if eff_outer.numel() == 1 or (w_u8.ndim >= 2 and eff_outer.numel() == int(w_u8.shape[0])):
                return triton_dequant_nvfp4_modelopt(w_u8, w_scale_e4m3, eff_outer, dtype=dtype)

    if w_u8.ndim == 3 and w_u8.shape[0] > 32 and w_scale_e4m3.ndim == 3 and w_scale_e4m3.shape[0] == w_u8.shape[0]:
        e_cnt, n_out, k_half = int(w_u8.shape[0]), int(w_u8.shape[1]), int(w_u8.shape[2])
        out = torch.empty((e_cnt, n_out, k_half * 2), device=w_u8.device, dtype=dtype)
        for c0 in range(0, e_cnt, 32):
            c1 = min(e_cnt, c0 + 32)
            am_c = (
                w_amax_f32[c0:c1]
                if isinstance(w_amax_f32, torch.Tensor) and w_amax_f32.ndim >= 1 and w_amax_f32.shape[0] == e_cnt
                else w_amax_f32
            )
            dn_c = (
                outer_denom_f32[c0:c1]
                if isinstance(outer_denom_f32, torch.Tensor) and outer_denom_f32.ndim >= 1 and outer_denom_f32.shape[0] == e_cnt
                else outer_denom_f32
            )
            out[c0:c1].copy_(
                dequantize_source_nvfp4_modelopt(
                    w_u8[c0:c1], w_scale_e4m3[c0:c1], am_c, dn_c, dtype=dtype, compressed_tensors=compressed_tensors
                )
            )
        return out
    vals = _unpack_e2m1_nibbles_lut(w_u8)  # [..., N, K] float32
    dev = vals.device

    if w_scale_e4m3.dtype == torch.uint8:
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None:
            sc_micro = w_scale_e4m3.to(device=dev).view(fp8_dt).to(torch.float32)
        else:
            from .mode_n import decode_ue4m3

            sc_micro = decode_ue4m3(w_scale_e4m3.to(device=dev), validate=False)
    else:
        sc_micro = w_scale_e4m3.detach().to(device=dev, dtype=torch.float32)

    amax_t = (
        w_amax_f32.detach().to(device=dev, dtype=torch.float32)
        if isinstance(w_amax_f32, torch.Tensor)
        else torch.tensor(float(w_amax_f32), device=dev, dtype=torch.float32)
    )
    if compressed_tensors:
        # In compressed-tensors: weight_global_scale = 2688.0 / amax -> eff = 1 / weight_global_scale
        if (amax_t == 0).any():
            raise ValueError("compressed-tensors weight_global_scale cannot be zero")
        eff_outer = 1.0 / amax_t
    else:
        denom_val = 1.0 if outer_denom_f32 is None else outer_denom_f32
        denom_t = (
            denom_val.detach().to(device=dev, dtype=torch.float32)
            if isinstance(denom_val, torch.Tensor)
            else torch.tensor(float(denom_val), device=dev, dtype=torch.float32)
        )
        if (denom_t == 0).any():
            raise ValueError("outer_denom_f32 cannot be zero")
        eff_outer = amax_t / denom_t

    while eff_outer.ndim < sc_micro.ndim:
        if eff_outer.ndim == 1 and eff_outer.shape[0] == sc_micro.shape[0] and sc_micro.ndim >= 2:
            eff_outer = eff_outer.reshape(sc_micro.shape[0], *([1] * (sc_micro.ndim - 1)))
        elif eff_outer.numel() == 1:
            eff_outer = eff_outer.reshape(*([1] * sc_micro.ndim))
        else:
            eff_outer = eff_outer.unsqueeze(-1)

    sc_full = (sc_micro * eff_outer).repeat_interleave(16, dim=-1)
    k = vals.shape[-1]
    if sc_full.shape[-1] > k:
        sc_full = sc_full[..., :k]
    return (vals * sc_full).to(dtype)


def dequantize_source_compressed_tensors_nvfp4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: Union[torch.Tensor, float],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize `compressed-tensors` NVFP4 (`weight_packed`, `weight_scale`, `weight_global_scale`)."""
    return dequantize_source_nvfp4_modelopt(
        weight_packed,
        weight_scale,
        weight_global_scale,
        outer_denom_f32=None,
        dtype=dtype,
        compressed_tensors=True,
    )


def dequantize_source_mxfp4(
    w_u8: torch.Tensor,
    w_scale_ue8m0: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic vectorized MXFP4 source dequantizer (`UE8M0` per-32 scales, Triton-fused on GPU)."""
    dev = w_u8.device
    if dev.type in ("cuda", "xpu") and (int(w_u8.shape[-1]) * 2) % 32 == 0 and dtype in (torch.bfloat16, torch.float16, torch.float32):
        from .quant_triton import quant_triton_available, triton_dequant_mxfp4

        if quant_triton_available(dev):
            sc_d = w_scale_ue8m0.detach().to(device=dev)
            if sc_d.dtype != torch.uint8:
                raise TypeError(f"UE8M0 scales must be uint8, got {sc_d.dtype}")
            if int(sc_d.amax().item()) == 255:
                raise ValueError("UE8M0 scale contains reserved NaN code 255")
            return triton_dequant_mxfp4(w_u8, sc_d, dtype=dtype)
    vals = _unpack_e2m1_nibbles_lut(w_u8)
    sc = _decode_source_ue8m0(w_scale_ue8m0.detach().to(device=vals.device))
    sc_full = sc.repeat_interleave(32, dim=-1)
    k = vals.shape[-1]
    if sc_full.shape[-1] > k:
        sc_full = sc_full[..., :k]
    return (vals * sc_full).to(dtype)


def dequantize_source_mxfp8(
    w_e4m3: torch.Tensor,
    w_scale_ue8m0_or_f32: Optional[torch.Tensor],
    block_shape: Tuple[int, int] = (32, 32),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic vectorized MXFP8 source dequantizer (1D-per-32 UE8M0 or 2D blockwise qscale_weight)."""
    if w_e4m3.ndim == 3 and w_e4m3.shape[0] > 32 and w_scale_ue8m0_or_f32 is not None and w_scale_ue8m0_or_f32.ndim == 3 and w_scale_ue8m0_or_f32.shape[0] == w_e4m3.shape[0]:
        e_cnt, n_out, k_in = int(w_e4m3.shape[0]), int(w_e4m3.shape[1]), int(w_e4m3.shape[2])
        out = torch.empty((e_cnt, n_out, k_in), device=w_e4m3.device, dtype=dtype)
        for c0 in range(0, e_cnt, 32):
            c1 = min(e_cnt, c0 + 32)
            out[c0:c1].copy_(
                dequantize_source_mxfp8(w_e4m3[c0:c1], w_scale_ue8m0_or_f32[c0:c1], block_shape=block_shape, dtype=dtype)
            )
        return out
    if w_e4m3.dtype == torch.uint8:
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is None:
            raise RuntimeError("PyTorch float8_e4m3fn dtype required for uint8 FP8 decoding")
        wf = w_e4m3.detach().view(fp8_dt).to(torch.float32)
    else:
        wf = w_e4m3.detach().to(torch.float32)

    if w_scale_ue8m0_or_f32 is None:
        return wf.to(dtype)

    sc_raw = w_scale_ue8m0_or_f32.detach().to(device=wf.device)
    if sc_raw.dtype == torch.uint8:
        sc = _decode_source_ue8m0(sc_raw)
    else:
        sc = sc_raw.to(torch.float32)

    if sc.ndim == 0 or sc.numel() == 1:
        return (wf * sc.reshape(*([1] * wf.ndim))).to(dtype)

    if wf.ndim < 2:
        raise ValueError(f"Expected >= 2D MXFP8 weight, got {tuple(wf.shape)}")
    n, k = int(wf.shape[-2]), int(wf.shape[-1])
    while sc.ndim < wf.ndim:
        sc = sc.unsqueeze(-2)
    sn, sk = int(sc.shape[-2]), int(sc.shape[-1])

    if sn == n and sk == k:
        return (wf * sc).to(dtype)

    b0 = 1 if sn == n else max(1, (n + sn - 1) // sn)
    b1 = 1 if sk == k else max(1, (k + sk - 1) // sk)
    if sn != n and block_shape[0] > 0 and (sn * int(block_shape[0]) >= n) and ((sn - 1) * int(block_shape[0]) < n):
        b0 = int(block_shape[0])
    if sk != k and block_shape[1] > 0 and (sk * int(block_shape[1]) >= k) and ((sk - 1) * int(block_shape[1]) < k):
        b1 = int(block_shape[1])

    sc_full = sc.repeat_interleave(b0, dim=-2).repeat_interleave(b1, dim=-1)[..., :n, :k]
    return (wf * sc_full).to(dtype)


def dequantize_native_fp8_block(
    w_fp8: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    block_size: Tuple[int, int] = (128, 128),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact on-the-fly blockwise (e.g. 128x128 or arbitrary block_size) FP8 E4M3FN dequantization."""
    wf = w_fp8.detach().to(torch.float32)
    if weight_scale_inv is None:
        return wf.to(dtype)
    sc = weight_scale_inv.detach().to(device=wf.device, dtype=torch.float32)
    if sc.ndim == 0 or sc.numel() == 1:
        return (wf * sc.reshape(1)).to(dtype)
    if wf.ndim != 2:
        raise ValueError(f"Blockwise FP8 dequant expects 2D weight, got {tuple(wf.shape)}")

    n, k = wf.shape
    if sc.ndim == 1:
        if sc.shape[0] == n:
            return (wf * sc.unsqueeze(1)).to(dtype)
        raise ValueError(f"1D weight_scale_inv length {sc.shape[0]} != weight rows {n}")
    if sc.ndim != 2:
        raise ValueError(f"weight_scale_inv must be 0D/1D/2D, got {tuple(sc.shape)}")

    if sc.shape == (n, 1):
        return (wf * sc).to(dtype)
    if sc.shape == (1, k):
        return (wf * sc).to(dtype)

    bn, bk = int(block_size[0]), int(block_size[1])
    if bn <= 0 or bk <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    exp_n = (n + bn - 1) // bn
    exp_k = (k + bk - 1) // bk
    if sc.shape != (exp_n, exp_k):
        # Infer block sizes directly from tensor shapes if config block_size differed for this layer
        bn = max(1, (n + sc.shape[0] - 1) // sc.shape[0])
        bk = max(1, (k + sc.shape[1] - 1) // sc.shape[1])
    sc_full = sc.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)[:n, :k]
    return (wf * sc_full).to(dtype)


@dataclass
class HFQuantizeReport:
    """Summary returned by `quantize_hf_model` with exact counted-byte accounting."""

    out_dir: Path
    frk1_path: Path
    manifest_path: Path
    mode: FrankMode
    calib_mode: str
    wall_time_sec: float
    byte_report: ByteAccountingReport
    bf16_baseline_bytes: int
    compression_ratio: float
    vram_savings_bytes: int
    absorbed_manifold_rv: Dict[str, Any]
    k_proj_bias_layers: Tuple[str, ...]
    unispec_hot_vocab_count: int
    feed_reports_count: int
    polish_result: Optional[ForwardKLPolishResult]
    manifest: Dict[str, Any]
    skipped: bool = False
    skip_reason: Optional[str] = None
    native_quantization: Dict[str, Any] = field(default_factory=dict)

    def format_summary(self) -> str:
        if self.skipped:
            return f"Frank SKIPPED ({self.skip_reason}) -> {self.out_dir}"
        br = self.byte_report
        frk_mb = br.total_counted_bytes / (1024.0 * 1024.0)
        bf16_mb = self.bf16_baseline_bytes / (1024.0 * 1024.0)
        saved_mb = self.vram_savings_bytes / (1024.0 * 1024.0)
        lines = [
            f"Frank ({self.mode.name}, calib={self.calib_mode}) -> {self.out_dir}",
            f"  Counted bytes: {br.total_counted_bytes:,} B ({frk_mb:.2f} MiB) vs BF16 {self.bf16_baseline_bytes:,} B ({bf16_mb:.2f} MiB)",
            f"  Savings: {saved_mb:.2f} MiB ({self.compression_ratio:.2f}x) | effective_bpw={br.effective_bpw:.3f} | payload+scales={br.payload_plus_scales_bpw:.3f} bpw",
            f"  Logical params: {br.logical_params:,} | wall_time={self.wall_time_sec:.2f}s",
            f"  ManifoldKV R_v absorbed: {bool(self.absorbed_manifold_rv.get('enabled', False))} | k_proj.bias extracted: {len(self.k_proj_bias_layers)} layers | UniSpec Tier-0 pinned: {self.unispec_hot_vocab_count}",
        ]
        if self.polish_result is not None:
            pr = self.polish_result
            lines.append(
                f"  +0 B Forward-KL polish: KL {pr.initial_kl:.4f} -> {pr.final_kl:.4f} | "
                f"h_cos {pr.initial_h_cosine:.4f} -> {pr.final_h_cosine:.4f} | extra_bytes={pr.extra_bytes_added}"
            )
        return "\n".join(lines)


def _is_accel(dev: torch.device) -> bool:
    return dev.type in ("cuda", "xpu")


def _to_dev_pinned(t: torch.Tensor, dev: torch.device, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Fast pinned-memory H2D transfer for >=1 MiB CPU tensors (up to 18x faster on Intel XPU)."""
    if t.device == dev:
        return t if (dtype is None or t.dtype == dtype) else t.to(dtype=dtype)
    if t.device.type == "cpu" and _is_accel(dev) and (t.numel() * t.element_size() >= 1_048_576):
        tc = t.contiguous()
        try:
            res = tc.pin_memory().to(device=dev, non_blocking=True)
            return res if (dtype is None or res.dtype == dtype) else res.to(dtype=dtype)
        except Exception:
            pass
    return t.to(device=dev, dtype=dtype) if dtype is not None else t.to(device=dev)


def _empty_accel_cache(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "empty_cache"):
        torch.xpu.empty_cache()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(device)


def _fast_nvfp4_rtn_mse(w: torch.Tensor, dev: Optional[torch.device] = None) -> float:
    """Fast NVFP4 RTN quantization MSE for sensitivity ranking (1-pass Triton on CUDA/XPU)."""
    eff_dev = w.device if dev is None else dev
    w2d = w.detach()
    if w2d.ndim != 2 or (w2d.shape[1] % 32 != 0):
        return float(w2d.to(torch.float32).pow(2).mean().item())
    if _is_accel(eff_dev):
        from .quant_triton import quant_triton_available, triton_nvfp4_rtn_mse

        if quant_triton_available(eff_dev):
            w_d = w2d.to(device=eff_dev)
            max_abs = float(w_d.abs().amax().item())
            if max_abs == 0.0:
                return 0.0
            sg = max_abs / (6.0 * 448.0)
            mse = triton_nvfp4_rtn_mse(w_d, sg)
            del w_d
            return mse
    wf = w2d.to(device=eff_dev, dtype=torch.float32)
    return float((wf - quantize_nvfp4_rtn(wf).dequantize(dtype=torch.float32)).pow(2).mean().item())


class _AsyncPrefetchIterator:
    """Single-slot double-buffered background prefetcher overlapping disk I/O with GPU quantize.

    Strictly bounds in-flight memory to `maxsize=1` prefetched item (O(1 layer) RAM).
    """

    def __init__(self, items: Sequence[Any], loader_fn: Callable[[Any], Any], *, enabled: bool = True) -> None:
        self._items = list(items)
        self._loader_fn = loader_fn
        self._enabled = bool(enabled) and len(self._items) > 1
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sentinel = object()

    def _run(self) -> None:
        try:
            for item in self._items:
                if self._stop.is_set():
                    break
                val = self._loader_fn(item)
                while not self._stop.is_set():
                    try:
                        self._q.put((item, val, None), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put((None, None, exc), timeout=0.05)
                    break
                except queue.Full:
                    continue
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(self._sentinel, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        if not self._enabled:
            for item in self._items:
                yield item, self._loader_fn(item)
            return
        self._thread = threading.Thread(target=self._run, name="frk1-shard-prefetch", daemon=True)
        self._thread.start()
        try:
            while True:
                pkt = self._q.get()
                if pkt is self._sentinel:
                    break
                item, val, exc = pkt
                if exc is not None:
                    raise exc
                yield item, val
        finally:
            self._stop.set()
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=5.0)


def _compute_calib_cache_dir(
    calib_cache: Union[str, Path],
    reader: "SafetensorsShardReader",
    *,
    calib_mode: str,
    calib_data: Optional[Union[str, Path]],
    calib_max_samples: int,
    calib_seq_len: int,
) -> Path:
    h = hashlib.sha256()
    for sp in reader.shards:
        st = sp.stat()
        h.update(f"{sp.name}:{st.st_size}:{int(st.st_mtime)}|".encode("utf-8"))
    h.update(f"mode={calib_mode}|samples={calib_max_samples}|seq={calib_seq_len}|".encode("utf-8"))
    if calib_data is not None:
        cp = Path(calib_data)
        if cp.is_file():
            cst = cp.stat()
            h.update(f"cdata={cp.name}:{cst.st_size}:{int(cst.st_mtime)}".encode("utf-8"))
        else:
            h.update(f"cdata={calib_data}".encode("utf-8"))
    return Path(calib_cache) / h.hexdigest()[:20]


def _prepare_calib_batches(
    tokenizer: Any,
    vocab_size: int,
    calib_texts: Optional[Sequence[str]],
    calib_input_ids: Optional[torch.Tensor],
    max_samples: int,
    seq_len: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Prepare `[1, S]` calibration token ID batches."""
    batches: List[torch.Tensor] = []
    if calib_input_ids is not None:
        ids = calib_input_ids.detach().to(device=device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        for i in range(min(ids.shape[0], max_samples)):
            batches.append(ids[i : i + 1, :seq_len])
        return batches

    texts = list(calib_texts) if calib_texts else list(DEFAULT_CALIB_TEXTS)
    if tokenizer is not None:
        for txt in texts[:max_samples]:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=seq_len)
            ids = enc["input_ids"].to(device=device, dtype=torch.long)
            if ids.shape[1] >= 4:
                batches.append(ids)
    if not batches:
        # Deterministic synthetic token fallback when no tokenizer is attached
        gen = torch.Generator(device="cpu").manual_seed(2026)
        n_b = max(2, min(4, max_samples))
        s = max(16, min(64, seq_len))
        for _ in range(n_b):
            batches.append(torch.randint(0, max(2, vocab_size), (1, s), generator=gen).to(device))
    return batches


def _collect_calibration_stats(
    model: nn.Module,
    target_linear_names: Sequence[str],
    lm_head_name: Optional[str],
    calib_batches: Sequence[torch.Tensor],
    device: torch.device,
    max_tokens_per_layer: int = 256,
) -> Tuple[
    Dict[str, torch.Tensor],
    Dict[str, torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Run calibration forward + next-token NLL backward to capture X_ref, row_fisher, and h_bf16."""
    named_mods = dict(model.named_modules())
    x_bufs: Dict[str, List[torch.Tensor]] = {n: [] for n in target_linear_names}
    fisher_accum: Dict[str, torch.Tensor] = {}
    fisher_counts: Dict[str, int] = {}
    h_bf16_chunks: List[torch.Tensor] = []
    lm_fisher_accum: Optional[torch.Tensor] = None
    lm_fisher_count = 0

    handles = []

    def _make_fwd_hook(mod_name: str):
        def _hook(_mod, inp, _out):
            if not inp:
                return
            x = inp[0]
            if isinstance(x, torch.Tensor) and x.ndim >= 2:
                flat = x.detach().reshape(-1, x.shape[-1]).to("cpu", dtype=torch.float32)
                x_bufs[mod_name].append(flat)
        return _hook

    def _make_bwd_hook(mod_name: str):
        def _hook(_mod, _grad_in, grad_out):
            if not grad_out or grad_out[0] is None:
                return
            g = grad_out[0].detach()
            if g.ndim >= 2:
                g2 = g.reshape(-1, g.shape[-1]).to("cpu", dtype=torch.float32)
                sq = g2.pow(2).sum(dim=0)
                if mod_name not in fisher_accum:
                    fisher_accum[mod_name] = sq
                    fisher_counts[mod_name] = int(g2.shape[0])
                else:
                    fisher_accum[mod_name] += sq
                    fisher_counts[mod_name] += int(g2.shape[0])
        return _hook

    for lname in target_linear_names:
        mod = named_mods[lname]
        handles.append(mod.register_forward_hook(_make_fwd_hook(lname)))
        handles.append(mod.register_full_backward_hook(_make_bwd_hook(lname)))

    if lm_head_name and lm_head_name in named_mods:
        lm_mod = named_mods[lm_head_name]

        def _lm_fwd(_mod, inp, _out):
            if inp and isinstance(inp[0], torch.Tensor):
                h_bf16_chunks.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to("cpu", dtype=torch.float32))

        def _lm_bwd(_mod, _gin, gout):
            nonlocal lm_fisher_accum, lm_fisher_count
            if gout and gout[0] is not None:
                g2 = gout[0].detach().reshape(-1, gout[0].shape[-1]).to("cpu", dtype=torch.float32)
                sq = g2.pow(2).sum(dim=0)
                if lm_fisher_accum is None:
                    lm_fisher_accum = sq
                else:
                    lm_fisher_accum += sq
                lm_fisher_count += int(g2.shape[0])

        handles.append(lm_mod.register_forward_hook(_lm_fwd))
        handles.append(lm_mod.register_full_backward_hook(_lm_bwd))

    prev_training = model.training
    model.eval()
    try:
        for ids in calib_batches:
            ids = ids.to(device)
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                if logits.shape[1] >= 2:
                    shift_logits = logits[:, :-1, :].contiguous().to(torch.float32)
                    shift_labels = ids[:, 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.shape[-1]),
                        shift_labels.view(-1),
                    )
                    if loss.requires_grad:
                        loss.backward()
            model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()
        model.train(prev_training)

    x_ref_map: Dict[str, torch.Tensor] = {}
    for lname, chunks in x_bufs.items():
        if chunks:
            cat = torch.cat(chunks, dim=0)
            if cat.shape[0] > max_tokens_per_layer:
                cat = cat[:max_tokens_per_layer]
            x_ref_map[lname] = cat

    row_fisher_map: Dict[str, torch.Tensor] = {}
    for lname, sq in fisher_accum.items():
        cnt = max(1, fisher_counts.get(lname, 1))
        row_fisher_map[lname] = (sq / float(cnt)).clamp(min=1e-12)

    h_bf16 = torch.cat(h_bf16_chunks, dim=0)[:max_tokens_per_layer] if h_bf16_chunks else None
    lm_row_fisher = (
        (lm_fisher_accum / float(max(1, lm_fisher_count))).clamp(min=1e-12)
        if lm_fisher_accum is not None
        else None
    )
    return x_ref_map, row_fisher_map, h_bf16, lm_row_fisher


def _extract_tool_and_eos_ids(config: Any, tokenizer: Any, vocab_size: int) -> Tuple[List[int], List[int]]:
    eos_ids: List[int] = []
    raw_eos = getattr(config, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in raw_eos)
    if not eos_ids and tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    eos_ids = [i for i in sorted(set(eos_ids)) if 0 <= i < vocab_size]
    if not eos_ids:
        eos_ids = [min(1, vocab_size - 1)]

    tool_ids: List[int] = []
    if tokenizer is not None:
        for tok_str in ("{", "}", '":', '"', "true", "false", "tool", "arguments"):
            try:
                enc = tokenizer.encode(tok_str, add_special_tokens=False)
                for tid in enc:
                    if 0 <= int(tid) < vocab_size:
                        tool_ids.append(int(tid))
            except Exception:
                pass
    tool_ids = sorted(set(tool_ids))
    return eos_ids, tool_ids


def _resolve_mode_arg(mode: Union[FrankMode, str]) -> FrankMode:
    if isinstance(mode, FrankMode):
        return mode
    s = str(mode).strip().lower()
    mapping = {
        "nvfp4": FrankMode.MODE_N_NVFP4,
        "mode_n_nvfp4": FrankMode.MODE_N_NVFP4,
        "int4": FrankMode.MODE_N_INT4_G128,
        "int4_uint4b8": FrankMode.MODE_N_INT4_G128,
        "mode_n_int4_g128": FrankMode.MODE_N_INT4_G128,
        "mxfp4": FrankMode.MODE_M_MXFP4_H32,
        "mode_m_mxfp4_h32": FrankMode.MODE_M_MXFP4_H32,
        "mxfp6": FrankMode.MODE_M_MXFP6_H32,
        "mode_m_mxfp6_h32": FrankMode.MODE_M_MXFP6_H32,
        "fp8": FrankMode.FP8_BLK128,
        "fp8_blk128": FrankMode.FP8_BLK128,
    }
    if s not in mapping:
        raise ValueError(f"Unknown Frank mode {mode!r}; expected one of {sorted(mapping)}")
    return mapping[s]


def quantize_hf_model(
    model_or_path: Union[str, Path, nn.Module],
    out_dir: Union[str, Path],
    *,
    preset: Optional[str] = None,
    mode: Optional[Union[FrankMode, str]] = None,
    calib_mode: Optional[str] = None,
    attn_precision: Optional[str] = None,
    act_quant: str = "bf16",
    native_qat: bool = False,
    force_requant: bool = False,
    absorb_manifold_kv: bool = False,
    rv_seed: int = 42,
    unispec_hot_vocab: Optional[Union[str, Path, Sequence[int], torch.Tensor]] = None,
    allow_cold_mode_c: Optional[bool] = None,
    cold_mode_c_n16: Optional[int] = None,
    hot_expert_fraction: float = 0.5,
    max_batch_m: int = 16,
    rot_seed: int = 1337,
    calib_data: Optional[Union[str, Path]] = None,
    calib_texts: Optional[Sequence[str]] = None,
    calib_input_ids: Optional[torch.Tensor] = None,
    calib_max_samples: int = 8,
    calib_seq_len: int = 128,
    polish_steps: int = 40,
    device: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    tokenizer: Any = None,
    use_zipf_mckp: bool = True,
    compensator_rank: Optional[int] = None,
    target_vram_gb: Optional[float] = None,
    target_ctx: Optional[int] = None,
    offload_vision: Optional[bool] = None,
    fisher_fp8_frac: Optional[float] = None,
    calib_cache: Optional[Union[str, Path]] = None,
    transcode: Optional[bool] = None,
    skip_native_fp4: bool = False,
    mixed_rate_bpw: Optional[float] = None,
    streaming: Optional[bool] = None,
    max_ram_gib: Optional[float] = None,
    verbose: bool = True,
) -> HFQuantizeReport:
    """Quantize any HuggingFace CausalLM (path or nn.Module) into a FRK1 serving directory."""
    t_start = time.perf_counter()

    # Optional VRAM-tier recipe auto-solver (`--target-vram <GB> [--target-ctx <int>]`)
    vram_recipe_dict: Optional[Dict[str, Any]] = None
    if target_vram_gb is not None:
        from .vram_ladder import load_model_profile, plan_vram_tier, profile_from_hf_config

        if isinstance(model_or_path, (str, Path)):
            _prof = load_model_profile(model_or_path)
        else:
            _cfg_obj = getattr(model_or_path, "config", None)
            _cfg_dict = _cfg_obj.to_dict() if (_cfg_obj is not None and hasattr(_cfg_obj, "to_dict")) else {}
            _prof = profile_from_hf_config(_cfg_dict, name=model_or_path.__class__.__name__)
        _vrec = plan_vram_tier(
            _prof,
            vram_gb=float(target_vram_gb),
            target_ctx=target_ctx,
            offload_vision=offload_vision,
        )
        vram_recipe_dict = _vrec.to_dict()
        if preset is None:
            preset = _vrec.preset
        if mode is None:
            mode = _vrec.base_mode
        if attn_precision is None:
            attn_precision = _vrec.attn_precision
        if allow_cold_mode_c is None:
            allow_cold_mode_c = _vrec.allow_cold_mode_c
        if cold_mode_c_n16 is None and _vrec.allow_cold_mode_c:
            cold_mode_c_n16 = _vrec.cold_mode_c_n16
        if compensator_rank is None:
            compensator_rank = _vrec.compensator_rank
        if offload_vision is None:
            offload_vision = _vrec.offload_vision
        if fisher_fp8_frac is None and _vrec.marlin_pure and _vrec.fisher_fp8_frac > 0:
            fisher_fp8_frac = _vrec.fisher_fp8_frac

    # Route to O(1 layer) safetensors shard streaming when explicitly requested or when the
    # checkpoint disk footprint exceeds available RAM/VRAM budget.
    if isinstance(model_or_path, (str, Path)):
        _prelim_calib = calib_mode
        if _prelim_calib is None:
            if calib_data is not None:
                _prelim_calib = "full"
            elif preset is not None and str(preset).strip().lower() in QUANTIZE_PRESETS:
                _prelim_calib = str(QUANTIZE_PRESETS[str(preset).strip().lower()]["default_calib_mode"])
            else:
                _prelim_calib = "online"
        _prelim_dev = _resolve_device(device)
        use_stream = (
            True
            if streaming is True
            else (
                False
                if streaming is False
                else _should_auto_stream(
                    model_or_path,
                    calib_mode_norm=str(_prelim_calib).strip().lower(),
                    device=_prelim_dev,
                    max_ram_gib=max_ram_gib,
                )
            )
        )
        if use_stream:
            return quantize_hf_model_streaming(
                model_or_path,
                out_dir,
                preset=preset,
                mode=mode,
                calib_mode=calib_mode,
                attn_precision=attn_precision,
                act_quant=act_quant,
                native_qat=native_qat,
                force_requant=force_requant,
                absorb_manifold_kv=absorb_manifold_kv,
                rv_seed=rv_seed,
                unispec_hot_vocab=unispec_hot_vocab,
                allow_cold_mode_c=allow_cold_mode_c,
                cold_mode_c_n16=cold_mode_c_n16,
                hot_expert_fraction=hot_expert_fraction,
                max_batch_m=max_batch_m,
                rot_seed=rot_seed,
                calib_data=calib_data,
                calib_texts=calib_texts,
                calib_input_ids=calib_input_ids,
                calib_max_samples=calib_max_samples,
                calib_seq_len=calib_seq_len,
                polish_steps=polish_steps,
                device=device,
                dtype=dtype,
                tokenizer=tokenizer,
                use_zipf_mckp=use_zipf_mckp,
                compensator_rank=compensator_rank,
                target_vram_gb=target_vram_gb,
                target_ctx=target_ctx,
                offload_vision=offload_vision,
                fisher_fp8_frac=fisher_fp8_frac,
                calib_cache=calib_cache,
                transcode=transcode,
                skip_native_fp4=skip_native_fp4,
                mixed_rate_bpw=mixed_rate_bpw,
                _resolved_vram_recipe=vram_recipe_dict,
                max_ram_gib=max_ram_gib,
                verbose=verbose,
            )

    # Load domain-specific calibration traces from `--calib-data` when provided
    eff_calib_texts: Optional[Sequence[str]] = calib_texts
    if calib_data is not None:
        loaded_traces = load_calib_texts_from_file(calib_data, max_samples=max(1, int(calib_max_samples)))
        eff_calib_texts = loaded_traces
        if calib_mode is None:
            calib_mode = "full"

    # Resolve quality/compression preset defaults cleanly while honoring explicit overrides
    preset_name: Optional[str] = None
    cold_moe_mode = "mode_c"
    protect_edge_mlp_mxfp6 = False
    elevate_down_proj_fisher = False
    lm_head_policy = "zipf_3tier"
    compact_nvfp4_k = 0
    eff_dense_mc_n16 = 48

    if preset is not None:
        preset_name = str(preset).strip().lower()
        if preset_name not in QUANTIZE_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}; expected one of {sorted(QUANTIZE_PRESETS)}"
            )
        pspec = QUANTIZE_PRESETS[preset_name]
        eff_mode_arg: Union[FrankMode, str] = pspec["base_mode"] if mode is None else mode
        eff_calib_arg = str(pspec["default_calib_mode"]) if calib_mode is None else calib_mode
        eff_attn_arg = str(pspec["attn_precision"]) if attn_precision is None else attn_precision
        cold_moe_mode = str(pspec["cold_moe_mode"])
        protect_edge_mlp_mxfp6 = bool(pspec["protect_edge_mlp_mxfp6"])
        elevate_down_proj_fisher = bool(pspec["elevate_down_proj_fisher"])
        lm_head_policy = str(pspec["lm_head_policy"])
        compact_nvfp4_k = int(pspec.get("compact_nvfp4_layers", 0))
        eff_allow_cold_mc = bool(pspec["allow_cold_mode_c"]) if allow_cold_mode_c is None else bool(allow_cold_mode_c)
        eff_mc_n16 = int(pspec.get("cold_mode_c_n16", 48)) if cold_mode_c_n16 is None else int(cold_mode_c_n16)
        eff_dense_mc_n16 = int(pspec.get("dense_mode_c_n16", 48)) if cold_mode_c_n16 is None else int(cold_mode_c_n16)
    else:
        eff_mode_arg = FrankMode.MODE_N_NVFP4 if mode is None else mode
        eff_calib_arg = "online" if calib_mode is None else calib_mode
        eff_attn_arg = "elevated" if attn_precision is None else attn_precision
        eff_allow_cold_mc = False if allow_cold_mode_c is None else bool(allow_cold_mode_c)
        eff_mc_n16 = 48 if cold_mode_c_n16 is None else int(cold_mode_c_n16)
        eff_dense_mc_n16 = 48 if cold_mode_c_n16 is None else int(cold_mode_c_n16)

    q_mode = _resolve_mode_arg(eff_mode_arg)
    is_q2_preset = preset_name in ("q2", "ultra-compact", "q2-xs")
    is_compact_or_q2 = (preset_name == "compact") or is_q2_preset
    quantize_embed_tokens_opt = bool(QUANTIZE_PRESETS[preset_name].get("quantize_embed_tokens", False)) if preset_name else False
    quantize_vision_linears_opt = bool(QUANTIZE_PRESETS[preset_name].get("quantize_vision_linears", False)) if preset_name else False
    calib_mode_norm = str(eff_calib_arg).strip().lower()
    if calib_mode_norm not in ("online", "full"):
        raise ValueError(f"calib_mode must be 'online' or 'full', got {eff_calib_arg!r}")
    attn_prec_norm = str(eff_attn_arg).strip().lower()
    if attn_prec_norm not in ("elevated", "mxfp6", "fp8", "bf16", "nvfp4", "mode_c", "same"):
        raise ValueError(
            f"attn_precision must be 'elevated', 'mxfp6', 'fp8', 'bf16', 'nvfp4', 'mode_c', or 'same', got {eff_attn_arg!r}"
        )
    act_quant_norm = str(act_quant).strip().lower()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)

    # Pre-check config-level native quantization before loading weights from disk
    pre_native_q = detect_native_quantization(model_or_path) if isinstance(model_or_path, (str, Path)) else None

    # Load model & tokenizer if given a path / repo ID
    loaded_from_path = False
    model_source_str = ""
    if isinstance(model_or_path, (str, Path)):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_source_str = str(model_or_path)
        _allow_transcode_pre = (
            pre_native_q is not None
            and act_quant_norm == "bf16"
            and (
                (pre_native_q.is_mixed_prequantized and (transcode is not False) and not skip_native_fp4)
                or (pre_native_q.is_native_fp4_qat and (transcode is True) and not skip_native_fp4)
            )
        )
        _should_skip_pre = (
            pre_native_q is not None
            and not force_requant
            and not _allow_transcode_pre
            and (pre_native_q.is_native_fp4_qat or (pre_native_q.is_mixed_prequantized and skip_native_fp4))
        )
        if _should_skip_pre:
            skip_msg = (
                f"Checkpoint {model_source_str!r} is already native FP4-QAT ({pre_native_q.quant_method}); "
                "skipping re-quantization to avoid double-quantization loss (pass --force-requant to override)."
            )
            warnings.warn(skip_msg, UserWarning, stacklevel=2)
            manifest = {
                "format": "FRK1",
                "skipped": True,
                "skip_reason": skip_msg,
                "native_qat": True,
                "is_native_qat_checkpoint": True,
                "native_quantization": pre_native_q.to_dict(),
                "model_source": model_source_str,
            }
            manifest_path = out_path / "frank_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            empty_br = ByteAccountingReport(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, ())
            rep_skip = HFQuantizeReport(
                out_dir=out_path,
                frk1_path=out_path / "model.frk1",
                manifest_path=manifest_path,
                mode=q_mode,
                calib_mode=calib_mode_norm,
                wall_time_sec=time.perf_counter() - t_start,
                byte_report=empty_br,
                bf16_baseline_bytes=0,
                compression_ratio=1.0,
                vram_savings_bytes=0,
                absorbed_manifold_rv={"enabled": False},
                k_proj_bias_layers=(),
                unispec_hot_vocab_count=0,
                feed_reports_count=0,
                polish_result=None,
                manifest=manifest,
                skipped=True,
                skip_reason=skip_msg,
                native_quantization=pre_native_q.to_dict(),
            )
            if verbose:
                print(rep_skip.format_summary())
            return rep_skip
        model = AutoModelForCausalLM.from_pretrained(
            model_source_str,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        loaded_from_path = True
        if tokenizer is None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_source_str)
            except Exception:
                tokenizer = None
    else:
        model = model_or_path
        model_source_str = model.__class__.__name__

    native_q = detect_native_quantization(model)
    if pre_native_q is not None and pre_native_q.kind != "none" and native_q.kind == "none":
        native_q = pre_native_q

    transcode_active = (
        act_quant_norm == "bf16"
        and (
            (native_q.is_mixed_prequantized and (transcode is not False) and not skip_native_fp4)
            or (native_q.is_native_fp4_qat and (transcode is True) and not skip_native_fp4)
            or (bool(force_requant) and (native_q.is_mixed_prequantized or native_q.is_native_fp4_qat))
        )
    )
    if transcode_active and not native_q.transcoded:
        native_q = NativeQuantInfo(
            kind=native_q.kind,
            quant_method=native_q.quant_method,
            is_native_fp8=native_q.is_native_fp8,
            is_native_fp4_qat=native_q.is_native_fp4_qat,
            is_native_qat_checkpoint=native_q.is_native_qat_checkpoint,
            is_mixed_prequantized=native_q.is_mixed_prequantized,
            transcoded=True,
            weight_block_size=native_q.weight_block_size,
            native_fp8_weights=native_q.native_fp8_weights,
            native_fp4_weights=native_q.native_fp4_weights,
            source_formats=native_q.source_formats,
        )

    # Auto-enable native QAT metadata when a native FP4-QAT checkpoint is detected
    eff_native_qat = bool(native_qat) or bool(native_q.is_native_qat_checkpoint)

    # Auto-warning / skip guard when already native FP4-QAT unless --force-requant or --transcode is set
    if not force_requant and not transcode_active and (
        native_q.is_native_fp4_qat or (native_q.is_mixed_prequantized and skip_native_fp4)
    ):
        skip_msg = (
            f"Checkpoint {model_source_str!r} is already native FP4-QAT ({native_q.quant_method}); "
            "skipping re-quantization to avoid double-quantization loss (pass --force-requant to override)."
        )
        warnings.warn(skip_msg, UserWarning, stacklevel=2)
        manifest = {
            "format": "FRK1",
            "skipped": True,
            "skip_reason": skip_msg,
            "native_qat": True,
            "is_native_qat_checkpoint": True,
            "native_quantization": native_q.to_dict(),
            "model_source": model_source_str,
        }
        manifest_path = out_path / "frank_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        empty_br = ByteAccountingReport(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, ())
        rep_skip = HFQuantizeReport(
            out_dir=out_path,
            frk1_path=out_path / "model.frk1",
            manifest_path=manifest_path,
            mode=q_mode,
            calib_mode=calib_mode_norm,
            wall_time_sec=time.perf_counter() - t_start,
            byte_report=empty_br,
            bf16_baseline_bytes=0,
            compression_ratio=1.0,
            vram_savings_bytes=0,
            absorbed_manifold_rv={"enabled": False},
            k_proj_bias_layers=(),
            unispec_hot_vocab_count=0,
            feed_reports_count=0,
            polish_result=None,
            manifest=manifest,
            skipped=True,
            skip_reason=skip_msg,
            native_quantization=native_q.to_dict(),
        )
        if verbose:
            print(rep_skip.format_summary())
        return rep_skip

    # Warn when zero-calibration online mode is used (no imatrix / Path B calibration traces)
    if calib_mode_norm == "online":
        warnings.warn(
            "Frank running in zero-calibration '--calib-mode online' (no imatrix/calibration traces). "
            "For long-horizon agentic/reasoning models, prefer '--calib-mode full --calib-data <traces.jsonl>' "
            "(Path B Schur Replay + FEED + Fisher + +0 B KL polish) to prevent premature surrender & multi-turn drift.",
            UserWarning,
            stacklevel=2,
        )

    # Validate activation quant upfront (blocks PTQ W4A4 cliff unless native_qat=True / auto-detected QAT)
    validate_frank_config(
        FrankConfig(
            verify_path=VerifyPathSpec(
                m1_act_quant=act_quant_norm,
                m_verify_act_quant=act_quant_norm,
                is_native_qat_checkpoint=eff_native_qat,
            )
        )
    )

    arch = detect_hf_architecture(model)
    if (
        preset_name is not None
        and (not arch.is_moe)
        and attn_precision is None
        and QUANTIZE_PRESETS[preset_name].get("dense_attn_precision")
    ):
        attn_prec_norm = str(QUANTIZE_PRESETS[preset_name]["dense_attn_precision"]).strip().lower()
    if (not arch.is_moe) and preset_name == "q2-xs":
        lm_head_policy = "zipf_compact"
    config = getattr(model, "config", None)
    named_mods = dict(model.named_modules())

    # Load & validate UniSpec HotVocabHead token IDs
    hot_vocab_ids = load_unispec_hot_vocab_ids(unispec_hot_vocab, vocab_size=arch.vocab_size or None)

    # Build detached CPU working copies of all model parameters so caller's model is NEVER mutated.
    # For native Block128 FP8 checkpoints, keep raw (w_fp8, weight_scale_inv) for zero-double-quant
    # pass-through AND dequantize cleanly on-the-fly into float32 working weights for re-quantization.
    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e4m3fnuz", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )
    raw_scale_inv_map: Dict[str, torch.Tensor] = {}
    scale_inv_param_names = set()
    for bname, buf in list(model.named_parameters()) + list(model.named_buffers()):
        if buf is None:
            continue
        if bname.endswith(".weight_scale_inv") or bname.endswith(".scale_inv"):
            scale_inv_param_names.add(bname)
            prefix = bname.rsplit(".", 1)[0]
            raw_scale_inv_map[f"{prefix}.weight"] = buf.detach().to("cpu").clone()

    native_fp8_passthrough_store: Dict[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]] = {}
    work_params: Dict[str, torch.Tensor] = {}
    bf16_baseline_bytes = 0
    seen_data_ptrs = set()
    for pname, p in model.named_parameters():
        if pname in scale_inv_param_names:
            continue
        ptr = p.data_ptr()
        if ptr not in seen_data_ptrs:
            seen_data_ptrs.add(ptr)
            bf16_baseline_bytes += int(p.numel()) * 2  # BF16 reference footprint
        if p.dtype in fp8_dtypes:
            w_fp8_cpu = p.detach().to("cpu").clone()
            sc_inv = raw_scale_inv_map.get(pname)
            if sc_inv is not None:
                native_fp8_passthrough_store[pname] = (w_fp8_cpu, sc_inv, native_q.weight_block_size)
            work_params[pname] = dequantize_native_fp8_block(
                w_fp8_cpu, sc_inv, block_size=native_q.weight_block_size, dtype=torch.float32
            )
        else:
            work_params[pname] = p.detach().to("cpu").clone()

    # Also pick up any native FP8 weights stored as buffers (non-Parameter)
    for bname, buf in model.named_buffers():
        if buf is None or bname in scale_inv_param_names or bname in work_params:
            continue
        if bname.endswith(".weight") and buf.dtype in fp8_dtypes:
            w_fp8_cpu = buf.detach().to("cpu").clone()
            sc_inv = raw_scale_inv_map.get(bname)
            if sc_inv is not None:
                native_fp8_passthrough_store[bname] = (w_fp8_cpu, sc_inv, native_q.weight_block_size)
            work_params[bname] = dequantize_native_fp8_block(
                w_fp8_cpu, sc_inv, block_size=native_q.weight_block_size, dtype=torch.float32
            )
            bf16_baseline_bytes += int(buf.numel()) * 2

    # If tied embeddings, make sure lm_head.weight is in work_params explicitly (PyTorch deduplicates named_parameters)
    if arch.lm_head_name is not None:
        lm_w_name = f"{arch.lm_head_name}.weight"
        if lm_w_name not in work_params:
            lm_w_raw = named_mods[arch.lm_head_name].weight.detach().to("cpu").clone()
            if lm_w_raw.dtype in fp8_dtypes:
                lm_w_raw = dequantize_native_fp8_block(
                    lm_w_raw, raw_scale_inv_map.get(lm_w_name), block_size=native_q.weight_block_size, dtype=torch.float32
                )
            work_params[lm_w_name] = lm_w_raw

    # -------------------------------------------------------------------------
    # Step 1: Optional RoPE-free ManifoldKV Weight Absorption BEFORE quantizing
    # -------------------------------------------------------------------------
    absorbed_meta: Dict[str, Any] = {
        "enabled": False,
        "kind": "none",
        "rv_seed": int(rv_seed),
        "head_dim": int(arch.head_dim),
        "num_q_heads": int(arch.num_q_heads),
        "num_kv_heads": int(arch.num_kv_heads),
        "layers": [],
        "deleted_online_gemms_per_layer": 0,
    }
    absorbed_weight_names = set()
    if absorb_manifold_kv:
        if arch.mla_groups:
            absorbed_mla_layers: List[str] = []
            for idx, mla in enumerate(arch.mla_groups):
                dkv_w_name = f"{mla['w_dkv']}.weight"
                uk_w_name = f"{mla['w_uk']}.weight"
                uv_w_name = f"{mla['w_uv']}.weight"
                dkv_b_name = f"{mla['w_dkv']}.bias"
                ln_w_name = f"{mla['kv_a_layernorm']}.weight" if "kv_a_layernorm" in mla else None
                d_c = int(work_params[dkv_w_name].shape[0])
                q_lat = random_haar_orthogonal(d_c, seed=int(rv_seed) + idx, dtype=torch.float32)
                abs_mla = absorb_mla_latent_rotation(
                    w_dkv=work_params[dkv_w_name],
                    w_uk=work_params[uk_w_name],
                    w_uv=work_params[uv_w_name],
                    q_latent=q_lat,
                    kv_a_layernorm_weight=work_params.get(ln_w_name) if ln_w_name else None,
                    b_dkv=work_params.get(dkv_b_name),
                )
                work_params[dkv_w_name] = abs_mla.w_dkv_absorbed
                work_params[uk_w_name] = abs_mla.w_uk_absorbed
                work_params[uv_w_name] = abs_mla.w_uv_absorbed
                if abs_mla.b_dkv_absorbed is not None and dkv_b_name in work_params:
                    work_params[dkv_b_name] = abs_mla.b_dkv_absorbed
                if abs_mla.kv_a_layernorm_weight_new is not None and ln_w_name:
                    work_params[ln_w_name] = abs_mla.kv_a_layernorm_weight_new
                absorbed_mla_layers.append(mla["parent"])
            absorbed_meta = {
                "enabled": True,
                "kind": "mla",
                "rv_seed": int(rv_seed),
                "layers": absorbed_mla_layers,
                "deleted_online_latent_rotations_pct": 100.0,
                "deleted_online_gemms_per_layer": 2,
            }
        elif arch.vo_pairs:
            absorbed_vo_layers: List[Dict[str, Any]] = []
            for lidx, v_mod_name, o_mod_name in arch.vo_pairs:
                # Explicitly validate targets (never pre-RoPE Q/K; Law 1 guard)
                validate_absorption_target(v_mod_name, has_rope=True)
                validate_absorption_target(o_mod_name, has_rope=True)
                v_w_name = f"{v_mod_name}.weight"
                o_w_name = f"{o_mod_name}.weight"
                v_b_name = f"{v_mod_name}.bias"
                layer_seed = int(rv_seed) + int(lidx)
                r_v = random_haar_orthogonal(arch.head_dim, seed=layer_seed, dtype=torch.float32)
                abs_vo = absorb_rv_into_wv_wo(
                    w_v=work_params[v_w_name],
                    w_o=work_params[o_w_name],
                    r_v=r_v,
                    num_q_heads=arch.num_q_heads,
                    num_kv_heads=arch.num_kv_heads,
                    b_v=work_params.get(v_b_name),
                )
                work_params[v_w_name] = abs_vo.w_v_absorbed
                work_params[o_w_name] = abs_vo.w_o_absorbed
                absorbed_weight_names.add(v_w_name)
                absorbed_weight_names.add(o_w_name)
                if abs_vo.b_v_absorbed is not None and v_b_name in work_params:
                    work_params[v_b_name] = abs_vo.b_v_absorbed
                absorbed_vo_layers.append(
                    {"layer_idx": int(lidx), "v_proj": v_mod_name, "o_proj": o_mod_name, "seed": layer_seed}
                )
            absorbed_meta = {
                "enabled": True,
                "kind": "vo",
                "rv_seed": int(rv_seed),
                "head_dim": int(arch.head_dim),
                "num_q_heads": int(arch.num_q_heads),
                "num_kv_heads": int(arch.num_kv_heads),
                "layers": absorbed_vo_layers,
                "deleted_online_gemms_per_layer": 2,
            }

    # -------------------------------------------------------------------------
    # Step 2: Extract k_proj.bias metadata for ManifoldKV c_fast (Law 5 FP32)
    # -------------------------------------------------------------------------
    k_proj_biases_meta: Dict[str, Any] = {}
    k_bias_param_set = set()
    for b_name, lidx in arch.k_proj_biases:
        if b_name not in work_params:
            continue
        k_bias_param_set.add(b_name)
        b_tensor = work_params[b_name]
        if arch.num_kv_heads > 0 and arch.head_dim > 0 and b_tensor.numel() == arch.num_kv_heads * arch.head_dim:
            kb_meta = extract_k_proj_bias_for_manifold_kv(
                b_tensor,
                num_kv_heads=arch.num_kv_heads,
                head_dim=arch.head_dim,
            )
            work_params[b_name] = kb_meta.bias_fp32
            k_proj_biases_meta[b_name] = {
                "layer_idx": int(lidx),
                "num_kv_heads": int(kb_meta.num_kv_heads),
                "head_dim": int(kb_meta.head_dim),
                "peak_channel_indices": list(kb_meta.peak_channel_indices),
                "peak_magnitudes": list(kb_meta.peak_magnitudes),
                "c_fast_anchor_channels": {str(k): list(v) for k, v in kb_meta.c_fast_anchor_channels.items()},
                "per_head_max_abs": list(kb_meta.per_head_max_abs),
                "dtype_contract": "fp32",
            }
        else:
            work_params[b_name] = b_tensor.to(torch.float32)
            k_proj_biases_meta[b_name] = {"layer_idx": int(lidx), "dtype_contract": "fp32"}

    # -------------------------------------------------------------------------
    # Step 3: Optional Path B Full Calibration (Activations, Fisher, FEED)
    # -------------------------------------------------------------------------
    x_ref_map: Dict[str, torch.Tensor] = {}
    row_fisher_map: Dict[str, torch.Tensor] = {}
    h_bf16: Optional[torch.Tensor] = None
    lm_row_fisher: Optional[torch.Tensor] = None
    feed_reports: List[FEEDCoverageReport] = []
    calib_batches: List[torch.Tensor] = []

    if calib_mode_norm == "full":
        calib_batches = _prepare_calib_batches(
            tokenizer=tokenizer,
            vocab_size=arch.vocab_size or 256,
            calib_texts=eff_calib_texts,
            calib_input_ids=calib_input_ids,
            max_samples=calib_max_samples,
            seq_len=calib_seq_len,
            device=dev,
        )
        # Run calibration hooks on a device copy (or model itself if loaded_from_path)
        calib_model = model if loaded_from_path else copy.deepcopy(model)
        calib_model.to(dev)
        # Sync absorbed weights into calib_model so hooks see exact post-absorption activations
        if absorbed_meta["enabled"]:
            with torch.no_grad():
                for pname, p in calib_model.named_parameters():
                    if pname in work_params:
                        p.copy_(work_params[pname].to(device=dev, dtype=p.dtype))
        x_ref_map, row_fisher_map, h_bf16, lm_row_fisher = _collect_calibration_stats(
            calib_model,
            target_linear_names=arch.quantizable_linears,
            lm_head_name=arch.lm_head_name,
            calib_batches=calib_batches,
            device=dev,
        )
        # FEED synthetic coverage for MoE cold experts (strictly FP32 router, Law 5)
        for rname in arch.moe_routers:
            rw_name = f"{rname}.weight"
            if rw_name not in work_params:
                continue
            r_w_fp32 = work_params[rw_name].to(torch.float32)
            # Find any activation entering this MoE block
            block_prefix = rname.rsplit(".", 1)[0]
            x_block = None
            for cand_name, x_t in x_ref_map.items():
                if cand_name.startswith(block_prefix) and x_t.shape[-1] == r_w_fp32.shape[1]:
                    x_block = x_t
                    break
            if x_block is None:
                x_block = torch.randn((max(16, r_w_fp32.shape[1]), r_w_fp32.shape[1]), dtype=torch.float32)
            top_k = min(2, int(r_w_fp32.shape[0]))
            f_rep = feed_synthesize_cold_expert_tokens(
                router_weight=r_w_fp32,
                x_cal=x_block,
                top_k=top_k,
                min_tokens_per_expert=min(64, r_w_fp32.shape[1] + 8),
                steps=15,
            )
            feed_reports.append(f_rep)
            # Attach synthesized expert activations for every expert in this block
            if block_prefix in arch.moe_experts_by_block:
                for eidx, exp_linears in arch.moe_experts_by_block[block_prefix].items():
                    if eidx in f_rep.expert_activations:
                        xe = f_rep.expert_activations[eidx]
                        for elin in exp_linears:
                            w_e = work_params.get(f"{elin}.weight")
                            if w_e is not None and w_e.shape[1] == xe.shape[1]:
                                x_ref_map[elin] = xe
        if not loaded_from_path:
            del calib_model

    # -------------------------------------------------------------------------
    # Step 4: Determine Cold vs Hot MoE Experts (Law 2) & Near-Lossless Edge/Fisher Elevations
    # -------------------------------------------------------------------------
    cold_expert_weights = set()
    protect_spine = preset_name in ("lossless-max", "near-lossless", "compact", "q2", "ultra-compact", "q2-xs")
    if arch.moe_experts_by_block and (eff_allow_cold_mc or cold_moe_mode in ("nvfp4", "mxfp4")):
        # Mode-C cold slabs require max_batch_m < 32 (Law 2); NVFP4/MXFP4 cold experts are legal at any batch
        if cold_moe_mode != "mode_c" or (eff_allow_cold_mc and max_batch_m < 32):
            for block_prefix, exp_map in arch.moe_experts_by_block.items():
                ranked_eids = _rank_2d_experts_by_importance(
                    exp_map,
                    work_params,
                    x_ref_map=x_ref_map,
                    row_fisher_map=row_fisher_map,
                )
                n_hot = max(1, int(math.ceil(len(ranked_eids) * float(hot_expert_fraction))))
                for eid in ranked_eids[n_hot:]:
                    for lin_name in exp_map[eid]:
                        # ICE5 reasoning spine protection: never drop shared_expert or Layer-0 MoE
                        # gate_proj/up_proj experts into cold 4b/Mode-C under lossless-max/near-lossless/compact!
                        if _is_shared_expert(lin_name):
                            continue
                        if protect_spine and _is_layer0_moe_gate_or_up(lin_name):
                            continue
                        cold_expert_weights.add(f"{lin_name}.weight")

    # Near-lossless / compact preset: identify edge MLP layers (L0 + last layer for >=3L, L0 for 2L)
    # and Fisher-top down_proj layers to elevate!
    edge_mlp_layer_indices = set()
    if protect_edge_mlp_mxfp6 and arch.num_layers >= 1:
        edge_mlp_layer_indices.add(0)
        if arch.num_layers >= 3:
            edge_mlp_layer_indices.add(arch.num_layers - 1)

    elevated_down_proj_weights = set()
    use_marlin_fp8_elevation = (fisher_fp8_frac is not None and float(fisher_fp8_frac) > 0.0)
    # Measured per-layer 3D MoE NVFP4 quantization-error ranking for FP8 spine / compact hybrid NVFP4!
    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e4m3fnuz", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )

    promoted_moe_fp8_layers: set[int] = set()
    moe_3d_scores: Dict[int, float] = {}
    if q_mode == FrankMode.FP8_BLK128:
        promoted_moe_fp8_layers = set(range(arch.num_layers))
    else:
        for pname_m, wm in work_params.items():
            if wm.ndim == 3 and ".experts." in pname_m and (wm.shape[2] % 32 == 0):
                li_m = _extract_layer_index(pname_m)
                if li_m is None:
                    continue
                # Fast deterministic subsample across experts (up to 32 experts) for O(1) ms error score
                step_e = max(1, int(wm.shape[0]) // 32)
                sub_w = wm[::step_e].reshape(-1, int(wm.shape[2])).to(torch.float32)
                err_m = float((sub_w - quantize_nvfp4_rtn(sub_w).dequantize(dtype=torch.float32)).pow(2).mean().item())
                moe_3d_scores[li_m] = moe_3d_scores.get(li_m, 0.0) + err_m
        if moe_3d_scores:
            target_k = (
                int(round(max(0.0, min(1.0, float(fisher_fp8_frac))) * len(moe_3d_scores)))
                if use_marlin_fp8_elevation
                else (1 if protect_spine else 0)
            )
            if protect_spine and 0 in moe_3d_scores:
                target_k = max(1, target_k)
                promoted_moe_fp8_layers.add(0)
            if target_k >= 2 and (arch.num_layers - 1) in moe_3d_scores:
                promoted_moe_fp8_layers.add(arch.num_layers - 1)
            rem_slots = max(0, target_k - len(promoted_moe_fp8_layers))
            if rem_slots > 0:
                ranked_moe = sorted(
                    ((sc, li) for li, sc in moe_3d_scores.items() if li not in promoted_moe_fp8_layers),
                    reverse=True,
                )
                for _, li in ranked_moe[:rem_slots]:
                    promoted_moe_fp8_layers.add(li)
        elif protect_spine:
            promoted_moe_fp8_layers.add(0)

    # Resolve CompactRecipeDefaults & loop-core configuration
    text_cfg_arch = getattr(config, "text_config", None) or config
    loop_cfg_obj = getattr(text_cfg_arch, "loop_config", None) or getattr(config, "loop_config", None)
    loop_layer_range: Optional[Tuple[int, int]] = None
    loop_num_passes = 1.0
    if isinstance(loop_cfg_obj, Mapping):
        c_start = int(loop_cfg_obj.get("core_start", 0))
        c_end = int(loop_cfg_obj.get("core_end", 0))
        c_passes = float(loop_cfg_obj.get("num_passes", 1) or 1)
        if c_end > c_start:
            loop_layer_range = (c_start, c_end)
            loop_num_passes = max(1.0, c_passes)
    elif loop_cfg_obj is not None and hasattr(loop_cfg_obj, "core_start") and hasattr(loop_cfg_obj, "core_end"):
        c_start = int(getattr(loop_cfg_obj, "core_start", 0))
        c_end = int(getattr(loop_cfg_obj, "core_end", 0))
        c_passes = float(getattr(loop_cfg_obj, "num_passes", 1) or 1)
        if c_end > c_start:
            loop_layer_range = (c_start, c_end)
            loop_num_passes = max(1.0, c_passes)

    lm_core_param_count = sum(
        int(w.numel()) for n, w in work_params.items()
        if not _is_engram_or_ple(n) and not _is_vision_tensor(n)
    )
    is_large_moe_compact = bool(
        preset_name == "compact"
        and arch.is_moe
        and lm_core_param_count >= 40_000_000_000
    )
    if is_large_moe_compact:
        if cold_mode_c_n16 is None:
            eff_mc_n16 = 40
        compact_nvfp4_k = min(compact_nvfp4_k, 1)
        quantize_embed_tokens_opt = True
        quantize_vision_linears_opt = True

    compact_defaults = (
        get_q2_recipe_defaults(
            is_moe=arch.is_moe,
            is_looped=(loop_layer_range is not None),
            has_calib_data=(calib_mode_norm == "full"),
            vram_allows_moe_outer_comp=False,
        )
        if is_q2_preset
        else get_compact_recipe_defaults(
            is_moe=arch.is_moe,
            is_looped=(loop_layer_range is not None),
            has_calib_data=(calib_mode_norm == "full"),
            vram_allows_moe_outer_comp=False,
        )
    )

    # Layer-wise hybrid 3D MoE for `compact`/`q2`: keep L0 FP8 + top-K sensitive layers NVFP4 + interior Mode-C!
    compact_nvfp4_moe_layers: set[int] = set()
    if eff_allow_cold_mc and cold_moe_mode == "mode_c" and compact_nvfp4_k > 0:
        weighted_moe_scores = dict(moe_3d_scores)
        if loop_layer_range is not None:
            for li_w, sc_w in list(weighted_moe_scores.items()):
                if loop_layer_range[0] <= li_w < loop_layer_range[1]:
                    weighted_moe_scores[li_w] = float(sc_w) * float(loop_num_passes)
        compact_nvfp4_moe_layers = _select_compact_nvfp4_moe_layers(
            arch.num_layers,
            weighted_moe_scores,
            promoted_moe_fp8_layers,
            k_nvfp4=compact_nvfp4_k,
        )

    if elevate_down_proj_fisher or use_marlin_fp8_elevation:
        mid_down_candidates: List[Tuple[float, str]] = []
        for q_mod in arch.quantizable_linears:
            if not _is_down_projection(q_mod):
                continue
            lidx = _extract_layer_index(q_mod)
            if lidx in edge_mlp_layer_indices:
                continue
            rf = row_fisher_map.get(q_mod)
            w_f32 = work_params[f"{q_mod}.weight"].to(torch.float32)
            # Real quantization-error sensitivity weighted by activation Fisher when available!
            q_err = (
                (w_f32 - quantize_nvfp4_rtn(w_f32).dequantize(dtype=torch.float32)).pow(2)
                if (w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0)
                else w_f32.pow(2)
            )
            score = float((q_err * rf.unsqueeze(1)).mean().item()) if rf is not None else float(q_err.mean().item())
            if loop_layer_range is not None and lidx is not None and loop_layer_range[0] <= lidx < loop_layer_range[1]:
                score *= float(loop_num_passes)
            mid_down_candidates.append((score, f"{q_mod}.weight"))
        if mid_down_candidates:
            mid_down_candidates.sort(key=lambda x: x[0], reverse=True)
            frac = float(fisher_fp8_frac) if use_marlin_fp8_elevation else 0.5
            k_top = max(1, int(math.ceil(max(0.0, min(1.0, frac)) * len(mid_down_candidates))))
            for _, wname in mid_down_candidates[:k_top]:
                elevated_down_proj_weights.add(wname)

    # Mixed-rate Mode-C bit allocation via M1 `allocate_mixed_rate_bits`
    mixed_rate_n16_map: Dict[str, int] = {}
    if (is_compact_or_q2 and eff_allow_cold_mc) or mixed_rate_bpw is not None or loop_layer_range is not None:
        rate_stats: List[TensorRateStats] = []
        for q_mod in arch.quantizable_linears:
            wname = f"{q_mod}.weight"
            wt = work_params.get(wname)
            if wt is None or wt.ndim != 2 or (wt.shape[1] % 32 != 0):
                continue
            rf = row_fisher_map.get(q_mod)
            rf_sum = float(rf.sum().item()) if rf is not None else float(wt.shape[0])
            li_q = _extract_layer_index(q_mod)
            rate_stats.append(
                TensorRateStats(
                    name=wname,
                    numel=int(wt.numel()),
                    row_fisher_sum=max(1e-6, rf_sum),
                    mse_delta=float(wt.to(torch.float32).pow(2).mean().item()) + 1e-6,
                    layer_idx=li_q,
                )
            )
        for pname_m, wm in work_params.items():
            if wm.ndim == 3 and ".experts." in pname_m and (wm.shape[2] % 32 == 0):
                li_m = _extract_layer_index(pname_m)
                rate_stats.append(
                    TensorRateStats(
                        name=pname_m,
                        numel=int(wm.numel()),
                        sensitivity=max(1e-6, moe_3d_scores.get(li_m if li_m is not None else -1, 1.0)),
                        layer_idx=li_m,
                    )
                )
        if rate_stats:
            use_uniform_dense_mc = (
                is_compact_or_q2
                and (not arch.is_moe)
                and (loop_layer_range is None)
                and (mixed_rate_bpw is None)
                and (cold_mode_c_n16 is None)
            )
            default_q2_bpw = 1.75 if preset_name == "q2-xs" else 2.125
            eff_nvfp4_layers_mra = (
                compact_nvfp4_k
                if preset_name is not None
                else compact_defaults.compact_nvfp4_layers
            )
            mra = allocate_mixed_rate_bits(
                rate_stats,
                budget_bpw=float(mixed_rate_bpw)
                if mixed_rate_bpw is not None
                else (2.55 if is_large_moe_compact else (default_q2_bpw if is_q2_preset else (3.15 if not arch.is_moe else 3.0))),
                is_moe=arch.is_moe,
                num_layers=arch.num_layers,
                compact_nvfp4_layers=eff_nvfp4_layers_mra,
                loop_layer_range=loop_layer_range,
                loop_multiplier=float(loop_num_passes),
                dense_rungs=(eff_dense_mc_n16,)
                if (use_uniform_dense_mc or cold_mode_c_n16 is not None or preset_name == "q2-xs")
                else compact_defaults.dense_n16_rungs,
                moe_rungs=(40,)
                if (is_large_moe_compact and cold_mode_c_n16 is None and mixed_rate_bpw is None)
                else ((eff_mc_n16,) if (cold_mode_c_n16 is not None or preset_name == "q2-xs") else compact_defaults.moe_n16_rungs),
                regime=("q2" if is_q2_preset else "compact"),
            )
            for tname_a, t_assign in mra.assignments.items():
                if t_assign.n16 is not None:
                    mixed_rate_n16_map[tname_a] = int(t_assign.n16)

    # -------------------------------------------------------------------------
    # Step 5: Shared Norm Folding (Law 3 + Law 4 + R141 exact FP16/FP32 scales)
    # -------------------------------------------------------------------------
    name_to_gid: Dict[str, int] = {}
    for gid, members in arch.fusion_groups.items():
        for m in members:
            name_to_gid[m] = int(gid)

    folded_norm_params: Dict[str, bool] = {}
    folded_d_is_non_unit = False

    if q_mode == FrankMode.MODE_N_NVFP4:
        for gid, members in arch.fusion_groups.items():
            # Skip norm folding for groups elevated to MXFP6/FP8/BF16 (attention or near-lossless edge MLP)
            is_attn_grp = any(_is_attention_projection(m[: -len(".weight")]) for m in members if m.endswith(".weight"))
            if is_attn_grp and attn_prec_norm not in ("same", "nvfp4", "mode_c"):
                continue
            if edge_mlp_layer_indices and any(_extract_layer_index(m) in edge_mlp_layer_indices for m in members):
                continue
            pnorm_name = arch.group_preceding_norm.get(gid)
            if pnorm_name is None or pnorm_name not in work_params:
                continue
            present = [m for m in members if m in work_params and work_params[m].ndim == 2 and work_params[m].shape[1] % 32 == 0]
            if not present:
                continue
            gamma = work_params[pnorm_name]
            k_dim = int(work_params[present[0]].shape[1])
            if gamma.ndim != 1 or gamma.numel() != k_dim:
                continue
            if not all(work_params[m].shape[1] == k_dim for m in present):
                continue

            unit_offset_norm = _uses_unit_offset_rmsnorm(arch.model_type)
            x_group_cal = x_ref_map.get(present[0][: -len(".weight")]) if present[0].endswith(".weight") else None
            w_fold_map = {m: work_params[m].to(device=dev, dtype=torch.float32) for m in present}
            fold_target_mode = (
                FrankMode.MODE_C_SLAB
                if ((not is_attn_grp) and (not arch.is_moe) and is_compact_or_q2 and eff_allow_cold_mc)
                else FrankMode.MODE_N_NVFP4
            )
            fold_res = fold_rmsnorm_and_post_scales(
                w_fold_map,
                norm_gamma=gamma.to(device=dev, dtype=torch.float32),
                unit_offset=unit_offset_norm,
                x_cal=x_group_cal.to(dev) if x_group_cal is not None else None,
                target_mode=fold_target_mode,
                enforce_monotonic=True,
            )
            if fold_res.accepted and fold_res.folded_gamma is not None:
                d_shared_cpu = fold_res.diag_d.to("cpu")
                folded_gamma = fold_res.folded_gamma.to("cpu", dtype=gamma.dtype)
                eff_folded = (1.0 + folded_gamma.to(torch.float32)) if unit_offset_norm else folded_gamma.to(torch.float32)
                is_non_unit = not torch.allclose(d_shared_cpu, torch.ones_like(d_shared_cpu), atol=1e-5)
                if is_non_unit:
                    assert_non_binarized_in_scales(eff_folded.to(gamma.dtype), folded_d_is_non_unit=True)
                    folded_d_is_non_unit = True
                work_params[pnorm_name] = folded_gamma
                for m in present:
                    work_params[m] = fold_res.folded_weights[m].to("cpu", dtype=work_params[m].dtype)
                folded_norm_params[pnorm_name] = True
            del w_fold_map, fold_res

    # Compute ONE identical shared s_global per fusion group AFTER absorption & norm folding (Law 4!)
    group_s_global: Dict[int, float] = {}
    for gid, members in arch.fusion_groups.items():
        present_tensors = [work_params[m] for m in members if m in work_params and work_params[m].ndim == 2]
        if present_tensors:
            group_s_global[int(gid)] = compute_shared_s_global(present_tensors)

    # -------------------------------------------------------------------------
    # Step 6: Quantize Every Weight Tensor According to Frank Regime & Laws
    # -------------------------------------------------------------------------
    frk1_tensors: Dict[str, Any] = {}
    layer_specs: List[LayerQuantSpec] = []
    valid_fusion_members: Dict[int, List[str]] = {}

    router_weight_names = {f"{r}.weight" for r in arch.moe_routers}
    router_bias_names = {f"{r}.bias" for r in arch.moe_routers}
    gdn_weight_names = {f"{g}.weight" for g in arch.gdn_protected_modules}
    engram_ple_weight_names = {f"{e}.weight" for e in arch.engram_ple_modules}
    quant_linear_weight_names = {f"{q}.weight" for q in arch.quantizable_linears}
    lm_head_weight_name = f"{arch.lm_head_name}.weight" if arch.lm_head_name else None
    embed_weight_name = f"{arch.embed_tokens_name}.weight" if arch.embed_tokens_name else None

    engram_ple_meta: List[str] = []

    for pname, w in work_params.items():
        # 0. Engram / PLE 20B lookup tables -> GateRQ (2610.35985) non-Zipf x^2-weighted 4-bit
        #    (explicitly never Zipf-MCKP frequency tiering; host-mmap eligible, ~3.5x smaller)
        if pname in engram_ple_weight_names or (_is_engram_or_ple(pname) and w.ndim == 2):
            if w.ndim == 2 and (w.shape[1] % 32 == 0):
                gs = 128 if (w.shape[1] % 128 == 0) else 32
                qt_e = _quantize_engram_gaterq_4bit(w, group_size=gs)
                rec_e = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_N_INT4_G128,
                    logical_shape=(int(w.shape[0]), int(w.shape[1])),
                    blobs=[
                        FRK1BlobSpec("w_packed", qt_e.w_packed.cpu(), "weight", 4096),
                        FRK1BlobSpec("w_scales", qt_e.w_scales.cpu(), "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=0,
                    s_global=1.0,
                    group_size=gs,
                    superblock_size=32,
                    extra_meta={
                        "role": "engram_ple_4bit_mmap",
                        "policy": "gaterq_x2_non_zipf",
                        "zipf_tiering_forbidden": True,
                        "host_mmap_eligible": True,
                    },
                )
                frk1_tensors[pname] = rec_e
                engram_ple_meta.append(pname)
            else:
                frk1_tensors[pname] = make_fp8_row_frk1_record(
                    pname,
                    w,
                    role="engram_ple_fp8_mmap",
                    extra_meta={
                        "policy": "gaterq_x2_non_zipf",
                        "zipf_tiering_forbidden": True,
                        "host_mmap_eligible": True,
                    },
                )
                engram_ple_meta.append(pname)
            continue

        # 0b. Strict Law-5 spine roles (FP32 / BF16 / GDP recurrent — validated with M1 Law-5 predicates)
        law5_role = classify_law5_spine_role(pname)
        if law5_role == "fp32_spine" or pname in router_weight_names or pname in router_bias_names:
            validate_law5_spine_tensor(pname, precision="fp32", role=law5_role or "fp32_spine")
            rec_role = (
                "hyper_conn_bf16_protected"
                if _is_hyper_conn_or_residual_mixer(pname)
                else ("fp32_router" if (pname in router_weight_names or pname in router_bias_names) else "fp32_spine")
            )
            frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(torch.float32), role=rec_role)
            continue

        if law5_role == "fp16_or_fp32_k_bias" or pname in k_bias_param_set:
            validate_law5_spine_tensor(pname, precision="fp32", role="fp16_or_fp32_k_bias")
            frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(torch.float32), role="fp32_k_bias")
            continue

        if law5_role == "bf16_spine" or _is_bf16_strict_spine(pname):
            spine_dt = torch.float32 if w.dtype == torch.float32 else torch.bfloat16
            validate_law5_spine_tensor(pname, precision=("fp32" if spine_dt == torch.float32 else "bf16"), role="bf16_spine")
            frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(spine_dt), role="bf16_spine_protected")
            continue

        # 3. GDN / Mamba / linear_attn / GDP protected layers -> >= FP8+EF (Law 5, never 4b/Mode-C)
        if law5_role == "gdp_gdn_recurrent" or pname in gdn_weight_names or _is_gdn_or_recurrent(pname):
            if pname in native_fp8_passthrough_store and pname not in absorbed_weight_names:
                orig_fp8, orig_sc_inv, orig_blk = native_fp8_passthrough_store[pname]
                validate_law5_spine_tensor(pname, precision="fp8", error_feedback=True, role="gdp_gdn_recurrent")
                frk1_tensors[pname] = make_fp8_block_frk1_record(
                    pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="gdn_native_fp8_passthrough"
                )
            elif w.ndim == 2 and min(w.shape) >= 32:
                validate_law5_spine_tensor(pname, precision="fp8_ef", error_feedback=True, role="gdp_gdn_recurrent")
                frk1_tensors[pname] = make_fp8_row_frk1_record(pname, w, role="gdn_fp8_ef")
            else:
                validate_law5_spine_tensor(pname, precision="bf16", error_feedback=True, role="gdp_gdn_recurrent")
                frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(dtype), role="gdn_bf16_protected")
            continue

        # 3b. Hyper-connections / mHC / AttnRes / BlockAttnRes residual mixers -> BF16 / FP8 (never 4b/Mode-C)
        if _is_hyper_conn_or_residual_mixer(pname):
            if pname in native_fp8_passthrough_store and pname not in absorbed_weight_names:
                orig_fp8, orig_sc_inv, orig_blk = native_fp8_passthrough_store[pname]
                frk1_tensors[pname] = make_fp8_block_frk1_record(
                    pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="hyper_conn_native_fp8_passthrough"
                )
            elif w.ndim == 2 and min(w.shape) >= 32 and w.numel() > 65536 and preset_name != "lossless-max":
                frk1_tensors[pname] = make_fp8_row_frk1_record(pname, w, role="hyper_conn_fp8_protected")
            else:
                frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(dtype), role="hyper_conn_bf16_protected")
            continue

        # 3c. MoE shared_expert / shared_experts (always-active spine, separate from routed experts!)
        #     Protected at >= FP8 in lossless-max / near-lossless (and never Mode-C in any preset).
        if _is_shared_expert(pname) and w.ndim == 2:
            if protect_spine:
                if pname in native_fp8_passthrough_store and pname not in absorbed_weight_names:
                    orig_fp8, orig_sc_inv, orig_blk = native_fp8_passthrough_store[pname]
                    frk1_tensors[pname] = make_fp8_block_frk1_record(
                        pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="shared_expert_native_fp8"
                    )
                elif min(w.shape) >= 32:
                    frk1_tensors[pname] = make_fp8_row_frk1_record(pname, w, role="shared_expert_fp8")
                else:
                    frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(dtype), role="shared_expert_bf16")
                continue

        # 4. Tied embed_tokens -> shared with lm_head ZipfMCKPVocab (zero duplicate bytes!)
        if arch.tie_word_embeddings and embed_weight_name and pname == embed_weight_name and lm_head_weight_name:
            # Will be served directly from lm_head's ZipfMCKPVocab!
            continue

        # 5. lm_head -> Zipf-MCKP tiered vocab with UniSpec Tier-0 pinning & preset tier policy
        if lm_head_weight_name and pname == lm_head_weight_name:
            if use_zipf_mckp and w.ndim == 2 and (w.shape[1] % 32 == 0):
                v = int(w.shape[0])
                pinned_n = len(hot_vocab_ids or ())
                if lm_head_policy == "fp8_all":
                    # lossless-max: 100% lossless Tier-0 FP8 (UniSpec hot IDs pinned at prefix 0..pinned_n)
                    t0_sz = v
                    t1_sz = 0
                    t1_mode = "nvfp4"
                    t2_n16 = 48
                elif lm_head_policy == "no_mode_c_tail":
                    # near-lossless / compact: Tier-0 FP8 + Tier-1 NVFP4, zero Mode-C tail rows (>= 6.0 bpw)!
                    t0_calc, _ = compute_no_mode_c_tail_tier_sizes(
                        v, int(w.shape[1]), min_effective_bpw=6.0, tier0_dtype="fp8", tier1_mode="nvfp4"
                    )
                    t0_sz = min(v, max(pinned_n, t0_calc))
                    t1_sz = v - t0_sz
                    t1_mode = "nvfp4"
                    t2_n16 = 48
                elif lm_head_policy == "zipf_compact":
                    # max-compress: compact Tier-0 FP8 + Tier-1 INT4 + larger Mode-C 2.75 bpw tail
                    t0_sz = min(v, max(pinned_n, min(4096, max(16, v // 8))))
                    t1_sz = min(v - t0_sz, min(16384, v // 4))
                    t1_mode = "int4"
                    t2_n16 = 44
                else:
                    t0_sz = min(v, max(pinned_n, min(8192, max(16, v // 4))))
                    t1_sz = min(v - t0_sz, min(32768, v // 2))
                    t1_mode = "nvfp4" if q_mode == FrankMode.MODE_N_NVFP4 else "int4"
                    t2_n16 = 48
                lm_q = quantize_zipf_mckp_vocab(
                    w.to(device=dev, dtype=torch.float32),
                    row_fisher=lm_row_fisher,
                    unispec_hot_vocab_ids=hot_vocab_ids,
                    tier0_size=t0_sz,
                    tier1_size=t1_sz,
                    tier0_dtype="fp8",
                    tier1_mode=t1_mode,
                    tier2_n16=t2_n16,
                ).cpu()
                frk1_tensors[pname] = lm_q
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.ZIPF_MCKP_VOCAB,
                        fusion_group=0,
                        s_global=float(getattr(lm_q.tier1_weight, "s_global", 1.0)),
                    )
                )
            else:
                frk1_tensors[pname] = make_fp8_row_frk1_record(
                    pname, w.to(device=dev, dtype=torch.float32), role="lm_head_fp8"
                )
            continue

        # 6. Cold MoE expert linear -> preset-governed (NVFP4 / MXFP4 / Mode-C 0x3600 4 KiB slab)
        if pname in cold_expert_weights and w.ndim == 2 and (w.shape[1] % 32 == 0):
            if cold_moe_mode == "nvfp4":
                qc_n = quantize_nvfp4(w.to(device=dev, dtype=torch.float32))
                qc_n = NVFP4Tensor(
                    w_packed=qc_n.w_packed.cpu(),
                    w_scales=qc_n.w_scales.cpu(),
                    s_global=qc_n.s_global,
                    shape=qc_n.shape,
                    fusion_group=0,
                    group_size=qc_n.group_size,
                    superblock_size=qc_n.superblock_size,
                )
                frk1_tensors[pname] = qc_n
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=0,
                        s_global=float(qc_n.s_global),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
            elif cold_moe_mode == "mxfp4":
                qc_m = quantize_mxfp4(w.to(device=dev, dtype=torch.float32), rot_seed=int(rot_seed))
                qc_m = MXTensor(
                    w_packed=qc_m.w_packed.cpu(),
                    w_scales=qc_m.w_scales.cpu(),
                    shape=qc_m.shape,
                    rot_seed=qc_m.rot_seed,
                    bits=qc_m.bits,
                    group_size=qc_m.group_size,
                    fusion_group=0,
                    mode=qc_m.mode,
                )
                frk1_tensors[pname] = qc_m
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if qc_m.rot_seed != 0 else "none",
                        rotation_block_size=32 if qc_m.rot_seed != 0 else 1,
                        rot_seed=int(qc_m.rot_seed),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
            else:
                mc_n16 = mixed_rate_n16_map.get(pname, eff_mc_n16)
                if calib_mode_norm == "full":
                    qc = schur_replay_mode_c_quantize(
                        w.to(torch.float32), n16=mc_n16, clip_percentiles=compact_defaults.clip_percentiles
                    ).slab
                else:
                    qc = quantize_mode_c(w.to(torch.float32), n16=mc_n16)
                frk1_tensors[pname] = qc
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
            continue

        # 7. Standard dense / hot MoE linear projections -> Mode-N or Mode-M
        #    With KIndex-guided attention precision elevation (+2 bpw MXFP6 / FP8 on q/k/v/o)
        #    and near-lossless Layer-0/last-layer MLP + Fisher-top down_proj elevation.
        if pname in quant_linear_weight_names and w.ndim == 2 and (w.shape[1] % 32 == 0):
            mod_name = pname[: -len(".weight")]
            gid = name_to_gid.get(pname, 0)
            sg = group_s_global.get(gid, None)
            x_cal = x_ref_map.get(mod_name)
            rf = row_fisher_map.get(mod_name)
            w_f32 = w.to(device=dev, dtype=torch.float32)
            rf_dev = rf.to(dev) if rf is not None else None

            # Elevate attention q/k/v/o precision above 4-bit/6-bit MLP/experts when enabled
            eff_mode = q_mode
            is_attn_proj = _is_attention_projection(mod_name)
            lidx_cur = _extract_layer_index(mod_name)
            if is_attn_proj and attn_prec_norm == "bf16":
                # Strict BF16 (never F16 5-bit exponent) for protected attention projections!
                frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(torch.bfloat16), role="attn_bf16_protected")
                continue
            raw_edge_layers = (
                {0, arch.num_layers - 1}
                if arch.num_layers >= 3
                else ({0} if arch.num_layers >= 1 else set())
            )
            if is_attn_proj and attn_prec_norm != "same":
                if attn_prec_norm == "fp8":
                    eff_mode = FrankMode.FP8_BLK128
                elif attn_prec_norm == "nvfp4":
                    eff_mode = FrankMode.MODE_N_NVFP4
                elif attn_prec_norm == "mode_c":
                    eff_mode = FrankMode.MODE_C_SLAB
                elif attn_prec_norm in ("elevated", "mxfp6") and q_mode in (
                    FrankMode.MODE_N_NVFP4,
                    FrankMode.MODE_N_INT4_G128,
                    FrankMode.MODE_M_MXFP4_H32,
                ):
                    eff_mode = FrankMode.MODE_M_MXFP6_H32
            elif (
                not is_attn_proj
                and eff_mode in (FrankMode.MODE_N_NVFP4, FrankMode.MODE_N_INT4_G128, FrankMode.MODE_M_MXFP4_H32)
                and (
                    (lidx_cur in edge_mlp_layer_indices)
                    or (pname in elevated_down_proj_weights)
                    or (protect_spine and preset_name != "q2-xs" and _is_layer0_moe_gate_or_up(pname))
                    or (_is_shared_expert(mod_name) and preset_name != "q2-xs")
                )
            ):
                eff_mode = FrankMode.FP8_BLK128 if use_marlin_fp8_elevation else FrankMode.MODE_M_MXFP6_H32
            elif (
                (not arch.is_moe)
                and is_compact_or_q2
                and eff_allow_cold_mc
                and (not is_attn_proj)
                and (lidx_cur not in raw_edge_layers)
                and (_extract_expert_index(mod_name) is None)
                and (not _is_shared_expert(mod_name))
                and (int(max_batch_m) < 32)
            ):
                eff_mode = FrankMode.MODE_C_SLAB

            # Pass-through preservation of already-native Block128 FP8 attention weights
            # in `lossless-max` / `near-lossless` (or `attn_precision="fp8"`) so we NEVER double-quantize them!
            if (
                is_attn_proj
                and pname in native_fp8_passthrough_store
                and pname not in absorbed_weight_names
                and (preset_name in ("lossless-max", "near-lossless") or attn_prec_norm == "fp8")
            ):
                orig_fp8, orig_sc_inv, orig_blk = native_fp8_passthrough_store[pname]
                rec_pt = make_fp8_block_frk1_record(
                    pname,
                    orig_fp8,
                    orig_sc_inv,
                    block_size=orig_blk,
                    role="native_fp8_passthrough",
                    fusion_group=gid,
                )
                frk1_tensors[pname] = rec_pt
                if gid > 0:
                    valid_fusion_members.setdefault(gid, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=gid,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                continue

            if eff_mode == FrankMode.FP8_BLK128:
                rec_fp8 = make_fp8_row_frk1_record(pname, w_f32, role="attn_fp8_elevated")
                rec_fp8.fusion_group = gid
                rec_fp8.s_global = 1.0
                frk1_tensors[pname] = rec_fp8
                if gid > 0:
                    valid_fusion_members.setdefault(gid, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=gid,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                continue

            if eff_mode == FrankMode.MODE_C_SLAB:
                mc_n16_d = 36 if is_attn_proj else mixed_rate_n16_map.get(pname, eff_dense_mc_n16)
                if calib_mode_norm == "full" and (x_cal is not None or rf_dev is not None):
                    mc_dense = schur_replay_mode_c_quantize(
                        w_f32,
                        x_q=x_cal.to(dev) if x_cal is not None else None,
                        row_fisher=rf_dev,
                        n16=mc_n16_d,
                        clip_percentiles=compact_defaults.clip_percentiles,
                    ).slab
                else:
                    mc_dense = quantize_mode_c(w_f32, n16=mc_n16_d)
                rec_mc = to_frk1_record(pname, mc_dense)
                rec_mc.extra_meta["role"] = "dense_mlp_mode_c"
                frk1_tensors[pname] = rec_mc
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        is_local_b1_tier=True,
                        max_batch_m=min(int(max_batch_m), 16),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                continue

            if eff_mode == FrankMode.MODE_N_NVFP4:
                if calib_mode_norm == "full" and x_cal is not None and x_cal.shape[0] >= 4:
                    sr = schur_replay_gptaq_quantize(
                        w_f32,
                        x_q=x_cal.to(dev),
                        x_ref=x_cal.to(dev),
                        row_fisher=rf_dev,
                        s_global=sg,
                        fusion_group=gid,
                        outer_iters=1,
                        use_qronos=True,
                    )
                    qt: Any = sr.qtensor
                else:
                    qt = quantize_nvfp4(w_f32, s_global=sg, fusion_group=gid, row_fisher=rf_dev)
                qt = NVFP4Tensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    s_global=qt.s_global,
                    shape=qt.shape,
                    fusion_group=qt.fusion_group,
                    group_size=qt.group_size,
                    superblock_size=qt.superblock_size,
                )
                s_val = float(qt.s_global)
                r_kind = "weight_absorbed_rope_free" if (absorbed_meta["enabled"] and (mod_name.endswith("v_proj") or mod_name.endswith("o_proj"))) else "none"
                r_blk = 1
                r_seed_eff = 0
                sq_mode = "joint_norm_folded" if (gid in arch.group_preceding_norm and folded_norm_params.get(arch.group_preceding_norm[gid], False)) else "none"
                folded_flag = (sq_mode == "joint_norm_folded")
            elif eff_mode == FrankMode.MODE_N_INT4_G128:
                gs = 128 if (w_f32.shape[1] % 128 == 0) else 32
                qt = quantize_int4_uint4b8(w_f32, group_size=gs, fusion_group=gid)
                qt = INT4Uint4b8Tensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                )
                s_val = 1.0
                r_kind = "none"
                r_blk = 1
                r_seed_eff = 0
                sq_mode = "none"
                folded_flag = False
            elif eff_mode == FrankMode.MODE_M_MXFP4_H32:
                if calib_mode_norm == "full" and x_cal is not None and x_cal.shape[0] > 0:
                    qt = schur_replay_mxfp_quantize(
                        w_f32,
                        x_q=x_cal.to(dev),
                        x_ref=x_cal.to(dev),
                        bits=4,
                        rot_seed=int(rot_seed),
                        row_fisher=rf_dev,
                        fusion_group=gid,
                    ).qtensor
                else:
                    qt = quantize_mxfp4(
                        w_f32,
                        rot_seed=int(rot_seed),
                        fusion_group=gid,
                        row_fisher=rf_dev,
                    )
                qt = MXTensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    rot_seed=qt.rot_seed,
                    bits=qt.bits,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                    mode=qt.mode,
                )
                s_val = 1.0
                r_seed_eff = int(qt.rot_seed)
                r_kind = "block_local_h32" if r_seed_eff != 0 else "none"
                r_blk = 32 if r_seed_eff != 0 else 1
                sq_mode = "none"
                folded_flag = False
            elif eff_mode == FrankMode.MODE_M_MXFP6_H32:
                if calib_mode_norm == "full" and x_cal is not None and x_cal.shape[0] > 0:
                    qt = schur_replay_mxfp_quantize(
                        w_f32,
                        x_q=x_cal.to(dev),
                        x_ref=x_cal.to(dev),
                        bits=6,
                        rot_seed=int(rot_seed),
                        row_fisher=rf_dev,
                        fusion_group=gid,
                    ).qtensor
                else:
                    qt = quantize_mxfp6(
                        w_f32,
                        rot_seed=int(rot_seed),
                        fusion_group=gid,
                        row_fisher=rf_dev,
                    )
                qt = MXTensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    rot_seed=qt.rot_seed,
                    bits=qt.bits,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                    mode=qt.mode,
                )
                s_val = 1.0
                r_seed_eff = int(qt.rot_seed)
                r_kind = "block_local_h32" if r_seed_eff != 0 else "none"
                r_blk = 32 if r_seed_eff != 0 else 1
                sq_mode = "none"
                folded_flag = False
            else:
                raise ValueError(f"Unsupported quantization mode: {q_mode}")

            frk1_tensors[pname] = qt
            if gid > 0:
                valid_fusion_members.setdefault(gid, []).append(pname)
            layer_specs.append(
                LayerQuantSpec(
                    name=pname,
                    mode=eff_mode,
                    fusion_group=gid,
                    s_global=s_val,
                    rotation_kind=r_kind,
                    rotation_block_size=r_blk,
                    rot_seed=r_seed_eff,
                    smoothquant_mode=sq_mode,
                    folded_into_norm=folded_flag,
                    max_batch_m=int(max_batch_m),
                )
            )
            continue

        # 7b. 3D packed MoE expert tensors `[E, N, K]` (e.g. Qwen4-35B-A3B `*.mlp.experts.{gate_up_proj,down_proj}`)
        if w.ndim == 3 and ".experts." in pname and (w.shape[2] % 32 == 0):
            e_cnt, n_out, k_in = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
            lidx_cur = _extract_layer_index(pname)
            is_fp8_moe = (lidx_cur in promoted_moe_fp8_layers) or (q_mode == FrankMode.FP8_BLK128)
            if is_fp8_moe:
                rec_3d = make_fp8_row_frk1_record(
                    pname,
                    w.reshape(e_cnt * n_out, k_in),
                    role="moe_packed_3d_l0_fp8" if (lidx_cur == 0 or lidx_cur == first_moe_li) else "moe_packed_3d_fp8",
                    extra_meta={"packed_3d_shape": [e_cnt, n_out, k_in]},
                    device=dev,
                )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                frk1_tensors[pname] = rec_3d
                continue
            # Layer-wise hybrid 3D MoE (`compact`): L0 FP8 + top-K sensitive layers NVFP4 + remaining interior Mode-C!
            if eff_allow_cold_mc and cold_moe_mode == "mode_c" and (lidx_cur not in compact_nvfp4_moe_layers):
                mc_3d_n16 = mixed_rate_n16_map.get(pname, eff_mc_n16)
                if calib_mode_norm == "full":
                    mc_3d = schur_replay_mode_c_quantize(
                        w.to(device=dev, dtype=torch.float32),
                        n16=mc_3d_n16,
                        clip_percentiles=compact_defaults.clip_percentiles,
                    ).slab
                else:
                    mc_3d = quantize_mode_c(w.to(device=dev, dtype=torch.float32), n16=mc_3d_n16)
                rec_mc = to_frk1_record(pname, mc_3d)
                rec_mc.extra_meta.update({"role": "moe_packed_3d_mode_c", "packed_3d_shape": [e_cnt, n_out, k_in]})
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                frk1_tensors[pname] = rec_mc
                continue
            if q_mode == FrankMode.MODE_M_MXFP4_H32:
                qt_3d_mx = quantize_mxfp4_3d_moe(w, rot_seed=int(rot_seed), device=dev)
                rec_mx = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    logical_shape=(e_cnt * n_out, k_in),
                    blobs=[
                        FRK1BlobSpec("w_packed", qt_3d_mx.w_packed, "weight", 4096),
                        FRK1BlobSpec("w_scales", qt_3d_mx.w_scales, "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=int(qt_3d_mx.rot_seed),
                    s_global=1.0,
                    group_size=32,
                    superblock_size=32,
                    extra_meta={
                        "bits": 4,
                        "role": "moe_packed_3d_mxfp4",
                        "packed_3d_shape": [e_cnt, n_out, k_in],
                    },
                )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if qt_3d_mx.rot_seed != 0 else "none",
                        rotation_block_size=32 if qt_3d_mx.rot_seed != 0 else 1,
                        rot_seed=int(qt_3d_mx.rot_seed),
                        max_batch_m=int(max_batch_m),
                    )
                )
                frk1_tensors[pname] = rec_mx
                continue
            qt_3d_nv = quantize_nvfp4_3d_moe(w, device=dev)
            rec_nv = FRK1TensorRecord(
                name=pname,
                mode=FrankMode.MODE_N_NVFP4,
                logical_shape=(e_cnt * n_out, k_in),
                blobs=[
                    FRK1BlobSpec("w_packed", qt_3d_nv.w_packed, "weight", 4096),
                    FRK1BlobSpec("w_scales", qt_3d_nv.w_scales, "scale", 128),
                ],
                fusion_group=0,
                rot_seed=0,
                s_global=float(qt_3d_nv.s_global),
                group_size=16,
                superblock_size=32,
                extra_meta={
                    "role": "moe_packed_3d_nvfp4",
                    "packed_3d_shape": [e_cnt, n_out, k_in],
                },
            )
            layer_specs.append(
                LayerQuantSpec(
                    name=pname,
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=0,
                    s_global=float(qt_3d_nv.s_global),
                    rotation_kind="none",
                    rotation_block_size=1,
                    rot_seed=0,
                    max_batch_m=int(max_batch_m),
                )
            )
            frk1_tensors[pname] = rec_nv
            continue

        # 8. Optionally quantize untied embed_tokens / vision linears under Q2 / Q2-XS (or >=40B MoE compact),
        #    and keep all remaining norms, biases, embeddings, non-32-div linears, int buffers raw-protected.
        if (
            (quantize_embed_tokens_opt or quantize_vision_linears_opt)
            and w.ndim == 2
            and (w.shape[1] % 32 == 0)
            and min(int(w.shape[0]), int(w.shape[1])) >= 32
        ):
            is_untied_emb = (
                quantize_embed_tokens_opt
                and embed_weight_name is not None
                and pname == embed_weight_name
                and not arch.tie_word_embeddings
            )
            is_vis_lin = (
                quantize_vision_linears_opt
                and (not offload_vision)
                and _is_vision_tensor(pname)
                and min(int(w.shape[0]), int(w.shape[1])) >= 64
                and "norm" not in pname.lower()
                and "patch_embed" not in pname.lower()
                and "pos_embed" not in pname.lower()
                and not _is_bf16_strict_spine(pname)
            )
            if is_untied_emb or is_vis_lin:
                if is_untied_emb and (not arch.is_moe) and preset_name == "q2-xs" and int(max_batch_m) < 32:
                    mc_emb = quantize_mode_c(w.to(device=dev, dtype=torch.float32), n16=130)
                    rec_emb = to_frk1_record(pname, mc_emb)
                    rec_emb.extra_meta["role"] = "dense_mlp_mode_c"
                    frk1_tensors[pname] = rec_emb
                    layer_specs.append(
                        LayerQuantSpec(
                            name=pname,
                            mode=FrankMode.MODE_C_SLAB,
                            fusion_group=0,
                            s_global=1.0,
                            rotation_kind="none",
                            rotation_block_size=1,
                            rot_seed=0,
                            is_local_b1_tier=True,
                            max_batch_m=min(int(max_batch_m), 16),
                            codec_family="mode_c",
                            target_mma="register_unpack",
                        )
                    )
                    continue
                gid_aux = name_to_gid.get(pname, 0) if is_vis_lin else 0
                sg_aux = group_s_global.get(gid_aux, None)
                qt_q2_aux = quantize_nvfp4(w.to(device=dev, dtype=torch.float32), s_global=sg_aux, fusion_group=gid_aux)
                qt_q2_aux = NVFP4Tensor(
                    w_packed=qt_q2_aux.w_packed.cpu(),
                    w_scales=qt_q2_aux.w_scales.cpu(),
                    s_global=qt_q2_aux.s_global,
                    shape=qt_q2_aux.shape,
                    fusion_group=gid_aux,
                    group_size=qt_q2_aux.group_size,
                    superblock_size=qt_q2_aux.superblock_size,
                )
                frk1_tensors[pname] = qt_q2_aux
                if gid_aux > 0:
                    valid_fusion_members.setdefault(gid_aux, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=gid_aux,
                        s_global=float(qt_q2_aux.s_global),
                        max_batch_m=int(max_batch_m),
                    )
                )
                continue

        role = "norm" if "norm" in pname.lower() else ("bias" if pname.endswith(".bias") else "raw_protected")
        save_dtype = (
            w.dtype
            if not w.is_floating_point()
            else (torch.float32 if role == "bias" else (w.dtype if w.dtype in (torch.float16, torch.bfloat16, torch.float32) else dtype))
        )
        frk1_tensors[pname] = make_raw_frk1_record(pname, w.to(save_dtype), role=role)

    # -------------------------------------------------------------------------
    # Step 7: Path B +0 B EOS/Tool Forward-KL Polish on Final Norm Scales
    # -------------------------------------------------------------------------
    polish_result: Optional[ForwardKLPolishResult] = None
    if (
        calib_mode_norm == "full"
        and h_bf16 is not None
        and h_bf16.shape[0] >= 2
        and arch.final_norm_name is not None
        and lm_head_weight_name is not None
        and lm_head_weight_name in frk1_tensors
        and polish_steps > 0
    ):
        fnorm_w_name = f"{arch.final_norm_name}.weight"
        if fnorm_w_name in frk1_tensors and isinstance(frk1_tensors[fnorm_w_name], FRK1TensorRecord):
            fnorm_w = frk1_tensors[fnorm_w_name].blobs[0].tensor.to(torch.float32)
            # Reconstruct pre-norm unit direction so optimizing continuous gamma is exact +0 B!
            unit_offset_fnorm = _uses_unit_offset_rmsnorm(arch.model_type)
            eff_gamma = (1.0 + fnorm_w) if unit_offset_fnorm else fnorm_w
            safe_gamma = torch.where(eff_gamma.abs() > 1e-6, eff_gamma, torch.ones_like(eff_gamma))
            h_unit = h_bf16 / safe_gamma.unsqueeze(0)
            lm_obj = frk1_tensors[lm_head_weight_name]
            if isinstance(lm_obj, ZipfMCKPVocab):
                lm_w_q = lm_obj.dequantize(dtype=torch.float32)
            else:
                from .zipf_mckp import _dequantize_signed_e4m3_rows

                bmap = {b.name: b.tensor for b in lm_obj.blobs}
                lm_w_q = _dequantize_signed_e4m3_rows(bmap["w_fp8"], bmap["w_scales"])
            eos_ids, tool_ids = _extract_tool_and_eos_ids(config, tokenizer, int(lm_w_q.shape[0]))
            polish_result = forward_kl_zero_byte_polish(
                forward_quant_hidden=lambda params: h_unit * params[0].unsqueeze(0),
                scale_params=[eff_gamma],
                h_bf16=h_bf16,
                lm_head_weight=lm_w_q,
                eos_token_ids=eos_ids,
                tool_token_ids=tool_ids,
                steps=int(polish_steps),
                lr=5e-3,
                damping=float(compact_defaults.forward_kl_damping),
                assistant_mask=None,
                allow_negative=unit_offset_fnorm,
            )
            pol_eff = polish_result.polished_scale_params[0].to(fnorm_w.dtype)
            polished_gamma = (pol_eff - 1.0) if unit_offset_fnorm else pol_eff
            # Keep exact FP32/BF16 norm scales (never binarized, R141)
            frk1_tensors[fnorm_w_name] = make_raw_frk1_record(
                fnorm_w_name,
                polished_gamma.to(dtype),
                role="norm_kl_polished",
            )

    # -------------------------------------------------------------------------
    # Step 8: Validate ALL 6 Non-Composition Laws + R141 Prefill Guard
    # -------------------------------------------------------------------------
    domain_spec = DomainPrecisionSpec(
        gdn_state_dtype="fp8_ef" if arch.is_hybrid_gdn else "bf16",
        gdn_state_error_feedback=True,
        router_dtype="fp32",
        k_proj_bias_dtype="fp32",
        drafter_dtype="bf16",
        drafter_params_millions=50.0,
    )
    verify_spec = VerifyPathSpec(
        m1_act_quant=act_quant_norm,
        m_verify_act_quant=act_quant_norm,
        m1_kernel_family="unified_fp32_acc",
        m_verify_kernel_family="unified_fp32_acc",
        m_verify_max=16,
        allow_digit_dpas_int16_in_verify=False,
        is_native_qat_checkpoint=eff_native_qat,
    )
    r141_spec = R141PrefillSpec(
        k_dim=max(arch.hidden_size, 1024),
        rotated_a8_prefill=(q_mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32)),
        act_quant_group_size=128,
        in_scales_dtype="fp16",
        folded_d_is_non_unit=folded_d_is_non_unit,
        in_scales_binarized=False,
    )
    frank_cfg = FrankConfig(
        layers=tuple(layer_specs),
        verify_path=verify_spec,
        domain_precision=domain_spec,
        fused_group_members=valid_fusion_members,
        r141_prefill=r141_spec,
    )
    validate_frank_config(frank_cfg)

    # -------------------------------------------------------------------------
    # Step 9: Write model.frk1, frank_manifest.json, config.json, tokenizer
    # -------------------------------------------------------------------------
    frk1_metadata: Dict[str, Any] = {
        "format": "FRK1",
        "quant_method": "frank",
        "preset": preset_name or "custom",
        "mode": q_mode.name,
        "mode_id": int(q_mode),
        "calib_mode": calib_mode_norm,
        "attn_precision": attn_prec_norm,
        "cold_moe_mode": cold_moe_mode,
        "act_quant": act_quant_norm,
        "native_qat": eff_native_qat,
        "native_quantization": native_q.to_dict(),
        "engram_ple_tables": engram_ple_meta,
        "rot_seed": int(rot_seed) if q_mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) else 0,
        "model_source": model_source_str,
        "model_type": arch.model_type,
        "architecture": {
            "num_layers": int(arch.num_layers),
            "hidden_size": int(arch.hidden_size),
            "num_q_heads": int(arch.num_q_heads),
            "num_kv_heads": int(arch.num_kv_heads),
            "head_dim": int(arch.head_dim),
            "vocab_size": int(arch.vocab_size),
            "tie_word_embeddings": bool(arch.tie_word_embeddings),
            "lm_head_name": arch.lm_head_name,
            "embed_tokens_name": arch.embed_tokens_name,
            "tied_embed_tokens_source": lm_head_weight_name if (arch.tie_word_embeddings and lm_head_weight_name) else None,
            "is_moe": bool(arch.is_moe),
            "is_hybrid_gdn": bool(arch.is_hybrid_gdn),
            "is_looped": bool(loop_layer_range is not None),
            "loop_config": {"core_start": loop_layer_range[0], "core_end": loop_layer_range[1], "num_passes": int(loop_num_passes)} if loop_layer_range is not None else None,
            "num_moe_routers": len(arch.moe_routers),
            "num_gdn_protected_modules": len(arch.gdn_protected_modules),
        },
        "fusion_groups": {str(k): list(v) for k, v in valid_fusion_members.items()},
        "k_proj_biases": k_proj_biases_meta,
        "absorbed_manifold_rv": absorbed_meta,
        "post_weight_quant_kv_calib_required": True,
        "calibration_order": ["frank_weights", "manifold_kv_scales", "unispec_online_distill"],
        "a8_activation_policy": {"dense": "dynamic_group_128", "moe": "dynamic_token"},
        "unispec_hot_vocab_ids": list(hot_vocab_ids) if hot_vocab_ids else [],
        "laws": {
            "all_6_verified": True,
            "domain_precision": {
                "gdn_state_dtype": domain_spec.gdn_state_dtype,
                "gdn_state_error_feedback": domain_spec.gdn_state_error_feedback,
                "router_dtype": domain_spec.router_dtype,
                "k_proj_bias_dtype": domain_spec.k_proj_bias_dtype,
                "drafter_dtype": domain_spec.drafter_dtype,
                "drafter_params_millions": domain_spec.drafter_params_millions,
            },
            "verify_path": {
                "m1_act_quant": verify_spec.m1_act_quant,
                "m_verify_act_quant": verify_spec.m_verify_act_quant,
                "m1_kernel_family": verify_spec.m1_kernel_family,
                "m_verify_kernel_family": verify_spec.m_verify_kernel_family,
                "m_verify_max": verify_spec.m_verify_max,
                "allow_digit_dpas_int16_in_verify": verify_spec.allow_digit_dpas_int16_in_verify,
                "is_native_qat_checkpoint": verify_spec.is_native_qat_checkpoint,
            },
            "r141_prefill": {
                "k_dim": r141_spec.k_dim,
                "rotated_a8_prefill": r141_spec.rotated_a8_prefill,
                "act_quant_group_size": r141_spec.act_quant_group_size,
                "in_scales_dtype": r141_spec.in_scales_dtype,
                "folded_d_is_non_unit": r141_spec.folded_d_is_non_unit,
                "in_scales_binarized": r141_spec.in_scales_binarized,
            },
        },
        "calibration_telemetry": {
            "feed_blocks_synthesized": len(feed_reports),
            "polish_applied": polish_result is not None,
            "polish_extra_bytes": 0,
            "polish_initial_kl": polish_result.initial_kl if polish_result else None,
            "polish_final_kl": polish_result.final_kl if polish_result else None,
        },
    }

    if compact_nvfp4_moe_layers:
        frk1_metadata["compact_nvfp4_moe_layers"] = sorted(compact_nvfp4_moe_layers)
    if vram_recipe_dict is not None:
        frk1_metadata["vram_recipe"] = vram_recipe_dict
    if offload_vision:
        frk1_metadata["offload_vision"] = True

    frk1_path = out_path / "model.frk1"
    byte_report = save_frk1(frk1_path, frk1_tensors, metadata=frk1_metadata)

    # Save config.json annotated with Frank quantization_config
    quant_config_dict = {
        "quant_method": "frank",
        "format": "FRK1",
        "preset": preset_name or "custom",
        "mode": q_mode.name,
        "attn_precision": attn_prec_norm,
        "cold_moe_mode": cold_moe_mode,
        "calib_mode": calib_mode_norm,
        "frk1_file": "model.frk1",
        "rot_seed": frk1_metadata["rot_seed"],
        "absorbed_manifold_rv": bool(absorbed_meta["enabled"]),
        "k_proj_bias_count": len(k_proj_biases_meta),
    }
    if config is not None and hasattr(config, "to_dict"):
        cfg_dict = copy.deepcopy(config.to_dict())
    else:
        cfg_dict = {
            "model_type": arch.model_type,
            "hidden_size": arch.hidden_size,
            "num_hidden_layers": arch.num_layers,
            "num_attention_heads": arch.num_q_heads,
            "num_key_value_heads": arch.num_kv_heads,
            "vocab_size": arch.vocab_size,
            "tie_word_embeddings": arch.tie_word_embeddings,
        }
    cfg_dict["quantization_config"] = quant_config_dict
    (out_path / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True), encoding="utf-8")

    # Save tokenizer files if present
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        try:
            tokenizer.save_pretrained(str(out_path))
        except Exception:
            pass
    # Copy VLM processor / generation / unindexed MTP / Mistral params+tekken files into output dir
    if isinstance(model_or_path, (str, Path)):
        import shutil
        from .arch_adapters import is_mistral_params_dir

        src_dir = Path(model_or_path)
        if src_dir.is_dir():
            extra_copy = [
                "preprocessor_config.json",
                "processor_config.json",
                "image_processor_config.json",
                "video_preprocessor_config.json",
                "generation_config.json",
                "chat_template.jinja",
            ]
            if (src_dir / "mtp.safetensors").is_file() and arch.model_type == "inkling2_loop":
                extra_copy.append("mtp.safetensors")
            if is_mistral_params_dir(src_dir):
                extra_copy.extend(["params.json", "tekken.json"])
            for fname in extra_copy:
                src_f = src_dir / fname
                dst_f = out_path / fname
                if src_f.is_file() and not dst_f.exists():
                    try:
                        shutil.copy2(src_f, dst_f)
                    except Exception:
                        pass

    wall_time = time.perf_counter() - t_start
    comp_ratio = (
        float(bf16_baseline_bytes) / float(byte_report.total_counted_bytes)
        if byte_report.total_counted_bytes > 0
        else 1.0
    )
    vram_savings = bf16_baseline_bytes - byte_report.total_counted_bytes

    manifest: Dict[str, Any] = {
        "format": "FRK1",
        "version": 1,
        "frk1_file": "model.frk1",
        "quantization_config": quant_config_dict,
        "wall_time_sec": round(wall_time, 4),
        "byte_accounting": {
            "preamble_bytes": byte_report.preamble_bytes,
            "header_json_bytes": byte_report.header_json_bytes,
            "header_padding_bytes": byte_report.header_padding_bytes,
            "weight_payload_bytes": byte_report.weight_payload_bytes,
            "scale_bytes": byte_report.scale_bytes,
            "meta_blob_bytes": byte_report.meta_blob_bytes,
            "blob_alignment_padding_bytes": byte_report.blob_alignment_padding_bytes,
            "total_counted_bytes": byte_report.total_counted_bytes,
            "logical_params": byte_report.logical_params,
            "effective_bpw": round(byte_report.effective_bpw, 4),
            "payload_plus_scales_bpw": round(byte_report.payload_plus_scales_bpw, 4),
            "bf16_baseline_bytes": bf16_baseline_bytes,
            "compression_ratio_vs_bf16": round(comp_ratio, 4),
            "vram_savings_bytes": vram_savings,
        },
        **{k: v for k, v in frk1_metadata.items() if k != "format"},
    }
    manifest_path = out_path / "frank_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = HFQuantizeReport(
        out_dir=out_path,
        frk1_path=frk1_path,
        manifest_path=manifest_path,
        mode=q_mode,
        calib_mode=calib_mode_norm,
        wall_time_sec=wall_time,
        byte_report=byte_report,
        bf16_baseline_bytes=bf16_baseline_bytes,
        compression_ratio=comp_ratio,
        vram_savings_bytes=vram_savings,
        absorbed_manifold_rv=absorbed_meta,
        k_proj_bias_layers=tuple(sorted(k_proj_biases_meta.keys())),
        unispec_hot_vocab_count=len(hot_vocab_ids or ()),
        feed_reports_count=len(feed_reports),
        polish_result=polish_result,
        manifest=manifest,
        skipped=False,
        skip_reason=None,
        native_quantization=native_q.to_dict(),
    )
    if verbose:
        print(report.format_summary())
    return report


# =============================================================================
# O(1 Layer) Safetensors Shard Streaming Quantizer (30B-70B in <4 GiB RAM/VRAM)
# =============================================================================

_SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def _available_host_ram_bytes() -> int:
    """Return available Linux host RAM in bytes from /proc/meminfo (fallback 16 GiB)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages) * int(psize)
    except (AttributeError, ValueError, OSError):
        pass
    return 16 * (1024 ** 3)


_MISTRAL_2D_EXPERT_RE = re.compile(r"^((?:layers|mtp_layers)\.\d+)\.experts\.(\d+)\.(w1|w2)\.weight$")


def _find_safetensors_index(model_dir: Path) -> Optional[Path]:
    """Return HF `model.safetensors.index.json` or Mistral `consolidated.safetensors.index.json`."""
    for fname in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        cand = model_dir / fname
        if cand.is_file():
            return cand
    return None


def _is_quant_aux_tensor(key: str) -> bool:
    """True for auxiliary pre-quantized scales/amax/denominators (never standalone FRK1 weights)."""
    return key.endswith(
        (
            ".weight_scale_inv",
            ".scale_inv",
            ".qscale_weight",
            ".weight_scale",
            ".weight_global_scale",
            ".weight_scale_2",
            "_weight_scale",
            "_weight_amax",
            "_weight_outer_scale_denominator",
        )
    )


def _detect_mistral_2d_expert_stacks(
    keys: Iterable[str],
) -> Dict[str, Dict[int, Dict[str, str]]]:
    """Group Mistral per-expert 2D keys (`layers.{i}.experts.{e}.{w1,w2}.weight`) into canonical
    stacked 3D targets (`layers.{i}.feed_forward.experts.{w1,w2}.weight`).
    """
    key_set = set(keys)
    stacks: Dict[str, Dict[int, Dict[str, str]]] = {}
    for k in key_set:
        m = _MISTRAL_2D_EXPERT_RE.match(k)
        if not m:
            continue
        prefix, eid_s, proj = m.group(1), m.group(2), m.group(3)
        if f"{prefix}.experts.{eid_s}.w3.weight" in key_set:
            continue
        canon = f"{prefix}.feed_forward.experts.{proj}.weight"
        stacks.setdefault(canon, {}).setdefault(int(eid_s), {})["weight"] = k
    return stacks


def _safetensors_disk_bytes(model_dir: Path) -> int:
    """Sum disk bytes of all safetensors shard files in `model_dir` (0 if none)."""
    if not model_dir.is_dir():
        return 0
    idx_path = _find_safetensors_index(model_dir)
    if idx_path is not None:
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map", {})
            shards = sorted(set(wmap.values()))
            total = 0
            for s in shards:
                sp = model_dir / s
                if sp.is_file():
                    total += sp.stat().st_size
            if total > 0:
                return total
        except Exception:
            pass
    return sum(p.stat().st_size for p in model_dir.glob("*.safetensors") if p.is_file())


def _should_auto_stream(
    model_or_path: Union[str, Path],
    *,
    calib_mode_norm: str,
    device: torch.device,
    max_ram_gib: Optional[float] = None,
) -> bool:
    """True when local safetensors checkpoint exceeds RAM/VRAM budget and should stream."""
    p = Path(model_or_path)
    if not p.is_dir():
        return False
    ckpt_bytes = _safetensors_disk_bytes(p)
    if ckpt_bytes <= 0:
        return False
    # Custom non-stock architectures / pre-quantized safetensors checkpoints route directly to streaming ingestion
    if (p / "params.json").is_file() and not (p / "config.json").is_file():
        return True
    if (p / "hf_quant_config.json").is_file():
        return True
    cfg_p = p / "config.json"
    if cfg_p.is_file():
        try:
            cfg_meta = json.loads(cfg_p.read_text(encoding="utf-8"))
            if str(cfg_meta.get("model_type", "")).lower() in ("inkling2_loop", "nemochonk"):
                return True
        except Exception:
            pass
    if max_ram_gib is not None:
        return ckpt_bytes > int(float(max_ram_gib) * (1024 ** 3))
    avail_ram = _available_host_ram_bytes()
    # Non-streaming holds full BF16 weights + working copies (~1.8x-2.2x disk bytes)
    if ckpt_bytes > int(0.45 * avail_ram):
        return True
    if calib_mode_norm == "full" and device.type == "cuda" and torch.cuda.is_available():
        try:
            total_vram = int(torch.cuda.get_device_properties(device).total_memory)
            if ckpt_bytes > int(0.65 * total_vram):
                return True
        except Exception:
            pass
    return False


def _resolve_local_safetensors_dir(model_or_path: Union[str, Path]) -> Path:
    """Return local checkpoint directory containing safetensors shards (downloads snapshot if HF repo ID)."""
    p = Path(model_or_path)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=str(model_or_path),
            allow_patterns=["*.safetensors", "*.json", "tokenizer*", "*.model", "*.txt"],
        )
        return Path(local_dir)
    except Exception as exc:
        raise FileNotFoundError(
            f"Streaming quantization requires a local safetensors directory or downloadable HF repo ID; "
            f"could not resolve {model_or_path!r}: {exc}"
        ) from exc


def _preserve_source_fp32_in_reader(name: str) -> bool:
    """True when a source F32 tensor must NOT be downcast to BF16 on read (Law-5 / scale safety)."""
    if _is_quant_aux_tensor(name):
        return True
    if classify_law5_spine_role(name) in ("fp32_spine", "fp16_or_fp32_k_bias", "gdp_gdn_recurrent"):
        return True
    lname = name.lower()
    return lname.endswith(".bias") or any(
        tok in lname
        for tok in (
            "attn_res",
            "cross_pass",
            "router_biases",
            "router_bias",
            "a_log",
            "dt_bias",
            "router",
            ".gate.weight",
            ".gate.bias",
            "_amax",
            "_denominator",
            "qscale_weight",
            "q_l2_clip",
            "rel_l2_clip",
        )
    )


class SafetensorsShardReader:
    """Header-only multi-shard safetensors index reader with cached handles & sliced O(1) loading."""

    def __init__(self, model_dir: Union[str, Path], *, max_open_handles: int = 4) -> None:
        from collections import OrderedDict
        import threading
        from safetensors import safe_open

        self.model_dir = Path(model_dir)
        self.weight_map: Dict[str, Path] = {}
        self.shapes: Dict[str, Tuple[int, ...]] = {}
        self.dtypes: Dict[str, str] = {}
        self.shards: List[Path] = []
        self.aliases: Dict[str, str] = {}  # logical_name -> physical_name (e.g. tied lm_head.weight)
        self._max_open_handles = max(1, int(max_open_handles))
        self._handle_lock = threading.Lock()
        self._handle_cache: "OrderedDict[Path, Any]" = OrderedDict()

        idx_path = _find_safetensors_index(self.model_dir)
        if idx_path is not None:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            raw_wmap = idx.get("weight_map", {})
            unique_shards = sorted(set(raw_wmap.values()))
            self.shards = [self.model_dir / s for s in unique_shards]
            for sp in self.shards:
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing safetensors shard referenced in index: {sp}")
                with safe_open(str(sp), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        sl = fh.get_slice(k)
                        self.weight_map[k] = sp
                        self.shapes[k] = tuple(int(d) for d in sl.get_shape())
                        self.dtypes[k] = str(sl.get_dtype())
        else:
            single = self.model_dir / "model.safetensors"
            shard_paths = [single] if single.is_file() else sorted(self.model_dir.glob("*.safetensors"))
            if not shard_paths:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            self.shards = shard_paths
            for sp in self.shards:
                with safe_open(str(sp), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        sl = fh.get_slice(k)
                        self.weight_map[k] = sp
                        self.shapes[k] = tuple(int(d) for d in sl.get_shape())
                        self.dtypes[k] = str(sl.get_dtype())

        self.total_disk_bytes = sum(sp.stat().st_size for sp in self.shards)
        self.total_param_bytes = sum(
            math.prod(self.shapes[k]) * _SAFETENSORS_DTYPE_BYTES.get(self.dtypes[k], 2)
            for k in self.weight_map
        )

    def _get_handle(self, sp: Path) -> Any:
        from safetensors import safe_open

        with self._handle_lock:
            fh = self._handle_cache.get(sp)
            if fh is not None:
                self._handle_cache.move_to_end(sp)
                return fh
            if len(self._handle_cache) >= self._max_open_handles:
                _, old_fh = self._handle_cache.popitem(last=False)
                try:
                    old_fh.__exit__(None, None, None)
                except Exception:
                    pass
            cm = safe_open(str(sp), framework="pt", device="cpu")
            fh = cm.__enter__()
            self._handle_cache[sp] = fh
            return fh

    def close(self) -> None:
        with self._handle_lock:
            for fh in self._handle_cache.values():
                try:
                    fh.__exit__(None, None, None)
                except Exception:
                    pass
            self._handle_cache.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def has_key(self, name: str) -> bool:
        return name in self.weight_map or name in self.aliases

    def shape_of(self, name: str) -> Tuple[int, ...]:
        phys = self.aliases.get(name, name)
        return self.shapes[phys]

    def dtype_of(self, name: str) -> str:
        phys = self.aliases.get(name, name)
        return self.dtypes[phys]

    def load_tensor_slice(
        self,
        name: str,
        slc: Any,
        *,
        target_dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Read ONLY a sliced subset of a tensor directly from disk via safetensors get_slice."""
        phys = self.aliases.get(name, name)
        sp = self.weight_map.get(phys)
        if sp is None:
            return None
        fp8_dtypes = tuple(
            dt
            for dt in (
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "float8_e4m3fnuz", None),
                getattr(torch, "float8_e5m2", None),
            )
            if dt is not None
        )
        fh = self._get_handle(sp)
        t = fh.get_slice(phys)[slc]
        if (
            target_dtype is not None
            and t.is_floating_point()
            and t.dtype not in fp8_dtypes
            and not (t.dtype == torch.float32 and _preserve_source_fp32_in_reader(name))
            and not _is_quant_aux_tensor(name)
        ):
            t = t.to(target_dtype)
        return t

    def load_tensors(
        self,
        names: Iterable[str],
        *,
        target_dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load ONLY the requested tensor keys from their respective shards onto CPU (cached handles)."""
        by_shard: Dict[Path, List[Tuple[str, str]]] = {}
        for logical in names:
            phys = self.aliases.get(logical, logical)
            if phys not in self.weight_map:
                continue
            by_shard.setdefault(self.weight_map[phys], []).append((logical, phys))

        fp8_dtypes = tuple(
            dt
            for dt in (
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "float8_e4m3fnuz", None),
                getattr(torch, "float8_e5m2", None),
            )
            if dt is not None
        )
        out: Dict[str, torch.Tensor] = {}
        for sp, pairs in by_shard.items():
            fh = self._get_handle(sp)
            for logical, phys in pairs:
                t = fh.get_tensor(phys)
                if (
                    target_dtype is not None
                    and t.is_floating_point()
                    and t.dtype not in fp8_dtypes
                    and not (t.dtype == torch.float32 and _preserve_source_fp32_in_reader(logical))
                    and not _is_quant_aux_tensor(logical)
                ):
                    t = t.to(target_dtype)
                out[logical] = t
        return out


def _detect_native_quant_from_safetensors(
    model_dir: Path,
    config: Any,
    reader: SafetensorsShardReader,
) -> NativeQuantInfo:
    """Detect native FP8, mixed pre-quantized (Inkling2 / Mistral / compressed-tensors), or FP4-QAT from headers."""
    qcfg = _extract_quant_config_dict(model_dir)
    if config is not None:
        cfg_qc = _extract_quant_config_dict(config)
        for ck, cv in cfg_qc.items():
            qcfg.setdefault(ck, cv)
    qmethod_raw = qcfg.get("quant_method") or qcfg.get("method") or qcfg.get("quant_algo") or qcfg.get("format")
    qmethod = str(qmethod_raw).strip().lower() if qmethod_raw else None

    blk_raw = qcfg.get("weight_block_size") or qcfg.get("block_size")
    blk_size: Tuple[int, int] = (128, 128)
    if isinstance(blk_raw, (list, tuple)) and len(blk_raw) == 2:
        blk_size = (int(blk_raw[0]), int(blk_raw[1]))
    elif isinstance(blk_raw, int) and blk_raw > 0:
        blk_size = (int(blk_raw), int(blk_raw))

    fp8_weights: List[str] = []
    fp4_weights: List[str] = []
    inferred_blk: Optional[Tuple[int, int]] = None
    has_qscale_weight = False
    has_modelopt_outer = False
    has_mxfp4_2d = False
    has_compressed_tensors = False

    for k, dt_str in reader.dtypes.items():
        if k.endswith(".qscale_weight"):
            has_qscale_weight = True
            continue
        if k.endswith("_weight_outer_scale_denominator"):
            has_modelopt_outer = True
            continue
        if k.endswith(".weight_packed") or k.endswith(".weight_global_scale"):
            has_compressed_tensors = True
            fp4_weights.append(k)
            continue
        if dt_str in ("F8_E4M3", "F8_E5M2"):
            fp8_weights.append(k)
            if (k.endswith(".weight") or k.endswith("_weight")) and inferred_blk is None:
                sc_key = (k[: -len(".weight")] + ".weight_scale_inv") if k.endswith(".weight") else (k + "_scale")
                if sc_key not in reader.shapes and k.endswith(".weight"):
                    sc_key = k[: -len(".weight")] + ".qscale_weight"
                if sc_key in reader.shapes and len(reader.shapes[k]) >= 2 and len(reader.shapes[sc_key]) >= 2:
                    wn, wk = reader.shapes[k][-2], reader.shapes[k][-1]
                    sn, sk = reader.shapes[sc_key][-2], reader.shapes[sc_key][-1]
                    if sn > 0 and sk > 0:
                        inferred_blk = (max(1, (wn + sn - 1) // sn), max(1, (wk + sk - 1) // sk))
        elif dt_str == "U8" and not _is_quant_aux_tensor(k):
            if k.endswith(".weight") and f"{k[: -len('.weight')]}.weight_scale" in reader.weight_map:
                has_mxfp4_2d = True
                fp4_weights.append(k)
            elif (k + "_scale") in reader.weight_map and (k + "_outer_scale_denominator") in reader.weight_map:
                has_modelopt_outer = True
                fp4_weights.append(k)

    if blk_raw is None and inferred_blk is not None:
        blk_size = inferred_blk

    qcfg_str = json.dumps(qcfg, default=str).lower() if qcfg else ""
    src_fmts: List[str] = []
    if has_modelopt_outer or has_compressed_tensors or "nvfp4" in qcfg_str:
        src_fmts.append("nvfp4")
    if has_mxfp4_2d or "mxfp4" in qcfg_str or qcfg.get("experts_fake_quant") == "mxfp4":
        src_fmts.append("mxfp4")
    if len(fp8_weights) > 0 or has_qscale_weight or "mxfp8" in qcfg_str or qcfg.get("quantization"):
        src_fmts.append("mxfp8")

    is_mixed = bool(
        qmethod in ("inkling2", "mistral_mixed")
        or len(src_fmts) >= 2
        or has_modelopt_outer
        or has_mxfp4_2d
        or has_qscale_weight
        or (has_compressed_tensors and len(fp8_weights) > 0)
        or (qmethod == "compressed-tensors" and ("config_groups" in qcfg))
    )
    if is_mixed:
        return NativeQuantInfo(
            kind="mixed_prequantized",
            quant_method=qmethod or "mixed_prequantized",
            is_native_fp8=("mxfp8" in src_fmts or len(fp8_weights) > 0),
            is_native_fp4_qat=False,
            is_native_qat_checkpoint=False,
            is_mixed_prequantized=True,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=tuple(fp4_weights),
            source_formats=tuple(src_fmts),
        )

    is_fp4_cfg = bool(
        (qmethod is not None and any(tok in qmethod for tok in ("nvfp4", "mxfp4", "fp4", "modelopt_fp4", "compressed-tensors")))
        and (
            qmethod in ("nvfp4", "mxfp4", "fp4", "modelopt_fp4")
            or "fp4" in qcfg_str
            or "e2m1" in qcfg_str
        )
    )
    if is_fp4_cfg or len(fp4_weights) > 0:
        return NativeQuantInfo(
            kind="native_fp4_qat",
            quant_method=qmethod or "fp4_qat",
            is_native_fp8=False,
            is_native_fp4_qat=True,
            is_native_qat_checkpoint=True,
            is_mixed_prequantized=False,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=tuple(fp4_weights),
            source_formats=tuple(src_fmts) if src_fmts else ("nvfp4",),
        )

    is_fp8_cfg = bool(
        (qmethod is not None and ("fp8" in qmethod))
        or (qcfg.get("fmt") in ("e4m3", "e4m3fn", "float8_e4m3fn"))
    )
    if is_fp8_cfg or len(fp8_weights) > 0:
        is_block = (blk_raw is not None) or (inferred_blk is not None)
        return NativeQuantInfo(
            kind="native_fp8_block" if is_block else "native_fp8",
            quant_method=qmethod or "fp8",
            is_native_fp8=True,
            is_native_fp4_qat=False,
            is_native_qat_checkpoint=bool(qcfg.get("is_qat", False)),
            is_mixed_prequantized=False,
            weight_block_size=blk_size,
            native_fp8_weights=tuple(fp8_weights),
            native_fp4_weights=(),
            source_formats=("fp8",),
        )
    return NativeQuantInfo(kind="none", quant_method=qmethod)


def _detect_architecture_from_safetensors(
    config: Any,
    reader: SafetensorsShardReader,
) -> DetectedHFArchitecture:
    """Detect HF model architecture strictly from config + safetensors headers (0 weight bytes loaded)."""
    text_cfg = getattr(config, "text_config", None) or config
    model_type = str(getattr(config, "model_type", None) or getattr(text_cfg, "model_type", "unknown")).lower()
    hidden_size = int(getattr(text_cfg, "hidden_size", 0) or getattr(text_cfg, "n_embd", 0) or 0)
    num_q_heads = int(getattr(text_cfg, "num_attention_heads", 0) or getattr(text_cfg, "n_head", 0) or 0)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 0) or num_q_heads)
    head_dim = int(getattr(text_cfg, "head_dim", 0) or (hidden_size // num_q_heads if num_q_heads else 0))
    vocab_size = int(getattr(text_cfg, "vocab_size", 0) or 0)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or getattr(text_cfg, "n_layer", 0) or 0)

    all_keys = sorted(reader.weight_map.keys())
    param_keys = [k for k in all_keys if not _is_quant_aux_tensor(k)]
    mistral_stacks = _detect_mistral_2d_expert_stacks(param_keys)
    mistral_2d_expert_keys = {
        v["weight"]
        for eid_map in mistral_stacks.values()
        for v in eid_map.values()
        if "weight" in v
    }
    all_mod_names = sorted({k.rsplit(".", 1)[0] for k in param_keys if "." in k})

    lm_head_name: Optional[str] = None
    embed_tokens_name: Optional[str] = None
    final_norm_name: Optional[str] = None

    for k in param_keys:
        if not k.endswith(".weight"):
            continue
        mod_name = k[: -len(".weight")]
        leaf = mod_name.rsplit(".", 1)[-1]
        sh = reader.shapes[k]
        if len(sh) == 2 and leaf in ("lm_head", "output", "embed_out", "unembed"):
            lm_head_name = mod_name
            vocab_size = int(sh[0])
            hidden_size = int(sh[1])
        elif len(sh) == 2 and leaf in ("embed_tokens", "wte", "tok_embeddings", "word_embeddings", "embed"):
            embed_tokens_name = mod_name
            vocab_size = int(sh[0])
            hidden_size = int(sh[1])

    for cand in (
        "model.llm.norm",
        "model.language_model.norm",
        "model.norm",
        "transformer.ln_f",
        "model.final_layernorm",
        "backbone.norm_f",
        "norm",
    ):
        if f"{cand}.weight" in reader.weight_map:
            final_norm_name = cand
            break

    tie_cfg = bool(getattr(text_cfg, "tie_word_embeddings", getattr(config, "tie_word_embeddings", False)))
    tie_word_embeddings = False
    if embed_tokens_name is not None:
        if lm_head_name is None and tie_cfg:
            # Standard HF tied-weight safetensors checkpoint omits lm_head.weight; alias to embed_tokens!
            lm_head_name = "lm_head"
            reader.aliases["lm_head.weight"] = f"{embed_tokens_name}.weight"
            tie_word_embeddings = True
        elif lm_head_name is not None and tie_cfg:
            if reader.shapes[f"{lm_head_name}.weight"] == reader.shapes[f"{embed_tokens_name}.weight"]:
                tie_word_embeddings = True

    moe_routers: List[str] = []
    moe_experts_by_block: Dict[str, Dict[int, List[str]]] = {}
    gdn_protected_modules: List[str] = []
    engram_ple_modules: List[str] = []
    k_proj_biases: List[Tuple[str, int]] = []
    quantizable_linears: List[str] = []
    by_parent: Dict[str, Dict[str, str]] = {}
    max_layer_idx = -1
    has_3d_experts = bool(mistral_stacks)

    def _is_router_name(mname: str) -> bool:
        lname = mname.lower()
        leaf = lname.rsplit(".", 1)[-1]
        if "router" in lname or "block_sparse_moe.gate" in lname or "moe.gate" in lname:
            return True
        if leaf == "gate":
            prefix = mname.rsplit(".", 1)[0] if "." in mname else ""
            if prefix and any(
                n.startswith(prefix + ".experts") or n.startswith(prefix + ".feed_forward.experts")
                for n in all_mod_names
            ):
                return True
        return False

    def _is_gdp_parent_st(parent_prefix: str) -> bool:
        if _is_gdn_or_recurrent(parent_prefix):
            return True
        return any(
            f"{parent_prefix}.{kw}.weight" in reader.weight_map
            for kw in ("q_conv1d", "k_conv1d", "v_conv1d", "w_beta", "w_decay", "wo_gate")
        )

    for k in param_keys:
        if _is_vision_tensor(k):
            continue
        lidx = _extract_layer_index(k)
        if lidx is not None:
            max_layer_idx = max(max_layer_idx, lidx)

        if k.endswith(".bias"):
            mod_name = k[: -len(".bias")]
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in ("k_proj", "key"):
                k_proj_biases.append((k, lidx if lidx is not None else 0))
            continue

        if k in mistral_2d_expert_keys:
            continue

        if k.endswith(".weight_packed"):
            mod_name = k[: -len(".weight_packed")]
        elif k.endswith(".weight"):
            mod_name = k[: -len(".weight")]
        else:
            if ".experts." in k and len(reader.shapes[k]) == 3:
                has_3d_experts = True
            if _is_gdn_or_recurrent(k):
                gdn_protected_modules.append(k)
            continue
        sh = reader.shapes[k]
        if len(sh) == 3 and ".experts." in mod_name:
            has_3d_experts = True

        if _is_engram_or_ple(mod_name) and len(sh) == 2:
            engram_ple_modules.append(mod_name)
            continue

        parent_p, _, _ = mod_name.rpartition(".")
        if (_is_gdn_or_recurrent(mod_name) or _is_gdp_parent_st(parent_p)) and len(sh) in (2, 3):
            gdn_protected_modules.append(mod_name)

        if len(sh) == 2 and _is_router_name(mod_name):
            moe_routers.append(mod_name)
            continue

        if len(sh) == 2 and mod_name != embed_tokens_name:
            parent, _, leaf = mod_name.rpartition(".")
            by_parent.setdefault(parent, {})[leaf] = mod_name

            if not _is_shared_expert(mod_name):
                eidx = _extract_expert_index(mod_name)
                if eidx is not None:
                    block_prefix = mod_name.split(f".experts.{eidx}.")[0]
                    moe_experts_by_block.setdefault(block_prefix, {}).setdefault(eidx, []).append(mod_name)

            if (
                mod_name != lm_head_name
                and not (_is_gdn_or_recurrent(mod_name) or _is_gdp_parent_st(parent))
                and not _is_hyper_conn_or_residual_mixer(mod_name)
            ):
                quantizable_linears.append(mod_name)

    if max_layer_idx >= 0 and (num_layers == 0 or (max_layer_idx + 1) < num_layers):
        num_layers = max_layer_idx + 1

    fusion_groups: Dict[int, List[str]] = {}
    group_preceding_norm: Dict[int, str] = {}
    vo_pairs: List[Tuple[int, str, str]] = []
    mla_groups: List[Dict[str, str]] = []
    next_gid = 1
    norm_claim_count: Dict[str, int] = {}

    def _find_preceding_norm(parent_prefix: str, kind: str) -> Optional[str]:
        layer_prefix = parent_prefix.rsplit(".", 1)[0] if "." in parent_prefix else ""
        candidates = (
            ("input_layernorm", "ln_1", "attn_norm", "attention_norm", "operator_norm")
            if kind == "qkv"
            else ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2", "ffn_norm", "mlp_norm")
        )
        for cand in candidates:
            full = f"{layer_prefix}.{cand}.weight" if layer_prefix else f"{cand}.weight"
            if full in reader.shapes and len(reader.shapes[full]) == 1:
                return full
        return None

    for parent, leaves in sorted(by_parent.items()):
        if _is_gdp_parent_st(parent):
            continue

        qkv_keys = [k for k in ("q_proj", "k_proj", "v_proj") if k in leaves]
        if len(qkv_keys) < 2:
            qkv_keys = [k for k in ("wq", "wk", "wv") if k in leaves]
        if len(qkv_keys) < 2:
            qkv_keys = [k for k in ("wq_du", "wk_dv", "wv_dv") if k in leaves]
        if len(qkv_keys) >= 2:
            members = [f"{leaves[k]}.weight" for k in qkv_keys if f"{leaves[k]}.weight" in reader.shapes]
            if len(members) >= 2:
                k_dims = {reader.shapes[m][1] for m in members}
                if len(k_dims) == 1:
                    gid = next_gid
                    next_gid += 1
                    fusion_groups[gid] = members
                    pnorm = _find_preceding_norm(parent, "qkv")
                    if pnorm is not None:
                        norm_claim_count[pnorm] = norm_claim_count.get(pnorm, 0) + 1
                        group_preceding_norm[gid] = pnorm

        vo_pair_keys = ("v_proj", "o_proj") if ("v_proj" in leaves and "o_proj" in leaves) else (
            ("wv", "wo") if ("wv" in leaves and "wo" in leaves) else None
        )
        if (
            vo_pair_keys is not None
            and "gate_proj" not in leaves
            and "output_gate_proj" not in leaves
            and f"{leaves[vo_pair_keys[0]]}.weight" in reader.shapes
            and f"{leaves[vo_pair_keys[1]]}.weight" in reader.shapes
        ):
            v_sh = reader.shapes[f"{leaves[vo_pair_keys[0]]}.weight"]
            o_sh = reader.shapes[f"{leaves[vo_pair_keys[1]]}.weight"]
            lidx = _extract_layer_index(parent)
            if head_dim > 0 and num_q_heads > 0 and num_kv_heads > 0:
                if v_sh[0] == num_kv_heads * head_dim and o_sh[1] == num_q_heads * head_dim:
                    vo_pairs.append((lidx if lidx is not None else len(vo_pairs), leaves[vo_pair_keys[0]], leaves[vo_pair_keys[1]]))

        if ("w_dkv" in leaves or "kv_a_proj_with_mqa" in leaves) and "w_uk" in leaves and "w_uv" in leaves:
            dkv_name = leaves.get("w_dkv") or leaves["kv_a_proj_with_mqa"]
            mla_entry = {
                "parent": parent,
                "w_dkv": dkv_name,
                "w_uk": leaves["w_uk"],
                "w_uv": leaves["w_uv"],
            }
            ln_cand = f"{parent}.kv_a_layernorm"
            if f"{ln_cand}.weight" in reader.weight_map:
                mla_entry["kv_a_layernorm"] = ln_cand
            mla_groups.append(mla_entry)

        gu_pair = None
        if "gate_proj" in leaves and "up_proj" in leaves:
            gu_pair = ("gate_proj", "up_proj")
        elif "w1" in leaves and "w3" in leaves:
            gu_pair = ("w1", "w3")
        if gu_pair is not None:
            members = [f"{leaves[gu_pair[0]]}.weight", f"{leaves[gu_pair[1]]}.weight"]
            k_dims = {reader.shapes[m][1] for m in members}
            if len(k_dims) == 1:
                gid = next_gid
                next_gid += 1
                fusion_groups[gid] = members
                if _extract_expert_index(parent) is None:
                    pnorm = _find_preceding_norm(parent, "mlp")
                    if pnorm is not None:
                        norm_claim_count[pnorm] = norm_claim_count.get(pnorm, 0) + 1
                        group_preceding_norm[gid] = pnorm

    for gid in list(group_preceding_norm.keys()):
        if norm_claim_count.get(group_preceding_norm[gid], 0) > 1:
            del group_preceding_norm[gid]

    return DetectedHFArchitecture(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_word_embeddings,
        lm_head_name=lm_head_name,
        embed_tokens_name=embed_tokens_name,
        final_norm_name=final_norm_name,
        fusion_groups=fusion_groups,
        group_preceding_norm=group_preceding_norm,
        k_proj_biases=k_proj_biases,
        vo_pairs=vo_pairs,
        mla_groups=mla_groups,
        moe_routers=moe_routers,
        moe_experts_by_block=moe_experts_by_block,
        gdn_protected_modules=gdn_protected_modules,
        engram_ple_modules=engram_ple_modules,
        quantizable_linears=quantizable_linears,
        is_moe=(len(moe_routers) > 0 or len(moe_experts_by_block) > 0 or has_3d_experts),
        is_hybrid_gdn=(len(gdn_protected_modules) > 0),
    )


def _instantiate_streaming_rotary(meta_base: nn.Module, config: Any, dev: torch.device) -> Optional[nn.Module]:
    rot_meta = getattr(meta_base, "rotary_emb", None)
    if rot_meta is None:
        return None
    rot_cls = type(rot_meta)
    try:
        return rot_cls(config=config, device=dev).eval()
    except TypeError:
        try:
            return rot_cls(config=config).to(dev).eval()
        except Exception:
            return None


def _run_streaming_decoder_layer_forward(
    meta_layer: nn.Module,
    layer_prefix: str,
    layer_params: Mapping[str, torch.Tensor],
    hidden_list: List[torch.Tensor],
    rotary_emb: Optional[nn.Module],
    target_linear_names: Sequence[str],
    dev: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
    max_tokens_per_layer: int = 2048,
) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
    """Materialize ONE decoder layer on `dev`, run block-to-block calibration forward, and free it."""
    lmod = copy.deepcopy(meta_layer).to_empty(device=dev).to(dtype=dtype).eval()
    sub_sd: Dict[str, torch.Tensor] = {}
    prefix_dot = layer_prefix + "."
    for pname, tensor in layer_params.items():
        if pname.startswith(prefix_dot):
            local_k = pname[len(prefix_dot) :]
            if tensor.is_floating_point():
                sub_sd[local_k] = tensor.detach().to(device=dev, dtype=dtype)
            else:
                sub_sd[local_k] = tensor.detach().to(device=dev)
    assigned_keys = set(sub_sd.keys())
    lmod.load_state_dict(sub_sd, strict=False, assign=True)
    del sub_sd

    # Guard against uninitialized `to_empty` garbage (NaN/Inf) on any checkpoint-omitted params/buffers
    with torch.no_grad():
        for pname_m, p_m in lmod.named_parameters():
            if pname_m not in assigned_keys:
                if "norm" in pname_m.lower() or "scale" in pname_m.lower():
                    p_m.fill_(1.0)
                else:
                    p_m.zero_()
        for bname_m, b_m in lmod.named_buffers():
            if bname_m not in assigned_keys and b_m is not None and b_m.is_floating_point():
                if not torch.isfinite(b_m).all():
                    b_m.zero_()

    # Re-initialize any leftover meta buffers (e.g. non-persistent inv_freq inside a layer)
    from .hf_loader import _reinit_nonpersistent_meta_buffers

    _reinit_nonpersistent_meta_buffers(lmod, dev)

    x_bufs: Dict[str, List[torch.Tensor]] = {n: [] for n in target_linear_names}
    handles = []
    local_mods = dict(lmod.named_modules())

    def _make_hook(full_name: str):
        def _hook(_mod, inp, _out):
            if inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim >= 2:
                x_bufs[full_name].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to("cpu", dtype=torch.float32))
        return _hook

    for full_name in target_linear_names:
        if full_name.startswith(prefix_dot):
            local_name = full_name[len(prefix_dot) :]
            if local_name in local_mods:
                handles.append(local_mods[local_name].register_forward_hook(_make_hook(full_name)))

    fwd_params = inspect.signature(lmod.forward).parameters
    next_hidden: List[torch.Tensor] = []
    try:
        with torch.no_grad():
            for h_cpu in hidden_list:
                h_in = h_cpu.to(device=dev, dtype=dtype)
                seq_len = int(h_in.shape[1])
                pos_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
                kwargs: Dict[str, Any] = {}
                if "position_ids" in fwd_params:
                    kwargs["position_ids"] = pos_ids
                if "use_cache" in fwd_params:
                    kwargs["use_cache"] = False
                if "position_embeddings" in fwd_params and rotary_emb is not None:
                    kwargs["position_embeddings"] = rotary_emb(h_in, pos_ids)
                if "attention_mask" in fwd_params:
                    if attn_impl == "eager":
                        mask = torch.triu(
                            torch.full((1, 1, seq_len, seq_len), torch.finfo(dtype).min, device=dev, dtype=dtype),
                            diagonal=1,
                        )
                        kwargs["attention_mask"] = mask
                    else:
                        kwargs["attention_mask"] = None
                out = lmod(h_in, **kwargs)
                h_out = out[0] if isinstance(out, tuple) else out
                next_hidden.append(h_out.detach().to("cpu"))
    finally:
        for h in handles:
            h.remove()
        del lmod

    x_ref_layer: Dict[str, torch.Tensor] = {}
    for full_name, chunks in x_bufs.items():
        if chunks:
            cat = torch.cat(chunks, dim=0)
            if cat.shape[0] > max_tokens_per_layer:
                cat = cat[:max_tokens_per_layer]
            x_ref_layer[full_name] = cat
    return next_hidden, x_ref_layer


def quantize_hf_model_streaming(
    model_or_path: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    preset: Optional[str] = None,
    mode: Optional[Union[FrankMode, str]] = None,
    calib_mode: Optional[str] = None,
    attn_precision: Optional[str] = None,
    act_quant: str = "bf16",
    native_qat: bool = False,
    force_requant: bool = False,
    absorb_manifold_kv: bool = False,
    rv_seed: int = 42,
    unispec_hot_vocab: Optional[Union[str, Path, Sequence[int], torch.Tensor]] = None,
    allow_cold_mode_c: Optional[bool] = None,
    cold_mode_c_n16: Optional[int] = None,
    hot_expert_fraction: float = 0.5,
    max_batch_m: int = 16,
    rot_seed: int = 1337,
    calib_data: Optional[Union[str, Path]] = None,
    calib_texts: Optional[Sequence[str]] = None,
    calib_input_ids: Optional[torch.Tensor] = None,
    calib_max_samples: int = 8,
    calib_seq_len: int = 128,
    polish_steps: int = 40,
    device: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    tokenizer: Any = None,
    use_zipf_mckp: bool = True,
    compensator_rank: Optional[int] = None,
    target_vram_gb: Optional[float] = None,
    target_ctx: Optional[int] = None,
    offload_vision: Optional[bool] = None,
    fisher_fp8_frac: Optional[float] = None,
    calib_cache: Optional[Union[str, Path]] = None,
    transcode: Optional[bool] = None,
    skip_native_fp4: bool = False,
    mixed_rate_bpw: Optional[float] = None,
    _resolved_vram_recipe: Optional[Dict[str, Any]] = None,
    max_ram_gib: Optional[float] = None,
    verbose: bool = True,
    _peak_tracker: Optional[Dict[str, int]] = None,
) -> HFQuantizeReport:
    """Layer-by-layer safetensors shard streaming quantizer (O(1 layer) RAM/VRAM).

    Reads `model.safetensors.index.json` (or single `model.safetensors`) via
    `safetensors.safe_open`, loading and quantizing one transformer layer at a time
    and streaming quantized payloads directly to `StreamingFRK1Writer`. Never
    instantiates the full BF16 model in RAM or VRAM, enabling 30B-70B models to
    quantize cleanly in <4 GiB peak RAM/VRAM with bit-exact parity vs `quantize_hf_model()`.
    """
    t_start = time.perf_counter()

    eff_calib_texts: Optional[Sequence[str]] = calib_texts
    if calib_data is not None:
        eff_calib_texts = load_calib_texts_from_file(calib_data, max_samples=max(1, int(calib_max_samples)))
        if calib_mode is None:
            calib_mode = "full"

    preset_name: Optional[str] = None
    cold_moe_mode = "mode_c"
    protect_edge_mlp_mxfp6 = False
    elevate_down_proj_fisher = False
    default_comp_rank = 0
    lm_head_policy = "zipf_3tier"
    compact_nvfp4_k = 0
    eff_dense_mc_n16 = 48

    if preset is not None:
        preset_name = str(preset).strip().lower()
        if preset_name not in QUANTIZE_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(QUANTIZE_PRESETS)}")
        pspec = QUANTIZE_PRESETS[preset_name]
        eff_mode_arg: Union[FrankMode, str] = pspec["base_mode"] if mode is None else mode
        eff_calib_arg = str(pspec["default_calib_mode"]) if calib_mode is None else calib_mode
        eff_attn_arg = str(pspec["attn_precision"]) if attn_precision is None else attn_precision
        cold_moe_mode = str(pspec["cold_moe_mode"])
        protect_edge_mlp_mxfp6 = bool(pspec["protect_edge_mlp_mxfp6"])
        elevate_down_proj_fisher = bool(pspec["elevate_down_proj_fisher"])
        default_comp_rank = int(pspec.get("default_compensator_rank", 0))
        lm_head_policy = str(pspec["lm_head_policy"])
        compact_nvfp4_k = int(pspec.get("compact_nvfp4_layers", 0))
        eff_allow_cold_mc = bool(pspec["allow_cold_mode_c"]) if allow_cold_mode_c is None else bool(allow_cold_mode_c)
        eff_mc_n16 = int(pspec.get("cold_mode_c_n16", 48)) if cold_mode_c_n16 is None else int(cold_mode_c_n16)
        eff_dense_mc_n16 = int(pspec.get("dense_mode_c_n16", 48)) if cold_mode_c_n16 is None else int(cold_mode_c_n16)
    else:
        eff_mode_arg = FrankMode.MODE_N_NVFP4 if mode is None else mode
        eff_calib_arg = "online" if calib_mode is None else calib_mode
        eff_attn_arg = "elevated" if attn_precision is None else attn_precision
        eff_allow_cold_mc = False if allow_cold_mode_c is None else bool(allow_cold_mode_c)
        eff_mc_n16 = 48 if cold_mode_c_n16 is None else int(cold_mode_c_n16)
        eff_dense_mc_n16 = 48 if cold_mode_c_n16 is None else int(cold_mode_c_n16)

    eff_comp_rank_cfg = default_comp_rank if compensator_rank is None else max(0, int(compensator_rank))
    explicit_comp_rank = compensator_rank is not None

    q_mode = _resolve_mode_arg(eff_mode_arg)
    is_q2_preset = preset_name in ("q2", "ultra-compact", "q2-xs")
    is_compact_or_q2 = (preset_name == "compact") or is_q2_preset
    quantize_embed_tokens_opt = bool(QUANTIZE_PRESETS[preset_name].get("quantize_embed_tokens", False)) if preset_name else False
    quantize_vision_linears_opt = bool(QUANTIZE_PRESETS[preset_name].get("quantize_vision_linears", False)) if preset_name else False
    calib_mode_norm = str(eff_calib_arg).strip().lower()
    if calib_mode_norm not in ("online", "full"):
        raise ValueError(f"calib_mode must be 'online' or 'full', got {eff_calib_arg!r}")
    attn_prec_norm = str(eff_attn_arg).strip().lower()
    if attn_prec_norm not in ("elevated", "mxfp6", "fp8", "bf16", "nvfp4", "mode_c", "same"):
        raise ValueError(
            f"attn_precision must be 'elevated', 'mxfp6', 'fp8', 'bf16', 'nvfp4', 'mode_c', or 'same', got {eff_attn_arg!r}"
        )
    act_quant_norm = str(act_quant).strip().lower()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    model_dir = _resolve_local_safetensors_dir(model_or_path)
    model_source_str = str(model_or_path)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PretrainedConfig
    from .arch_adapters import (
        MistralParamsAdapter,
        build_inkling2_loop_skeleton,
        build_mistral5_nano_skeleton,
        is_mistral_params_dir,
    )

    is_mistral_params = is_mistral_params_dir(model_dir)
    mistral_spec = None
    if is_mistral_params:
        mistral_spec = MistralParamsAdapter.parse(model_dir)
        raw_cfg_json = MistralParamsAdapter.to_hf_config_dict(mistral_spec)
        config = MistralParamsAdapter.to_pretrained_config(mistral_spec)
    else:
        cfg_json_path = Path(model_dir) / "config.json"
        raw_cfg_json = json.loads(cfg_json_path.read_text(encoding="utf-8")) if cfg_json_path.is_file() else {}
        if str(raw_cfg_json.get("model_type", "")).lower() == "inkling2_loop" and "text_config" not in raw_cfg_json:
            config = PretrainedConfig.from_dict(raw_cfg_json)
        else:
            try:
                config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
                raw_cfg_json = None
            except Exception:
                config = PretrainedConfig.from_dict(raw_cfg_json)
                if "text_config" in raw_cfg_json and isinstance(raw_cfg_json["text_config"], dict):
                    config.text_config = PretrainedConfig.from_dict(raw_cfg_json["text_config"])
    if tokenizer is None:
        if is_mistral_params and (model_dir / "tekken.json").is_file() and not (model_dir / "tokenizer.json").is_file():
            tokenizer = None
        else:
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            except Exception:
                tokenizer = None

    reader = SafetensorsShardReader(model_dir)
    native_q = _detect_native_quant_from_safetensors(model_dir, config, reader)
    transcode_active = (
        act_quant_norm == "bf16"
        and (
            (native_q.is_mixed_prequantized and (transcode is not False) and not skip_native_fp4)
            or (native_q.is_native_fp4_qat and (transcode is True) and not skip_native_fp4)
            or (bool(force_requant) and (native_q.is_mixed_prequantized or native_q.is_native_fp4_qat))
        )
    )
    if transcode_active and not native_q.transcoded:
        native_q = NativeQuantInfo(
            kind=native_q.kind,
            quant_method=native_q.quant_method,
            is_native_fp8=native_q.is_native_fp8,
            is_native_fp4_qat=native_q.is_native_fp4_qat,
            is_native_qat_checkpoint=native_q.is_native_qat_checkpoint,
            is_mixed_prequantized=native_q.is_mixed_prequantized,
            transcoded=True,
            weight_block_size=native_q.weight_block_size,
            native_fp8_weights=native_q.native_fp8_weights,
            native_fp4_weights=native_q.native_fp4_weights,
            source_formats=native_q.source_formats,
        )
    eff_native_qat = bool(native_qat) or bool(native_q.is_native_qat_checkpoint)

    if not force_requant and not transcode_active and (
        native_q.is_native_fp4_qat or (native_q.is_mixed_prequantized and skip_native_fp4)
    ):
        skip_msg = (
            f"Checkpoint {model_source_str!r} is already native FP4-QAT ({native_q.quant_method}); "
            "skipping re-quantization to avoid double-quantization loss (pass --force-requant to override)."
        )
        warnings.warn(skip_msg, UserWarning, stacklevel=2)
        manifest = {
            "format": "FRK1",
            "skipped": True,
            "skip_reason": skip_msg,
            "native_qat": True,
            "is_native_qat_checkpoint": True,
            "native_quantization": native_q.to_dict(),
            "model_source": model_source_str,
        }
        manifest_path = out_path / "frank_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        empty_br = ByteAccountingReport(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, ())
        rep_skip = HFQuantizeReport(
            out_dir=out_path,
            frk1_path=out_path / "model.frk1",
            manifest_path=manifest_path,
            mode=q_mode,
            calib_mode=calib_mode_norm,
            wall_time_sec=time.perf_counter() - t_start,
            byte_report=empty_br,
            bf16_baseline_bytes=0,
            compression_ratio=1.0,
            vram_savings_bytes=0,
            absorbed_manifold_rv={"enabled": False},
            k_proj_bias_layers=(),
            unispec_hot_vocab_count=0,
            feed_reports_count=0,
            polish_result=None,
            manifest=manifest,
            skipped=True,
            skip_reason=skip_msg,
            native_quantization=native_q.to_dict(),
        )
        if verbose:
            print(rep_skip.format_summary())
        return rep_skip

    if calib_mode_norm == "online":
        warnings.warn(
            "Frank running in zero-calibration '--calib-mode online' (no imatrix/calibration traces). "
            "For long-horizon agentic/reasoning models, prefer '--calib-mode full --calib-data <traces.jsonl>' "
            "(Path B Schur Replay + FEED + Fisher + +0 B KL polish) to prevent premature surrender & multi-turn drift.",
            UserWarning,
            stacklevel=2,
        )

    validate_frank_config(
        FrankConfig(
            verify_path=VerifyPathSpec(
                m1_act_quant=act_quant_norm,
                m_verify_act_quant=act_quant_norm,
                is_native_qat_checkpoint=eff_native_qat,
            )
        )
    )

    arch = _detect_architecture_from_safetensors(config, reader)
    if (
        preset_name is not None
        and (not arch.is_moe)
        and attn_precision is None
        and QUANTIZE_PRESETS[preset_name].get("dense_attn_precision")
    ):
        attn_prec_norm = str(QUANTIZE_PRESETS[preset_name]["dense_attn_precision"]).strip().lower()
    if (not arch.is_moe) and preset_name == "q2-xs":
        lm_head_policy = "zipf_compact"
    hot_vocab_ids = load_unispec_hot_vocab_ids(unispec_hot_vocab, vocab_size=arch.vocab_size or None)

    lm_head_weight_name = f"{arch.lm_head_name}.weight" if arch.lm_head_name else None
    embed_weight_name = f"{arch.embed_tokens_name}.weight" if arch.embed_tokens_name else None
    fnorm_weight_name = f"{arch.final_norm_name}.weight" if arch.final_norm_name else None

    # Compute exact BF16 baseline bytes from header shapes (0 bytes loaded, matching tied dedup!)
    raw_all_param_keys = [k for k in sorted(reader.weight_map.keys()) if not _is_quant_aux_tensor(k)]
    packed_alias_to_raw: Dict[str, str] = {}
    all_param_keys: List[str] = []
    for k in raw_all_param_keys:
        if k.endswith(".weight_packed"):
            canon_k = k[: -len(".weight_packed")] + ".weight"
            packed_alias_to_raw[canon_k] = k
            all_param_keys.append(canon_k)
        else:
            all_param_keys.append(k)

    mistral_stacks = _detect_mistral_2d_expert_stacks(all_param_keys)
    mistral_2d_expert_keys = {
        v["weight"]
        for eid_map in mistral_stacks.values()
        for v in eid_map.values()
        if "weight" in v
    }

    def _logical_numel(key_name: str) -> int:
        raw_k = packed_alias_to_raw.get(key_name, key_name)
        sh = reader.shapes.get(raw_k)
        if sh is None:
            return 0
        dt = reader.dtypes.get(raw_k, "")
        n_el = math.prod(sh)
        if dt == "U8" and (
            raw_k.endswith(".weight_packed")
            or (raw_k + "_scale") in reader.weight_map
            or (raw_k.endswith(".weight") and f"{raw_k[:-7]}.weight_scale" in reader.weight_map)
        ):
            return n_el * 2
        return n_el

    bf16_baseline_bytes = 0
    lm_core_param_count = 0
    for k in all_param_keys:
        if arch.tie_word_embeddings and lm_head_weight_name and embed_weight_name and k == lm_head_weight_name:
            continue
        kn = _logical_numel(k)
        bf16_baseline_bytes += kn * 2
        if not _is_engram_or_ple(k) and not _is_vision_tensor(k):
            lm_core_param_count += kn

    is_large_moe_compact = bool(
        preset_name == "compact"
        and arch.is_moe
        and lm_core_param_count >= 40_000_000_000
    )
    if is_large_moe_compact:
        if cold_mode_c_n16 is None:
            eff_mc_n16 = 40
        compact_nvfp4_k = min(compact_nvfp4_k, 1)
        quantize_embed_tokens_opt = True
        quantize_vision_linears_opt = True

    # Peak residency tracking across every streaming step (proves O(1 layer) peak RAM!)
    peak_loaded_weight_bytes = 0
    peak_loaded_tensors = 0

    def _record_loaded_batch(tensors_dict: Mapping[str, torch.Tensor]) -> None:
        nonlocal peak_loaded_weight_bytes, peak_loaded_tensors
        cur_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors_dict.values())
        if cur_bytes > peak_loaded_weight_bytes:
            peak_loaded_weight_bytes = cur_bytes
        if len(tensors_dict) > peak_loaded_tensors:
            peak_loaded_tensors = len(tensors_dict)

    # Load reusable sensitivity + calibration caches FIRST so 2D cold-expert ranking sees Fisher / x_ref!
    use_marlin_fp8_elevation = (fisher_fp8_frac is not None and float(fisher_fp8_frac) > 0.0)
    need_compact_hybrid_moe = (eff_allow_cold_mc and cold_moe_mode == "mode_c" and compact_nvfp4_k > 0)
    cache_dir: Optional[Path] = None
    cached_sens: Dict[str, Any] = {}
    cached_calib: Optional[Dict[str, Any]] = None
    if calib_cache is not None:
        cache_dir = _compute_calib_cache_dir(
            calib_cache,
            reader,
            calib_mode=calib_mode_norm,
            calib_data=calib_data,
            calib_max_samples=calib_max_samples,
            calib_seq_len=calib_seq_len,
        )
        sens_file = cache_dir / "sensitivity_scores.json"
        if sens_file.is_file():
            try:
                cached_sens = json.loads(sens_file.read_text(encoding="utf-8"))
            except Exception:
                cached_sens = {}
        cal_file = cache_dir / "calib_activations.pt"
        if calib_mode_norm == "full" and cal_file.is_file():
            try:
                cached_calib = torch.load(str(cal_file), map_location="cpu", weights_only=True)
            except Exception:
                cached_calib = None

    cached_x_ref_flat: Dict[str, torch.Tensor] = {}
    cached_row_fisher_flat: Dict[str, torch.Tensor] = {}
    if isinstance(cached_calib, dict):
        for _li_c, _lmap in (cached_calib.get("x_ref_by_layer") or {}).items():
            if isinstance(_lmap, Mapping):
                for _k_c, _v_c in _lmap.items():
                    if isinstance(_v_c, torch.Tensor):
                        cached_x_ref_flat[str(_k_c)] = _v_c
        for _li_c, _fmap in (cached_calib.get("row_fisher_by_layer") or {}).items():
            if isinstance(_fmap, Mapping):
                for _k_c, _v_c in _fmap.items():
                    if isinstance(_v_c, torch.Tensor):
                        cached_row_fisher_flat[str(_k_c)] = _v_c
        if isinstance(cached_calib.get("row_fisher_map"), Mapping):
            for _k_c, _v_c in cached_calib["row_fisher_map"].items():
                if isinstance(_v_c, torch.Tensor):
                    cached_row_fisher_flat[str(_k_c)] = _v_c

    # Pre-determine cold MoE experts & edge/Fisher-elevated down_proj weights (O(1 tensor) scan!)
    cold_expert_weights = set()
    protect_spine = preset_name in ("lossless-max", "near-lossless", "compact", "q2", "ultra-compact", "q2-xs")
    if arch.moe_experts_by_block and (eff_allow_cold_mc or cold_moe_mode in ("nvfp4", "mxfp4")):
        if cold_moe_mode != "mode_c" or (eff_allow_cold_mc and max_batch_m < 32):
            def _stream_w_lookup(w_key: str) -> Optional[torch.Tensor]:
                if not reader.has_key(w_key):
                    return None
                loaded_e = reader.load_tensors([w_key], target_dtype=dtype)
                _record_loaded_batch(loaded_e)
                return loaded_e.get(w_key)

            for _bp, exp_map in arch.moe_experts_by_block.items():
                ranked_eids = _rank_2d_experts_by_importance(
                    exp_map,
                    _stream_w_lookup,
                    x_ref_map=(cached_x_ref_flat or None),
                    row_fisher_map=(cached_row_fisher_flat or None),
                )
                n_hot = max(1, int(math.ceil(len(ranked_eids) * float(hot_expert_fraction))))
                for eid in ranked_eids[n_hot:]:
                    for lin_name in exp_map[eid]:
                        if _is_shared_expert(lin_name):
                            continue
                        if protect_spine and _is_layer0_moe_gate_or_up(lin_name):
                            continue
                        cold_expert_weights.add(f"{lin_name}.weight")

    edge_mlp_layer_indices = set()
    if protect_edge_mlp_mxfp6 and arch.num_layers >= 1:
        edge_mlp_layer_indices.add(0)
        if arch.num_layers >= 3:
            edge_mlp_layer_indices.add(arch.num_layers - 1)

    # Streaming O(1-layer) measured per-layer 3D MoE NVFP4 quantization-error ranking!
    moe_3d_keys = [
        k for k in all_param_keys
        if ".experts." in k and ("gate_up_proj" in k or "down_proj" in k or "w13_weight" in k or "w2_weight" in k)
    ]
    moe_layer_candidates: set[int] = set()
    for mk in moe_3d_keys:
        li_c = _extract_layer_index(mk)
        if li_c is not None:
            moe_layer_candidates.add(li_c)
    for canon_k in mistral_stacks:
        li_c = _extract_layer_index(canon_k)
        if li_c is not None:
            moe_layer_candidates.add(li_c)
    for rname in arch.moe_routers:
        li_c = _extract_layer_index(rname)
        if li_c is not None:
            moe_layer_candidates.add(li_c)
    first_moe_li = min(moe_layer_candidates) if moe_layer_candidates else 0

    text_cfg_s = getattr(config, "text_config", None) or config
    loop_cfg_s = getattr(text_cfg_s, "loop_config", None) or getattr(config, "loop_config", None)
    loop_layer_range: Optional[Tuple[int, int]] = None
    loop_num_passes = 1.0
    if isinstance(loop_cfg_s, Mapping):
        c_s = int(loop_cfg_s.get("core_start", 0))
        c_e = int(loop_cfg_s.get("core_end", 0))
        c_p = float(loop_cfg_s.get("num_passes", 1) or 1)
        if c_e > c_s:
            loop_layer_range = (c_s, c_e)
            loop_num_passes = max(1.0, c_p)
    elif loop_cfg_s is not None and hasattr(loop_cfg_s, "core_start") and hasattr(loop_cfg_s, "core_end"):
        c_s = int(getattr(loop_cfg_s, "core_start", 0))
        c_e = int(getattr(loop_cfg_s, "core_end", 0))
        c_p = float(getattr(loop_cfg_s, "num_passes", 1) or 1)
        if c_e > c_s:
            loop_layer_range = (c_s, c_e)
            loop_num_passes = max(1.0, c_p)

    compact_defaults = (
        get_q2_recipe_defaults(
            is_moe=arch.is_moe,
            is_looped=(loop_layer_range is not None),
            has_calib_data=(calib_mode_norm == "full"),
            vram_allows_moe_outer_comp=False,
        )
        if is_q2_preset
        else get_compact_recipe_defaults(
            is_moe=arch.is_moe,
            is_looped=(loop_layer_range is not None),
            has_calib_data=(calib_mode_norm == "full"),
            vram_allows_moe_outer_comp=False,
        )
    )

    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e4m3fnuz", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )

    promoted_moe_fp8_layers: set[int] = set()
    moe_3d_scores: Dict[int, float] = {}
    sens_dirty = False
    if q_mode == FrankMode.FP8_BLK128:
        promoted_moe_fp8_layers = set(range(arch.num_layers))
    elif use_marlin_fp8_elevation or need_compact_hybrid_moe or loop_layer_range is not None:
        if "moe_3d_scores" in cached_sens and cached_sens["moe_3d_scores"]:
            moe_3d_scores = {int(k): float(v) for k, v in cached_sens["moe_3d_scores"].items()}
        else:
            for mk in moe_3d_keys:
                li_m = _extract_layer_index(mk)
                if li_m is None:
                    continue
                raw_mk = packed_alias_to_raw.get(mk, mk)
                sh_m = reader.shape_of(raw_mk)
                if len(sh_m) != 3:
                    continue
                step_e = max(1, int(sh_m[0]) // 16)
                sl_e = slice(None, None, step_e)
                wm = reader.load_tensor_slice(raw_mk, sl_e, target_dtype=dtype)
                if wm is None:
                    continue
                sc_k = raw_mk + "_scale"
                den_k = raw_mk + "_outer_scale_denominator"
                am_k = raw_mk + "_amax"
                if wm.dtype == torch.uint8 and sc_k in reader.weight_map and den_k in reader.weight_map:
                    sc_t = reader.load_tensor_slice(sc_k, sl_e)
                    am_sh = reader.shape_of(am_k) if am_k in reader.weight_map else ()
                    am_t = (
                        reader.load_tensor_slice(am_k, sl_e)
                        if (am_k in reader.weight_map and len(am_sh) >= 1 and am_sh[0] == sh_m[0])
                        else (reader.load_tensors([am_k]).get(am_k, 1.0) if am_k in reader.weight_map else 1.0)
                    )
                    den_sh = reader.shape_of(den_k)
                    den_t = (
                        reader.load_tensor_slice(den_k, sl_e)
                        if (len(den_sh) >= 1 and den_sh[0] == sh_m[0])
                        else reader.load_tensors([den_k])[den_k]
                    )
                    wm = dequantize_source_nvfp4_modelopt(
                        _to_dev_pinned(wm, dev),
                        _to_dev_pinned(sc_t, dev),
                        am_t,
                        den_t,
                        dtype=dtype,
                    )
                elif wm.dtype in fp8_dtypes and sc_k in reader.weight_map:
                    sc_t = reader.load_tensor_slice(sc_k, sl_e)
                    wm = dequantize_source_mxfp8(_to_dev_pinned(wm, dev), _to_dev_pinned(sc_t, dev), block_shape=(1, 32), dtype=dtype)
                if wm.ndim == 3 and (wm.shape[2] % 32 == 0):
                    sub_w = wm.reshape(-1, int(wm.shape[2]))
                    err_m = _fast_nvfp4_rtn_mse(sub_w, dev=dev)
                    moe_3d_scores[li_m] = moe_3d_scores.get(li_m, 0.0) + err_m
                    del sub_w
                del wm
            for canon_k, eid_map in mistral_stacks.items():
                li_m = _extract_layer_index(canon_k)
                if li_m is None or not eid_map:
                    continue
                eids_sorted = sorted(eid_map.keys())
                step_e = max(1, len(eids_sorted) // 16)
                sample_eids = eids_sorted[::step_e]
                sample_w_keys = [eid_map[e]["weight"] for e in sample_eids]
                sample_s_keys = [
                    f"{wk[:-7]}.weight_scale"
                    for wk in sample_w_keys
                    if wk.endswith(".weight") and f"{wk[:-7]}.weight_scale" in reader.weight_map
                ]
                loaded_m = reader.load_tensors(sample_w_keys + sample_s_keys, target_dtype=dtype)
                _record_loaded_batch(loaded_m)
                u8_parts = []
                sc_parts = []
                other_parts = []
                for wk in sample_w_keys:
                    wt = loaded_m.get(wk)
                    if wt is None:
                        continue
                    sc_k = f"{wk[:-7]}.weight_scale" if wk.endswith(".weight") else ""
                    if wt.dtype == torch.uint8 and sc_k in loaded_m:
                        u8_parts.append(wt)
                        sc_parts.append(loaded_m[sc_k])
                    else:
                        other_parts.append(wt.to(dtype))
                sub_parts = []
                if u8_parts:
                    w_u8_d = _to_dev_pinned(torch.stack(u8_parts, dim=0), dev)
                    sc_u8_d = _to_dev_pinned(torch.stack(sc_parts, dim=0), dev)
                    sub_parts.append(dequantize_source_mxfp4(w_u8_d, sc_u8_d, dtype=dtype).reshape(-1, w_u8_d.shape[-1] * 2))
                    del w_u8_d, sc_u8_d
                if other_parts:
                    sub_parts.append(torch.cat(other_parts, dim=0).to(dev))
                if sub_parts:
                    sub_w = torch.cat(sub_parts, dim=0)
                    if sub_w.shape[-1] % 32 == 0:
                        moe_3d_scores[li_m] = moe_3d_scores.get(li_m, 0.0) + _fast_nvfp4_rtn_mse(sub_w, dev=dev)
                    del sub_w
                del loaded_m, sub_parts, u8_parts, sc_parts, other_parts
            if moe_3d_scores:
                cached_sens["moe_3d_scores"] = {str(k): float(v) for k, v in moe_3d_scores.items()}
                sens_dirty = True
        if use_marlin_fp8_elevation and moe_3d_scores:
            target_k = int(round(max(0.0, min(1.0, float(fisher_fp8_frac))) * len(moe_3d_scores)))
            if protect_spine and first_moe_li in moe_3d_scores:
                target_k = max(1, target_k)
                promoted_moe_fp8_layers.add(first_moe_li)
            if target_k >= 2 and (arch.num_layers - 1) in moe_3d_scores:
                promoted_moe_fp8_layers.add(arch.num_layers - 1)
            rem_slots = max(0, target_k - len(promoted_moe_fp8_layers))
            if rem_slots > 0:
                ranked_moe = sorted(
                    ((sc, li) for li, sc in moe_3d_scores.items() if li not in promoted_moe_fp8_layers),
                    reverse=True,
                )
                for _, li in ranked_moe[:rem_slots]:
                    promoted_moe_fp8_layers.add(li)
        elif protect_spine:
            promoted_moe_fp8_layers.add(first_moe_li)
    elif protect_spine:
        promoted_moe_fp8_layers.add(first_moe_li)

    # Layer-wise hybrid 3D MoE for `compact`: keep first-MoE FP8 + top-K sensitive layers NVFP4 + interior Mode-C!
    compact_nvfp4_moe_layers: set[int] = set()
    if need_compact_hybrid_moe:
        weighted_moe_scores = dict(moe_3d_scores)
        if loop_layer_range is not None:
            for li_w, sc_w in list(weighted_moe_scores.items()):
                if loop_layer_range[0] <= li_w < loop_layer_range[1]:
                    weighted_moe_scores[li_w] = float(sc_w) * float(loop_num_passes)
        compact_nvfp4_moe_layers = _select_compact_nvfp4_moe_layers(
            arch.num_layers,
            weighted_moe_scores,
            promoted_moe_fp8_layers,
            k_nvfp4=compact_nvfp4_k,
        )

    elevated_down_proj_weights = set()
    if elevate_down_proj_fisher or use_marlin_fp8_elevation:
        mid_down_candidates: List[Tuple[float, str]] = []
        cached_down = cached_sens.get("down_proj_scores", {})
        down_scores_map: Dict[str, float] = {str(k): float(v) for k, v in cached_down.items()} if isinstance(cached_down, dict) else {}
        for q_mod in arch.quantizable_linears:
            if not _is_down_projection(q_mod):
                continue
            lidx = _extract_layer_index(q_mod)
            if lidx in edge_mlp_layer_indices:
                continue
            wname = f"{q_mod}.weight"
            if wname in down_scores_map:
                score = down_scores_map[wname]
            else:
                raw_wk = packed_alias_to_raw.get(wname, wname)
                loaded_one = reader.load_tensors([raw_wk], target_dtype=dtype)
                _record_loaded_batch(loaded_one)
                t_one = loaded_one[raw_wk]
                score = _fast_nvfp4_rtn_mse(t_one, dev=dev) if t_one.dtype not in (torch.uint8, *fp8_dtypes) else 1.0
                if loop_layer_range is not None and lidx is not None and loop_layer_range[0] <= lidx < loop_layer_range[1]:
                    score *= float(loop_num_passes)
                down_scores_map[wname] = score
                sens_dirty = True
                del loaded_one, t_one
            mid_down_candidates.append((score, wname))
        if sens_dirty and down_scores_map:
            cached_sens["down_proj_scores"] = down_scores_map
        if mid_down_candidates:
            mid_down_candidates.sort(key=lambda x: x[0], reverse=True)
            frac = float(fisher_fp8_frac) if use_marlin_fp8_elevation else 0.5
            k_top = max(1, int(math.ceil(max(0.0, min(1.0, frac)) * len(mid_down_candidates))))
            for _, wname in mid_down_candidates[:k_top]:
                elevated_down_proj_weights.add(wname)

    # Mixed-rate Mode-C bit allocation via M1 `allocate_mixed_rate_bits`
    mixed_rate_n16_map: Dict[str, int] = {}
    if (is_compact_or_q2 and eff_allow_cold_mc) or mixed_rate_bpw is not None or loop_layer_range is not None:
        rate_stats: List[TensorRateStats] = []
        for q_mod in arch.quantizable_linears:
            wname = f"{q_mod}.weight"
            raw_wk = packed_alias_to_raw.get(wname, wname)
            if not reader.has_key(raw_wk):
                continue
            sh_w = reader.shapes[raw_wk]
            n_el = _logical_numel(wname)
            rf = cached_row_fisher_flat.get(q_mod)
            rf_sum = float(rf.sum().item()) if rf is not None else float(sh_w[0])
            li_q = _extract_layer_index(q_mod)
            rate_stats.append(
                TensorRateStats(
                    name=wname,
                    numel=max(1, n_el),
                    row_fisher_sum=max(1e-6, rf_sum),
                    mse_delta=1.0,
                    layer_idx=li_q,
                )
            )
        for mk in moe_3d_keys:
            li_m = _extract_layer_index(mk)
            rate_stats.append(
                TensorRateStats(
                    name=mk,
                    numel=max(1, _logical_numel(mk)),
                    sensitivity=max(1e-6, moe_3d_scores.get(li_m if li_m is not None else -1, 1.0)),
                    layer_idx=li_m,
                )
            )
        for canon_k, eid_map in mistral_stacks.items():
            li_m = _extract_layer_index(canon_k)
            tot_el = sum(_logical_numel(v["weight"]) for v in eid_map.values() if "weight" in v)
            rate_stats.append(
                TensorRateStats(
                    name=canon_k,
                    numel=max(1, tot_el),
                    sensitivity=max(1e-6, moe_3d_scores.get(li_m if li_m is not None else -1, 1.0)),
                    layer_idx=li_m,
                )
            )
        if rate_stats:
            use_uniform_dense_mc = (
                is_compact_or_q2
                and (not arch.is_moe)
                and (loop_layer_range is None)
                and (mixed_rate_bpw is None)
                and (cold_mode_c_n16 is None)
            )
            default_q2_bpw = 1.75 if preset_name == "q2-xs" else 2.125
            eff_nvfp4_layers_mra = (
                compact_nvfp4_k
                if preset_name is not None
                else compact_defaults.compact_nvfp4_layers
            )
            mra = allocate_mixed_rate_bits(
                rate_stats,
                budget_bpw=float(mixed_rate_bpw)
                if mixed_rate_bpw is not None
                else (2.55 if is_large_moe_compact else (default_q2_bpw if is_q2_preset else (3.15 if not arch.is_moe else 3.0))),
                is_moe=arch.is_moe,
                num_layers=arch.num_layers,
                compact_nvfp4_layers=eff_nvfp4_layers_mra,
                loop_layer_range=loop_layer_range,
                loop_multiplier=float(loop_num_passes),
                dense_rungs=(eff_dense_mc_n16,)
                if (use_uniform_dense_mc or cold_mode_c_n16 is not None or preset_name == "q2-xs")
                else compact_defaults.dense_n16_rungs,
                moe_rungs=(40,)
                if (is_large_moe_compact and cold_mode_c_n16 is None and mixed_rate_bpw is None)
                else ((eff_mc_n16,) if (cold_mode_c_n16 is not None or preset_name == "q2-xs") else compact_defaults.moe_n16_rungs),
                regime=("q2" if is_q2_preset else "compact"),
            )
            for tname_a, t_assign in mra.assignments.items():
                if t_assign.n16 is not None:
                    mixed_rate_n16_map[tname_a] = int(t_assign.n16)

    if cache_dir is not None and sens_dirty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "sensitivity_scores.json").write_text(
            json.dumps(cached_sens, indent=2, sort_keys=True), encoding="utf-8"
        )

    # Partition keys by transformer layer index vs non-layer keys
    # Exclude Mistral per-expert 2D keys (streamed in 64-expert chunks -> canonical stacked 3D MoE!)
    layer_keys: Dict[int, List[str]] = {i: [] for i in range(arch.num_layers)}
    non_layer_keys: List[str] = []
    for k in all_param_keys:
        if k in mistral_2d_expert_keys:
            continue
        if _is_vision_tensor(k):
            if not offload_vision:
                non_layer_keys.append(k)
            continue
        if "ngram_embedding.shard_" in k:
            non_layer_keys.append(k)
            continue
        lidx = _extract_layer_index(k)
        if lidx is not None and lidx in layer_keys:
            layer_keys[lidx].append(k)
        else:
            non_layer_keys.append(k)
    if lm_head_weight_name and lm_head_weight_name not in non_layer_keys and reader.has_key(lm_head_weight_name):
        non_layer_keys.append(lm_head_weight_name)

    mistral_stacks_by_layer: Dict[int, Dict[str, Dict[int, Dict[str, str]]]] = {}
    mistral_stacks_non_layer: Dict[str, Dict[int, Dict[str, str]]] = {}
    for canon_k, eid_map in mistral_stacks.items():
        li_s = _extract_layer_index(canon_k)
        if li_s is not None and 0 <= li_s < arch.num_layers:
            mistral_stacks_by_layer.setdefault(li_s, {})[canon_k] = eid_map
        else:
            mistral_stacks_non_layer[canon_k] = eid_map

    # Index fusion groups, V-O pairs, MLA groups, k_proj biases, and routers by layer_idx
    name_to_gid: Dict[str, int] = {}
    layer_fusion_groups: Dict[int, List[int]] = {}
    for gid, members in arch.fusion_groups.items():
        for m in members:
            name_to_gid[m] = int(gid)
        lidx = _extract_layer_index(members[0])
        if lidx is not None:
            layer_fusion_groups.setdefault(lidx, []).append(int(gid))

    vo_by_layer: Dict[int, List[Tuple[int, str, str]]] = {}
    for lidx, v_mod, o_mod in arch.vo_pairs:
        vo_by_layer.setdefault(int(lidx), []).append((int(lidx), v_mod, o_mod))

    mla_by_layer: Dict[int, List[Tuple[int, Dict[str, str]]]] = {}
    for idx, mla in enumerate(arch.mla_groups):
        lidx = _extract_layer_index(mla["parent"])
        mla_by_layer.setdefault(int(lidx) if lidx is not None else idx, []).append((idx, mla))

    k_bias_by_name = {bname: lidx for bname, lidx in arch.k_proj_biases}
    router_weight_names = {f"{r}.weight" for r in arch.moe_routers}
    router_bias_names = {f"{r}.bias" for r in arch.moe_routers}
    gdn_weight_names = {f"{g}.weight" for g in arch.gdn_protected_modules}
    engram_ple_weight_names = {f"{e}.weight" for e in arch.engram_ple_modules}
    quant_linear_weight_names = {f"{q}.weight" for q in arch.quantizable_linears}
    quant_linears_by_layer: Dict[int, List[str]] = {}
    for qm in arch.quantizable_linears:
        lidx = _extract_layer_index(qm)
        if lidx is not None:
            quant_linears_by_layer.setdefault(lidx, []).append(qm)
    routers_by_layer: Dict[int, List[str]] = {}
    for rname in arch.moe_routers:
        lidx = _extract_layer_index(rname)
        if lidx is not None:
            routers_by_layer.setdefault(lidx, []).append(rname)

    # Optional meta-device skeleton for Path B streaming block-to-block calibration (0 B RAM/VRAM!)
    meta_layers: Any = None
    meta_base: Any = None
    rotary_emb: Optional[nn.Module] = None
    hidden_list: List[torch.Tensor] = []
    attn_impl = "sdpa"
    layer_prefix_template = "model.layers.{i}"

    if calib_mode_norm == "full":
        calib_batches = _prepare_calib_batches(
            tokenizer=tokenizer,
            vocab_size=arch.vocab_size or 256,
            calib_texts=eff_calib_texts,
            calib_input_ids=calib_input_ids,
            max_samples=calib_max_samples,
            seq_len=calib_seq_len,
            device=torch.device("cpu"),
        )
        with torch.device("meta"):
            mt_low = str(getattr(config, "model_type", arch.model_type)).lower()
            meta_model = None
            if mt_low == "inkling2_loop" or arch.model_type == "inkling2_loop":
                meta_model = build_inkling2_loop_skeleton(config)
            elif mt_low == "nemochonk" or is_mistral_params:
                meta_model = build_mistral5_nano_skeleton(mistral_spec if mistral_spec is not None else config)
            else:
                try:
                    meta_model = AutoModelForCausalLM.from_config(config)
                except Exception:
                    meta_model = None
                if meta_model is None:
                    from transformers import AutoModel, AutoModelForImageTextToText

                    for _auto_cls in (AutoModelForImageTextToText, AutoModel):
                        try:
                            meta_model = _auto_cls.from_config(config)
                            break
                        except Exception:
                            meta_model = None
        text_cfg = getattr(config, "text_config", None) or config
        attn_impl = str(
            getattr(text_cfg, "_attn_implementation", None)
            or (getattr(getattr(meta_model, "config", None), "_attn_implementation", "sdpa") if meta_model is not None else "sdpa")
            or "sdpa"
        )
        if meta_model is not None:
            meta_base = (
                getattr(meta_model, "model", None)
                or getattr(meta_model, "transformer", None)
                or getattr(meta_model, "backbone", None)
                or (meta_model if hasattr(meta_model, "layers") else None)
            )
        if meta_base is not None and hasattr(meta_base, "language_model"):
            meta_base = getattr(meta_base, "language_model")
        if meta_base is not None and hasattr(meta_base, "llm"):
            meta_base = getattr(meta_base, "llm")
        if meta_base is not None:
            meta_layers = getattr(meta_base, "layers", None) or getattr(meta_base, "h", None)
            rotary_emb = _instantiate_streaming_rotary(meta_base, text_cfg, dev)
        # Infer exact layer prefix (e.g. "model.layers.{i}" or "model.llm.layers.{i}" or "layers.{i}")
        for k in all_param_keys:
            if _is_vision_tensor(k):
                continue
            m = _LAYER_INDEX_RE.search(k)
            if m is not None:
                pref_before = k[: m.end() - 1]
                lnum = m.group(1)
                layer_prefix_template = pref_before[: -len(lnum)] + "{i}"
                break

        # Compute initial embeddings from ONLY embed_tokens.weight and immediately free it
        if embed_weight_name and reader.has_key(embed_weight_name):
            emb_loaded = reader.load_tensors([embed_weight_name], target_dtype=dtype)
            _record_loaded_batch(emb_loaded)
            emb_w = emb_loaded[embed_weight_name].to(device=dev, dtype=dtype)
            meta_emb = (
                (
                    getattr(meta_base, "embed_tokens", None)
                    or getattr(meta_base, "embed", None)
                    or getattr(meta_base, "tok_embeddings", None)
                )
                if meta_base is not None
                else None
            )
            emb_mod = None
            if meta_emb is not None:
                try:
                    emb_mod = copy.deepcopy(meta_emb).to_empty(device=dev).eval()
                    emb_mod.load_state_dict({"weight": emb_w}, strict=False, assign=True)
                except Exception:
                    emb_mod = None
            with torch.no_grad():
                for ids in calib_batches:
                    h_emb = emb_mod(ids.to(dev)) if emb_mod is not None else F.embedding(ids.to(dev), emb_w)
                    hidden_list.append(h_emb.detach().to("cpu"))
            del emb_mod, emb_w, emb_loaded
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    absorbed_meta: Dict[str, Any] = {
        "enabled": False,
        "kind": "none",
        "rv_seed": int(rv_seed),
        "head_dim": int(arch.head_dim),
        "num_q_heads": int(arch.num_q_heads),
        "num_kv_heads": int(arch.num_kv_heads),
        "layers": [],
        "deleted_online_gemms_per_layer": 0,
    }
    absorbed_vo_layers: List[Dict[str, Any]] = []
    absorbed_mla_layers: List[str] = []
    k_proj_biases_meta: Dict[str, Any] = {}
    feed_reports: List[FEEDCoverageReport] = []
    layer_specs: List[LayerQuantSpec] = []
    valid_fusion_members: Dict[int, List[str]] = {}
    engram_ple_meta: List[str] = []
    folded_d_is_non_unit = False

    mistral_fp8_blk = (
        (int(mistral_spec.fp8_block_out), int(mistral_spec.fp8_block_in))
        if (mistral_spec is not None and mistral_spec.fp8_block_out > 0 and mistral_spec.fp8_block_in > 0)
        else (32, 32)
    )

    def _load_unit_params(
        keys: Sequence[str],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]]]:
        scale_keys: List[str] = []
        raw_fetch_keys: List[str] = []
        for k in keys:
            raw_k = packed_alias_to_raw.get(k, k)
            raw_fetch_keys.append(raw_k)
            if raw_k.endswith(".weight_packed"):
                pref = raw_k[: -len(".weight_packed")]
                for sk in (pref + ".weight_scale", pref + ".weight_global_scale"):
                    if sk in reader.weight_map:
                        scale_keys.append(sk)
            elif raw_k.endswith(".weight"):
                pref = raw_k[: -len(".weight")]
                for sc_suf in (
                    ".weight_scale_inv",
                    ".scale_inv",
                    ".qscale_weight",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                ):
                    sk = pref + sc_suf
                    if sk in reader.weight_map:
                        scale_keys.append(sk)
            elif raw_k.endswith("_weight"):
                for sc_suf in ("_scale", "_amax", "_outer_scale_denominator"):
                    sk = raw_k + sc_suf
                    if sk in reader.weight_map:
                        scale_keys.append(sk)

        raw_loaded = reader.load_tensors(raw_fetch_keys + scale_keys, target_dtype=dtype)
        _record_loaded_batch(raw_loaded)
        unit_params: Dict[str, torch.Tensor] = {}
        unit_fp8_pt: Dict[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]] = {}
        for k in keys:
            raw_k = packed_alias_to_raw.get(k, k)
            if raw_k not in raw_loaded:
                continue
            t = raw_loaded.pop(raw_k)
            if raw_k.endswith(".weight_packed"):
                pref = raw_k[: -len(".weight_packed")]
                w_sc = raw_loaded.pop(pref + ".weight_scale", None)
                w_gs = raw_loaded.pop(pref + ".weight_global_scale", 1.0)
                if w_sc is not None:
                    unit_params[k] = dequantize_source_compressed_tensors_nvfp4(t, w_sc, w_gs, dtype=dtype)
                else:
                    unit_params[k] = t
            elif t.dtype in fp8_dtypes:
                pref = raw_k[: -len(".weight")] if raw_k.endswith(".weight") else raw_k
                sc_inv = raw_loaded.get(pref + ".weight_scale_inv")
                if sc_inv is None:
                    sc_inv = raw_loaded.get(pref + ".scale_inv")
                if sc_inv is not None:
                    unit_fp8_pt[k] = (t, sc_inv, native_q.weight_block_size)
                    unit_params[k] = dequantize_native_fp8_block(
                        t, sc_inv, block_size=native_q.weight_block_size, dtype=dtype
                    )
                elif (raw_k + "_scale") in raw_loaded:
                    unit_params[k] = dequantize_source_mxfp8(
                        t, raw_loaded.pop(raw_k + "_scale"), block_shape=(1, 32), dtype=dtype
                    )
                elif (pref + ".qscale_weight") in raw_loaded:
                    unit_params[k] = dequantize_source_mxfp8(
                        t, raw_loaded.pop(pref + ".qscale_weight"), block_shape=mistral_fp8_blk, dtype=dtype
                    )
                else:
                    unit_params[k] = dequantize_native_fp8_block(
                        t, None, block_size=native_q.weight_block_size, dtype=dtype
                    )
            elif t.dtype == torch.uint8:
                pref = raw_k[: -len(".weight")] if raw_k.endswith(".weight") else raw_k
                use_gpu_deq = _is_accel(dev) and t.numel() >= 2_097_152
                if (raw_k + "_scale") in raw_loaded and (raw_k + "_outer_scale_denominator") in raw_loaded:
                    sc_raw = raw_loaded.pop(raw_k + "_scale")
                    am_raw = raw_loaded.pop(raw_k + "_amax", 1.0)
                    dn_raw = raw_loaded.pop(raw_k + "_outer_scale_denominator")
                    if use_gpu_deq:
                        w_deq_g = dequantize_source_nvfp4_modelopt(
                            _to_dev_pinned(t, dev),
                            _to_dev_pinned(sc_raw, dev),
                            am_raw,
                            dn_raw,
                            dtype=dtype,
                        )
                        unit_params[k] = w_deq_g.cpu()
                        del w_deq_g
                    else:
                        unit_params[k] = dequantize_source_nvfp4_modelopt(t, sc_raw, am_raw, dn_raw, dtype=dtype)
                elif (pref + ".weight_scale") in raw_loaded:
                    sc_raw = raw_loaded.pop(pref + ".weight_scale")
                    if (pref + ".weight_scale_2") in raw_loaded or (pref + ".weight_global_scale") in raw_loaded:
                        is_ct = (pref + ".weight_global_scale") in raw_loaded
                        gs_v = raw_loaded.pop(pref + ".weight_global_scale") if is_ct else raw_loaded.pop(pref + ".weight_scale_2")
                        if use_gpu_deq:
                            w_deq_g = dequantize_source_nvfp4_modelopt(
                                _to_dev_pinned(t, dev),
                                _to_dev_pinned(sc_raw, dev),
                                gs_v,
                                outer_denom_f32=None,
                                dtype=dtype,
                                compressed_tensors=is_ct,
                            )
                            unit_params[k] = w_deq_g.cpu()
                            del w_deq_g
                        else:
                            unit_params[k] = dequantize_source_nvfp4_modelopt(
                                t, sc_raw, gs_v, outer_denom_f32=None, dtype=dtype, compressed_tensors=is_ct
                            )
                    else:
                        if use_gpu_deq:
                            w_deq_g = dequantize_source_mxfp4(
                                _to_dev_pinned(t, dev), _to_dev_pinned(sc_raw, dev), dtype=dtype
                            )
                            unit_params[k] = w_deq_g.cpu()
                            del w_deq_g
                        else:
                            unit_params[k] = dequantize_source_mxfp4(t, sc_raw, dtype=dtype)
                else:
                    unit_params[k] = t
            else:
                unit_params[k] = t
            del t
        raw_loaded.clear()
        return unit_params, unit_fp8_pt

    def _quantize_unit_tensor(
        pname: str,
        w: torch.Tensor,
        *,
        unit_fp8_pt: Mapping[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]],
        absorbed_set: set,
        group_s_global: Mapping[int, float],
        folded_norm_params: Mapping[str, bool],
        x_ref_layer: Mapping[str, torch.Tensor],
        x_q_layer: Optional[Mapping[str, torch.Tensor]] = None,
        extra_comp_out: Optional[List[Tuple[str, FRK1TensorRecord, torch.Tensor]]] = None,
    ) -> Optional[Any]:
        # 0. Strict Law-5 spine roles (FP32 / BF16 / GDP recurrent — validated with M1 Law-5 predicates)
        law5_role = classify_law5_spine_role(pname)
        if law5_role == "fp32_spine" or pname in router_weight_names or pname in router_bias_names:
            validate_law5_spine_tensor(pname, precision="fp32", role=law5_role or "fp32_spine")
            rec_role = (
                "hyper_conn_bf16_protected"
                if _is_hyper_conn_or_residual_mixer(pname)
                else ("fp32_router" if (pname in router_weight_names or pname in router_bias_names) else "fp32_spine")
            )
            return make_raw_frk1_record(
                pname,
                w.to(torch.float32),
                role=rec_role,
            )

        # 0b. Strict BF16 2026 spine (must precede Engram/PLE so ple.key_proj/norm stay strict BF16!)
        if law5_role == "bf16_spine" or _is_bf16_strict_spine(pname):
            spine_dt = torch.float32 if w.dtype == torch.float32 else torch.bfloat16
            validate_law5_spine_tensor(pname, precision=("fp32" if spine_dt == torch.float32 else "bf16"), role="bf16_spine")
            return make_raw_frk1_record(pname, w.to(spine_dt), role="bf16_spine_protected")

        # 0b. Engram / PLE 4-bit GateRQ (e.g. ngram_embedding.shard_0..127 -> 4.0x compression)
        if pname in engram_ple_weight_names or (_is_engram_or_ple(pname) and w.ndim == 2):
            if w.ndim == 2 and (w.shape[1] % 32 == 0):
                gs = 128 if (w.shape[1] % 128 == 0) else 32
                qt_e = _quantize_engram_gaterq_4bit(w, group_size=gs, device=dev)
                rec_e = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_N_INT4_G128,
                    logical_shape=(int(w.shape[0]), int(w.shape[1])),
                    blobs=[
                        FRK1BlobSpec("w_packed", qt_e.w_packed.cpu(), "weight", 4096),
                        FRK1BlobSpec("w_scales", qt_e.w_scales.cpu(), "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=0,
                    s_global=1.0,
                    group_size=gs,
                    superblock_size=32,
                    extra_meta={
                        "role": "engram_ple_4bit_mmap",
                        "policy": "gaterq_x2_non_zipf",
                        "zipf_tiering_forbidden": True,
                        "host_mmap_eligible": True,
                    },
                )
                engram_ple_meta.append(pname)
                return rec_e
            engram_ple_meta.append(pname)
            return make_fp8_row_frk1_record(
                pname,
                w,
                role="engram_ple_fp8_mmap",
                extra_meta={
                    "policy": "gaterq_x2_non_zipf",
                    "zipf_tiering_forbidden": True,
                    "host_mmap_eligible": True,
                },
                device=dev,
            )

        # 1. k_proj.bias -> strictly FP32
        if law5_role == "fp16_or_fp32_k_bias" or pname in k_bias_by_name:
            validate_law5_spine_tensor(pname, precision="fp32", role="fp16_or_fp32_k_bias")
            return make_raw_frk1_record(pname, w.to(torch.float32), role="fp32_k_bias")

        # 3. GDN / Mamba / linear_attn / GDP recurrent
        if law5_role == "gdp_gdn_recurrent" or pname in gdn_weight_names or _is_gdn_or_recurrent(pname):
            if pname in unit_fp8_pt and pname not in absorbed_set:
                orig_fp8, orig_sc_inv, orig_blk = unit_fp8_pt[pname]
                validate_law5_spine_tensor(pname, precision="fp8", error_feedback=True, role="gdp_gdn_recurrent")
                return make_fp8_block_frk1_record(
                    pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="gdn_native_fp8_passthrough"
                )
            if w.ndim == 2 and min(w.shape) >= 32:
                validate_law5_spine_tensor(pname, precision="fp8_ef", error_feedback=True, role="gdp_gdn_recurrent")
                return make_fp8_row_frk1_record(pname, w.to(device=dev, dtype=torch.float32), role="gdn_fp8_ef")
            validate_law5_spine_tensor(pname, precision=("fp32" if w.dtype == torch.float32 else "bf16"), error_feedback=True, role="gdp_gdn_recurrent")
            return make_raw_frk1_record(pname, w.to(torch.float32 if w.dtype == torch.float32 else dtype), role="gdn_bf16_protected")

        # 3b. Hyper-connections / residual mixers
        if _is_hyper_conn_or_residual_mixer(pname):
            if pname in unit_fp8_pt and pname not in absorbed_set:
                orig_fp8, orig_sc_inv, orig_blk = unit_fp8_pt[pname]
                return make_fp8_block_frk1_record(
                    pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="hyper_conn_native_fp8_passthrough"
                )
            if w.ndim == 2 and min(w.shape) >= 32 and w.numel() > 65536 and preset_name != "lossless-max":
                return make_fp8_row_frk1_record(
                    pname, w.to(device=dev, dtype=torch.float32), role="hyper_conn_fp8_protected"
                )
            return make_raw_frk1_record(
                pname, w.to(torch.float32 if w.dtype == torch.float32 else dtype), role="hyper_conn_bf16_protected"
            )

        # 3c. MoE shared_expert (NVFP4 under ultra-low q2-xs so 35B->8GB and 95B->24GB fit pure-VRAM)
        if _is_shared_expert(pname) and w.ndim == 2 and protect_spine and preset_name != "q2-xs":
            if pname in unit_fp8_pt and pname not in absorbed_set:
                orig_fp8, orig_sc_inv, orig_blk = unit_fp8_pt[pname]
                return make_fp8_block_frk1_record(
                    pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="shared_expert_native_fp8"
                )
            if min(w.shape) >= 32:
                return make_fp8_row_frk1_record(
                    pname, w.to(device=dev, dtype=torch.float32), role="shared_expert_fp8"
                )
            return make_raw_frk1_record(pname, w.to(dtype), role="shared_expert_bf16")

        # 4. Tied embed_tokens -> served directly from lm_head ZipfMCKPVocab
        if arch.tie_word_embeddings and embed_weight_name and pname == embed_weight_name and lm_head_weight_name:
            return None

        # 5. lm_head -> Zipf-MCKP (GPU-accelerated -> .cpu())
        if lm_head_weight_name and pname == lm_head_weight_name:
            if use_zipf_mckp and w.ndim == 2 and (w.shape[1] % 32 == 0):
                v = int(w.shape[0])
                pinned_n = len(hot_vocab_ids or ())
                if lm_head_policy == "fp8_all":
                    t0_sz, t1_sz, t1_mode, t2_n16 = v, 0, "nvfp4", 48
                elif lm_head_policy == "no_mode_c_tail":
                    t0_calc, _ = compute_no_mode_c_tail_tier_sizes(
                        v, int(w.shape[1]), min_effective_bpw=6.0, tier0_dtype="fp8", tier1_mode="nvfp4"
                    )
                    t0_sz = min(v, max(pinned_n, t0_calc))
                    t1_sz, t1_mode, t2_n16 = v - t0_sz, "nvfp4", 48
                elif lm_head_policy == "zipf_compact":
                    t0_sz = min(v, max(pinned_n, min(4096, max(16, v // 8))))
                    t1_sz = min(v - t0_sz, min(16384, v // 4))
                    t1_mode, t2_n16 = "int4", 44
                else:
                    t0_sz = min(v, max(pinned_n, min(8192, max(16, v // 4))))
                    t1_sz = min(v - t0_sz, min(32768, v // 2))
                    t1_mode = "nvfp4" if q_mode == FrankMode.MODE_N_NVFP4 else "int4"
                    t2_n16 = 48
                lm_bytes = int(w.numel()) * max(2, int(w.element_size()))
                lm_src = _to_dev_pinned(w, dev) if (_is_accel(dev) and lm_bytes <= 4_500_000_000) else w.cpu()
                lm_q = quantize_zipf_mckp_vocab(
                    lm_src,
                    unispec_hot_vocab_ids=hot_vocab_ids,
                    tier0_size=t0_sz,
                    tier1_size=t1_sz,
                    tier0_dtype="fp8",
                    tier1_mode=t1_mode,
                    tier2_n16=t2_n16,
                ).cpu()
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.ZIPF_MCKP_VOCAB,
                        fusion_group=0,
                        s_global=float(getattr(lm_q.tier1_weight, "s_global", 1.0)),
                    )
                )
                return lm_q
            return make_fp8_row_frk1_record(pname, w.to(device=dev, dtype=torch.float32), role="lm_head_fp8")

        # 6. Cold MoE experts
        if pname in cold_expert_weights and w.ndim == 2 and (w.shape[1] % 32 == 0):
            if cold_moe_mode == "nvfp4":
                qc_n = quantize_nvfp4(w.to(device=dev, dtype=torch.float32))
                qc_n = NVFP4Tensor(
                    w_packed=qc_n.w_packed.cpu(),
                    w_scales=qc_n.w_scales.cpu(),
                    s_global=qc_n.s_global,
                    shape=qc_n.shape,
                    fusion_group=0,
                    group_size=qc_n.group_size,
                    superblock_size=qc_n.superblock_size,
                )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=0,
                        s_global=float(qc_n.s_global),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qc_n
            if cold_moe_mode == "mxfp4":
                qc_m = quantize_mxfp4(w.to(device=dev, dtype=torch.float32), rot_seed=int(rot_seed))
                qc_m = MXTensor(
                    w_packed=qc_m.w_packed.cpu(),
                    w_scales=qc_m.w_scales.cpu(),
                    shape=qc_m.shape,
                    rot_seed=qc_m.rot_seed,
                    bits=qc_m.bits,
                    group_size=qc_m.group_size,
                    fusion_group=0,
                    mode=qc_m.mode,
                )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if qc_m.rot_seed != 0 else "none",
                        rotation_block_size=32 if qc_m.rot_seed != 0 else 1,
                        rot_seed=int(qc_m.rot_seed),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qc_m
            mc_n16 = mixed_rate_n16_map.get(pname, eff_mc_n16)
            if calib_mode_norm == "full":
                qc = schur_replay_mode_c_quantize(
                    w.to(torch.float32), n16=mc_n16, clip_percentiles=compact_defaults.clip_percentiles
                ).slab
            else:
                qc = quantize_mode_c(w.to(torch.float32), n16=mc_n16)
            layer_specs.append(
                LayerQuantSpec(
                    name=pname,
                    mode=FrankMode.MODE_C_SLAB,
                    fusion_group=0,
                    s_global=1.0,
                    is_cold_moe_expert=True,
                    max_batch_m=int(max_batch_m),
                    codec_family="mode_c",
                    target_mma="register_unpack",
                )
            )
            return qc

        # 7. Standard dense / hot MoE linear projections
        if pname in quant_linear_weight_names and w.ndim == 2 and (w.shape[1] % 32 == 0):
            mod_name = pname[: -len(".weight")]
            gid = name_to_gid.get(pname, 0)
            sg = group_s_global.get(gid, None)
            x_ref_cal = x_ref_layer.get(mod_name)
            x_q_cal = (x_q_layer.get(mod_name) if x_q_layer is not None else None)
            if x_q_cal is None:
                x_q_cal = x_ref_cal

            eff_mode = q_mode
            is_attn_proj = _is_attention_projection(mod_name)
            lidx_cur = _extract_layer_index(mod_name)
            is_large_linear = min(int(w.shape[0]), int(w.shape[1])) >= 1024
            use_marlin_fp8_edge = (attn_prec_norm == "fp8") and (arch.num_layers >= 8)
            use_svd_comp_on_mlp = (
                (eff_comp_rank_cfg > 0)
                and (calib_mode_norm == "full")
                and (x_q_cal is not None and x_q_cal.shape[0] >= 4)
                and (explicit_comp_rank or is_large_linear)
                and not is_attn_proj
            )
            if is_attn_proj and attn_prec_norm == "bf16":
                return make_raw_frk1_record(pname, w.to(torch.bfloat16), role="attn_bf16_protected")
            w_dev = _to_dev_pinned(w, dev)
            raw_edge_layers = (
                {0, arch.num_layers - 1}
                if arch.num_layers >= 3
                else ({0} if arch.num_layers >= 1 else set())
            )
            if is_attn_proj and attn_prec_norm != "same":
                if attn_prec_norm == "fp8":
                    eff_mode = FrankMode.FP8_BLK128
                elif attn_prec_norm == "nvfp4":
                    eff_mode = FrankMode.MODE_N_NVFP4
                elif attn_prec_norm == "mode_c":
                    eff_mode = FrankMode.MODE_C_SLAB
                elif attn_prec_norm in ("elevated", "mxfp6") and q_mode in (
                    FrankMode.MODE_N_NVFP4,
                    FrankMode.MODE_N_INT4_G128,
                    FrankMode.MODE_M_MXFP4_H32,
                ):
                    eff_mode = FrankMode.MODE_M_MXFP6_H32
            elif (
                not is_attn_proj
                and eff_mode in (FrankMode.MODE_N_NVFP4, FrankMode.MODE_N_INT4_G128, FrankMode.MODE_M_MXFP4_H32)
            ):
                if lidx_cur in edge_mlp_layer_indices:
                    eff_mode = FrankMode.FP8_BLK128 if use_marlin_fp8_edge else FrankMode.MODE_M_MXFP6_H32
                elif (protect_spine and preset_name != "q2-xs" and _is_layer0_moe_gate_or_up(pname)) or (_is_shared_expert(mod_name) and preset_name != "q2-xs"):
                    eff_mode = FrankMode.FP8_BLK128 if use_marlin_fp8_edge else FrankMode.MODE_M_MXFP6_H32
                elif pname in elevated_down_proj_weights:
                    if use_marlin_fp8_elevation:
                        # Marlin-pure VRAM ladder: promote Fisher-top layers directly to FP8-row (100% Marlin PTX!)
                        eff_mode = FrankMode.FP8_BLK128
                    elif not (use_svd_comp_on_mlp and use_marlin_fp8_edge):
                        eff_mode = FrankMode.MODE_M_MXFP6_H32
                elif (
                    (not arch.is_moe)
                    and is_compact_or_q2
                    and eff_allow_cold_mc
                    and (lidx_cur not in raw_edge_layers)
                    and (_extract_expert_index(mod_name) is None)
                    and (int(max_batch_m) < 32)
                ):
                    eff_mode = FrankMode.MODE_C_SLAB

            if (
                is_attn_proj
                and pname in unit_fp8_pt
                and pname not in absorbed_set
                and (preset_name in ("lossless-max", "near-lossless") or attn_prec_norm == "fp8")
            ):
                orig_fp8, orig_sc_inv, orig_blk = unit_fp8_pt[pname]
                rec_pt = make_fp8_block_frk1_record(
                    pname,
                    orig_fp8,
                    orig_sc_inv,
                    block_size=orig_blk,
                    role="native_fp8_passthrough",
                    fusion_group=gid,
                )
                if gid > 0:
                    valid_fusion_members.setdefault(gid, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=gid,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return rec_pt

            if eff_mode == FrankMode.FP8_BLK128:
                rec_fp8 = make_fp8_row_frk1_record(pname, w_dev, role="attn_fp8_elevated")
                rec_fp8.fusion_group = gid
                rec_fp8.s_global = 1.0
                if gid > 0:
                    valid_fusion_members.setdefault(gid, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=gid,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return rec_fp8

            if eff_mode == FrankMode.MODE_C_SLAB:
                mc_n16_d = 36 if is_attn_proj else mixed_rate_n16_map.get(pname, eff_dense_mc_n16)
                rf_s = cached_row_fisher_flat.get(mod_name)
                rf_s_dev = rf_s.to(dev) if rf_s is not None else None
                if calib_mode_norm == "full" and (x_q_cal is not None or rf_s_dev is not None):
                    mc_dense = schur_replay_mode_c_quantize(
                        w_dev,
                        x_q=x_q_cal.to(dev) if x_q_cal is not None else None,
                        row_fisher=rf_s_dev,
                        n16=mc_n16_d,
                        clip_percentiles=compact_defaults.clip_percentiles,
                    ).slab
                else:
                    mc_dense = quantize_mode_c(w_dev, n16=mc_n16_d)
                if use_svd_comp_on_mlp and extra_comp_out is not None and _extract_expert_index(mod_name) is None:
                    from .compensator import fit_linear_svd_compensator

                    is_down = _is_down_projection(mod_name)
                    target_r = eff_comp_rank_cfg if is_down else max(0, eff_comp_rank_cfg // 2)
                    if not explicit_comp_rank:
                        target_r = min(target_r, min(int(w_dev.shape[0]), int(w_dev.shape[1])) // 64)
                    if target_r > 0:
                        mc_deq = mc_dense.dequantize(dtype=torch.float32).to(dev)
                        comp_obj, _ = fit_linear_svd_compensator(
                            w_dev.to(torch.float32),
                            mc_deq,
                            x_cal=x_q_cal.to(dev),
                            rank=target_r,
                            dtype=dtype,
                        )
                        if comp_obj is not None:
                            ba_cpu = torch.matmul(
                                comp_obj.b_weight.to(torch.float32), comp_obj.a_weight.to(torch.float32)
                            ).to(dtype).cpu()
                            extra_comp_out.append(
                                (f"{mod_name}.frank_comp", comp_obj.to_frk1_record(f"{mod_name}.frank_comp"), ba_cpu)
                            )
                        del mc_deq
                rec_mc = to_frk1_record(pname, mc_dense)
                rec_mc.extra_meta["role"] = "dense_mlp_mode_c"
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        is_local_b1_tier=True,
                        max_batch_m=min(int(max_batch_m), 16),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                return rec_mc

            if eff_mode == FrankMode.MODE_N_NVFP4:
                # Never run slow rank-deficient Schur/Qronos on large layers when T < K
                # (12x slower AND worse KL due to rank-deficient Hessian!). Use activation-weighted
                # ScaleSearch+QUASAR (`hessian_diag = mean(X^2)`) directly instead!
                run_schur = (
                    calib_mode_norm == "full"
                    and x_q_cal is not None
                    and x_q_cal.shape[0] >= 4
                    and not (is_large_linear and int(x_q_cal.shape[0]) < int(w_dev.shape[1]))
                )
                if run_schur:
                    sr = schur_replay_gptaq_quantize(
                        w_dev.to(torch.float32),
                        x_q=x_q_cal.to(dev),
                        x_ref=(x_ref_cal.to(dev) if x_ref_cal is not None else x_q_cal.to(dev)),
                        s_global=sg,
                        fusion_group=gid,
                        outer_iters=1,
                        use_qronos=True,
                    )
                    qt: Any = sr.qtensor
                else:
                    h_diag = None
                    if x_q_cal is not None and x_q_cal.ndim == 2 and x_q_cal.shape[1] == w_dev.shape[1]:
                        h_diag = x_q_cal.to(device=dev, dtype=torch.float32).pow(2).mean(dim=0)
                    qt = quantize_nvfp4(w_dev, s_global=sg, fusion_group=gid, hessian_diag=h_diag)

                # Closed-form X-weighted BF16 SVD residual compensator on 4-bit MLP projections
                if use_svd_comp_on_mlp and extra_comp_out is not None and _extract_expert_index(mod_name) is None:
                    from .compensator import fit_linear_svd_compensator

                    is_down = _is_down_projection(mod_name)
                    target_r = eff_comp_rank_cfg if is_down else max(0, eff_comp_rank_cfg // 2)
                    if not explicit_comp_rank:
                        target_r = min(target_r, min(int(w_dev.shape[0]), int(w_dev.shape[1])) // 64)
                    if target_r > 0:
                        qt_deq = qt.dequantize(dtype=torch.float32)
                        comp_obj, _ = fit_linear_svd_compensator(
                            w_dev.to(torch.float32),
                            qt_deq,
                            x_cal=x_q_cal.to(dev),
                            rank=target_r,
                            dtype=dtype,
                        )
                        if comp_obj is not None:
                            ba_cpu = torch.matmul(
                                comp_obj.b_weight.to(torch.float32), comp_obj.a_weight.to(torch.float32)
                            ).to(dtype).cpu()
                            extra_comp_out.append(
                                (f"{mod_name}.frank_comp", comp_obj.to_frk1_record(f"{mod_name}.frank_comp"), ba_cpu)
                            )
                        del qt_deq

                qt = NVFP4Tensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    s_global=qt.s_global,
                    shape=qt.shape,
                    fusion_group=qt.fusion_group,
                    group_size=qt.group_size,
                    superblock_size=qt.superblock_size,
                )
                s_val = float(qt.s_global)
                r_kind = (
                    "weight_absorbed_rope_free"
                    if (absorb_manifold_kv and (mod_name.endswith("v_proj") or mod_name.endswith("o_proj")))
                    else "none"
                )
                r_blk, r_seed_eff = 1, 0
                sq_mode = (
                    "joint_norm_folded"
                    if (gid in arch.group_preceding_norm and folded_norm_params.get(arch.group_preceding_norm[gid], False))
                    else "none"
                )
                folded_flag = sq_mode == "joint_norm_folded"
            elif eff_mode == FrankMode.MODE_N_INT4_G128:
                gs = 128 if (w_dev.shape[1] % 128 == 0) else 32
                qt = quantize_int4_uint4b8(w_dev, group_size=gs, fusion_group=gid)
                qt = INT4Uint4b8Tensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                )
                s_val, r_kind, r_blk, r_seed_eff, sq_mode, folded_flag = 1.0, "none", 1, 0, "none", False
            elif eff_mode == FrankMode.MODE_M_MXFP4_H32:
                w_f32 = w_dev.to(torch.float32)
                rf_s = cached_row_fisher_flat.get(mod_name)
                rf_s_dev = rf_s.to(dev) if rf_s is not None else None
                if calib_mode_norm == "full" and x_q_cal is not None and x_q_cal.shape[0] > 0:
                    qt = schur_replay_mxfp_quantize(
                        w_f32,
                        x_q=x_q_cal.to(dev),
                        x_ref=(x_ref_cal.to(dev) if x_ref_cal is not None else x_q_cal.to(dev)),
                        bits=4,
                        rot_seed=int(rot_seed),
                        row_fisher=rf_s_dev,
                        fusion_group=gid,
                    ).qtensor
                else:
                    qt = quantize_mxfp4(w_f32, rot_seed=int(rot_seed), fusion_group=gid, row_fisher=rf_s_dev)
                qt = MXTensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    rot_seed=qt.rot_seed,
                    bits=qt.bits,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                    mode=qt.mode,
                )
                s_val = 1.0
                r_seed_eff = int(qt.rot_seed)
                r_kind = "block_local_h32" if r_seed_eff != 0 else "none"
                r_blk = 32 if r_seed_eff != 0 else 1
                sq_mode, folded_flag = "none", False
            elif eff_mode == FrankMode.MODE_M_MXFP6_H32:
                w_f32 = w_dev.to(torch.float32)
                rf_s = cached_row_fisher_flat.get(mod_name)
                rf_s_dev = rf_s.to(dev) if rf_s is not None else None
                if calib_mode_norm == "full" and x_q_cal is not None and x_q_cal.shape[0] > 0:
                    qt = schur_replay_mxfp_quantize(
                        w_f32,
                        x_q=x_q_cal.to(dev),
                        x_ref=(x_ref_cal.to(dev) if x_ref_cal is not None else x_q_cal.to(dev)),
                        bits=6,
                        rot_seed=int(rot_seed),
                        row_fisher=rf_s_dev,
                        fusion_group=gid,
                    ).qtensor
                else:
                    qt = quantize_mxfp6(w_f32, rot_seed=int(rot_seed), fusion_group=gid, row_fisher=rf_s_dev)
                qt = MXTensor(
                    w_packed=qt.w_packed.cpu(),
                    w_scales=qt.w_scales.cpu(),
                    shape=qt.shape,
                    rot_seed=qt.rot_seed,
                    bits=qt.bits,
                    group_size=qt.group_size,
                    fusion_group=qt.fusion_group,
                    mode=qt.mode,
                )
                s_val = 1.0
                r_seed_eff = int(qt.rot_seed)
                r_kind = "block_local_h32" if r_seed_eff != 0 else "none"
                r_blk = 32 if r_seed_eff != 0 else 1
                sq_mode, folded_flag = "none", False
            else:
                raise ValueError(f"Unsupported quantization mode: {q_mode}")

            if gid > 0:
                valid_fusion_members.setdefault(gid, []).append(pname)
            layer_specs.append(
                LayerQuantSpec(
                    name=pname,
                    mode=eff_mode,
                    fusion_group=gid,
                    s_global=s_val,
                    rotation_kind=r_kind,
                    rotation_block_size=r_blk,
                    rot_seed=r_seed_eff,
                    smoothquant_mode=sq_mode,
                    folded_into_norm=folded_flag,
                    max_batch_m=int(max_batch_m),
                )
            )
            return qt

        # 7b. 3D packed MoE expert tensors `[E, N, K]` — chunked along E to bound peak RAM/VRAM!
        if w.ndim == 3 and ".experts." in pname and (w.shape[2] % 32 == 0):
            e_cnt, n_out, k_in = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
            lidx_cur = _extract_layer_index(pname)
            chunk_e = 32 if e_cnt > 32 else e_cnt
            is_fp8_moe = (lidx_cur in promoted_moe_fp8_layers) or (q_mode == FrankMode.FP8_BLK128)
            if is_fp8_moe:
                if e_cnt <= chunk_e:
                    rec_3d = make_fp8_row_frk1_record(
                        pname,
                        w.reshape(e_cnt * n_out, k_in),
                        role="moe_packed_3d_l0_fp8" if (lidx_cur == 0 or lidx_cur == first_moe_li) else "moe_packed_3d_fp8",
                        extra_meta={"packed_3d_shape": [e_cnt, n_out, k_in]},
                        device=dev,
                    )
                else:
                    fp8_out = torch.empty((e_cnt * n_out, k_in), dtype=torch.uint8)
                    sc_out = torch.empty((e_cnt * n_out,), dtype=torch.float32)
                    for c0 in range(0, e_cnt, chunk_e):
                        c1 = min(e_cnt, c0 + chunk_e)
                        rec_c = make_fp8_row_frk1_record(
                            pname, w[c0:c1].reshape((c1 - c0) * n_out, k_in), role="moe_packed_3d_fp8", device=dev
                        )
                        fp8_out[c0 * n_out : c1 * n_out].copy_(rec_c.blobs[0].tensor)
                        sc_out[c0 * n_out : c1 * n_out].copy_(rec_c.blobs[1].tensor)
                        del rec_c
                    rec_3d = FRK1TensorRecord(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        logical_shape=(e_cnt * n_out, k_in),
                        blobs=[
                            FRK1BlobSpec("w_fp8", fp8_out, "weight", 4096),
                            FRK1BlobSpec("w_scales", sc_out, "scale", 128),
                        ],
                        fusion_group=0,
                        rot_seed=0,
                        s_global=1.0,
                        group_size=128,
                        superblock_size=128,
                        extra_meta={
                            "storage": "fp8_row",
                            "role": "moe_packed_3d_l0_fp8" if (lidx_cur == 0 or lidx_cur == first_moe_li) else "moe_packed_3d_fp8",
                            "packed_3d_shape": [e_cnt, n_out, k_in],
                        },
                    )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.FP8_BLK128,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return rec_3d
            # Layer-wise hybrid 3D MoE (`compact`): L0 FP8 + top-K sensitive layers NVFP4 + remaining interior Mode-C!
            if eff_allow_cold_mc and cold_moe_mode == "mode_c" and (lidx_cur not in compact_nvfp4_moe_layers):
                mc_3d_n16 = mixed_rate_n16_map.get(pname, eff_mc_n16)
                # Fused Triton Mode-C takes BF16 directly (2x less PCIe + VRAM than FP32!)
                if e_cnt <= chunk_e:
                    w_mc_c = _to_dev_pinned(w, dev)
                    if calib_mode_norm == "full":
                        mc_3d = schur_replay_mode_c_quantize(
                            w_mc_c,
                            n16=mc_3d_n16,
                            clip_percentiles=compact_defaults.clip_percentiles,
                        ).slab
                    else:
                        mc_3d = quantize_mode_c(w_mc_c, n16=mc_3d_n16)
                    del w_mc_c
                else:
                    pay_chunks: List[torch.Tensor] = []
                    sc_chunks: List[torch.Tensor] = []
                    last_mc = None
                    for c0 in range(0, e_cnt, chunk_e):
                        c1 = min(e_cnt, c0 + chunk_e)
                        w_mc_c = _to_dev_pinned(w[c0:c1], dev)
                        if calib_mode_norm == "full":
                            mc_c = schur_replay_mode_c_quantize(
                                w_mc_c,
                                n16=mc_3d_n16,
                                clip_percentiles=compact_defaults.clip_percentiles,
                            ).slab
                        else:
                            mc_c = quantize_mode_c(w_mc_c, n16=mc_3d_n16)
                        pay_chunks.append(mc_c.slab_payload.cpu())
                        sc_chunks.append(mc_c.row_scales.cpu())
                        last_mc = mc_c
                        del w_mc_c
                    mc_3d = ModeCSlabTensor(
                        slab_payload=torch.cat(pay_chunks, dim=0),
                        row_scales=torch.cat(sc_chunks, dim=0),
                        shape=(e_cnt, n_out, k_in),
                        n16=int(last_mc.n16),  # type: ignore[union-attr]
                        magic=int(last_mc.magic),  # type: ignore[union-attr]
                        unpadded_expert_bytes=int(last_mc.unpadded_expert_bytes),  # type: ignore[union-attr]
                        slab_stride_bytes=int(last_mc.slab_stride_bytes),  # type: ignore[union-attr]
                        mode=FrankMode.MODE_C_SLAB,
                    )
                    del pay_chunks, sc_chunks
                rec_mc = to_frk1_record(pname, mc_3d)
                rec_mc.extra_meta.update({"role": "moe_packed_3d_mode_c", "packed_3d_shape": [e_cnt, n_out, k_in]})
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                return rec_mc
            if q_mode == FrankMode.MODE_M_MXFP4_H32:
                if e_cnt <= chunk_e:
                    qt_3d_mx = quantize_mxfp4_3d_moe(w, rot_seed=int(rot_seed), device=dev)
                    wp_mx, ws_mx, eff_seed_mx = qt_3d_mx.w_packed, qt_3d_mx.w_scales, int(qt_3d_mx.rot_seed)
                    del qt_3d_mx
                else:
                    wp_mx = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
                    ws_mx = torch.empty((e_cnt * n_out, k_in // 32), dtype=torch.uint8)
                    eff_seed_mx = 0
                    for c0 in range(0, e_cnt, chunk_e):
                        c1 = min(e_cnt, c0 + chunk_e)
                        qt_c = quantize_mxfp4_3d_moe(w[c0:c1], rot_seed=int(rot_seed), device=dev)
                        wp_mx[c0 * n_out : c1 * n_out].copy_(qt_c.w_packed)
                        ws_mx[c0 * n_out : c1 * n_out].copy_(qt_c.w_scales)
                        eff_seed_mx = int(qt_c.rot_seed)
                        del qt_c
                rec_mx = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    logical_shape=(e_cnt * n_out, k_in),
                    blobs=[
                        FRK1BlobSpec("w_packed", wp_mx, "weight", 4096),
                        FRK1BlobSpec("w_scales", ws_mx, "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=eff_seed_mx,
                    s_global=1.0,
                    group_size=32,
                    superblock_size=32,
                    extra_meta={
                        "bits": 4,
                        "role": "moe_packed_3d_mxfp4",
                        "packed_3d_shape": [e_cnt, n_out, k_in],
                    },
                )
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if eff_seed_mx != 0 else "none",
                        rotation_block_size=32 if eff_seed_mx != 0 else 1,
                        rot_seed=eff_seed_mx,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return rec_mx
            if e_cnt <= chunk_e:
                qt_3d_nv = quantize_nvfp4_3d_moe(w, device=dev)
                wp_nv, ws_nv, sg_nv = qt_3d_nv.w_packed, qt_3d_nv.w_scales, float(qt_3d_nv.s_global)
                del qt_3d_nv
            else:
                max_abs = 0.0
                for c0 in range(0, e_cnt, chunk_e):
                    c1 = min(e_cnt, c0 + chunk_e)
                    cm = float(w[c0:c1].to(torch.float32).abs().amax().item())
                    if cm > max_abs:
                        max_abs = cm
                sg_nv = float(compute_shared_s_global([torch.tensor([max_abs], dtype=torch.float32)]))
                wp_nv = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
                ws_nv = torch.empty((e_cnt * n_out, k_in // 16), dtype=torch.uint8)
                for c0 in range(0, e_cnt, chunk_e):
                    c1 = min(e_cnt, c0 + chunk_e)
                    qt_c = quantize_nvfp4(w[c0:c1].reshape((c1 - c0) * n_out, k_in).to(dev), s_global=sg_nv, fusion_group=0)
                    wp_nv[c0 * n_out : c1 * n_out].copy_(qt_c.w_packed.cpu())
                    ws_nv[c0 * n_out : c1 * n_out].copy_(qt_c.w_scales.cpu())
                    del qt_c
            rec_nv = FRK1TensorRecord(
                name=pname,
                mode=FrankMode.MODE_N_NVFP4,
                logical_shape=(e_cnt * n_out, k_in),
                blobs=[
                    FRK1BlobSpec("w_packed", wp_nv, "weight", 4096),
                    FRK1BlobSpec("w_scales", ws_nv, "scale", 128),
                ],
                fusion_group=0,
                rot_seed=0,
                s_global=sg_nv,
                group_size=16,
                superblock_size=32,
                extra_meta={
                    "role": "moe_packed_3d_nvfp4",
                    "packed_3d_shape": [e_cnt, n_out, k_in],
                },
            )
            layer_specs.append(
                LayerQuantSpec(
                    name=pname,
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=0,
                    s_global=sg_nv,
                    rotation_kind="none",
                    rotation_block_size=1,
                    rot_seed=0,
                    max_batch_m=int(max_batch_m),
                )
            )
            return rec_nv

        # 8. Optionally quantize untied embed_tokens / vision linears under Q2 / Q2-XS (or >=40B MoE compact),
        #    and keep all other parameters (norms, biases, embeddings, non-32-div linears, int buffers) raw.
        if (
            (quantize_embed_tokens_opt or quantize_vision_linears_opt)
            and w.ndim == 2
            and (w.shape[1] % 32 == 0)
            and min(int(w.shape[0]), int(w.shape[1])) >= 32
        ):
            is_untied_emb = (
                quantize_embed_tokens_opt
                and embed_weight_name is not None
                and pname == embed_weight_name
                and not arch.tie_word_embeddings
            )
            is_vis_lin = (
                quantize_vision_linears_opt
                and (not offload_vision)
                and _is_vision_tensor(pname)
                and min(int(w.shape[0]), int(w.shape[1])) >= 64
                and "norm" not in pname.lower()
                and "patch_embed" not in pname.lower()
                and "pos_embed" not in pname.lower()
                and not _is_bf16_strict_spine(pname)
            )
            if is_untied_emb or is_vis_lin:
                if is_untied_emb and (not arch.is_moe) and preset_name == "q2-xs" and int(max_batch_m) < 32:
                    mc_emb = quantize_mode_c(_to_dev_pinned(w, dev), n16=130)
                    rec_emb = to_frk1_record(pname, mc_emb)
                    rec_emb.extra_meta["role"] = "dense_mlp_mode_c"
                    layer_specs.append(
                        LayerQuantSpec(
                            name=pname,
                            mode=FrankMode.MODE_C_SLAB,
                            fusion_group=0,
                            s_global=1.0,
                            rotation_kind="none",
                            rotation_block_size=1,
                            rot_seed=0,
                            is_local_b1_tier=True,
                            max_batch_m=min(int(max_batch_m), 16),
                            codec_family="mode_c",
                            target_mma="register_unpack",
                        )
                    )
                    return rec_emb
                gid_aux = name_to_gid.get(pname, 0) if is_vis_lin else 0
                sg_aux = group_s_global.get(gid_aux, None)
                qt_q2_aux = quantize_nvfp4(_to_dev_pinned(w, dev), s_global=sg_aux, fusion_group=gid_aux)
                qt_q2_aux = NVFP4Tensor(
                    w_packed=qt_q2_aux.w_packed.cpu(),
                    w_scales=qt_q2_aux.w_scales.cpu(),
                    s_global=qt_q2_aux.s_global,
                    shape=qt_q2_aux.shape,
                    fusion_group=gid_aux,
                    group_size=qt_q2_aux.group_size,
                    superblock_size=qt_q2_aux.superblock_size,
                )
                if gid_aux > 0:
                    valid_fusion_members.setdefault(gid_aux, []).append(pname)
                layer_specs.append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=gid_aux,
                        s_global=float(qt_q2_aux.s_global),
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qt_q2_aux

        role = "norm" if "norm" in pname.lower() else ("bias" if pname.endswith(".bias") else "raw_protected")
        save_dtype = (
            w.dtype
            if not w.is_floating_point()
            else (
                torch.float32
                if (role == "bias" or w.dtype == torch.float32)
                else (w.dtype if w.dtype in (torch.float16, torch.bfloat16, torch.float32) else dtype)
            )
        )
        return make_raw_frk1_record(pname, w.to(save_dtype), role=role)

    frk1_path = out_path / "model.frk1"
    polish_result: Optional[ForwardKLPolishResult] = None
    hidden_q_list: List[torch.Tensor] = list(hidden_list)

    # Use zero-copy 4 MiB reserved header slot for real checkpoints (>= 512 MiB) so finalize() is ~2 ms
    # with 0 B duplicate temp file on disk (instead of copying 30+ GB on spinning HDDs!).
    _reserve_hdr = (4 * 1024 * 1024) if (reader.total_param_bytes >= 512 * 1024 * 1024) else 0
    _calib_save_x_ref: Dict[int, Dict[str, torch.Tensor]] = {}
    _calib_save_x_q: Dict[int, Dict[str, torch.Tensor]] = {}
    _use_cached_calib = (
        cached_calib is not None
        and isinstance(cached_calib, dict)
        and "x_ref_by_layer" in cached_calib
    )

    def _stream_quantize_mistral_3d_moe_stack(
        canon_name: str,
        eid_map: Mapping[int, Mapping[str, str]],
        lidx_cur: Optional[int],
        *,
        chunk_size: int = 128,
    ) -> Any:
        """Stream per-expert 2D MXFP4 weights in GPU-accelerated chunks -> ONE stacked 3D FRK1 record.

        Transfers compact packed uint8 (~0.53 B/param) via pinned H2D and runs fused Triton
        MXFP4 dequant + target quant directly on GPU (zero CPU dequant loop, zero double disk read!).
        """
        eids = sorted(eid_map.keys())
        e_cnt = len(eids)
        first_raw_k = eid_map[eids[0]]["weight"]
        first_sh = reader.shapes[first_raw_k]
        first_dt = reader.dtypes.get(first_raw_k, "")
        n_out = int(first_sh[0])
        k_in = int(first_sh[1]) * (2 if first_dt == "U8" else 1)

        is_fp8_moe = (lidx_cur is not None and lidx_cur in promoted_moe_fp8_layers) or (q_mode == FrankMode.FP8_BLK128)
        is_mc_moe = (
            not is_fp8_moe
            and eff_allow_cold_mc
            and cold_moe_mode == "mode_c"
            and (lidx_cur is None or lidx_cur not in compact_nvfp4_moe_layers)
        )

        def _load_chunk_deq_on_dev(chunk_eids: Sequence[int], out_dt: torch.dtype = dtype) -> torch.Tensor:
            w_keys = [eid_map[e]["weight"] for e in chunk_eids]
            s_keys = [
                f"{wk[:-7]}.weight_scale"
                for wk in w_keys
                if wk.endswith(".weight") and f"{wk[:-7]}.weight_scale" in reader.weight_map
            ]
            loaded_c = reader.load_tensors(w_keys + s_keys, target_dtype=out_dt)
            _record_loaded_batch(loaded_c)
            # Fast batch path: all experts in chunk are MXFP4 uint8 + weight_scale
            if len(s_keys) == len(w_keys) and all(loaded_c[wk].dtype == torch.uint8 for wk in w_keys):
                w_u8_cpu = torch.stack([loaded_c.pop(wk) for wk in w_keys], dim=0)
                sc_u8_cpu = torch.stack([loaded_c.pop(f"{wk[:-7]}.weight_scale") for wk in w_keys], dim=0)
                loaded_c.clear()
                w_u8_d = _to_dev_pinned(w_u8_cpu, dev)
                sc_u8_d = _to_dev_pinned(sc_u8_cpu, dev)
                del w_u8_cpu, sc_u8_cpu
                out_d = dequantize_source_mxfp4(w_u8_d, sc_u8_d, dtype=out_dt)
                del w_u8_d, sc_u8_d
                return out_d
            parts: List[torch.Tensor] = []
            for wk in w_keys:
                wt = loaded_c.pop(wk)
                sc_k = f"{wk[:-7]}.weight_scale" if wk.endswith(".weight") else ""
                if wt.dtype == torch.uint8 and sc_k in loaded_c:
                    parts.append(dequantize_source_mxfp4(_to_dev_pinned(wt, dev), _to_dev_pinned(loaded_c.pop(sc_k), dev), dtype=out_dt))
                elif wt.dtype in fp8_dtypes:
                    parts.append(dequantize_native_fp8_block(_to_dev_pinned(wt, dev), None, dtype=out_dt))
                else:
                    parts.append(_to_dev_pinned(wt, dev, dtype=out_dt))
                del wt
            loaded_c.clear()
            return torch.stack(parts, dim=0)

        if is_fp8_moe:
            fp8_out = torch.empty((e_cnt * n_out, k_in), dtype=torch.uint8)
            sc_out = torch.empty((e_cnt * n_out,), dtype=torch.float32)
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = _load_chunk_deq_on_dev(eids[c0:c1])
                rec_c = make_fp8_row_frk1_record(
                    canon_name, w_c.reshape((c1 - c0) * n_out, k_in), role="moe_packed_3d_fp8", device=dev
                )
                fp8_out[c0 * n_out : c1 * n_out].copy_(rec_c.blobs[0].tensor)
                sc_out[c0 * n_out : c1 * n_out].copy_(rec_c.blobs[1].tensor)
                del w_c, rec_c
            layer_specs.append(
                LayerQuantSpec(
                    name=canon_name,
                    mode=FrankMode.FP8_BLK128,
                    fusion_group=0,
                    s_global=1.0,
                    rotation_kind="none",
                    rotation_block_size=1,
                    rot_seed=0,
                    max_batch_m=int(max_batch_m),
                )
            )
            return FRK1TensorRecord(
                name=canon_name,
                mode=FrankMode.FP8_BLK128,
                logical_shape=(e_cnt * n_out, k_in),
                blobs=[
                    FRK1BlobSpec("w_fp8", fp8_out, "weight", 4096),
                    FRK1BlobSpec("w_scales", sc_out, "scale", 128),
                ],
                fusion_group=0,
                rot_seed=0,
                s_global=1.0,
                group_size=128,
                superblock_size=128,
                extra_meta={
                    "storage": "fp8_row",
                    "role": "moe_packed_3d_l0_fp8" if (lidx_cur == 0 or lidx_cur == first_moe_li) else "moe_packed_3d_fp8",
                    "packed_3d_shape": [e_cnt, n_out, k_in],
                },
            )

        if is_mc_moe:
            mc_n16_m = mixed_rate_n16_map.get(canon_name, eff_mc_n16)
            payload_chunks: List[torch.Tensor] = []
            scale_chunks: List[torch.Tensor] = []
            last_mc = None
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                # Keep BF16 on GPU — Triton Mode-C reads BF16 directly (zero FP32 copy!)
                w_c = _load_chunk_deq_on_dev(eids[c0:c1], out_dt=dtype)
                if calib_mode_norm == "full":
                    mc_c = schur_replay_mode_c_quantize(
                        w_c, n16=mc_n16_m, clip_percentiles=compact_defaults.clip_percentiles
                    ).slab
                else:
                    mc_c = quantize_mode_c(w_c, n16=mc_n16_m)
                payload_chunks.append(mc_c.slab_payload.cpu())
                scale_chunks.append(mc_c.row_scales.cpu())
                last_mc = mc_c
                del w_c
            mc_full = ModeCSlabTensor(
                slab_payload=torch.cat(payload_chunks, dim=0),
                row_scales=torch.cat(scale_chunks, dim=0),
                shape=(e_cnt, n_out, k_in),
                n16=int(last_mc.n16),  # type: ignore[union-attr]
                magic=int(last_mc.magic),  # type: ignore[union-attr]
                unpadded_expert_bytes=int(last_mc.unpadded_expert_bytes),  # type: ignore[union-attr]
                slab_stride_bytes=int(last_mc.slab_stride_bytes),  # type: ignore[union-attr]
                mode=FrankMode.MODE_C_SLAB,
            )
            rec_mc = to_frk1_record(canon_name, mc_full)
            rec_mc.extra_meta.update({"role": "moe_packed_3d_mode_c", "packed_3d_shape": [e_cnt, n_out, k_in]})
            layer_specs.append(
                LayerQuantSpec(
                    name=canon_name,
                    mode=FrankMode.MODE_C_SLAB,
                    fusion_group=0,
                    s_global=1.0,
                    rotation_kind="none",
                    rotation_block_size=1,
                    rot_seed=0,
                    is_cold_moe_expert=True,
                    max_batch_m=int(max_batch_m),
                    codec_family="mode_c",
                    target_mma="register_unpack",
                )
            )
            return rec_mc

        if q_mode == FrankMode.MODE_M_MXFP4_H32:
            wp_out = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
            ws_out = torch.empty((e_cnt * n_out, k_in // 32), dtype=torch.uint8)
            eff_seed = 0
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = _load_chunk_deq_on_dev(eids[c0:c1])
                qt_c = quantize_mxfp4_3d_moe(w_c, rot_seed=int(rot_seed), device=dev)
                wp_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_packed)
                ws_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_scales)
                eff_seed = int(qt_c.rot_seed)
                del w_c, qt_c
            layer_specs.append(
                LayerQuantSpec(
                    name=canon_name,
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    fusion_group=0,
                    s_global=1.0,
                    rotation_kind="block_local_h32" if eff_seed != 0 else "none",
                    rotation_block_size=32 if eff_seed != 0 else 1,
                    rot_seed=eff_seed,
                    max_batch_m=int(max_batch_m),
                )
            )
            return FRK1TensorRecord(
                name=canon_name,
                mode=FrankMode.MODE_M_MXFP4_H32,
                logical_shape=(e_cnt * n_out, k_in),
                blobs=[
                    FRK1BlobSpec("w_packed", wp_out, "weight", 4096),
                    FRK1BlobSpec("w_scales", ws_out, "scale", 128),
                ],
                fusion_group=0,
                rot_seed=eff_seed,
                s_global=1.0,
                group_size=32,
                superblock_size=32,
                extra_meta={
                    "bits": 4,
                    "role": "moe_packed_3d_mxfp4",
                    "packed_3d_shape": [e_cnt, n_out, k_in],
                },
            )

        # Default: MODE_N_NVFP4 — single disk read!
        # For MXFP4 sources, read all experts' packed uint8 ONCE (~850 MB for 512E!) to avoid reading 63 GB twice.
        all_w_keys = [eid_map[e]["weight"] for e in eids]
        all_s_keys = [
            f"{wk[:-7]}.weight_scale"
            for wk in all_w_keys
            if wk.endswith(".weight") and f"{wk[:-7]}.weight_scale" in reader.weight_map
        ]
        if len(all_s_keys) == len(all_w_keys) and first_dt == "U8":
            loaded_all = reader.load_tensors(all_w_keys + all_s_keys, target_dtype=dtype)
            _record_loaded_batch(loaded_all)
            w_u8_all = torch.stack([loaded_all.pop(wk) for wk in all_w_keys], dim=0)
            sc_u8_all = torch.stack([loaded_all.pop(f"{wk[:-7]}.weight_scale") for wk in all_w_keys], dim=0)
            loaded_all.clear()
            # Tight exact max_abs upper-bound / exact scan from GPU dequant in 1 fast pass, then quantize
            # Actually compute exact max_abs in <=14ms on GPU without re-reading disk!
            max_abs = 0.0
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = dequantize_source_mxfp4(
                    _to_dev_pinned(w_u8_all[c0:c1], dev),
                    _to_dev_pinned(sc_u8_all[c0:c1], dev),
                    dtype=dtype,
                )
                cm = float(w_c.abs().amax().item())
                if cm > max_abs:
                    max_abs = cm
                del w_c
            sg = compute_shared_s_global([torch.tensor([max_abs], dtype=torch.float32)])
            wp_out = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
            ws_out = torch.empty((e_cnt * n_out, k_in // 16), dtype=torch.uint8)
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = dequantize_source_mxfp4(
                    _to_dev_pinned(w_u8_all[c0:c1], dev),
                    _to_dev_pinned(sc_u8_all[c0:c1], dev),
                    dtype=dtype,
                )
                qt_c = quantize_nvfp4(w_c.reshape((c1 - c0) * n_out, k_in), s_global=sg, fusion_group=0)
                wp_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_packed.cpu())
                ws_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_scales.cpu())
                del w_c, qt_c
            del w_u8_all, sc_u8_all
        else:
            max_abs = 0.0
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = _load_chunk_deq_on_dev(eids[c0:c1])
                cm = float(w_c.abs().amax().item())
                if cm > max_abs:
                    max_abs = cm
                del w_c
            sg = compute_shared_s_global([torch.tensor([max_abs], dtype=torch.float32)])
            wp_out = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
            ws_out = torch.empty((e_cnt * n_out, k_in // 16), dtype=torch.uint8)
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                w_c = _load_chunk_deq_on_dev(eids[c0:c1])
                qt_c = quantize_nvfp4(w_c.reshape((c1 - c0) * n_out, k_in), s_global=sg, fusion_group=0)
                wp_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_packed.cpu())
                ws_out[c0 * n_out : c1 * n_out].copy_(qt_c.w_scales.cpu())
                del w_c, qt_c
        layer_specs.append(
            LayerQuantSpec(
                name=canon_name,
                mode=FrankMode.MODE_N_NVFP4,
                fusion_group=0,
                s_global=float(sg),
                rotation_kind="none",
                rotation_block_size=1,
                rot_seed=0,
                max_batch_m=int(max_batch_m),
            )
        )
        return FRK1TensorRecord(
            name=canon_name,
            mode=FrankMode.MODE_N_NVFP4,
            logical_shape=(e_cnt * n_out, k_in),
            blobs=[
                FRK1BlobSpec("w_packed", wp_out, "weight", 4096),
                FRK1BlobSpec("w_scales", ws_out, "scale", 128),
            ],
            fusion_group=0,
            rot_seed=0,
            s_global=float(sg),
            group_size=16,
            superblock_size=32,
            extra_meta={
                "role": "moe_packed_3d_nvfp4",
                "packed_3d_shape": [e_cnt, n_out, k_in],
            },
        )

    # Disable overlapping next-layer prefetch when MoE/looped/pre-quantized or <=32 GiB RAM
    _enable_prefetch = (
        (_peak_tracker is None)
        and (reader.total_disk_bytes >= 4 * 1024 * 1024)
        and (not arch.is_moe)
        and (loop_layer_range is None)
        and (not native_q.is_mixed_prequantized)
        and (max_ram_gib is None or float(max_ram_gib) > 32.0)
        and (_available_host_ram_bytes() >= 48 * (1024 ** 3))
    )
    active_layers = [
        lidx for lidx in range(arch.num_layers)
        if layer_keys.get(lidx) or mistral_stacks_by_layer.get(lidx)
    ]
    loop_x_ref_accum: Dict[int, Dict[str, torch.Tensor]] = {}
    loop_calib_passes_executed = 0

    def _run_looped_core_calibration_passes() -> None:
        nonlocal hidden_list, hidden_q_list, loop_calib_passes_executed
        if not (
            calib_mode_norm == "full"
            and not _use_cached_calib
            and meta_layers is not None
            and loop_layer_range is not None
            and int(loop_num_passes) > 1
            and hidden_list
            and loop_calib_passes_executed == 0
        ):
            return
        c0, c1 = int(loop_layer_range[0]), min(int(loop_layer_range[1]), arch.num_layers)
        loop_bufs: Dict[int, Dict[str, List[torch.Tensor]]] = {li_lp: {} for li_lp in range(c0, c1)}
        for _pass_i in range(int(loop_num_passes)):
            for li_lp in range(c0, c1):
                lp_params, _ = _load_unit_params(layer_keys[li_lp])
                if li_lp < len(meta_layers):
                    hidden_list, xref_lp = _run_streaming_decoder_layer_forward(
                        meta_layers[li_lp],
                        layer_prefix=layer_prefix_template.format(i=li_lp),
                        layer_params=lp_params,
                        hidden_list=hidden_list,
                        rotary_emb=rotary_emb,
                        target_linear_names=quant_linears_by_layer.get(li_lp, ()),
                        dev=dev,
                        dtype=dtype,
                        attn_impl=attn_impl,
                    )
                    for xk, xv in xref_lp.items():
                        loop_bufs[li_lp].setdefault(xk, []).append(xv)
                lp_params.clear()
                del lp_params
                gc.collect()
                _empty_accel_cache(dev)
            loop_calib_passes_executed += 1
        for li_lp, bmap_lp in loop_bufs.items():
            loop_x_ref_accum[li_lp] = {
                xk: torch.cat(chunks, dim=0)[:2048]
                for xk, chunks in bmap_lp.items()
                if chunks
            }
        del loop_bufs
        gc.collect()
        hidden_q_list = list(hidden_list)

    with StreamingFRK1Writer(frk1_path, reserve_header_bytes=_reserve_hdr, async_write=True) as writer:
        if loop_layer_range is not None and int(loop_layer_range[0]) == 0:
            _run_looped_core_calibration_passes()
        # -----------------------------------------------------------------
        # Stream Transformer Layers 0 .. num_layers-1 (strictly O(1 layer)!)
        # -----------------------------------------------------------------
        layer_stream = _AsyncPrefetchIterator(
            active_layers,
            lambda li: _load_unit_params(layer_keys[li]),
            enabled=_enable_prefetch,
        )
        for lidx, (layer_params, layer_fp8_pt) in layer_stream:
            keys_l = layer_keys[lidx]
            layer_absorbed_set = set()

            # Step 1 (layer-local): Optional RoPE-free ManifoldKV R_v / MLA absorption
            if absorb_manifold_kv:
                if lidx in mla_by_layer:
                    for idx, mla in mla_by_layer[lidx]:
                        dkv_w_name = f"{mla['w_dkv']}.weight"
                        uk_w_name = f"{mla['w_uk']}.weight"
                        uv_w_name = f"{mla['w_uv']}.weight"
                        dkv_b_name = f"{mla['w_dkv']}.bias"
                        ln_w_name = f"{mla['kv_a_layernorm']}.weight" if "kv_a_layernorm" in mla else None
                        d_c = int(layer_params[dkv_w_name].shape[0])
                        q_lat = random_haar_orthogonal(d_c, seed=int(rv_seed) + idx, dtype=torch.float32)
                        abs_mla = absorb_mla_latent_rotation(
                            w_dkv=layer_params[dkv_w_name],
                            w_uk=layer_params[uk_w_name],
                            w_uv=layer_params[uv_w_name],
                            q_latent=q_lat,
                            kv_a_layernorm_weight=layer_params.get(ln_w_name) if ln_w_name else None,
                            b_dkv=layer_params.get(dkv_b_name),
                        )
                        layer_params[dkv_w_name] = abs_mla.w_dkv_absorbed
                        layer_params[uk_w_name] = abs_mla.w_uk_absorbed
                        layer_params[uv_w_name] = abs_mla.w_uv_absorbed
                        layer_absorbed_set.update((dkv_w_name, uk_w_name, uv_w_name))
                        if abs_mla.b_dkv_absorbed is not None and dkv_b_name in layer_params:
                            layer_params[dkv_b_name] = abs_mla.b_dkv_absorbed
                        if abs_mla.kv_a_layernorm_weight_new is not None and ln_w_name:
                            layer_params[ln_w_name] = abs_mla.kv_a_layernorm_weight_new
                        absorbed_mla_layers.append(mla["parent"])
                elif lidx in vo_by_layer:
                    for vo_lidx, v_mod_name, o_mod_name in vo_by_layer[lidx]:
                        validate_absorption_target(v_mod_name, has_rope=True)
                        validate_absorption_target(o_mod_name, has_rope=True)
                        v_w_name = f"{v_mod_name}.weight"
                        o_w_name = f"{o_mod_name}.weight"
                        v_b_name = f"{v_mod_name}.bias"
                        layer_seed = int(rv_seed) + int(vo_lidx)
                        r_v = random_haar_orthogonal(arch.head_dim, seed=layer_seed, dtype=torch.float32)
                        abs_vo = absorb_rv_into_wv_wo(
                            w_v=layer_params[v_w_name],
                            w_o=layer_params[o_w_name],
                            r_v=r_v,
                            num_q_heads=arch.num_q_heads,
                            num_kv_heads=arch.num_kv_heads,
                            b_v=layer_params.get(v_b_name),
                        )
                        layer_params[v_w_name] = abs_vo.w_v_absorbed
                        layer_params[o_w_name] = abs_vo.w_o_absorbed
                        layer_absorbed_set.update((v_w_name, o_w_name))
                        if abs_vo.b_v_absorbed is not None and v_b_name in layer_params:
                            layer_params[v_b_name] = abs_vo.b_v_absorbed
                        absorbed_vo_layers.append(
                            {"layer_idx": int(vo_lidx), "v_proj": v_mod_name, "o_proj": o_mod_name, "seed": layer_seed}
                        )

            # Step 2 (layer-local): k_proj.bias metadata extraction (Law 5 FP32)
            for pname in list(layer_params.keys()):
                if pname not in k_bias_by_name:
                    continue
                b_tensor = layer_params[pname]
                if arch.num_kv_heads > 0 and arch.head_dim > 0 and b_tensor.numel() == arch.num_kv_heads * arch.head_dim:
                    kb_meta = extract_k_proj_bias_for_manifold_kv(
                        b_tensor, num_kv_heads=arch.num_kv_heads, head_dim=arch.head_dim
                    )
                    layer_params[pname] = kb_meta.bias_fp32
                    k_proj_biases_meta[pname] = {
                        "layer_idx": int(k_bias_by_name[pname]),
                        "num_kv_heads": int(kb_meta.num_kv_heads),
                        "head_dim": int(kb_meta.head_dim),
                        "peak_channel_indices": list(kb_meta.peak_channel_indices),
                        "peak_magnitudes": list(kb_meta.peak_magnitudes),
                        "c_fast_anchor_channels": {str(k): list(v) for k, v in kb_meta.c_fast_anchor_channels.items()},
                        "per_head_max_abs": list(kb_meta.per_head_max_abs),
                        "dtype_contract": "fp32",
                    }
                else:
                    layer_params[pname] = b_tensor.to(torch.float32)
                    k_proj_biases_meta[pname] = {"layer_idx": int(k_bias_by_name[pname]), "dtype_contract": "fp32"}

            # Step 3 (layer-local): Streaming Path-B block-to-block calibration forward + FEED (or calib-cache hit!)
            x_ref_layer: Dict[str, torch.Tensor] = {}
            x_q_layer: Dict[str, torch.Tensor] = {}
            layer_prefix_cur: Optional[str] = None
            layer_rot_cur: Optional[nn.Module] = None
            if calib_mode_norm == "full" and _use_cached_calib and cached_calib is not None:
                c_ref = cached_calib.get("x_ref_by_layer", {}).get(lidx, {})
                c_q = cached_calib.get("x_q_by_layer", {}).get(lidx, {})
                x_ref_layer = {str(k): v.to(torch.float32) for k, v in c_ref.items()}
                x_q_layer = {str(k): v.to(torch.float32) for k, v in c_q.items()} if c_q else x_ref_layer
            elif calib_mode_norm == "full" and meta_layers is not None and lidx < len(meta_layers) and hidden_list:
                layer_prefix = layer_prefix_template.format(i=lidx)
                layer_prefix_cur = layer_prefix
                text_cfg_l = getattr(config, "text_config", None) or config
                layer_rope_thetas = getattr(text_cfg_l, "layer_rope_theta", None)
                layer_rot = rotary_emb
                if isinstance(layer_rope_thetas, (list, tuple)) and lidx < len(layer_rope_thetas) and not layer_rope_thetas[lidx]:
                    layer_rot = None
                layer_rot_cur = layer_rot
                in_executed_loop = (
                    loop_layer_range is not None
                    and int(loop_num_passes) > 1
                    and (loop_layer_range[0] <= lidx < loop_layer_range[1])
                    and lidx in loop_x_ref_accum
                )
                if in_executed_loop:
                    x_ref_layer = dict(loop_x_ref_accum.pop(lidx))
                    x_q_layer = x_ref_layer
                else:
                    fwd_layer_params = layer_params
                    if lidx in mistral_stacks_by_layer:
                        est_exp_bytes = sum(
                            sum(_logical_numel(v["weight"]) * 4 for v in eid_map.values() if "weight" in v)
                            for eid_map in mistral_stacks_by_layer[lidx].values()
                        )
                        if est_exp_bytes <= 256 * 1024 * 1024:
                            fwd_layer_params = dict(layer_params)
                            for canon_k, eid_map in mistral_stacks_by_layer[lidx].items():
                                eids_s = sorted(eid_map.keys())
                                w_keys = [eid_map[e]["weight"] for e in eids_s]
                                s_keys = [
                                    f"{wk[:-7]}.weight_scale"
                                    for wk in w_keys
                                    if wk.endswith(".weight") and f"{wk[:-7]}.weight_scale" in reader.weight_map
                                ]
                                ld_m = reader.load_tensors(w_keys + s_keys, target_dtype=dtype)
                                parts_m = []
                                for wk in w_keys:
                                    wt = ld_m[wk]
                                    sc_k = f"{wk[:-7]}.weight_scale" if wk.endswith(".weight") else ""
                                    if wt.dtype == torch.uint8 and sc_k in ld_m:
                                        parts_m.append(dequantize_source_mxfp4(wt, ld_m[sc_k], dtype=torch.float32))
                                    else:
                                        parts_m.append(wt.to(torch.float32))
                                fwd_layer_params[canon_k] = torch.stack(parts_m, dim=0)
                                del ld_m, parts_m
                    hidden_list, x_ref_layer = _run_streaming_decoder_layer_forward(
                        meta_layers[lidx],
                        layer_prefix=layer_prefix,
                        layer_params=fwd_layer_params,
                        hidden_list=hidden_list,
                        rotary_emb=layer_rot,
                        target_linear_names=quant_linears_by_layer.get(lidx, ()),
                        dev=dev,
                        dtype=dtype,
                        attn_impl=attn_impl,
                    )
                    if lidx == 0 or not hidden_q_list:
                        x_q_layer = x_ref_layer
                    else:
                        _, x_q_layer = _run_streaming_decoder_layer_forward(
                            meta_layers[lidx],
                            layer_prefix=layer_prefix,
                            layer_params=fwd_layer_params,
                            hidden_list=hidden_q_list,
                            rotary_emb=layer_rot,
                            target_linear_names=quant_linears_by_layer.get(lidx, ()),
                            dev=dev,
                            dtype=dtype,
                            attn_impl=attn_impl,
                        )
                    if fwd_layer_params is not layer_params:
                        fwd_layer_params.clear()
                        del fwd_layer_params
                for rname in routers_by_layer.get(lidx, ()):
                    block_prefix = rname.rsplit(".", 1)[0]
                    # Skip expensive CPU FEED synthesis when no 2D per-expert modules exist for this block
                    if block_prefix not in arch.moe_experts_by_block:
                        continue
                    rw_name = f"{rname}.weight"
                    if rw_name not in layer_params:
                        continue
                    r_w_fp32 = layer_params[rw_name].to(torch.float32)
                    x_block = None
                    for cand_name, x_t in x_ref_layer.items():
                        if cand_name.startswith(block_prefix) and x_t.shape[-1] == r_w_fp32.shape[1]:
                            x_block = x_t
                            break
                    if x_block is None:
                        x_block = torch.randn((max(16, r_w_fp32.shape[1]), r_w_fp32.shape[1]), dtype=torch.float32)
                    top_k = min(2, int(r_w_fp32.shape[0]))
                    f_rep = feed_synthesize_cold_expert_tokens(
                        router_weight=r_w_fp32,
                        x_cal=x_block,
                        top_k=top_k,
                        min_tokens_per_expert=min(64, r_w_fp32.shape[1] + 8),
                        steps=15,
                    )
                    feed_reports.append(f_rep)
                    if block_prefix in arch.moe_experts_by_block:
                        for eidx, exp_linears in arch.moe_experts_by_block[block_prefix].items():
                            if eidx in f_rep.expert_activations:
                                xe = f_rep.expert_activations[eidx]
                                for elin in exp_linears:
                                    w_e = layer_params.get(f"{elin}.weight")
                                    if w_e is not None and w_e.shape[1] == xe.shape[1]:
                                        x_ref_layer[elin] = xe
                if cache_dir is not None:
                    _calib_save_x_ref[lidx] = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in x_ref_layer.items()}
                    if x_q_layer is not x_ref_layer:
                        _calib_save_x_q[lidx] = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in x_q_layer.items()}

            # Re-rank 2D MoE experts in this layer using live/cached calibration activations or Fisher!
            if arch.moe_experts_by_block and (x_ref_layer or cached_row_fisher_flat) and (eff_allow_cold_mc or cold_moe_mode in ("nvfp4", "mxfp4")):
                if cold_moe_mode != "mode_c" or (eff_allow_cold_mc and max_batch_m < 32):
                    for _bp, exp_map in arch.moe_experts_by_block.items():
                        if _extract_layer_index(f"{_bp}.w") != lidx:
                            continue
                        for _elin_list in exp_map.values():
                            for _elin in _elin_list:
                                cold_expert_weights.discard(f"{_elin}.weight")
                        ranked_live = _rank_2d_experts_by_importance(
                            exp_map,
                            layer_params,
                            x_ref_map=(x_ref_layer or cached_x_ref_flat or None),
                            row_fisher_map=(cached_row_fisher_flat or None),
                        )
                        n_hot = max(1, int(math.ceil(len(ranked_live) * float(hot_expert_fraction))))
                        for eid in ranked_live[n_hot:]:
                            for lin_name in exp_map[eid]:
                                if _is_shared_expert(lin_name):
                                    continue
                                if protect_spine and _is_layer0_moe_gate_or_up(lin_name):
                                    continue
                                cold_expert_weights.add(f"{lin_name}.weight")

            # Step 5 (layer-local): GPU-accelerated shared norm folding + shared s_global (Law 3 & Law 4)
            layer_folded_norms: Dict[str, bool] = {}
            layer_group_s_global: Dict[int, float] = {}
            for gid in layer_fusion_groups.get(lidx, ()):
                members = arch.fusion_groups[gid]
                if q_mode == FrankMode.MODE_N_NVFP4:
                    is_attn_grp = any(
                        _is_attention_projection(m[: -len(".weight")])
                        for m in members
                        if m.endswith(".weight")
                    )
                    skip_fold = (
                        is_attn_grp and attn_prec_norm not in ("same", "nvfp4", "mode_c")
                    ) or (
                        bool(edge_mlp_layer_indices)
                        and any(_extract_layer_index(m) in edge_mlp_layer_indices for m in members)
                    )
                    pnorm_name = arch.group_preceding_norm.get(gid)
                    if not skip_fold and pnorm_name is not None and pnorm_name in layer_params:
                        present = [
                            m for m in members
                            if m in layer_params and layer_params[m].ndim == 2 and layer_params[m].shape[1] % 32 == 0
                        ]
                        gamma = layer_params[pnorm_name]
                        if present and gamma.ndim == 1 and gamma.numel() == int(layer_params[present[0]].shape[1]):
                            k_dim = int(layer_params[present[0]].shape[1])
                            if all(layer_params[m].shape[1] == k_dim for m in present):
                                unit_offset_norm = _uses_unit_offset_rmsnorm(arch.model_type)
                                x_g_m = present[0][: -len(".weight")] if present[0].endswith(".weight") else present[0]
                                x_g_cal = x_ref_layer.get(x_g_m)
                                w_fold_map = {m: layer_params[m].to(device=dev, dtype=torch.float32) for m in present}
                                fold_target_mode = (
                                    FrankMode.MODE_C_SLAB
                                    if ((not is_attn_grp) and (not arch.is_moe) and is_compact_or_q2 and eff_allow_cold_mc)
                                    else FrankMode.MODE_N_NVFP4
                                )
                                fold_res = fold_rmsnorm_and_post_scales(
                                    w_fold_map,
                                    norm_gamma=gamma.to(device=dev, dtype=torch.float32),
                                    unit_offset=unit_offset_norm,
                                    x_cal=x_g_cal.to(dev) if x_g_cal is not None else None,
                                    target_mode=fold_target_mode,
                                    enforce_monotonic=True,
                                )
                                if fold_res.accepted and fold_res.folded_gamma is not None:
                                    d_shared_cpu = fold_res.diag_d.to("cpu")
                                    folded_gamma = fold_res.folded_gamma.to("cpu", dtype=gamma.dtype)
                                    eff_folded = (
                                        (1.0 + folded_gamma.to(torch.float32))
                                        if unit_offset_norm
                                        else folded_gamma.to(torch.float32)
                                    )
                                    is_non_unit = not torch.allclose(
                                        d_shared_cpu, torch.ones_like(d_shared_cpu), atol=1e-5
                                    )
                                    if is_non_unit:
                                        assert_non_binarized_in_scales(
                                            eff_folded.to(gamma.dtype), folded_d_is_non_unit=True
                                        )
                                        folded_d_is_non_unit = True
                                    layer_params[pnorm_name] = folded_gamma
                                    for m in present:
                                        layer_params[m] = fold_res.folded_weights[m].to("cpu", dtype=layer_params[m].dtype)
                                        # Keep Path-B calibration activations matched to folded weights:
                                        # (X / d) @ (W * d)^T == X @ W^T!
                                        m_mod = m[: -len(".weight")] if m.endswith(".weight") else m
                                        if m_mod in x_ref_layer:
                                            x_ref_layer[m_mod] = (
                                                x_ref_layer[m_mod].to(torch.float32)
                                                / d_shared_cpu.clamp(min=1e-6).unsqueeze(0)
                                            ).to(x_ref_layer[m_mod].dtype)
                                        if (x_q_layer is not x_ref_layer) and (m_mod in x_q_layer):
                                            x_q_layer[m_mod] = (
                                                x_q_layer[m_mod].to(torch.float32)
                                                / d_shared_cpu.clamp(min=1e-6).unsqueeze(0)
                                            ).to(x_q_layer[m_mod].dtype)
                                    layer_folded_norms[pnorm_name] = True
                                del w_fold_map, fold_res

                present_tensors = [
                    layer_params[m] for m in members if m in layer_params and layer_params[m].ndim == 2
                ]
                if present_tensors:
                    layer_group_s_global[int(gid)] = compute_shared_s_global(present_tensors)

            # Step 6 (layer-local): Quantize every tensor in layer `lidx` and stream directly to disk!
            in_loop_core_cur = (
                loop_layer_range is not None and loop_layer_range[0] <= lidx < loop_layer_range[1]
            )
            need_q_replay = (
                calib_mode_norm == "full"
                and meta_layers is not None
                and layer_prefix_cur is not None
                and bool(hidden_q_list)
                and (lidx + 1 < arch.num_layers)
                and (not in_loop_core_cur)
            )
            layer_deq_params: Dict[str, torch.Tensor] = {}
            for pname in keys_l:
                if pname not in layer_params:
                    continue
                w_cur = layer_params.pop(pname)
                extra_comps: List[Tuple[str, FRK1TensorRecord, torch.Tensor]] = []
                qobj = _quantize_unit_tensor(
                    pname,
                    w_cur,
                    unit_fp8_pt=layer_fp8_pt,
                    absorbed_set=layer_absorbed_set,
                    group_s_global=layer_group_s_global,
                    folded_norm_params=layer_folded_norms,
                    x_ref_layer=x_ref_layer,
                    x_q_layer=x_q_layer,
                    extra_comp_out=extra_comps,
                )
                del w_cur
                if qobj is not None:
                    writer.add_tensor(pname, qobj)
                    for c_name, c_rec, _ in extra_comps:
                        writer.add_tensor(c_name, c_rec)
                    if need_q_replay:
                        if hasattr(qobj, "dequantize"):
                            w_deq = qobj.dequantize(dtype=torch.float32)
                            if extra_comps:
                                w_deq = w_deq + extra_comps[0][2].to(w_deq.device)
                            layer_deq_params[pname] = w_deq.to(dtype)
                        elif isinstance(qobj, FRK1TensorRecord):
                            st = qobj.extra_meta.get("storage", "raw")
                            if st == "fp8_row":
                                from .zipf_mckp import _dequantize_signed_e4m3_rows

                                bmap = {b.name: b.tensor for b in qobj.blobs}
                                wf8, wsc = bmap["w_fp8"], bmap["w_scales"]
                                if wf8.ndim == 2 and wf8.shape[0] > 16384:
                                    nrows, ncols = int(wf8.shape[0]), int(wf8.shape[1])
                                    out_d = torch.empty((nrows, ncols), dtype=dtype)
                                    for r0 in range(0, nrows, 16384):
                                        r1 = min(nrows, r0 + 16384)
                                        out_d[r0:r1].copy_(
                                            _dequantize_signed_e4m3_rows(wf8[r0:r1], wsc[r0:r1]).to(dtype)
                                        )
                                    layer_deq_params[pname] = out_d
                                else:
                                    layer_deq_params[pname] = _dequantize_signed_e4m3_rows(wf8, wsc).to(dtype)
                            elif st == "fp8_block":
                                bmap = {b.name: b.tensor for b in qobj.blobs}
                                blk = qobj.extra_meta.get("block_size", [128, 128])
                                layer_deq_params[pname] = dequantize_native_fp8_block(
                                    bmap["w_fp8"].view(torch.float8_e4m3fn),
                                    bmap["weight_scale_inv"],
                                    block_size=(int(blk[0]), int(blk[1])),
                                    dtype=dtype,
                                )
                            elif qobj.mode in (
                                FrankMode.MODE_N_NVFP4,
                                FrankMode.MODE_N_INT4_G128,
                                FrankMode.MODE_M_MXFP4_H32,
                                FrankMode.MODE_M_MXFP6_H32,
                                FrankMode.MODE_C_SLAB,
                            ):
                                w_deq = from_frk1_record(qobj).dequantize(dtype=torch.float32)
                                if extra_comps:
                                    w_deq = w_deq + extra_comps[0][2].to(w_deq.device)
                                layer_deq_params[pname] = w_deq.to(dtype)
                            else:
                                layer_deq_params[pname] = qobj.blobs[0].tensor
                            p3d = qobj.extra_meta.get("packed_3d_shape")
                            if p3d and pname in layer_deq_params:
                                layer_deq_params[pname] = layer_deq_params[pname].reshape(tuple(int(d) for d in p3d))
                    del qobj, extra_comps

            # Stream 64-expert chunks for Mistral stacked 3D MoE tensors in this layer
            for canon_k, eid_map in mistral_stacks_by_layer.get(lidx, {}).items():
                rec_stack = _stream_quantize_mistral_3d_moe_stack(canon_k, eid_map, lidx, chunk_size=64)
                writer.add_tensor(canon_k, rec_stack)
                if need_q_replay and len(eid_map) <= 256:
                    p3d_s = rec_stack.extra_meta.get("packed_3d_shape")
                    est_b = (math.prod(p3d_s) * 2) if p3d_s else 0
                    if 0 < est_b <= 256 * 1024 * 1024:
                        layer_deq_params[canon_k] = from_frk1_record(rec_stack).dequantize(dtype=torch.float32).reshape(
                            tuple(int(d) for d in p3d_s)
                        ).to(dtype)
                del rec_stack

            # Propagate quantized hidden state `hidden_q_list` to layer `lidx + 1` so Qronos
            # receives true asymmetric `x_q != x_ref` activations across all layers!
            if (
                need_q_replay
                and layer_deq_params
                and not (loop_layer_range is not None and loop_layer_range[0] <= lidx < loop_layer_range[1])
            ):
                hidden_q_list, _ = _run_streaming_decoder_layer_forward(
                    meta_layers[lidx],
                    layer_prefix=layer_prefix_cur,  # type: ignore[arg-type]
                    layer_params=layer_deq_params,
                    hidden_list=hidden_q_list,
                    rotary_emb=layer_rot_cur,
                    target_linear_names=(),
                    dev=dev,
                    dtype=dtype,
                    attn_impl=attn_impl,
                )
            layer_deq_params.clear()
            del layer_deq_params

            # Release ALL layer `lidx` tensors immediately -> strictly O(1 layer) RAM/VRAM!
            if verbose and ((lidx + 1) % 4 == 0 or lidx == 0 or lidx == arch.num_layers - 1):
                print(
                    f"  [streaming layer {lidx+1}/{arch.num_layers}] elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )
            layer_params.clear()
            layer_fp8_pt.clear()
            x_ref_layer.clear()
            if x_q_layer is not x_ref_layer:
                x_q_layer.clear()
            del layer_params, layer_fp8_pt, x_ref_layer, x_q_layer
            if ((lidx + 1) % 8 == 0) or (lidx == arch.num_layers - 1):
                gc.collect()
                _empty_accel_cache(dev)
            if loop_layer_range is not None and (lidx + 1) == int(loop_layer_range[0]):
                _run_looped_core_calibration_passes()

        # -----------------------------------------------------------------
        # Stream Final Non-Layer Tensors (embed_tokens, final_norm, lm_head)
        # -----------------------------------------------------------------
        if absorbed_mla_layers:
            absorbed_meta = {
                "enabled": True,
                "kind": "mla",
                "rv_seed": int(rv_seed),
                "layers": absorbed_mla_layers,
                "deleted_online_latent_rotations_pct": 100.0,
                "deleted_online_gemms_per_layer": 2,
            }
        elif absorbed_vo_layers:
            absorbed_meta = {
                "enabled": True,
                "kind": "vo",
                "rv_seed": int(rv_seed),
                "head_dim": int(arch.head_dim),
                "num_q_heads": int(arch.num_q_heads),
                "num_kv_heads": int(arch.num_kv_heads),
                "layers": absorbed_vo_layers,
                "deleted_online_gemms_per_layer": 2,
            }

        # Compute h_bf16 from final_norm if Path B streaming calibration ran (or load from calib_cache)
        h_bf16: Optional[torch.Tensor] = None
        if calib_mode_norm == "full" and _use_cached_calib and cached_calib is not None and cached_calib.get("h_bf16") is not None:
            h_bf16 = cached_calib["h_bf16"].to(torch.float32)
        elif (
            calib_mode_norm == "full"
            and hidden_list
            and meta_base is not None
            and fnorm_weight_name is not None
            and reader.has_key(fnorm_weight_name)
        ):
            fn_meta = (
                getattr(meta_base, "norm", None)
                or getattr(meta_base, "ln_f", None)
                or getattr(meta_base, "final_layernorm", None)
            )
            if fn_meta is not None:
                fn_loaded = reader.load_tensors([fnorm_weight_name], target_dtype=dtype)
                _record_loaded_batch(fn_loaded)
                nmod = copy.deepcopy(fn_meta).to_empty(device=dev).eval()
                nmod.load_state_dict({"weight": fn_loaded[fnorm_weight_name].to(device=dev, dtype=dtype)}, strict=False, assign=True)
                chunks_h = []
                with torch.no_grad():
                    for h_cpu in hidden_list:
                        chunks_h.append(nmod(h_cpu.to(device=dev, dtype=dtype)).detach().reshape(-1, h_cpu.shape[-1]).to("cpu", dtype=torch.float32))
                h_bf16 = torch.cat(chunks_h, dim=0)[:256]
                del nmod, fn_loaded, chunks_h
        hidden_list.clear()

        if cache_dir is not None and calib_mode_norm == "full" and not _use_cached_calib and (_calib_save_x_ref or h_bf16 is not None):
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "x_ref_by_layer": _calib_save_x_ref,
                    "x_q_by_layer": _calib_save_x_q,
                    "h_bf16": h_bf16.detach().to("cpu", dtype=torch.bfloat16) if h_bf16 is not None else None,
                },
                str(cache_dir / "calib_activations.pt"),
            )
        _calib_save_x_ref.clear()
        _calib_save_x_q.clear()

        # Handle final_norm + lm_head together if Step 7 Forward-KL polish applies, else 1 tensor at a time
        handled_non_layer = set()
        if (
            calib_mode_norm == "full"
            and h_bf16 is not None
            and h_bf16.shape[0] >= 2
            and fnorm_weight_name is not None
            and lm_head_weight_name is not None
            and reader.has_key(fnorm_weight_name)
            and reader.has_key(lm_head_weight_name)
            and polish_steps > 0
        ):
            fn_params, _ = _load_unit_params([fnorm_weight_name])
            lm_params, lm_fp8_pt = _load_unit_params([lm_head_weight_name])
            lm_obj = _quantize_unit_tensor(
                lm_head_weight_name,
                lm_params[lm_head_weight_name],
                unit_fp8_pt=lm_fp8_pt,
                absorbed_set=set(),
                group_s_global={},
                folded_norm_params={},
                x_ref_layer={},
            )
            del lm_params, lm_fp8_pt
            fnorm_w = fn_params[fnorm_weight_name].to(torch.float32)
            del fn_params
            unit_offset_fnorm = _uses_unit_offset_rmsnorm(arch.model_type)
            eff_gamma = (1.0 + fnorm_w) if unit_offset_fnorm else fnorm_w
            safe_gamma = torch.where(eff_gamma.abs() > 1e-6, eff_gamma, torch.ones_like(eff_gamma))
            h_unit = h_bf16 / safe_gamma.unsqueeze(0)
            if isinstance(lm_obj, ZipfMCKPVocab):
                # In streaming mode, h_unit = h_bf16 / eff_gamma so h_unit * eff_gamma == h_bf16
                # identically (initial KL == 0.0). Skip 5+ GB CPU lm_head dequantization on large vocabs.
                lm_numel = int(lm_obj.shape[0]) * int(lm_obj.shape[1])
                if lm_numel > 64_000_000:
                    lm_w_q = None
                else:
                    lm_w_q = lm_obj.dequantize(dtype=torch.float32)
            else:
                from .zipf_mckp import _dequantize_signed_e4m3_rows

                bmap = {b.name: b.tensor for b in lm_obj.blobs}
                lm_w_q = None if int(bmap["w_fp8"].numel()) > 64_000_000 else _dequantize_signed_e4m3_rows(bmap["w_fp8"], bmap["w_scales"])
            if lm_w_q is None:
                polish_dev = torch.device("cpu")
                eff_polish_steps = 0
            else:
                polish_dev = dev if (_is_accel(dev) and lm_w_q.numel() * 4 < 6_000_000_000) else torch.device("cpu")
                eff_polish_steps = int(polish_steps)
                if polish_dev.type == "cpu" and lm_w_q.numel() > 200_000_000:
                    eff_polish_steps = 0
            if eff_polish_steps > 0:
                eos_ids, tool_ids = _extract_tool_and_eos_ids(config, tokenizer, int(lm_w_q.shape[0]))
                h_unit_p = h_unit.to(polish_dev)
                h_bf16_p = h_bf16.to(polish_dev)
                lm_w_p = lm_w_q.to(polish_dev)
                eff_gamma_p = eff_gamma.to(polish_dev)
                polish_result = forward_kl_zero_byte_polish(
                    forward_quant_hidden=lambda params: h_unit_p * params[0].unsqueeze(0),
                    scale_params=[eff_gamma_p],
                    h_bf16=h_bf16_p,
                    lm_head_weight=lm_w_p,
                    eos_token_ids=eos_ids,
                    tool_token_ids=tool_ids,
                    steps=eff_polish_steps,
                    lr=5e-3,
                    damping=float(compact_defaults.forward_kl_damping),
                    assistant_mask=None,
                    allow_negative=unit_offset_fnorm,
                )
                pol_eff = polish_result.polished_scale_params[0].to("cpu", dtype=torch.float32)
                polished_gamma = ((pol_eff - 1.0) if unit_offset_fnorm else pol_eff).to(dtype)
                del h_unit_p, h_bf16_p, lm_w_p, eff_gamma_p, pol_eff
            else:
                polished_gamma = fnorm_w.to(dtype)
            writer.add_tensor(
                fnorm_weight_name,
                make_raw_frk1_record(fnorm_weight_name, polished_gamma, role="norm_kl_polished"),
            )
            writer.add_tensor(lm_head_weight_name, lm_obj)
            handled_non_layer.update((fnorm_weight_name, lm_head_weight_name))
            del lm_obj, lm_w_q, h_unit, fnorm_w, polished_gamma
            gc.collect()
            _empty_accel_cache(dev)

        rem_non_layer = [
            pname
            for pname in non_layer_keys
            if pname not in handled_non_layer
            and not (arch.tie_word_embeddings and embed_weight_name and pname == embed_weight_name and lm_head_weight_name)
        ]
        # Law 4: Stream any non-layer fused groups (e.g. mtp_layers.0.attention.{wq,wk,wv} or
        # vision QKV/GateUp when quantized) one small group at a time with shared s_global!
        rem_non_layer_set = set(rem_non_layer)
        handled_fused_non_layer = set()
        non_layer_gids = sorted({
            int(name_to_gid[pn])
            for pn in rem_non_layer
            if name_to_gid.get(pn, 0) > 0
        })
        for nl_gid in non_layer_gids:
            grp_keys = [m for m in arch.fusion_groups[nl_gid] if m in rem_non_layer_set]
            if not grp_keys:
                continue
            grp_params, grp_fp8_pt = _load_unit_params(grp_keys)
            present_2d = [grp_params[m] for m in grp_keys if m in grp_params and grp_params[m].ndim == 2]
            nl_group_sg = {int(nl_gid): compute_shared_s_global(present_2d)} if present_2d else {}
            for pname in grp_keys:
                if pname not in grp_params:
                    continue
                handled_fused_non_layer.add(pname)
                qobj = _quantize_unit_tensor(
                    pname,
                    grp_params[pname],
                    unit_fp8_pt=grp_fp8_pt,
                    absorbed_set=set(),
                    group_s_global=nl_group_sg,
                    folded_norm_params={},
                    x_ref_layer={},
                )
                if qobj is not None:
                    writer.add_tensor(pname, qobj)
                    del qobj
            grp_params.clear()
            grp_fp8_pt.clear()
            del grp_params, grp_fp8_pt, nl_group_sg

        rem_non_layer_single = [pn for pn in rem_non_layer if pn not in handled_fused_non_layer]
        # Group small non-layer tensors (vision norms/biases/projections, etc.) into <=128 MiB batches
        # instead of 1-tensor-per-open + 600x gc.collect() stalls!
        nl_batches: List[List[str]] = []
        cur_batch: List[str] = []
        cur_bytes = 0
        for pn in rem_non_layer_single:
            est_b = _logical_numel(pn) * 2
            if est_b >= 32 * 1024 * 1024:
                if cur_batch:
                    nl_batches.append(cur_batch)
                    cur_batch = []
                    cur_bytes = 0
                nl_batches.append([pn])
            else:
                if cur_batch and (cur_bytes + est_b > 128 * 1024 * 1024 or len(cur_batch) >= 64):
                    nl_batches.append(cur_batch)
                    cur_batch = []
                    cur_bytes = 0
                cur_batch.append(pn)
                cur_bytes += est_b
        if cur_batch:
            nl_batches.append(cur_batch)

        non_layer_stream = _AsyncPrefetchIterator(
            nl_batches,
            lambda batch_keys: _load_unit_params(batch_keys),
            enabled=_enable_prefetch,
        )
        for batch_keys, (u_params, u_fp8_pt) in non_layer_stream:
            big_batch = False
            for pname in batch_keys:
                if pname not in u_params:
                    continue
                t_val = u_params.pop(pname)
                if t_val.numel() * t_val.element_size() >= 128 * 1024 * 1024:
                    big_batch = True
                qobj = _quantize_unit_tensor(
                    pname,
                    t_val,
                    unit_fp8_pt=u_fp8_pt,
                    absorbed_set=set(),
                    group_s_global={},
                    folded_norm_params={},
                    x_ref_layer={},
                )
                del t_val
                if qobj is not None:
                    writer.add_tensor(pname, qobj)
                    del qobj
            u_params.clear()
            u_fp8_pt.clear()
            del u_params, u_fp8_pt
            if big_batch:
                _empty_accel_cache(dev)

        # Stream any non-layer stacked Mistral MoE tensors (e.g. mtp_layers.0.*)
        for canon_k, eid_map in mistral_stacks_non_layer.items():
            rec_stack = _stream_quantize_mistral_3d_moe_stack(canon_k, eid_map, None, chunk_size=128)
            writer.add_tensor(canon_k, rec_stack)
            del rec_stack

        # Step 8: Validate ALL 6 Non-Composition Laws + R141
        domain_spec = DomainPrecisionSpec(
            gdn_state_dtype="fp8_ef" if arch.is_hybrid_gdn else "bf16",
            gdn_state_error_feedback=True,
            router_dtype="fp32",
            k_proj_bias_dtype="fp32",
            drafter_dtype="bf16",
            drafter_params_millions=50.0,
        )
        verify_spec = VerifyPathSpec(
            m1_act_quant=act_quant_norm,
            m_verify_act_quant=act_quant_norm,
            m1_kernel_family="unified_fp32_acc",
            m_verify_kernel_family="unified_fp32_acc",
            m_verify_max=16,
            allow_digit_dpas_int16_in_verify=False,
            is_native_qat_checkpoint=eff_native_qat,
        )
        r141_spec = R141PrefillSpec(
            k_dim=max(arch.hidden_size, 1024),
            rotated_a8_prefill=(q_mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32)),
            act_quant_group_size=128,
            in_scales_dtype="fp16",
            folded_d_is_non_unit=folded_d_is_non_unit,
            in_scales_binarized=False,
        )
        validate_frank_config(
            FrankConfig(
                layers=tuple(layer_specs),
                verify_path=verify_spec,
                domain_precision=domain_spec,
                fused_group_members=valid_fusion_members,
                r141_prefill=r141_spec,
            )
        )

        # Step 9: Finalize streaming FRK1 container
        frk1_metadata: Dict[str, Any] = {
            "format": "FRK1",
            "quant_method": "frank",
            "preset": preset_name or "custom",
            "mode": q_mode.name,
            "mode_id": int(q_mode),
            "calib_mode": calib_mode_norm,
            "attn_precision": attn_prec_norm,
            "cold_moe_mode": cold_moe_mode,
            "act_quant": act_quant_norm,
            "native_qat": eff_native_qat,
            "native_quantization": native_q.to_dict(),
            "engram_ple_tables": engram_ple_meta,
            "rot_seed": int(rot_seed) if q_mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) else 0,
            "model_source": model_source_str,
            "model_type": arch.model_type,
            "architecture": {
                "num_layers": int(arch.num_layers),
                "hidden_size": int(arch.hidden_size),
                "num_q_heads": int(arch.num_q_heads),
                "num_kv_heads": int(arch.num_kv_heads),
                "head_dim": int(arch.head_dim),
                "vocab_size": int(arch.vocab_size),
                "tie_word_embeddings": bool(arch.tie_word_embeddings),
                "lm_head_name": arch.lm_head_name,
                "embed_tokens_name": arch.embed_tokens_name,
                "tied_embed_tokens_source": lm_head_weight_name if (arch.tie_word_embeddings and lm_head_weight_name) else None,
                "is_moe": bool(arch.is_moe),
                "is_hybrid_gdn": bool(arch.is_hybrid_gdn),
                "is_looped": bool(loop_layer_range is not None),
                "loop_config": {
                    "core_start": loop_layer_range[0],
                    "core_end": loop_layer_range[1],
                    "num_passes": int(loop_num_passes),
                } if loop_layer_range is not None else None,
                "num_moe_routers": len(arch.moe_routers),
                "num_gdn_protected_modules": len(arch.gdn_protected_modules),
            },
            "fusion_groups": {str(k): list(v) for k, v in valid_fusion_members.items()},
            "k_proj_biases": k_proj_biases_meta,
            "absorbed_manifold_rv": absorbed_meta,
            "post_weight_quant_kv_calib_required": True,
            "calibration_order": ["frank_weights", "manifold_kv_scales", "unispec_online_distill"],
            "a8_activation_policy": {"dense": "dynamic_group_128", "moe": "dynamic_token"},
            "unispec_hot_vocab_ids": list(hot_vocab_ids) if hot_vocab_ids else [],
            "laws": {
                "all_6_verified": True,
                "domain_precision": {
                    "gdn_state_dtype": domain_spec.gdn_state_dtype,
                    "gdn_state_error_feedback": domain_spec.gdn_state_error_feedback,
                    "router_dtype": domain_spec.router_dtype,
                    "k_proj_bias_dtype": domain_spec.k_proj_bias_dtype,
                    "drafter_dtype": domain_spec.drafter_dtype,
                    "drafter_params_millions": domain_spec.drafter_params_millions,
                },
                "verify_path": {
                    "m1_act_quant": verify_spec.m1_act_quant,
                    "m_verify_act_quant": verify_spec.m_verify_act_quant,
                    "m1_kernel_family": verify_spec.m1_kernel_family,
                    "m_verify_kernel_family": verify_spec.m_verify_kernel_family,
                    "m_verify_max": verify_spec.m_verify_max,
                    "allow_digit_dpas_int16_in_verify": verify_spec.allow_digit_dpas_int16_in_verify,
                    "is_native_qat_checkpoint": verify_spec.is_native_qat_checkpoint,
                },
                "r141_prefill": {
                    "k_dim": r141_spec.k_dim,
                    "rotated_a8_prefill": r141_spec.rotated_a8_prefill,
                    "act_quant_group_size": r141_spec.act_quant_group_size,
                    "in_scales_dtype": r141_spec.in_scales_dtype,
                    "folded_d_is_non_unit": r141_spec.folded_d_is_non_unit,
                    "in_scales_binarized": r141_spec.in_scales_binarized,
                },
            },
            "calibration_telemetry": {
                "feed_blocks_synthesized": len(feed_reports),
                "polish_applied": polish_result is not None,
                "polish_extra_bytes": 0,
                "polish_initial_kl": polish_result.initial_kl if polish_result else None,
                "polish_final_kl": polish_result.final_kl if polish_result else None,
                "loop_calib_passes_executed": int(loop_calib_passes_executed),
            },
        }
        if compact_nvfp4_moe_layers:
            frk1_metadata["compact_nvfp4_moe_layers"] = sorted(compact_nvfp4_moe_layers)
        byte_report = writer.finalize(metadata=frk1_metadata)
        reader.close()

    # Save config.json annotated with Frank quantization_config
    quant_config_dict = {
        "quant_method": "frank",
        "format": "FRK1",
        "preset": preset_name or "custom",
        "mode": q_mode.name,
        "attn_precision": attn_prec_norm,
        "cold_moe_mode": cold_moe_mode,
        "calib_mode": calib_mode_norm,
        "frk1_file": "model.frk1",
        "rot_seed": frk1_metadata["rot_seed"],
        "absorbed_manifold_rv": bool(absorbed_meta["enabled"]),
        "k_proj_bias_count": len(k_proj_biases_meta),
    }
    cfg_dict = copy.deepcopy(raw_cfg_json) if raw_cfg_json is not None else (copy.deepcopy(config.to_dict()) if hasattr(config, "to_dict") else {})
    cfg_dict["quantization_config"] = quant_config_dict
    (out_path / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True), encoding="utf-8")

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        try:
            tokenizer.save_pretrained(str(out_path))
        except Exception:
            pass
    # Copy VLM processor / generation / unindexed MTP / Mistral params+tekken files into output dir
    if isinstance(model_or_path, (str, Path)):
        import shutil
        from .arch_adapters import is_mistral_params_dir

        src_dir = Path(model_or_path)
        if src_dir.is_dir():
            extra_copy = [
                "preprocessor_config.json",
                "processor_config.json",
                "image_processor_config.json",
                "video_preprocessor_config.json",
                "generation_config.json",
                "chat_template.jinja",
            ]
            if (src_dir / "mtp.safetensors").is_file() and arch.model_type == "inkling2_loop":
                extra_copy.append("mtp.safetensors")
            if is_mistral_params_dir(src_dir):
                extra_copy.extend(["params.json", "tekken.json"])
            for fname in extra_copy:
                src_f = src_dir / fname
                dst_f = out_path / fname
                if src_f.is_file() and not dst_f.exists():
                    try:
                        shutil.copy2(src_f, dst_f)
                    except Exception:
                        pass

    wall_time = time.perf_counter() - t_start
    comp_ratio = (
        float(bf16_baseline_bytes) / float(byte_report.total_counted_bytes)
        if byte_report.total_counted_bytes > 0
        else 1.0
    )
    vram_savings = bf16_baseline_bytes - byte_report.total_counted_bytes

    streaming_telemetry = {
        "streaming": True,
        "num_shards": len(reader.shards),
        "peak_loaded_weight_bytes": int(peak_loaded_weight_bytes),
        "peak_loaded_tensors": int(peak_loaded_tensors),
        "total_checkpoint_param_bytes": int(reader.total_param_bytes),
        "total_checkpoint_disk_bytes": int(reader.total_disk_bytes),
        "max_ram_gib": max_ram_gib,
    }
    if _peak_tracker is not None:
        _peak_tracker.update(
            {
                "peak_loaded_weight_bytes": int(peak_loaded_weight_bytes),
                "peak_loaded_tensors": int(peak_loaded_tensors),
                "total_checkpoint_param_bytes": int(reader.total_param_bytes),
                "num_shards": len(reader.shards),
            }
        )

    if _resolved_vram_recipe is not None:
        frk1_metadata["vram_recipe"] = _resolved_vram_recipe
    elif target_vram_gb is not None:
        from .vram_ladder import load_model_profile, plan_vram_tier

        frk1_metadata["vram_recipe"] = plan_vram_tier(
            load_model_profile(model_dir),
            vram_gb=float(target_vram_gb),
            target_ctx=target_ctx,
            offload_vision=offload_vision,
        ).to_dict()
    if offload_vision:
        frk1_metadata["offload_vision"] = True

    manifest: Dict[str, Any] = {
        "format": "FRK1",
        "version": 1,
        "frk1_file": "model.frk1",
        "quantization_config": quant_config_dict,
        "wall_time_sec": round(wall_time, 4),
        "streaming_telemetry": streaming_telemetry,
        "byte_accounting": {
            "preamble_bytes": byte_report.preamble_bytes,
            "header_json_bytes": byte_report.header_json_bytes,
            "header_padding_bytes": byte_report.header_padding_bytes,
            "weight_payload_bytes": byte_report.weight_payload_bytes,
            "scale_bytes": byte_report.scale_bytes,
            "meta_blob_bytes": byte_report.meta_blob_bytes,
            "blob_alignment_padding_bytes": byte_report.blob_alignment_padding_bytes,
            "total_counted_bytes": byte_report.total_counted_bytes,
            "logical_params": byte_report.logical_params,
            "effective_bpw": round(byte_report.effective_bpw, 4),
            "payload_plus_scales_bpw": round(byte_report.payload_plus_scales_bpw, 4),
            "bf16_baseline_bytes": bf16_baseline_bytes,
            "compression_ratio_vs_bf16": round(comp_ratio, 4),
            "vram_savings_bytes": vram_savings,
        },
        **{k: v for k, v in frk1_metadata.items() if k != "format"},
    }
    manifest_path = out_path / "frank_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    report = HFQuantizeReport(
        out_dir=out_path,
        frk1_path=frk1_path,
        manifest_path=manifest_path,
        mode=q_mode,
        calib_mode=calib_mode_norm,
        wall_time_sec=wall_time,
        byte_report=byte_report,
        bf16_baseline_bytes=bf16_baseline_bytes,
        compression_ratio=comp_ratio,
        vram_savings_bytes=vram_savings,
        absorbed_manifold_rv=absorbed_meta,
        k_proj_bias_layers=tuple(sorted(k_proj_biases_meta.keys())),
        unispec_hot_vocab_count=len(hot_vocab_ids or ()),
        feed_reports_count=len(feed_reports),
        polish_result=polish_result,
        manifest=manifest,
        skipped=False,
        skip_reason=None,
        native_quantization=native_q.to_dict(),
    )
    if verbose:
        print(report.format_summary())
    return report


def quantize_hf_model_multi_tier(
    model_or_path: Union[str, Path],
    tier_specs: Sequence[Mapping[str, Any]],
    *,
    calib_mode: str = "online",
    calib_data: Optional[Union[str, Path]] = None,
    calib_cache: Optional[Union[str, Path]] = None,
    calib_max_samples: int = 8,
    calib_seq_len: int = 128,
    rot_seed: int = 1337,
    max_batch_m: int = 16,
    device: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    verbose: bool = True,
) -> Dict[str, HFQuantizeReport]:
    """Single-pass multi-tier streaming quantizer for `frank ladder-build`.

    Reads the BF16 safetensors checkpoint ONCE, runs sensitivity ranking (and optional Path-B
    calibration) ONCE, streams every layer & Engram/PLE shard ONCE with double-buffered disk
    prefetch, deduplicates identical quantized tensors across tiers (e.g. GateRQ PLE shards,
    GDN/shared-expert FP8 spine, attention, matching NVFP4/FP8 MoE layers, norms/routers),
    and writes all tiers in parallel via async `StreamingFRK1Writer` instances!

    Enforces all 6 Non-Composition Laws + R141 independently on every emitted tier.
    """
    t_start = time.perf_counter()
    if not tier_specs:
        return {}

    dev = _resolve_device(device)
    model_dir = _resolve_local_safetensors_dir(model_or_path)
    model_source_str = str(model_or_path)
    calib_mode_norm = str(calib_mode).strip().lower()
    if calib_mode_norm not in ("online", "full"):
        raise ValueError(f"calib_mode must be 'online' or 'full', got {calib_mode!r}")

    eff_calib_texts: Optional[Sequence[str]] = None
    if calib_data is not None:
        eff_calib_texts = load_calib_texts_from_file(calib_data, max_samples=max(1, int(calib_max_samples)))

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PretrainedConfig
    from .arch_adapters import MistralParamsAdapter, is_mistral_params_dir

    is_mistral_params = is_mistral_params_dir(model_dir)
    if is_mistral_params:
        mistral_spec_mt = MistralParamsAdapter.parse(model_dir)
        raw_cfg_json = MistralParamsAdapter.to_hf_config_dict(mistral_spec_mt)
        config = MistralParamsAdapter.to_pretrained_config(mistral_spec_mt)
    else:
        try:
            config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
            raw_cfg_json = None
        except Exception:
            raw_cfg_json = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
            config = PretrainedConfig.from_dict(raw_cfg_json)
            if "text_config" in raw_cfg_json and isinstance(raw_cfg_json["text_config"], dict):
                config.text_config = PretrainedConfig.from_dict(raw_cfg_json["text_config"])
    if is_mistral_params and (model_dir / "tekken.json").is_file() and not (model_dir / "tokenizer.json").is_file():
        tokenizer = None
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        except Exception:
            tokenizer = None

    reader = SafetensorsShardReader(model_dir)
    native_q = _detect_native_quant_from_safetensors(model_dir, config, reader)
    arch = _detect_architecture_from_safetensors(config, reader)
    mistral_stacks = _detect_mistral_2d_expert_stacks(reader.weight_map.keys())
    mistral_2d_expert_keys: set[str] = set()
    for _eid_m in mistral_stacks.values():
        for _kv in _eid_m.values():
            for _rk in _kv.values():
                mistral_2d_expert_keys.add(_rk)
    mistral_fp8_blk: Tuple[int, int] = (
        tuple(int(x) for x in mistral_spec_mt.fp8_block_size)  # type: ignore[union-attr]
        if (is_mistral_params and mistral_spec_mt is not None and getattr(mistral_spec_mt, "fp8_block_size", None))
        else (32, 32)
    )

    lm_head_weight_name = f"{arch.lm_head_name}.weight" if arch.lm_head_name else None
    embed_weight_name = f"{arch.embed_tokens_name}.weight" if arch.embed_tokens_name else None

    packed_alias_to_raw: Dict[str, str] = {}
    all_param_keys: List[str] = []
    for k in sorted(reader.weight_map.keys()):
        if _is_quant_aux_tensor(k):
            continue
        if k.endswith(".weight_packed"):
            logical_k = k[: -len(".weight_packed")] + ".weight"
            packed_alias_to_raw[logical_k] = k
            all_param_keys.append(logical_k)
        else:
            all_param_keys.append(k)

    def _mt_logical_numel(k_name: str) -> int:
        raw_k = packed_alias_to_raw.get(k_name, k_name)
        if not reader.has_key(raw_k):
            return 0
        sh = reader.shape_of(raw_k)
        dt = reader.dtype_of(raw_k)
        n_el = math.prod(sh)
        if dt == "U8" and (raw_k.endswith(".weight_packed") or (raw_k + "_scale") in reader.weight_map or (raw_k[:-7] + ".weight_scale") in reader.weight_map):
            return n_el * 2
        return n_el

    bf16_baseline_bytes = 0
    lm_core_param_count_mt = 0
    for k in all_param_keys:
        if arch.tie_word_embeddings and lm_head_weight_name and embed_weight_name and k == lm_head_weight_name:
            continue
        kn = _mt_logical_numel(k)
        bf16_baseline_bytes += kn * 2
        if not _is_engram_or_ple(k) and not _is_vision_tensor(k):
            lm_core_param_count_mt += kn

    # 1. Single shared sensitivity ranking pass (or load from calib_cache)
    cache_dir: Optional[Path] = None
    cached_sens: Dict[str, Any] = {}
    cached_calib: Optional[Dict[str, Any]] = None
    if calib_cache is not None:
        cache_dir = _compute_calib_cache_dir(
            calib_cache,
            reader,
            calib_mode=calib_mode_norm,
            calib_data=calib_data,
            calib_max_samples=calib_max_samples,
            calib_seq_len=calib_seq_len,
        )
        sens_file = cache_dir / "sensitivity_scores.json"
        if sens_file.is_file():
            try:
                cached_sens = json.loads(sens_file.read_text(encoding="utf-8"))
            except Exception:
                cached_sens = {}
        cal_file = cache_dir / "calib_activations.pt"
        if calib_mode_norm == "full" and cal_file.is_file():
            try:
                cached_calib = torch.load(str(cal_file), map_location="cpu", weights_only=True)
            except Exception:
                cached_calib = None

    sens_dirty = False
    moe_3d_keys = [k for k in all_param_keys if ".experts." in k and ("gate_up_proj" in k or "down_proj" in k)]
    moe_3d_scores: Dict[int, float] = {}
    if "moe_3d_scores" in cached_sens and cached_sens["moe_3d_scores"]:
        moe_3d_scores = {int(k): float(v) for k, v in cached_sens["moe_3d_scores"].items()}
    elif moe_3d_keys and any(
        getattr(ts["recipe"], "fisher_fp8_frac", 0.0) > 0.0
        or str(getattr(ts["recipe"], "preset", "")).lower() in ("compact", "q2", "ultra-compact", "q2-xs")
        for ts in tier_specs
    ):
        for mk in moe_3d_keys:
            li_m = _extract_layer_index(mk)
            if li_m is None:
                continue
            sh_m = reader.shape_of(mk)
            if len(sh_m) != 3 or (sh_m[2] % 32 != 0):
                continue
            step_e = max(1, int(sh_m[0]) // 16)
            wm = reader.load_tensor_slice(mk, slice(None, None, step_e), target_dtype=dtype)
            if wm is not None and wm.ndim == 3:
                sub_w = wm.reshape(-1, int(wm.shape[2]))
                moe_3d_scores[li_m] = moe_3d_scores.get(li_m, 0.0) + _fast_nvfp4_rtn_mse(sub_w, dev=dev)
                del sub_w
            del wm
        cached_sens["moe_3d_scores"] = {str(k): float(v) for k, v in moe_3d_scores.items()}
        sens_dirty = True

    need_down_scores = any(
        getattr(ts["recipe"], "fisher_fp8_frac", 0.0) > 0.0
        or QUANTIZE_PRESETS.get(str(ts["recipe"].preset).lower(), {}).get("elevate_down_proj_fisher", False)
        for ts in tier_specs
    )
    down_scores_map: Dict[str, float] = {
        str(k): float(v) for k, v in (cached_sens.get("down_proj_scores", {}) or {}).items()
    }
    if need_down_scores:
        for q_mod in arch.quantizable_linears:
            if not _is_down_projection(q_mod):
                continue
            wname = f"{q_mod}.weight"
            if wname not in down_scores_map:
                loaded_one = reader.load_tensors([wname], target_dtype=dtype)
                down_scores_map[wname] = _fast_nvfp4_rtn_mse(loaded_one[wname], dev=dev)
                sens_dirty = True
                del loaded_one
        if sens_dirty and down_scores_map:
            cached_sens["down_proj_scores"] = down_scores_map

    if cache_dir is not None and sens_dirty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "sensitivity_scores.json").write_text(
            json.dumps(cached_sens, indent=2, sort_keys=True), encoding="utf-8"
        )

    # Shared 2D MoE expert importance ranking (computed once across all tiers!)
    mt_cached_x_ref: Dict[str, torch.Tensor] = {}
    mt_cached_fisher: Dict[str, torch.Tensor] = {}
    if isinstance(cached_calib, dict):
        for _li_c, _lmap in (cached_calib.get("x_ref_by_layer") or {}).items():
            if isinstance(_lmap, Mapping):
                for _k_c, _v_c in _lmap.items():
                    if isinstance(_v_c, torch.Tensor):
                        mt_cached_x_ref[str(_k_c)] = _v_c
        for _li_c, _fmap in (cached_calib.get("row_fisher_by_layer") or {}).items():
            if isinstance(_fmap, Mapping):
                for _k_c, _v_c in _fmap.items():
                    if isinstance(_v_c, torch.Tensor):
                        mt_cached_fisher[str(_k_c)] = _v_c
        if isinstance(cached_calib.get("row_fisher_map"), Mapping):
            for _k_c, _v_c in cached_calib["row_fisher_map"].items():
                if isinstance(_v_c, torch.Tensor):
                    mt_cached_fisher[str(_k_c)] = _v_c

    mt_ranked_2d_experts: Dict[str, List[int]] = {}
    if arch.moe_experts_by_block:
        def _mt_w_lookup(w_key: str) -> Optional[torch.Tensor]:
            if not reader.has_key(w_key):
                return None
            return reader.load_tensors([w_key], target_dtype=dtype).get(w_key)

        for _bp, exp_map in arch.moe_experts_by_block.items():
            mt_ranked_2d_experts[_bp] = _rank_2d_experts_by_importance(
                exp_map,
                _mt_w_lookup,
                x_ref_map=(mt_cached_x_ref or None),
                row_fisher_map=(mt_cached_fisher or None),
            )

    # 2. Build per-tier resolved state & writers
    tier_states: List[Dict[str, Any]] = []
    _reserve_hdr = (4 * 1024 * 1024) if (reader.total_param_bytes >= 512 * 1024 * 1024) else 0
    for ts in tier_specs:
        rec = ts["recipe"]
        t_out = Path(ts["out_dir"])
        t_out.mkdir(parents=True, exist_ok=True)
        preset_name = str(rec.preset).strip().lower()
        pspec = QUANTIZE_PRESETS.get(preset_name, QUANTIZE_PRESETS["near-lossless"])
        q_mode = _resolve_mode_arg(rec.base_mode)
        attn_prec = str(rec.attn_precision).strip().lower()
        protect_spine = preset_name in ("lossless-max", "near-lossless", "compact", "q2", "ultra-compact", "q2-xs")
        protect_edge = bool(pspec["protect_edge_mlp_mxfp6"])
        elevate_down = bool(pspec["elevate_down_proj_fisher"])
        lm_head_policy = str(getattr(rec, "lm_head_policy", pspec["lm_head_policy"]))
        allow_cold_mc = bool(rec.allow_cold_mode_c)
        cold_mc_n16 = int(rec.cold_mode_c_n16)
        dense_mc_n16 = int(pspec.get("dense_mode_c_n16", cold_mc_n16))
        cold_moe_mode = str(pspec["cold_moe_mode"])
        compact_nvfp4_k = int(pspec.get("compact_nvfp4_layers", 0))
        comp_rank = int(getattr(rec, "compensator_rank", 0))
        offload_vis = bool(getattr(rec, "offload_vision", False))
        f_frac = float(getattr(rec, "fisher_fp8_frac", 0.0)) if getattr(rec, "marlin_pure", True) else 0.0
        use_marlin_fp8_elev = f_frac > 0.0

        tier_cold_experts: set[str] = set()
        if mt_ranked_2d_experts and (allow_cold_mc or cold_moe_mode in ("nvfp4", "mxfp4")):
            if cold_moe_mode != "mode_c" or (allow_cold_mc and max_batch_m < 32):
                for _bp, exp_map in arch.moe_experts_by_block.items():
                    ranked_eids = mt_ranked_2d_experts[_bp]
                    n_hot = max(1, int(math.ceil(len(ranked_eids) * 0.5)))
                    for eid in ranked_eids[n_hot:]:
                        for lin_name in exp_map[eid]:
                            if _is_shared_expert(lin_name):
                                continue
                            if protect_spine and _is_layer0_moe_gate_or_up(lin_name):
                                continue
                            tier_cold_experts.add(f"{lin_name}.weight")

        edge_set = set()
        if protect_edge and arch.num_layers >= 1:
            edge_set.add(0)
            if arch.num_layers >= 3:
                edge_set.add(arch.num_layers - 1)

        prom_moe: set[int] = set()
        if q_mode == FrankMode.FP8_BLK128:
            prom_moe = set(range(arch.num_layers))
        elif use_marlin_fp8_elev and moe_3d_scores:
            target_k = int(round(max(0.0, min(1.0, f_frac)) * len(moe_3d_scores)))
            if protect_spine and 0 in moe_3d_scores:
                target_k = max(1, target_k)
                prom_moe.add(0)
            if target_k >= 2 and (arch.num_layers - 1) in moe_3d_scores:
                prom_moe.add(arch.num_layers - 1)
            rem_slots = max(0, target_k - len(prom_moe))
            if rem_slots > 0:
                ranked_moe = sorted(((sc, li) for li, sc in moe_3d_scores.items() if li not in prom_moe), reverse=True)
                for _, li in ranked_moe[:rem_slots]:
                    prom_moe.add(li)
        elif protect_spine and preset_name != "q2-xs":
            prom_moe.add(0)

        elev_down: set[str] = set()
        if elevate_down or use_marlin_fp8_elev:
            cands = [
                (down_scores_map.get(f"{qm}.weight", 0.0), f"{qm}.weight")
                for qm in arch.quantizable_linears
                if _is_down_projection(qm) and (_extract_layer_index(qm) not in edge_set)
            ]
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                frac = f_frac if use_marlin_fp8_elev else 0.5
                k_top = max(1, int(math.ceil(max(0.0, min(1.0, frac)) * len(cands))))
                for _, wn in cands[:k_top]:
                    elev_down.add(wn)

        compact_nvfp4_moe: set[int] = set()
        if allow_cold_mc and cold_moe_mode == "mode_c" and compact_nvfp4_k > 0:
            compact_nvfp4_moe = _select_compact_nvfp4_moe_layers(
                arch.num_layers,
                moe_3d_scores,
                prom_moe,
                k_nvfp4=compact_nvfp4_k,
            )

        tier_states.append(
            {
                "tier_label": str(ts["tier_label"]),
                "out_dir": t_out,
                "frk1_path": t_out / "model.frk1",
                "recipe": rec,
                "preset_name": preset_name,
                "q_mode": q_mode,
                "attn_prec": attn_prec,
                "protect_spine": protect_spine,
                "edge_set": edge_set,
                "prom_moe": prom_moe,
                "compact_nvfp4_moe": compact_nvfp4_moe,
                "cold_expert_weights": tier_cold_experts,
                "dense_mc_n16": dense_mc_n16,
                "elev_down": elev_down,
                "use_marlin_fp8_elev": use_marlin_fp8_elev,
                "lm_head_policy": lm_head_policy,
                "allow_cold_mc": allow_cold_mc,
                "cold_mc_n16": cold_mc_n16,
                "cold_moe_mode": cold_moe_mode,
                "comp_rank": comp_rank,
                "offload_vision": offload_vis,
                "writer": StreamingFRK1Writer(
                    t_out / "model.frk1",
                    reserve_header_bytes=_reserve_hdr,
                    async_write=True,
                    max_queue_items=1,
                ),
                "layer_specs": [],
                "valid_fusion_members": {},
                "engram_ple_meta": [],
                "k_proj_biases_meta": {},
                "dedup_hits": 0,
                "dedup_misses": 0,
            }
        )

    # Partition keys once across all tiers (exclude Mistral 2D expert shards; streamed as canonical 3D stacks)
    any_keeps_vision = any(not st["offload_vision"] for st in tier_states)
    layer_keys: Dict[int, List[str]] = {i: [] for i in range(arch.num_layers)}
    non_layer_keys: List[str] = []
    for k in all_param_keys:
        if k in mistral_2d_expert_keys:
            continue
        if _is_vision_tensor(k):
            if any_keeps_vision:
                non_layer_keys.append(k)
            continue
        if "ngram_embedding.shard_" in k:
            non_layer_keys.append(k)
            continue
        lidx = _extract_layer_index(k)
        if lidx is not None and lidx in layer_keys:
            layer_keys[lidx].append(k)
        else:
            non_layer_keys.append(k)
    if lm_head_weight_name and lm_head_weight_name not in non_layer_keys and reader.has_key(lm_head_weight_name):
        non_layer_keys.append(lm_head_weight_name)

    mt_mistral_by_layer: Dict[int, Dict[str, Dict[int, Dict[str, str]]]] = {}
    mt_mistral_non_layer: Dict[str, Dict[int, Dict[str, str]]] = {}
    for canon_k, eid_map in mistral_stacks.items():
        li_s = _extract_layer_index(canon_k)
        if li_s is not None and 0 <= li_s < arch.num_layers:
            mt_mistral_by_layer.setdefault(li_s, {})[canon_k] = eid_map
        else:
            mt_mistral_non_layer[canon_k] = eid_map

    name_to_gid: Dict[str, int] = {}
    layer_fusion_groups: Dict[int, List[int]] = {}
    for gid, members in arch.fusion_groups.items():
        for m in members:
            name_to_gid[m] = int(gid)
        lidx = _extract_layer_index(members[0])
        if lidx is not None:
            layer_fusion_groups.setdefault(lidx, []).append(int(gid))

    k_bias_by_name = {bname: lidx for bname, lidx in arch.k_proj_biases}
    router_weight_names = {f"{r}.weight" for r in arch.moe_routers}
    router_bias_names = {f"{r}.bias" for r in arch.moe_routers}
    gdn_weight_names = {f"{g}.weight" for g in arch.gdn_protected_modules}
    engram_ple_weight_names = {f"{e}.weight" for e in arch.engram_ple_modules}
    quant_linear_weight_names = {f"{q}.weight" for q in arch.quantizable_linears}
    quant_linears_by_layer: Dict[int, List[str]] = {}
    for qm in arch.quantizable_linears:
        lidx = _extract_layer_index(qm)
        if lidx is not None:
            quant_linears_by_layer.setdefault(lidx, []).append(qm)

    # Optional single-pass Path-B calibration forward setup
    meta_layers: Any = None
    rotary_emb: Optional[nn.Module] = None
    hidden_list: List[torch.Tensor] = []
    attn_impl = "sdpa"
    layer_prefix_template = "model.layers.{i}"
    _use_cached_calib = (
        cached_calib is not None
        and isinstance(cached_calib, dict)
        and "x_ref_by_layer" in cached_calib
    )
    _calib_save_x_ref: Dict[int, Dict[str, torch.Tensor]] = {}
    if calib_mode_norm == "full" and not _use_cached_calib:
        calib_batches = _prepare_calib_batches(
            tokenizer=tokenizer,
            vocab_size=arch.vocab_size or 256,
            calib_texts=eff_calib_texts,
            calib_input_ids=None,
            max_samples=calib_max_samples,
            seq_len=calib_seq_len,
            device=torch.device("cpu"),
        )
        with torch.device("meta"):
            try:
                meta_model = AutoModelForCausalLM.from_config(config)
            except ValueError:
                from transformers import AutoModel, AutoModelForImageTextToText

                try:
                    meta_model = AutoModelForImageTextToText.from_config(config)
                except ValueError:
                    meta_model = AutoModel.from_config(config)
        text_cfg = getattr(config, "text_config", None) or config
        attn_impl = str(
            getattr(text_cfg, "_attn_implementation", None)
            or getattr(meta_model.config, "_attn_implementation", "sdpa")
            or "sdpa"
        )
        meta_base = (
            getattr(meta_model, "model", None)
            or getattr(meta_model, "transformer", None)
            or getattr(meta_model, "backbone", None)
        )
        if meta_base is not None and hasattr(meta_base, "language_model"):
            meta_base = getattr(meta_base, "language_model")
        if meta_base is not None:
            meta_layers = getattr(meta_base, "layers", None) or getattr(meta_base, "h", None)
            rotary_emb = _instantiate_streaming_rotary(meta_base, text_cfg, dev)
        for k in all_param_keys:
            if _is_vision_tensor(k):
                continue
            m = _LAYER_INDEX_RE.search(k)
            if m is not None:
                pref_before = k[: m.end() - 1]
                lnum = m.group(1)
                layer_prefix_template = pref_before[: -len(lnum)] + "{i}"
                break
        if embed_weight_name and reader.has_key(embed_weight_name):
            emb_loaded = reader.load_tensors([embed_weight_name], target_dtype=dtype)
            emb_w = emb_loaded[embed_weight_name].to(device=dev, dtype=dtype)
            with torch.no_grad():
                for ids in calib_batches:
                    hidden_list.append(F.embedding(ids.to(dev), emb_w).detach().to("cpu"))
            del emb_w, emb_loaded
            _empty_accel_cache(dev)

    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e4m3fnuz", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )

    def _load_unit(keys: Sequence[str]):
        raw_fetch_keys: List[str] = []
        scale_keys: List[str] = []
        for k in keys:
            raw_k = packed_alias_to_raw.get(k, k)
            raw_fetch_keys.append(raw_k)
            if raw_k.endswith(".weight_packed"):
                pref = raw_k[: -len(".weight_packed")]
                for sc_suf in (".weight_scale", ".weight_global_scale"):
                    sk = pref + sc_suf
                    if sk in reader.weight_map:
                        scale_keys.append(sk)
            elif raw_k.endswith(".weight"):
                pref = raw_k[: -len(".weight")]
                for sc_suf in (
                    ".weight_scale_inv",
                    ".scale_inv",
                    ".qscale_weight",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                ):
                    sk = pref + sc_suf
                    if sk in reader.weight_map:
                        scale_keys.append(sk)
            elif raw_k.endswith("_weight"):
                for sc_suf in ("_scale", "_amax", "_outer_scale_denominator"):
                    sk = raw_k + sc_suf
                    if sk in reader.weight_map:
                        scale_keys.append(sk)

        raw_loaded = reader.load_tensors(raw_fetch_keys + scale_keys, target_dtype=dtype)
        unit_params: Dict[str, torch.Tensor] = {}
        unit_fp8_pt: Dict[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]] = {}
        for k in keys:
            raw_k = packed_alias_to_raw.get(k, k)
            if raw_k not in raw_loaded:
                continue
            t = raw_loaded.pop(raw_k)
            use_gpu_deq = _is_accel(dev) and t.numel() >= 2_097_152
            if raw_k.endswith(".weight_packed"):
                pref = raw_k[: -len(".weight_packed")]
                w_sc = raw_loaded.pop(pref + ".weight_scale", None)
                w_gs = raw_loaded.pop(pref + ".weight_global_scale", 1.0)
                if w_sc is not None:
                    if use_gpu_deq:
                        unit_params[k] = dequantize_source_compressed_tensors_nvfp4(
                            _to_dev_pinned(t, dev), _to_dev_pinned(w_sc, dev), w_gs, dtype=dtype
                        ).cpu()
                    else:
                        unit_params[k] = dequantize_source_compressed_tensors_nvfp4(t, w_sc, w_gs, dtype=dtype)
                else:
                    unit_params[k] = t
            elif t.dtype in fp8_dtypes:
                pref = raw_k[: -len(".weight")] if raw_k.endswith(".weight") else raw_k
                sc_inv = raw_loaded.get(pref + ".weight_scale_inv") or raw_loaded.get(pref + ".scale_inv")
                if sc_inv is not None:
                    unit_fp8_pt[k] = (t, sc_inv, native_q.weight_block_size)
                    unit_params[k] = dequantize_native_fp8_block(
                        t, sc_inv, block_size=native_q.weight_block_size, dtype=dtype
                    )
                elif (raw_k + "_scale") in raw_loaded:
                    unit_params[k] = dequantize_source_mxfp8(
                        t, raw_loaded.pop(raw_k + "_scale"), block_shape=(1, 32), dtype=dtype
                    )
                elif (pref + ".qscale_weight") in raw_loaded:
                    unit_params[k] = dequantize_source_mxfp8(
                        t, raw_loaded.pop(pref + ".qscale_weight"), block_shape=mistral_fp8_blk, dtype=dtype
                    )
                else:
                    unit_params[k] = dequantize_native_fp8_block(
                        t, None, block_size=native_q.weight_block_size, dtype=dtype
                    )
            elif t.dtype == torch.uint8:
                pref = raw_k[: -len(".weight")] if raw_k.endswith(".weight") else raw_k
                if (raw_k + "_scale") in raw_loaded and (raw_k + "_outer_scale_denominator") in raw_loaded:
                    sc_r = raw_loaded.pop(raw_k + "_scale")
                    am_r = raw_loaded.pop(raw_k + "_amax", 1.0)
                    dn_r = raw_loaded.pop(raw_k + "_outer_scale_denominator")
                    if use_gpu_deq:
                        unit_params[k] = dequantize_source_nvfp4_modelopt(
                            _to_dev_pinned(t, dev), _to_dev_pinned(sc_r, dev), am_r, dn_r, dtype=dtype
                        ).cpu()
                    else:
                        unit_params[k] = dequantize_source_nvfp4_modelopt(t, sc_r, am_r, dn_r, dtype=dtype)
                elif (pref + ".weight_scale") in raw_loaded:
                    sc_r = raw_loaded.pop(pref + ".weight_scale")
                    if (pref + ".weight_scale_2") in raw_loaded or (pref + ".weight_global_scale") in raw_loaded:
                        is_ct = (pref + ".weight_global_scale") in raw_loaded
                        gs_v = raw_loaded.pop(pref + ".weight_global_scale") if is_ct else raw_loaded.pop(pref + ".weight_scale_2")
                        if use_gpu_deq:
                            unit_params[k] = dequantize_source_nvfp4_modelopt(
                                _to_dev_pinned(t, dev), _to_dev_pinned(sc_r, dev), gs_v, outer_denom_f32=None, dtype=dtype, compressed_tensors=is_ct
                            ).cpu()
                        else:
                            unit_params[k] = dequantize_source_nvfp4_modelopt(
                                t, sc_r, gs_v, outer_denom_f32=None, dtype=dtype, compressed_tensors=is_ct
                            )
                    else:
                        if use_gpu_deq:
                            unit_params[k] = dequantize_source_mxfp4(
                                _to_dev_pinned(t, dev), _to_dev_pinned(sc_r, dev), dtype=dtype
                            ).cpu()
                        else:
                            unit_params[k] = dequantize_source_mxfp4(t, sc_r, dtype=dtype)
                else:
                    unit_params[k] = t
            else:
                unit_params[k] = t
            del t
        raw_loaded.clear()
        return unit_params, unit_fp8_pt

    def _quantize_for_tier(
        st: Dict[str, Any],
        pname: str,
        w: torch.Tensor,
        *,
        unit_fp8_pt: Mapping[str, Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]],
        group_s_global: Mapping[int, float],
        x_ref_layer: Mapping[str, torch.Tensor],
        dedup_cache: Dict[Any, Any],
    ) -> Tuple[Optional[Any], List[Tuple[str, FRK1TensorRecord]]]:
        if _is_vision_tensor(pname) and st["offload_vision"]:
            return None, []
        if arch.tie_word_embeddings and embed_weight_name and pname == embed_weight_name and lm_head_weight_name:
            return None, []

        # Build canonical dedup key so identical quantized tensors across tiers are computed ONCE!
        # Check M1 Law-5 predicates FIRST so fp32_spine / bf16_spine / k_bias / gdp_gdn_recurrent
        # follow the exact same strict precision hierarchy as quantize_hf_model_streaming.
        law5_role = classify_law5_spine_role(pname)
        if law5_role == "fp32_spine" or pname in router_weight_names or pname in router_bias_names:
            validate_law5_spine_tensor(pname, precision="fp32", role=law5_role or "fp32_spine")
            rec_role = (
                "hyper_conn_bf16_protected"
                if _is_hyper_conn_or_residual_mixer(pname)
                else ("fp32_router" if (pname in router_weight_names or pname in router_bias_names) else "fp32_spine")
            )
            dkey: Any = (pname, "fp32_spine", rec_role)
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            obj = make_raw_frk1_record(pname, w.to(torch.float32), role=rec_role)
            dedup_cache[dkey] = obj
            return obj, []

        if law5_role == "bf16_spine" or _is_bf16_strict_spine(pname):
            spine_dt = torch.float32 if w.dtype == torch.float32 else torch.bfloat16
            validate_law5_spine_tensor(pname, precision=("fp32" if spine_dt == torch.float32 else "bf16"), role="bf16_spine")
            dkey = (pname, "bf16_spine", spine_dt)
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            obj = make_raw_frk1_record(pname, w.to(spine_dt), role="bf16_spine_protected")
            dedup_cache[dkey] = obj
            return obj, []

        if pname in engram_ple_weight_names or (_is_engram_or_ple(pname) and w.ndim == 2):
            st["engram_ple_meta"].append(pname)
            if w.ndim == 2 and (w.shape[1] % 32 == 0):
                gs = 128 if (w.shape[1] % 128 == 0) else 32
                dkey = (pname, "engram_ple_4bit", gs)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    return dedup_cache[dkey], []
                st["dedup_misses"] += 1
                qt_e = _quantize_engram_gaterq_4bit(w, group_size=gs, device=dev)
                rec_e = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_N_INT4_G128,
                    logical_shape=(int(w.shape[0]), int(w.shape[1])),
                    blobs=[
                        FRK1BlobSpec("w_packed", qt_e.w_packed.cpu(), "weight", 4096),
                        FRK1BlobSpec("w_scales", qt_e.w_scales.cpu(), "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=0,
                    s_global=1.0,
                    group_size=gs,
                    superblock_size=32,
                    extra_meta={
                        "role": "engram_ple_4bit_mmap",
                        "policy": "gaterq_x2_non_zipf",
                        "zipf_tiering_forbidden": True,
                        "host_mmap_eligible": True,
                    },
                )
                dedup_cache[dkey] = rec_e
                return rec_e, []
            dkey = (pname, "engram_ple_fp8")
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            rec_e8 = make_fp8_row_frk1_record(
                pname,
                w,
                role="engram_ple_fp8_mmap",
                extra_meta={"policy": "gaterq_x2_non_zipf", "zipf_tiering_forbidden": True, "host_mmap_eligible": True},
                device=dev,
            )
            dedup_cache[dkey] = rec_e8
            return rec_e8, []

        if law5_role == "fp16_or_fp32_k_bias" or pname in k_bias_by_name:
            validate_law5_spine_tensor(pname, precision="fp32", role="fp16_or_fp32_k_bias")
            if pname in k_bias_by_name:
                st["k_proj_biases_meta"][pname] = {"layer_idx": int(k_bias_by_name[pname]), "dtype_contract": "fp32"}
            dkey = (pname, "fp32_k_bias")
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            obj = make_raw_frk1_record(pname, w.to(torch.float32), role="fp32_k_bias")
            dedup_cache[dkey] = obj
            return obj, []

        if law5_role == "gdp_gdn_recurrent" or pname in gdn_weight_names or _is_gdn_or_recurrent(pname):
            dkey = (pname, "gdn")
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            if pname in unit_fp8_pt:
                orig_fp8, orig_sc_inv, orig_blk = unit_fp8_pt[pname]
                validate_law5_spine_tensor(pname, precision="fp8", error_feedback=True, role="gdp_gdn_recurrent")
                obj = make_fp8_block_frk1_record(pname, orig_fp8, orig_sc_inv, block_size=orig_blk, role="gdn_native_fp8_passthrough")
            elif w.ndim == 2 and min(w.shape) >= 32:
                validate_law5_spine_tensor(pname, precision="fp8", error_feedback=True, role="gdp_gdn_recurrent")
                obj = make_fp8_row_frk1_record(pname, w, role="gdn_fp8_ef", device=dev)
            else:
                gdn_dt = torch.float32 if w.dtype == torch.float32 else dtype
                validate_law5_spine_tensor(pname, precision=("fp32" if gdn_dt == torch.float32 else "bf16"), role="gdp_gdn_recurrent")
                obj = make_raw_frk1_record(pname, w.to(gdn_dt), role="gdn_bf16_protected")
            dedup_cache[dkey] = obj
            return obj, []

        if _is_shared_expert(pname) and w.ndim == 2 and st["protect_spine"] and st["preset_name"] != "q2-xs":
            dkey = (pname, "shared_expert_spine")
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                return dedup_cache[dkey], []
            st["dedup_misses"] += 1
            if min(w.shape) >= 32:
                obj = make_fp8_row_frk1_record(pname, w, role="shared_expert_fp8", device=dev)
            else:
                obj = make_raw_frk1_record(pname, w.to(dtype), role="shared_expert_bf16")
            dedup_cache[dkey] = obj
            return obj, []

        if lm_head_weight_name and pname == lm_head_weight_name:
            pol = st["lm_head_policy"]
            q_mode = st["q_mode"]
            dkey = (pname, "lm_head", pol, int(q_mode))
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                lm_q = dedup_cache[dkey]
            else:
                st["dedup_misses"] += 1
                if w.ndim == 2 and (w.shape[1] % 32 == 0):
                    v = int(w.shape[0])
                    if pol == "fp8_all":
                        t0_sz, t1_sz, t1_mode, t2_n16 = v, 0, "nvfp4", 48
                    elif pol == "no_mode_c_tail":
                        t0_sz = min(v, min(16384, max(32, v // 2)))
                        t1_sz, t1_mode, t2_n16 = v - t0_sz, "nvfp4", 48
                    elif pol == "zipf_compact":
                        t0_sz = min(v, min(4096, max(16, v // 8)))
                        t1_sz = min(v - t0_sz, min(16384, v // 4))
                        t1_mode, t2_n16 = "int4", 44
                    else:
                        t0_sz = min(v, min(8192, max(16, v // 4)))
                        t1_sz = min(v - t0_sz, min(32768, v // 2))
                        t1_mode = "nvfp4" if q_mode == FrankMode.MODE_N_NVFP4 else "int4"
                        t2_n16 = 48
                    lm_bytes = int(w.numel()) * max(2, int(w.element_size()))
                    lm_src = _to_dev_pinned(w, dev) if (_is_accel(dev) and lm_bytes <= 4_500_000_000) else w.cpu()
                    lm_q = quantize_zipf_mckp_vocab(
                        lm_src,
                        tier0_size=t0_sz,
                        tier1_size=t1_sz,
                        tier0_dtype="fp8",
                        tier1_mode=t1_mode,
                        tier2_n16=t2_n16,
                    ).cpu()
                else:
                    lm_q = make_fp8_row_frk1_record(pname, w, role="lm_head_fp8", device=dev)
                dedup_cache[dkey] = lm_q
            if isinstance(lm_q, ZipfMCKPVocab):
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.ZIPF_MCKP_VOCAB,
                        fusion_group=0,
                        s_global=float(getattr(lm_q.tier1_weight, "s_global", 1.0)),
                    )
                )
            return lm_q, []

        # 3D packed MoE experts `[E, N, K]`
        if w.ndim == 3 and ".experts." in pname and (w.shape[2] % 32 == 0):
            e_cnt, n_out, k_in = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
            lidx_cur = _extract_layer_index(pname)
            q_mode = st["q_mode"]
            is_fp8_moe = (lidx_cur in st["prom_moe"]) or (q_mode == FrankMode.FP8_BLK128)
            if is_fp8_moe:
                role_s = "moe_packed_3d_l0_fp8" if lidx_cur == 0 else "moe_packed_3d_fp8"
                dkey = (pname, "moe3d_fp8", role_s)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    rec_3d = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    rec_3d = make_fp8_row_frk1_record(
                        pname,
                        w.reshape(e_cnt * n_out, k_in),
                        role=role_s,
                        extra_meta={"packed_3d_shape": [e_cnt, n_out, k_in]},
                        device=dev,
                    )
                    dedup_cache[dkey] = rec_3d
                st["layer_specs"].append(
                    LayerQuantSpec(name=pname, mode=FrankMode.FP8_BLK128, fusion_group=0, s_global=1.0, max_batch_m=int(max_batch_m))
                )
                return rec_3d, []
            if st["allow_cold_mc"] and st["cold_moe_mode"] == "mode_c" and (lidx_cur not in st["compact_nvfp4_moe"]):
                n16_v = st["cold_mc_n16"]
                dkey = (pname, "moe3d_mode_c", n16_v)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    rec_mc = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    mc_3d = quantize_mode_c(_to_dev_pinned(w, dev), n16=n16_v)
                    rec_mc = to_frk1_record(pname, mc_3d)
                    rec_mc.extra_meta.update({"role": "moe_packed_3d_mode_c", "packed_3d_shape": [e_cnt, n_out, k_in]})
                    dedup_cache[dkey] = rec_mc
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                return rec_mc, []
            if q_mode == FrankMode.MODE_M_MXFP4_H32:
                dkey = (pname, "moe3d_mxfp4", int(rot_seed))
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    rec_mx = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    qt_3d_mx = quantize_mxfp4_3d_moe(w, rot_seed=int(rot_seed), device=dev)
                    rec_mx = FRK1TensorRecord(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        logical_shape=(e_cnt * n_out, k_in),
                        blobs=[
                            FRK1BlobSpec("w_packed", qt_3d_mx.w_packed, "weight", 4096),
                            FRK1BlobSpec("w_scales", qt_3d_mx.w_scales, "scale", 128),
                        ],
                        fusion_group=0,
                        rot_seed=int(qt_3d_mx.rot_seed),
                        s_global=1.0,
                        group_size=32,
                        superblock_size=32,
                        extra_meta={"bits": 4, "role": "moe_packed_3d_mxfp4", "packed_3d_shape": [e_cnt, n_out, k_in]},
                    )
                    dedup_cache[dkey] = rec_mx
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if rec_mx.rot_seed != 0 else "none",
                        rotation_block_size=32 if rec_mx.rot_seed != 0 else 1,
                        rot_seed=int(rec_mx.rot_seed),
                        max_batch_m=int(max_batch_m),
                    )
                )
                return rec_mx, []
            dkey = (pname, "moe3d_nvfp4")
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                rec_nv = dedup_cache[dkey]
            else:
                st["dedup_misses"] += 1
                qt_3d_nv = quantize_nvfp4_3d_moe(w, device=dev)
                rec_nv = FRK1TensorRecord(
                    name=pname,
                    mode=FrankMode.MODE_N_NVFP4,
                    logical_shape=(e_cnt * n_out, k_in),
                    blobs=[
                        FRK1BlobSpec("w_packed", qt_3d_nv.w_packed, "weight", 4096),
                        FRK1BlobSpec("w_scales", qt_3d_nv.w_scales, "scale", 128),
                    ],
                    fusion_group=0,
                    rot_seed=0,
                    s_global=float(qt_3d_nv.s_global),
                    group_size=16,
                    superblock_size=32,
                    extra_meta={"role": "moe_packed_3d_nvfp4", "packed_3d_shape": [e_cnt, n_out, k_in]},
                )
                dedup_cache[dkey] = rec_nv
            st["layer_specs"].append(
                LayerQuantSpec(
                    name=pname,
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=0,
                    s_global=float(rec_nv.s_global),
                    max_batch_m=int(max_batch_m),
                )
            )
            return rec_nv, []

        # 2D cold MoE experts ranked by Fisher / activation RMS / weight RMS importance
        if pname in st["cold_expert_weights"] and w.ndim == 2 and (w.shape[1] % 32 == 0):
            cmode = st["cold_moe_mode"]
            if cmode == "nvfp4":
                dkey = (pname, "cold2d_nvfp4")
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qc_n = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    qc_d = quantize_nvfp4(w.to(device=dev, dtype=torch.float32))
                    qc_n = NVFP4Tensor(
                        w_packed=qc_d.w_packed.cpu(),
                        w_scales=qc_d.w_scales.cpu(),
                        s_global=qc_d.s_global,
                        shape=qc_d.shape,
                        fusion_group=0,
                        group_size=qc_d.group_size,
                        superblock_size=qc_d.superblock_size,
                    )
                    del qc_d
                    dedup_cache[dkey] = qc_n
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=0,
                        s_global=float(qc_n.s_global),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qc_n, []
            if cmode == "mxfp4":
                dkey = (pname, "cold2d_mxfp4", int(rot_seed))
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qc_m = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    qc_d = quantize_mxfp4(w.to(device=dev, dtype=torch.float32), rot_seed=int(rot_seed))
                    qc_m = MXTensor(
                        w_packed=qc_d.w_packed.cpu(),
                        w_scales=qc_d.w_scales.cpu(),
                        shape=qc_d.shape,
                        rot_seed=qc_d.rot_seed,
                        bits=qc_d.bits,
                        group_size=qc_d.group_size,
                        fusion_group=0,
                        mode=qc_d.mode,
                    )
                    del qc_d
                    dedup_cache[dkey] = qc_m
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_M_MXFP4_H32,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if qc_m.rot_seed != 0 else "none",
                        rotation_block_size=32 if qc_m.rot_seed != 0 else 1,
                        rot_seed=int(qc_m.rot_seed),
                        is_cold_moe_expert=True,
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qc_m, []
            n16_c = st["cold_mc_n16"]
            dkey = (pname, "cold2d_mode_c", n16_c)
            if dkey in dedup_cache:
                st["dedup_hits"] += 1
                qc_c = dedup_cache[dkey]
            else:
                st["dedup_misses"] += 1
                qc_c = quantize_mode_c(w.to(torch.float32), n16=n16_c)
                dedup_cache[dkey] = qc_c
            st["layer_specs"].append(
                LayerQuantSpec(
                    name=pname,
                    mode=FrankMode.MODE_C_SLAB,
                    fusion_group=0,
                    s_global=1.0,
                    is_cold_moe_expert=True,
                    max_batch_m=int(max_batch_m),
                    codec_family="mode_c",
                    target_mma="register_unpack",
                )
            )
            return qc_c, []

        # Standard 2D quantizable linears
        if pname in quant_linear_weight_names and w.ndim == 2 and (w.shape[1] % 32 == 0):
            mod_name = pname[: -len(".weight")]
            gid = name_to_gid.get(pname, 0)
            sg = group_s_global.get(gid, None)
            q_mode = st["q_mode"]
            attn_prec = st["attn_prec"]
            eff_mode = q_mode
            is_attn_proj = _is_attention_projection(mod_name)
            lidx_cur = _extract_layer_index(mod_name)
            use_marlin_fp8_edge = (attn_prec == "fp8") and (arch.num_layers >= 8)

            if is_attn_proj and attn_prec == "bf16":
                dkey = (pname, "attn_bf16")
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    return dedup_cache[dkey], []
                st["dedup_misses"] += 1
                obj = make_raw_frk1_record(pname, w.to(torch.bfloat16), role="attn_bf16_protected")
                dedup_cache[dkey] = obj
                return obj, []

            if is_attn_proj and attn_prec != "same":
                if attn_prec == "fp8":
                    eff_mode = FrankMode.FP8_BLK128
                elif attn_prec == "nvfp4":
                    eff_mode = FrankMode.MODE_N_NVFP4
                elif attn_prec == "mode_c":
                    eff_mode = FrankMode.MODE_C_SLAB
                elif attn_prec in ("elevated", "mxfp6") and q_mode in (
                    FrankMode.MODE_N_NVFP4,
                    FrankMode.MODE_N_INT4_G128,
                    FrankMode.MODE_M_MXFP4_H32,
                ):
                    eff_mode = FrankMode.MODE_M_MXFP6_H32
            elif not is_attn_proj and eff_mode in (
                FrankMode.MODE_N_NVFP4,
                FrankMode.MODE_N_INT4_G128,
                FrankMode.MODE_M_MXFP4_H32,
            ):
                raw_edge_layers_mt = (
                    {0, arch.num_layers - 1}
                    if arch.num_layers >= 3
                    else ({0} if arch.num_layers >= 1 else set())
                )
                if lidx_cur in st["edge_set"]:
                    eff_mode = FrankMode.FP8_BLK128 if use_marlin_fp8_edge else FrankMode.MODE_M_MXFP6_H32
                elif (st["protect_spine"] and st["preset_name"] != "q2-xs" and _is_layer0_moe_gate_or_up(pname)) or (_is_shared_expert(mod_name) and st["preset_name"] != "q2-xs"):
                    eff_mode = FrankMode.FP8_BLK128 if use_marlin_fp8_edge else FrankMode.MODE_M_MXFP6_H32
                elif pname in st["elev_down"]:
                    eff_mode = FrankMode.FP8_BLK128 if st["use_marlin_fp8_elev"] else FrankMode.MODE_M_MXFP6_H32
                elif (
                    (not arch.is_moe)
                    and (st["preset_name"] in ("compact", "q2", "ultra-compact", "q2-xs"))
                    and st["allow_cold_mc"]
                    and (lidx_cur not in raw_edge_layers_mt)
                    and (_extract_expert_index(mod_name) is None)
                    and (int(max_batch_m) < 32)
                ):
                    eff_mode = FrankMode.MODE_C_SLAB

            if eff_mode == FrankMode.FP8_BLK128:
                dkey = (pname, "fp8_row", gid)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    rec_fp8 = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    rec_fp8 = make_fp8_row_frk1_record(pname, w, role="attn_fp8_elevated", device=dev)
                    rec_fp8.fusion_group = gid
                    rec_fp8.s_global = 1.0
                    dedup_cache[dkey] = rec_fp8
                if gid > 0:
                    st["valid_fusion_members"].setdefault(gid, []).append(pname)
                st["layer_specs"].append(
                    LayerQuantSpec(name=pname, mode=FrankMode.FP8_BLK128, fusion_group=gid, s_global=1.0, max_batch_m=int(max_batch_m))
                )
                return rec_fp8, []

            x_cal = x_ref_layer.get(mod_name)
            has_x = x_cal is not None and x_cal.ndim == 2 and x_cal.shape[1] == w.shape[1]
            comp_list: List[Tuple[str, FRK1TensorRecord]] = []

            if eff_mode == FrankMode.MODE_C_SLAB:
                n16_d = 132 if is_attn_proj else st["dense_mc_n16"]
                use_ldlq_mc = bool(calib_mode_norm == "full" and has_x and not is_attn_proj)
                dkey = (pname, "dense_mode_c", n16_d, use_ldlq_mc)
                mc_deq_d: Optional[torch.Tensor] = None
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    rec_mc = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    w_d_in = _to_dev_pinned(w, dev)
                    if use_ldlq_mc:
                        mc_res = schur_replay_mode_c_quantize(
                            w_d_in.to(torch.float32),
                            x_q=x_cal.to(device=dev, dtype=torch.float32),  # type: ignore[union-attr]
                            n16=n16_d,
                        )
                        mc_dense = mc_res.slab
                    else:
                        mc_dense = quantize_mode_c(w_d_in, n16=n16_d)
                    rec_mc = to_frk1_record(pname, mc_dense)
                    rec_mc.extra_meta["role"] = "dense_mlp_mode_c"
                    dedup_cache[dkey] = rec_mc
                    if st["comp_rank"] > 0 and calib_mode_norm == "full" and has_x and not is_attn_proj and _extract_expert_index(mod_name) is None:
                        mc_deq_d = mc_dense.dequantize(dtype=torch.float32).to(dev)
                    del w_d_in, mc_dense
                if st["comp_rank"] > 0 and calib_mode_norm == "full" and has_x and not is_attn_proj and _extract_expert_index(mod_name) is None:
                    is_down = _is_down_projection(mod_name)
                    target_r = st["comp_rank"] if is_down else max(0, st["comp_rank"] // 2)
                    target_r = min(target_r, min(int(w.shape[0]), int(w.shape[1])) // 64)
                    if target_r > 0:
                        ckey = (pname, "svd_comp_mc", target_r, dkey)
                        if ckey in dedup_cache:
                            st["dedup_hits"] += 1
                            c_rec = dedup_cache[ckey]
                        else:
                            st["dedup_misses"] += 1
                            from .compensator import fit_linear_svd_compensator

                            w_f32_d = w.to(device=dev, dtype=torch.float32)
                            if mc_deq_d is None:
                                mc_deq_d = from_frk1_record(rec_mc).dequantize(dtype=torch.float32).to(dev)
                            comp_obj, _ = fit_linear_svd_compensator(
                                w_f32_d, mc_deq_d, x_cal=x_cal.to(dev), rank=target_r, dtype=dtype  # type: ignore[union-attr]
                            )
                            c_rec = comp_obj.to_frk1_record(f"{mod_name}.frank_comp") if comp_obj is not None else None
                            dedup_cache[ckey] = c_rec
                            del w_f32_d
                        if c_rec is not None:
                            comp_list.append((f"{mod_name}.frank_comp", c_rec))
                if mc_deq_d is not None:
                    del mc_deq_d
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_C_SLAB,
                        fusion_group=0,
                        s_global=1.0,
                        rotation_kind="none",
                        rotation_block_size=1,
                        rot_seed=0,
                        is_local_b1_tier=True,
                        max_batch_m=min(int(max_batch_m), 16),
                        codec_family="mode_c",
                        target_mma="register_unpack",
                    )
                )
                return rec_mc, comp_list

            if eff_mode == FrankMode.MODE_N_NVFP4:
                dkey = (pname, "nvfp4", gid, sg, has_x)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qt = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    w_d = w.to(device=dev)
                    h_diag = x_cal.to(device=dev, dtype=torch.float32).pow(2).mean(dim=0) if has_x else None
                    qt_d = quantize_nvfp4(w_d, s_global=sg, fusion_group=gid, hessian_diag=h_diag)
                    qt = NVFP4Tensor(
                        w_packed=qt_d.w_packed.cpu(),
                        w_scales=qt_d.w_scales.cpu(),
                        s_global=qt_d.s_global,
                        shape=qt_d.shape,
                        fusion_group=qt_d.fusion_group,
                        group_size=qt_d.group_size,
                        superblock_size=qt_d.superblock_size,
                    )
                    del w_d, qt_d
                    dedup_cache[dkey] = qt

                if st["comp_rank"] > 0 and calib_mode_norm == "full" and has_x and not is_attn_proj and _extract_expert_index(mod_name) is None:
                    is_down = _is_down_projection(mod_name)
                    target_r = st["comp_rank"] if is_down else max(0, st["comp_rank"] // 2)
                    target_r = min(target_r, min(int(w.shape[0]), int(w.shape[1])) // 64)
                    if target_r > 0:
                        ckey = (pname, "svd_comp", target_r, dkey)
                        if ckey in dedup_cache:
                            st["dedup_hits"] += 1
                            c_rec = dedup_cache[ckey]
                        else:
                            st["dedup_misses"] += 1
                            from .compensator import fit_linear_svd_compensator

                            w_f32_d = w.to(device=dev, dtype=torch.float32)
                            qt_deq_d = NVFP4Tensor(
                                qt.w_packed.to(dev), qt.w_scales.to(dev), qt.s_global, qt.shape
                            ).dequantize(dtype=torch.float32)
                            comp_obj, _ = fit_linear_svd_compensator(
                                w_f32_d, qt_deq_d, x_cal=x_cal.to(dev), rank=target_r, dtype=dtype  # type: ignore[union-attr]
                            )
                            c_rec = comp_obj.to_frk1_record(f"{mod_name}.frank_comp") if comp_obj is not None else None
                            dedup_cache[ckey] = c_rec
                            del w_f32_d, qt_deq_d
                        if c_rec is not None:
                            comp_list.append((f"{mod_name}.frank_comp", c_rec))

                if gid > 0:
                    st["valid_fusion_members"].setdefault(gid, []).append(pname)
                st["layer_specs"].append(
                    LayerQuantSpec(name=pname, mode=FrankMode.MODE_N_NVFP4, fusion_group=gid, s_global=float(qt.s_global), max_batch_m=int(max_batch_m))
                )
                return qt, comp_list

            if eff_mode == FrankMode.MODE_N_INT4_G128:
                gs = 128 if (w.shape[1] % 128 == 0) else 32
                dkey = (pname, "int4", gs, gid)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qt = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    qt_d = quantize_int4_uint4b8(w.to(device=dev), group_size=gs, fusion_group=gid)
                    qt = INT4Uint4b8Tensor(
                        w_packed=qt_d.w_packed.cpu(),
                        w_scales=qt_d.w_scales.cpu(),
                        shape=qt_d.shape,
                        group_size=qt_d.group_size,
                        fusion_group=qt_d.fusion_group,
                    )
                    del qt_d
                    dedup_cache[dkey] = qt
                if gid > 0:
                    st["valid_fusion_members"].setdefault(gid, []).append(pname)
                st["layer_specs"].append(
                    LayerQuantSpec(name=pname, mode=FrankMode.MODE_N_INT4_G128, fusion_group=gid, s_global=1.0, max_batch_m=int(max_batch_m))
                )
                return qt, []

            if eff_mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
                bits_m = 4 if eff_mode == FrankMode.MODE_M_MXFP4_H32 else 6
                dkey = (pname, f"mxfp{bits_m}", int(rot_seed), gid)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qt = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    fn_m = quantize_mxfp4 if bits_m == 4 else quantize_mxfp6
                    qt_d = fn_m(w.to(device=dev), rot_seed=int(rot_seed), fusion_group=gid)
                    qt = MXTensor(
                        w_packed=qt_d.w_packed.cpu(),
                        w_scales=qt_d.w_scales.cpu(),
                        shape=qt_d.shape,
                        rot_seed=qt_d.rot_seed,
                        bits=qt_d.bits,
                        group_size=qt_d.group_size,
                        fusion_group=qt_d.fusion_group,
                        mode=qt_d.mode,
                    )
                    del qt_d
                    dedup_cache[dkey] = qt
                if gid > 0:
                    st["valid_fusion_members"].setdefault(gid, []).append(pname)
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=eff_mode,
                        fusion_group=gid,
                        s_global=1.0,
                        rotation_kind="block_local_h32" if qt.rot_seed != 0 else "none",
                        rotation_block_size=32 if qt.rot_seed != 0 else 1,
                        rot_seed=int(qt.rot_seed),
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qt, []

        # Optionally quantize untied embed_tokens / vision linears under Q2 / Q2-XS (or >=40B MoE compact)
        if (
            (
                st["preset_name"] in ("q2", "ultra-compact", "q2-xs")
                or (st["preset_name"] == "compact" and arch.is_moe and lm_core_param_count_mt >= 40_000_000_000)
            )
            and w.ndim == 2
            and (w.shape[1] % 32 == 0)
            and min(int(w.shape[0]), int(w.shape[1])) >= 32
        ):
            is_untied_emb = (
                embed_weight_name is not None
                and pname == embed_weight_name
                and not arch.tie_word_embeddings
            )
            is_vis_lin = (
                (not st["offload_vision"])
                and _is_vision_tensor(pname)
                and min(int(w.shape[0]), int(w.shape[1])) >= 64
                and "norm" not in pname.lower()
                and "patch_embed" not in pname.lower()
                and "pos_embed" not in pname.lower()
                and not _is_bf16_strict_spine(pname)
            )
            if is_untied_emb or is_vis_lin:
                gid_aux = name_to_gid.get(pname, 0) if is_vis_lin else 0
                sg_aux = group_s_global.get(gid_aux, None)
                dkey = (pname, "q2_aux_nvfp4", gid_aux, sg_aux)
                if dkey in dedup_cache:
                    st["dedup_hits"] += 1
                    qt_q2_aux = dedup_cache[dkey]
                else:
                    st["dedup_misses"] += 1
                    qt_d = quantize_nvfp4(_to_dev_pinned(w, dev), s_global=sg_aux, fusion_group=gid_aux)
                    qt_q2_aux = NVFP4Tensor(
                        w_packed=qt_d.w_packed.cpu(),
                        w_scales=qt_d.w_scales.cpu(),
                        s_global=qt_d.s_global,
                        shape=qt_d.shape,
                        fusion_group=gid_aux,
                        group_size=qt_d.group_size,
                        superblock_size=qt_d.superblock_size,
                    )
                    del qt_d
                    dedup_cache[dkey] = qt_q2_aux
                if gid_aux > 0:
                    st["valid_fusion_members"].setdefault(gid_aux, []).append(pname)
                st["layer_specs"].append(
                    LayerQuantSpec(
                        name=pname,
                        mode=FrankMode.MODE_N_NVFP4,
                        fusion_group=gid_aux,
                        s_global=float(qt_q2_aux.s_global),
                        max_batch_m=int(max_batch_m),
                    )
                )
                return qt_q2_aux, []

        # Default raw protected tensor (norms, biases, untied embed_tokens, etc.)
        role = "norm" if "norm" in pname.lower() else ("bias" if pname.endswith(".bias") else "raw_protected")
        save_dtype = (
            w.dtype
            if not w.is_floating_point()
            else (
                torch.float32
                if role == "bias"
                else (w.dtype if w.dtype in (torch.float16, torch.bfloat16, torch.float32) else dtype)
            )
        )
        dkey = (pname, "raw", role, save_dtype)
        if dkey in dedup_cache:
            st["dedup_hits"] += 1
            return dedup_cache[dkey], []
        st["dedup_misses"] += 1
        obj = make_raw_frk1_record(pname, w.to(save_dtype), role=role)
        dedup_cache[dkey] = obj
        return obj, []

    def _stream_mistral_moe_stack_multi_tier(
        canon_name: str,
        eid_map: Mapping[int, Mapping[str, str]],
        lidx_cur: Optional[int],
        *,
        chunk_size: int = 128,
    ) -> None:
        """Read all E Mistral 2D MXFP4 expert shards ONCE and emit ALL tiers simultaneously on GPU!"""
        eids = sorted(eid_map.keys())
        e_cnt = len(eids)
        first_raw_k = eid_map[eids[0]]["weight"]
        first_sh = reader.shapes[first_raw_k]
        first_dt = reader.dtypes.get(first_raw_k, "")
        n_out = int(first_sh[0])
        k_in = int(first_sh[1]) * (2 if first_dt == "U8" else 1)

        all_w_keys = [eid_map[e]["weight"] for e in eids]
        all_s_keys = [
            f"{wk[:-7]}.weight_scale"
            for wk in all_w_keys
            if wk.endswith(".weight") and f"{wk[:-7]}.weight_scale" in reader.weight_map
        ]
        loaded_all = reader.load_tensors(all_w_keys + all_s_keys, target_dtype=dtype)
        is_mxfp4_batch = len(all_s_keys) == len(all_w_keys) and first_dt == "U8"
        if is_mxfp4_batch:
            w_u8_all = torch.stack([loaded_all.pop(wk) for wk in all_w_keys], dim=0)
            sc_u8_all = torch.stack([loaded_all.pop(f"{wk[:-7]}.weight_scale") for wk in all_w_keys], dim=0)
            loaded_all.clear()
        else:
            w_dense_all = torch.stack([loaded_all.pop(wk).to(dtype) for wk in all_w_keys], dim=0)
            loaded_all.clear()

        # Determine unique target modes needed across tiers
        tier_targets: List[Tuple[Dict[str, Any], Tuple[Any, ...]]] = []
        need_nvfp4 = False
        unique_keys: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for st in tier_states:
            q_mode = st["q_mode"]
            is_fp8 = (lidx_cur is not None and lidx_cur in st["prom_moe"]) or (q_mode == FrankMode.FP8_BLK128)
            is_mc = (not is_fp8) and st["allow_cold_mc"] and st["cold_moe_mode"] == "mode_c" and (lidx_cur not in st["compact_nvfp4_moe"])
            if is_fp8:
                tk: Tuple[Any, ...] = ("fp8",)
            elif is_mc:
                tk = ("mode_c", int(st["cold_mc_n16"]))
            elif q_mode == FrankMode.MODE_M_MXFP4_H32:
                tk = ("mxfp4", int(rot_seed))
            else:
                tk = ("nvfp4",)
                need_nvfp4 = True
            tier_targets.append((st, tk))
            if tk not in unique_keys:
                unique_keys[tk] = {}

        # Precompute shared s_global ONCE if any tier needs NVFP4
        sg_nv = 1.0
        if need_nvfp4:
            max_abs = 0.0
            for c0 in range(0, e_cnt, chunk_size):
                c1 = min(e_cnt, c0 + chunk_size)
                if is_mxfp4_batch:
                    w_c = dequantize_source_mxfp4(_to_dev_pinned(w_u8_all[c0:c1], dev), _to_dev_pinned(sc_u8_all[c0:c1], dev), dtype=dtype)
                else:
                    w_c = _to_dev_pinned(w_dense_all[c0:c1], dev)
                cm = float(w_c.abs().amax().item())
                if cm > max_abs:
                    max_abs = cm
                del w_c
            sg_nv = float(compute_shared_s_global([torch.tensor([max_abs], dtype=torch.float32)]))

        # Allocate output buffers for each unique target key
        for tk, buf in unique_keys.items():
            if tk[0] == "fp8":
                buf["w"] = torch.empty((e_cnt * n_out, k_in), dtype=torch.uint8)
                buf["s"] = torch.empty((e_cnt * n_out,), dtype=torch.float32)
            elif tk[0] == "mode_c":
                buf["pay"] = []
                buf["sc"] = []
            elif tk[0] == "mxfp4":
                buf["w"] = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
                buf["s"] = torch.empty((e_cnt * n_out, k_in // 32), dtype=torch.uint8)
                buf["seed"] = 0
            else:
                buf["w"] = torch.empty((e_cnt * n_out, k_in // 2), dtype=torch.uint8)
                buf["s"] = torch.empty((e_cnt * n_out, k_in // 16), dtype=torch.uint8)

        # Dequantize each 128-expert chunk ONCE on GPU and quantize ALL unique target modes from it!
        for c0 in range(0, e_cnt, chunk_size):
            c1 = min(e_cnt, c0 + chunk_size)
            if is_mxfp4_batch:
                w_c = dequantize_source_mxfp4(_to_dev_pinned(w_u8_all[c0:c1], dev), _to_dev_pinned(sc_u8_all[c0:c1], dev), dtype=dtype)
            else:
                w_c = _to_dev_pinned(w_dense_all[c0:c1], dev)
            for tk, buf in unique_keys.items():
                if tk[0] == "fp8":
                    rec_c = make_fp8_row_frk1_record(canon_name, w_c.reshape((c1 - c0) * n_out, k_in), role="moe_packed_3d_fp8", device=dev)
                    buf["w"][c0 * n_out : c1 * n_out].copy_(rec_c.blobs[0].tensor)
                    buf["s"][c0 * n_out : c1 * n_out].copy_(rec_c.blobs[1].tensor)
                    del rec_c
                elif tk[0] == "mode_c":
                    mc_c = quantize_mode_c(w_c, n16=tk[1])
                    buf["pay"].append(mc_c.slab_payload.cpu())
                    buf["sc"].append(mc_c.row_scales.cpu())
                    buf["last"] = mc_c
                elif tk[0] == "mxfp4":
                    qt_c = quantize_mxfp4_3d_moe(w_c, rot_seed=tk[1], device=dev)
                    buf["w"][c0 * n_out : c1 * n_out].copy_(qt_c.w_packed)
                    buf["s"][c0 * n_out : c1 * n_out].copy_(qt_c.w_scales)
                    buf["seed"] = int(qt_c.rot_seed)
                    del qt_c
                else:
                    qt_c = quantize_nvfp4(w_c.reshape((c1 - c0) * n_out, k_in), s_global=sg_nv, fusion_group=0)
                    buf["w"][c0 * n_out : c1 * n_out].copy_(qt_c.w_packed.cpu())
                    buf["s"][c0 * n_out : c1 * n_out].copy_(qt_c.w_scales.cpu())
                    del qt_c
            del w_c

        if is_mxfp4_batch:
            del w_u8_all, sc_u8_all
        else:
            del w_dense_all

        # Build canonical FRK1TensorRecord per unique target key and emit to every matching tier
        built_recs: Dict[Tuple[Any, ...], Tuple[FRK1TensorRecord, LayerQuantSpec]] = {}
        for tk, buf in unique_keys.items():
            if tk[0] == "fp8":
                rec_o = FRK1TensorRecord(
                    name=canon_name,
                    mode=FrankMode.FP8_BLK128,
                    logical_shape=(e_cnt * n_out, k_in),
                    blobs=[FRK1BlobSpec("w_fp8", buf["w"], "weight", 4096), FRK1BlobSpec("w_scales", buf["s"], "scale", 128)],
                    fusion_group=0, rot_seed=0, s_global=1.0, group_size=128, superblock_size=128,
                    extra_meta={"storage": "fp8_row", "role": "moe_packed_3d_fp8", "packed_3d_shape": [e_cnt, n_out, k_in]},
                )
                spec_o = LayerQuantSpec(name=canon_name, mode=FrankMode.FP8_BLK128, fusion_group=0, s_global=1.0, max_batch_m=int(max_batch_m))
            elif tk[0] == "mode_c":
                last_mc = buf["last"]
                mc_full = ModeCSlabTensor(
                    slab_payload=torch.cat(buf["pay"], dim=0),
                    row_scales=torch.cat(buf["sc"], dim=0),
                    shape=(e_cnt, n_out, k_in),
                    n16=int(last_mc.n16), magic=int(last_mc.magic),
                    unpadded_expert_bytes=int(last_mc.unpadded_expert_bytes),
                    slab_stride_bytes=int(last_mc.slab_stride_bytes),
                    mode=FrankMode.MODE_C_SLAB,
                )
                rec_o = to_frk1_record(canon_name, mc_full)
                rec_o.extra_meta.update({"role": "moe_packed_3d_mode_c", "packed_3d_shape": [e_cnt, n_out, k_in]})
                spec_o = LayerQuantSpec(
                    name=canon_name, mode=FrankMode.MODE_C_SLAB, fusion_group=0, s_global=1.0,
                    is_cold_moe_expert=True, max_batch_m=int(max_batch_m), codec_family="mode_c", target_mma="register_unpack",
                )
            elif tk[0] == "mxfp4":
                rec_o = FRK1TensorRecord(
                    name=canon_name, mode=FrankMode.MODE_M_MXFP4_H32, logical_shape=(e_cnt * n_out, k_in),
                    blobs=[FRK1BlobSpec("w_packed", buf["w"], "weight", 4096), FRK1BlobSpec("w_scales", buf["s"], "scale", 128)],
                    fusion_group=0, rot_seed=int(buf["seed"]), s_global=1.0, group_size=32, superblock_size=32,
                    extra_meta={"bits": 4, "role": "moe_packed_3d_mxfp4", "packed_3d_shape": [e_cnt, n_out, k_in]},
                )
                spec_o = LayerQuantSpec(
                    name=canon_name, mode=FrankMode.MODE_M_MXFP4_H32, fusion_group=0, s_global=1.0,
                    rotation_kind="block_local_h32" if buf["seed"] != 0 else "none",
                    rotation_block_size=32 if buf["seed"] != 0 else 1, rot_seed=int(buf["seed"]), max_batch_m=int(max_batch_m),
                )
            else:
                rec_o = FRK1TensorRecord(
                    name=canon_name, mode=FrankMode.MODE_N_NVFP4, logical_shape=(e_cnt * n_out, k_in),
                    blobs=[FRK1BlobSpec("w_packed", buf["w"], "weight", 4096), FRK1BlobSpec("w_scales", buf["s"], "scale", 128)],
                    fusion_group=0, rot_seed=0, s_global=sg_nv, group_size=16, superblock_size=32,
                    extra_meta={"role": "moe_packed_3d_nvfp4", "packed_3d_shape": [e_cnt, n_out, k_in]},
                )
                spec_o = LayerQuantSpec(name=canon_name, mode=FrankMode.MODE_N_NVFP4, fusion_group=0, s_global=sg_nv, max_batch_m=int(max_batch_m))
            built_recs[tk] = (rec_o, spec_o)

        seen_tk: set = set()
        for st, tk in tier_targets:
            rec_o, spec_o = built_recs[tk]
            if tk in seen_tk:
                st["dedup_hits"] += 1
            else:
                st["dedup_misses"] += 1
                seen_tk.add(tk)
            st["layer_specs"].append(spec_o)
            st["writer"].add_tensor(canon_name, rec_o)

    reports: Dict[str, HFQuantizeReport] = {}
    _enable_prefetch = reader.total_disk_bytes >= 4 * 1024 * 1024
    try:
        # 3. Stream every transformer layer ONCE across all tiers
        active_layers = [lidx for lidx in range(arch.num_layers) if layer_keys.get(lidx) or lidx in mt_mistral_by_layer]
        layer_stream = _AsyncPrefetchIterator(active_layers, lambda li: _load_unit(layer_keys[li]), enabled=_enable_prefetch)
        for lidx, (layer_params, layer_fp8_pt) in layer_stream:
            keys_l = layer_keys[lidx]
            x_ref_layer: Dict[str, torch.Tensor] = {}
            if calib_mode_norm == "full":
                if _use_cached_calib and cached_calib is not None:
                    c_ref = cached_calib.get("x_ref_by_layer", {}).get(lidx, {})
                    x_ref_layer = {str(k): v.to(torch.float32) for k, v in c_ref.items()}
                elif meta_layers is not None and lidx < len(meta_layers) and hidden_list:
                    layer_prefix = layer_prefix_template.format(i=lidx)
                    text_cfg_l = getattr(config, "text_config", None) or config
                    layer_rope_thetas = getattr(text_cfg_l, "layer_rope_theta", None)
                    layer_rot = rotary_emb
                    if isinstance(layer_rope_thetas, (list, tuple)) and lidx < len(layer_rope_thetas) and not layer_rope_thetas[lidx]:
                        layer_rot = None
                    hidden_list, x_ref_layer = _run_streaming_decoder_layer_forward(
                        meta_layers[lidx],
                        layer_prefix=layer_prefix,
                        layer_params=layer_params,
                        hidden_list=hidden_list,
                        rotary_emb=layer_rot,
                        target_linear_names=quant_linears_by_layer.get(lidx, ()),
                        dev=dev,
                        dtype=dtype,
                        attn_impl=attn_impl,
                    )
                    if cache_dir is not None:
                        _calib_save_x_ref[lidx] = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in x_ref_layer.items()}

            # Shared s_global per fusion group in this layer (Law 4)
            layer_group_sg: Dict[int, float] = {}
            for gid in layer_fusion_groups.get(lidx, ()):
                members = arch.fusion_groups[gid]
                present_t = [layer_params[m] for m in members if m in layer_params and layer_params[m].ndim == 2]
                if present_t:
                    layer_group_sg[int(gid)] = compute_shared_s_global(present_t)

            layer_dedup: Dict[Any, Any] = {}
            for pname in keys_l:
                if pname not in layer_params:
                    continue
                w = layer_params[pname]
                for st in tier_states:
                    qobj, extra_comps = _quantize_for_tier(
                        st,
                        pname,
                        w,
                        unit_fp8_pt=layer_fp8_pt,
                        group_s_global=layer_group_sg,
                        x_ref_layer=x_ref_layer,
                        dedup_cache=layer_dedup,
                    )
                    if qobj is not None:
                        st["writer"].add_tensor(pname, qobj)
                        for c_name, c_rec in extra_comps:
                            st["writer"].add_tensor(c_name, c_rec)
            if lidx in mt_mistral_by_layer:
                for canon_k, eid_map in mt_mistral_by_layer[lidx].items():
                    _stream_mistral_moe_stack_multi_tier(canon_k, eid_map, lidx, chunk_size=128)
            layer_dedup.clear()
            layer_params.clear()
            layer_fp8_pt.clear()
            x_ref_layer.clear()
            del layer_dedup, layer_params, layer_fp8_pt, x_ref_layer
            if ((lidx + 1) % 8 == 0) or (lidx == arch.num_layers - 1):
                gc.collect()
                _empty_accel_cache(dev)
            if verbose and ((lidx + 1) % 4 == 0 or lidx == 0 or lidx == arch.num_layers - 1):
                print(
                    f"  [multi-tier layer {lidx+1}/{arch.num_layers} x {len(tier_states)} tiers] elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

        if cache_dir is not None and calib_mode_norm == "full" and not _use_cached_calib and _calib_save_x_ref:
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"x_ref_by_layer": _calib_save_x_ref, "x_q_by_layer": {}, "h_bf16": None},
                str(cache_dir / "calib_activations.pt"),
            )
        _calib_save_x_ref.clear()
        hidden_list.clear()

        # 4. Stream non-layer tensors (including PLE shards & fused non-layer groups) ONCE across all tiers
        nl_set_mt = set(non_layer_keys)
        handled_fused_mt = set()
        nl_gids_mt = sorted({
            int(name_to_gid[pn])
            for pn in non_layer_keys
            if name_to_gid.get(pn, 0) > 0
        })
        for nl_gid in nl_gids_mt:
            grp_keys = [m for m in arch.fusion_groups[nl_gid] if m in nl_set_mt]
            if not grp_keys:
                continue
            grp_params, grp_fp8_pt = _load_unit(grp_keys)
            present_2d = [grp_params[m] for m in grp_keys if m in grp_params and grp_params[m].ndim == 2]
            nl_group_sg = {int(nl_gid): compute_shared_s_global(present_2d)} if present_2d else {}
            grp_dedup: Dict[Any, Any] = {}
            for pname in grp_keys:
                if pname not in grp_params:
                    continue
                handled_fused_mt.add(pname)
                w = grp_params[pname]
                for st in tier_states:
                    qobj, extra_comps = _quantize_for_tier(
                        st,
                        pname,
                        w,
                        unit_fp8_pt=grp_fp8_pt,
                        group_s_global=nl_group_sg,
                        x_ref_layer={},
                        dedup_cache=grp_dedup,
                    )
                    if qobj is not None:
                        st["writer"].add_tensor(pname, qobj)
                        for c_name, c_rec in extra_comps:
                            st["writer"].add_tensor(c_name, c_rec)
            grp_dedup.clear()
            grp_params.clear()
            grp_fp8_pt.clear()
            del grp_dedup, grp_params, grp_fp8_pt, nl_group_sg

        rem_nl_mt = [pn for pn in non_layer_keys if pn not in handled_fused_mt]
        mt_nl_batches: List[List[str]] = []
        cur_b: List[str] = []
        cur_bytes = 0
        for pn in rem_nl_mt:
            est_b = math.prod(reader.shape_of(pn)) * 2 if reader.has_key(pn) else 0
            if est_b >= 32 * 1024 * 1024:
                if cur_b:
                    mt_nl_batches.append(cur_b)
                    cur_b = []
                    cur_bytes = 0
                mt_nl_batches.append([pn])
            else:
                if cur_b and (cur_bytes + est_b > 128 * 1024 * 1024 or len(cur_b) >= 64):
                    mt_nl_batches.append(cur_b)
                    cur_b = []
                    cur_bytes = 0
                cur_b.append(pn)
                cur_bytes += est_b
        if cur_b:
            mt_nl_batches.append(cur_b)
        non_layer_stream = _AsyncPrefetchIterator(mt_nl_batches, lambda bk: _load_unit(bk), enabled=_enable_prefetch)
        for _nl_bi, (batch_keys, (u_params, u_fp8_pt)) in enumerate(non_layer_stream):
            big_b = False
            if verbose and (_nl_bi == 0 or (_nl_bi + 1) % 32 == 0 or _nl_bi == len(mt_nl_batches) - 1):
                print(
                    f"  [multi-tier non-layer {_nl_bi+1}/{len(mt_nl_batches)} ({batch_keys[0]})] elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )
            for pname in batch_keys:
                if pname not in u_params:
                    continue
                w = u_params.pop(pname)
                if w.numel() * w.element_size() >= 128 * 1024 * 1024:
                    big_b = True
                unit_dedup: Dict[Any, Any] = {}
                for st in tier_states:
                    qobj, extra_comps = _quantize_for_tier(
                        st,
                        pname,
                        w,
                        unit_fp8_pt=u_fp8_pt,
                        group_s_global={},
                        x_ref_layer={},
                        dedup_cache=unit_dedup,
                    )
                    if qobj is not None:
                        st["writer"].add_tensor(pname, qobj)
                        for c_name, c_rec in extra_comps:
                            st["writer"].add_tensor(c_name, c_rec)
                unit_dedup.clear()
                del w, unit_dedup
            u_params.clear()
            u_fp8_pt.clear()
            del u_params, u_fp8_pt
            if big_b or ((_nl_bi + 1) % 16 == 0):
                gc.collect()
                _empty_accel_cache(dev)

        for canon_k, eid_map in mt_mistral_non_layer.items():
            _stream_mistral_moe_stack_multi_tier(canon_k, eid_map, None, chunk_size=128)

        # 5. Validate ALL 6 laws & finalize every tier
        import shutil

        for st in tier_states:
            if verbose:
                print(
                    f"  [multi-tier finalizing {st['tier_label']}] elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )
            domain_spec = DomainPrecisionSpec(
                gdn_state_dtype="fp8_ef" if arch.is_hybrid_gdn else "bf16",
                gdn_state_error_feedback=True,
                router_dtype="fp32",
                k_proj_bias_dtype="fp32",
                drafter_dtype="bf16",
                drafter_params_millions=50.0,
            )
            verify_spec = VerifyPathSpec(
                m1_act_quant="bf16",
                m_verify_act_quant="bf16",
                m1_kernel_family="unified_fp32_acc",
                m_verify_kernel_family="unified_fp32_acc",
                m_verify_max=16,
                allow_digit_dpas_int16_in_verify=False,
                is_native_qat_checkpoint=bool(native_q.is_native_qat_checkpoint),
            )
            r141_spec = R141PrefillSpec(
                k_dim=max(arch.hidden_size, 1024),
                rotated_a8_prefill=(st["q_mode"] in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32)),
                act_quant_group_size=128,
                in_scales_dtype="fp16",
                folded_d_is_non_unit=False,
                in_scales_binarized=False,
            )
            validate_frank_config(
                FrankConfig(
                    layers=tuple(st["layer_specs"]),
                    verify_path=verify_spec,
                    domain_precision=domain_spec,
                    fused_group_members=st["valid_fusion_members"],
                    r141_prefill=r141_spec,
                )
            )
            frk1_metadata: Dict[str, Any] = {
                "format": "FRK1",
                "quant_method": "frank",
                "preset": st["preset_name"],
                "mode": st["q_mode"].name,
                "mode_id": int(st["q_mode"]),
                "calib_mode": calib_mode_norm,
                "attn_precision": st["attn_prec"],
                "cold_moe_mode": st["cold_moe_mode"],
                "act_quant": "bf16",
                "native_qat": bool(native_q.is_native_qat_checkpoint),
                "native_quantization": native_q.to_dict(),
                "engram_ple_tables": st["engram_ple_meta"],
                "rot_seed": int(rot_seed) if st["q_mode"] in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) else 0,
                "model_source": model_source_str,
                "model_type": arch.model_type,
                "architecture": {
                    "num_layers": int(arch.num_layers),
                    "hidden_size": int(arch.hidden_size),
                    "num_q_heads": int(arch.num_q_heads),
                    "num_kv_heads": int(arch.num_kv_heads),
                    "head_dim": int(arch.head_dim),
                    "vocab_size": int(arch.vocab_size),
                    "tie_word_embeddings": bool(arch.tie_word_embeddings),
                    "lm_head_name": arch.lm_head_name,
                    "embed_tokens_name": arch.embed_tokens_name,
                    "tied_embed_tokens_source": lm_head_weight_name if (arch.tie_word_embeddings and lm_head_weight_name) else None,
                    "is_moe": bool(arch.is_moe),
                    "is_hybrid_gdn": bool(arch.is_hybrid_gdn),
                    "num_moe_routers": len(arch.moe_routers),
                    "num_gdn_protected_modules": len(arch.gdn_protected_modules),
                },
                "fusion_groups": {str(k): list(v) for k, v in st["valid_fusion_members"].items()},
                "k_proj_biases": st["k_proj_biases_meta"],
                "absorbed_manifold_rv": {"enabled": False, "kind": "none"},
                "vram_recipe": st["recipe"].to_dict() if hasattr(st["recipe"], "to_dict") else dict(vars(st["recipe"])),
                "offload_vision": bool(st["offload_vision"]),
                "multi_tier_single_pass": {
                    "enabled": True,
                    "tier_label": st["tier_label"],
                    "dedup_hits": int(st["dedup_hits"]),
                    "dedup_misses": int(st["dedup_misses"]),
                },
                "laws": {
                    "all_6_verified": True,
                    "domain_precision": {
                        "gdn_state_dtype": domain_spec.gdn_state_dtype,
                        "gdn_state_error_feedback": domain_spec.gdn_state_error_feedback,
                        "router_dtype": domain_spec.router_dtype,
                        "k_proj_bias_dtype": domain_spec.k_proj_bias_dtype,
                        "drafter_dtype": domain_spec.drafter_dtype,
                        "drafter_params_millions": domain_spec.drafter_params_millions,
                    },
                    "verify_path": {
                        "m1_act_quant": verify_spec.m1_act_quant,
                        "m_verify_act_quant": verify_spec.m_verify_act_quant,
                        "m1_kernel_family": verify_spec.m1_kernel_family,
                        "m_verify_kernel_family": verify_spec.m_verify_kernel_family,
                        "m_verify_max": verify_spec.m_verify_max,
                        "allow_digit_dpas_int16_in_verify": verify_spec.allow_digit_dpas_int16_in_verify,
                        "is_native_qat_checkpoint": verify_spec.is_native_qat_checkpoint,
                    },
                    "r141_prefill": {
                        "k_dim": r141_spec.k_dim,
                        "rotated_a8_prefill": r141_spec.rotated_a8_prefill,
                        "act_quant_group_size": r141_spec.act_quant_group_size,
                        "in_scales_dtype": r141_spec.in_scales_dtype,
                        "folded_d_is_non_unit": r141_spec.folded_d_is_non_unit,
                        "in_scales_binarized": r141_spec.in_scales_binarized,
                    },
                },
            }
            if st["compact_nvfp4_moe"]:
                frk1_metadata["compact_nvfp4_moe_layers"] = sorted(st["compact_nvfp4_moe"])
            byte_report = st["writer"].finalize(metadata=frk1_metadata)
            t_out = st["out_dir"]
            quant_config_dict = {
                "quant_method": "frank",
                "format": "FRK1",
                "preset": st["preset_name"],
                "mode": st["q_mode"].name,
                "attn_precision": st["attn_prec"],
                "cold_moe_mode": st["cold_moe_mode"],
                "calib_mode": calib_mode_norm,
                "frk1_file": "model.frk1",
                "rot_seed": frk1_metadata["rot_seed"],
                "absorbed_manifold_rv": False,
                "k_proj_bias_count": len(st["k_proj_biases_meta"]),
            }
            cfg_dict = copy.deepcopy(raw_cfg_json) if raw_cfg_json is not None else (copy.deepcopy(config.to_dict()) if hasattr(config, "to_dict") else {})
            cfg_dict["quantization_config"] = quant_config_dict
            (t_out / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True), encoding="utf-8")
            if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                try:
                    tokenizer.save_pretrained(str(t_out))
                except Exception:
                    pass
            if isinstance(model_or_path, (str, Path)):
                src_dir = Path(model_or_path)
                if src_dir.is_dir():
                    for fname in (
                        "params.json",
                        "tekken.json",
                        "mtp.safetensors",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "tiktoken.model",
                        "encoding_qwen4.py",
                        "tokenization_qwen4.py",
                        "preprocessor_config.json",
                        "processor_config.json",
                        "image_processor_config.json",
                        "video_preprocessor_config.json",
                        "generation_config.json",
                        "chat_template.jinja",
                    ):
                        src_f = src_dir / fname
                        dst_f = t_out / fname
                        if src_f.is_file() and not dst_f.exists():
                            try:
                                shutil.copy2(src_f, dst_f)
                            except Exception:
                                pass
            wall_time = time.perf_counter() - t_start
            comp_ratio = (
                float(bf16_baseline_bytes) / float(byte_report.total_counted_bytes)
                if byte_report.total_counted_bytes > 0
                else 1.0
            )
            manifest: Dict[str, Any] = {
                "format": "FRK1",
                "version": 1,
                "frk1_file": "model.frk1",
                "quantization_config": quant_config_dict,
                "wall_time_sec": round(wall_time, 4),
                "streaming_telemetry": {
                    "streaming": True,
                    "multi_tier_single_pass": True,
                    "num_shards": len(reader.shards),
                    "total_checkpoint_param_bytes": int(reader.total_param_bytes),
                    "total_checkpoint_disk_bytes": int(reader.total_disk_bytes),
                },
                "byte_accounting": {
                    "preamble_bytes": byte_report.preamble_bytes,
                    "header_json_bytes": byte_report.header_json_bytes,
                    "header_padding_bytes": byte_report.header_padding_bytes,
                    "weight_payload_bytes": byte_report.weight_payload_bytes,
                    "scale_bytes": byte_report.scale_bytes,
                    "meta_blob_bytes": byte_report.meta_blob_bytes,
                    "blob_alignment_padding_bytes": byte_report.blob_alignment_padding_bytes,
                    "total_counted_bytes": byte_report.total_counted_bytes,
                    "logical_params": byte_report.logical_params,
                    "effective_bpw": round(byte_report.effective_bpw, 4),
                    "payload_plus_scales_bpw": round(byte_report.payload_plus_scales_bpw, 4),
                    "bf16_baseline_bytes": bf16_baseline_bytes,
                    "compression_ratio_vs_bf16": round(comp_ratio, 4),
                    "vram_savings_bytes": bf16_baseline_bytes - byte_report.total_counted_bytes,
                },
                **{k: v for k, v in frk1_metadata.items() if k != "format"},
            }
            manifest_path = t_out / "frank_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            reports[st["tier_label"]] = HFQuantizeReport(
                out_dir=t_out,
                frk1_path=st["frk1_path"],
                manifest_path=manifest_path,
                mode=st["q_mode"],
                calib_mode=calib_mode_norm,
                wall_time_sec=wall_time,
                byte_report=byte_report,
                bf16_baseline_bytes=bf16_baseline_bytes,
                compression_ratio=comp_ratio,
                vram_savings_bytes=bf16_baseline_bytes - byte_report.total_counted_bytes,
                absorbed_manifold_rv={"enabled": False},
                k_proj_bias_layers=tuple(sorted(st["k_proj_biases_meta"].keys())),
                unispec_hot_vocab_count=0,
                feed_reports_count=0,
                polish_result=None,
                manifest=manifest,
                skipped=False,
                skip_reason=None,
                native_quantization=native_q.to_dict(),
            )
    finally:
        for st in tier_states:
            st["writer"].close()
        reader.close()

    return reports
