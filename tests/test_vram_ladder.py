"""Comprehensive & adversarial CPU test suite for Frank v2 downward-only VRAM ladder
(`frank/vram_ladder.py`), CLI flags (`frank/cli.py`), and `frank/hf_quantize.py` fixes
(L1954 Fisher/RMS 2D cold-expert ranking + L4659 layer-wise hybrid 3D MoE `compact` mode).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn

from frank.cli import inspect_frank_dir, main as frank_cli_main
from frank.container import read_frk1_header
from frank.hf_quantize import (
    QUANTIZE_PRESETS,
    _rank_2d_experts_by_importance,
    _select_compact_nvfp4_moe_layers,
    quantize_hf_model,
)
from frank.laws import FrankMode
from frank.vram_ladder import (
    BUILTIN_MODEL_PROFILES,
    GIB,
    ModelArchitectureProfile,
    _WEIGHT_REGIMES,
    _max_ctx_that_fits,
    build_serve_matrix,
    build_vram_ladder,
    compute_kv_cache_bytes,
    compute_lm_head_bytes,
    deduplicate_ladder_artifacts,
    default_target_ctx,
    format_serve_matrix,
    format_vram_ladder,
    is_low_hkv_dense_or_swa,
    load_model_profile,
    plan_vram_tier,
    profile_from_hf_config,
    render_hf_ladder_card,
)


# =============================================================================
# 1. Strict Downward-Only Ceiling & Zero Upward Regimes
# =============================================================================


def test_no_upward_regimes_or_fisher_fp8_promotion():
    forbidden = {"fp8-full", "fp8-row-marlin", "lossless-max", "balanced-mxfp4-marlin"}
    regime_names = {r.name for r in _WEIGHT_REGIMES}
    assert regime_names == {"nl", "compact", "q2", "q2-xs"}
    assert regime_names.isdisjoint(forbidden)

    for key in ("qwen4-35b-a3b", "muse-glimmer-30b"):
        for shippable in (True, False):
            ladder = build_vram_ladder(
                key,
                vram_tiers_gb=(96, 80, 48, 32, 24, 16, 12, 8),
                shippable_only=shippable,
            )
            assert len(ladder) == 8
            for r in ladder:
                assert r.feasible is True
                assert r.regime_name in ("nl", "compact", "q2", "q2-xs")
                assert r.artifact_name in ("nl", "compact", "q2", "q2-xs")
                assert r.preset in ("near-lossless", "compact", "q2", "q2-xs")
                assert r.fisher_fp8_frac == 0.0
                assert r.total_gpu_gib <= r.usable_vram_gib + 1e-3
                assert r.usable_vram_gib == pytest.approx(0.90 * r.vram_gb, abs=0.01)
                if shippable:
                    assert r.artifact_name == "nl"
                    assert r.kl_gate_required is False
            # Quality score must step strictly non-increasingly downward from highest to lowest VRAM
            scores = [r.quality_score for r in ladder]
            assert scores == sorted(scores, reverse=True)


# =============================================================================
# 2. Exact 4.0x SWA KV Bug Fix & Built-in Profile Reconciliation
# =============================================================================


def test_muse_swa_kv_math_and_builtin_profile():
    muse = BUILTIN_MODEL_PROFILES["muse-glimmer-30b"]
    assert muse.num_layers == 52
    assert muse.num_full_attn_layers == 13
    assert muse.num_swa_layers == 39
    assert muse.sliding_window == 2048
    assert muse.hidden_size == 6656
    assert muse.num_attention_heads == 32
    assert muse.num_kv_heads == 2
    assert muse.head_dim == 128
    assert muse.tie_word_embeddings is False
    assert muse.embed_tokens_params == pytest.approx(1.345e9, rel=0.01)
    assert muse.lm_head_params == pytest.approx(1.345e9, rel=0.01)
    assert muse.vision_params == pytest.approx(1.92e9, rel=0.01)
    core_params = (
        muse.attn_params
        + muse.spine_fp8_params
        + muse.spine_bf16_params
        + muse.spine_fp32_params
        + muse.interior_mlp_params
    )
    assert core_params == pytest.approx(25.165e9, rel=0.005)

    # Exact SWA-capped KV bytes verified against converged spec #343 / #349
    assert compute_kv_cache_bytes(muse, 32768, "bf16") / GIB == pytest.approx(0.482, abs=0.01)
    assert compute_kv_cache_bytes(muse, 65536, "bf16") / GIB == pytest.approx(0.888, abs=0.01)
    assert compute_kv_cache_bytes(muse, 131072, "bf16") / GIB == pytest.approx(1.700, abs=0.01)
    assert compute_kv_cache_bytes(muse, 65536, "fp8") / GIB == pytest.approx(0.453, abs=0.01)
    assert compute_kv_cache_bytes(muse, 131072, "fp8") / GIB == pytest.approx(0.868, abs=0.01)
    assert compute_kv_cache_bytes(muse, 262144, "fp8") / GIB == pytest.approx(1.695, abs=0.01)
    assert compute_kv_cache_bytes(muse, 1048576, "manifold_4b4b") / GIB == pytest.approx(3.465, abs=0.02)

    # Adversarial SWA inverse check: `_max_ctx_that_fits` must NOT suffer the 4x linear bug!
    b_128k_fp8 = compute_kv_cache_bytes(muse, 131072, "fp8")
    assert _max_ctx_that_fits(muse, b_128k_fp8, "fp8", batch_size=1, cap_ctx=1048576) == 131072
    b_1m_4b4b = compute_kv_cache_bytes(muse, 1048576, "manifold_4b4b")
    assert _max_ctx_that_fits(muse, b_1m_4b4b, "manifold_4b4b", batch_size=1, cap_ctx=1048576) == 1048576
    # Sub-window ctx (< 2048): SWA layers scale linearly with ctx
    b_1k = compute_kv_cache_bytes(muse, 1024, "bf16")
    b_2k = compute_kv_cache_bytes(muse, 2048, "bf16")
    assert b_2k == pytest.approx(2 * b_1k, rel=1e-4)
    # Zero budget -> 0 ctx
    assert _max_ctx_that_fits(muse, 0, "fp8", batch_size=1, cap_ctx=1048576) == 0


def test_profile_from_hf_config_parses_swa_and_pure_swa_edge_case():
    cfg_swa = {
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "tie_word_embeddings": False,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
        },
        "vision_config": {
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 50,
            "merge_size": 2,
        },
        "projector_hidden_size": 4096,
    }
    p = profile_from_hf_config(cfg_swa, name="muse-from-cfg")
    assert p.num_full_attn_layers == 13
    assert p.num_swa_layers == 39
    assert p.sliding_window == 2048
    assert compute_kv_cache_bytes(p, 131072, "fp8") / GIB == pytest.approx(0.868, abs=0.01)
    assert compute_kv_cache_bytes(p, 1048576, "manifold_4b4b") / GIB == pytest.approx(3.465, abs=0.02)

    # Edge case: 100% sliding-window model (0 full-attention layers)
    cfg_all_swa = {
        "model_type": "mistral",
        "num_hidden_layers": 8,
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 32000,
        "max_position_embeddings": 131072,
        "sliding_window": 4096,
        "layer_types": ["sliding_attention"] * 8,
    }
    p_all = profile_from_hf_config(cfg_all_swa, name="all-swa")
    assert p_all.num_full_attn_layers == 0 and p_all.num_swa_layers == 8
    b_4k = compute_kv_cache_bytes(p_all, 4096, "fp8")
    b_128k = compute_kv_cache_bytes(p_all, 131072, "fp8")
    assert b_4k == b_128k
    assert _max_ctx_that_fits(p_all, b_4k, "fp8", batch_size=1, cap_ctx=131072) == 131072


def test_qwen4_builtin_profile_matches_real_frk1_budget():
    q4 = BUILTIN_MODEL_PROFILES["qwen4-35b-a3b"]
    assert q4.num_layers == 40
    assert q4.num_full_attn_layers == 10
    assert q4.num_gdn_layers == 30
    assert q4.num_swa_layers == 0
    assert q4.is_moe is True and q4.num_experts == 256
    assert q4.interior_mlp_params == pytest.approx(31.944e9, rel=0.002)

    # Check exact 24GB LM-only weight budget under zipf_native vs vllm_bf16_dequant
    r_zipf = plan_vram_tier(q4, 24.0, lm_head_mode="zipf_native", shippable_only=True)
    r_bf16 = plan_vram_tier(q4, 24.0, lm_head_mode="vllm_bf16_dequant", shippable_only=True)
    assert r_zipf.feasible and r_bf16.feasible
    assert r_zipf.artifact_name == "nl" and r_bf16.artifact_name == "nl"
    assert r_zipf.offload_engram_ple is True and r_zipf.ple_gpu_gib == 0.0
    assert r_zipf.ple_host_gib == pytest.approx(9.835, abs=0.05)
    assert r_zipf.weights_gpu_gib == pytest.approx(19.85, abs=0.08)
    assert r_bf16.weights_gpu_gib == pytest.approx(20.51, abs=0.08)
    assert (r_bf16.weights_gpu_gib - r_zipf.weights_gpu_gib) == pytest.approx(0.665, abs=0.02)

    # Multimodal 32GB+ keeps BF16 embed (0.95G) + BF16 vision (0.83G) on GPU -> 21.63G
    r_32 = plan_vram_tier(q4, 32.0, lm_head_mode="zipf_native", shippable_only=True)
    assert r_32.offload_vision is False and r_32.offload_embed_tokens is False
    assert r_32.vision_gpu_gib == pytest.approx(0.832, abs=0.02)
    assert (r_32.weights_gpu_gib + r_32.vision_gpu_gib) == pytest.approx(21.63, abs=0.08)


# =============================================================================
# 3. BF16 Embed/Vision, lm_head_mode, Utilization Cap, Default Context, KV Floor
# =============================================================================


def test_lm_head_mode_and_bf16_embed_vision_and_util_cap():
    muse = BUILTIN_MODEL_PROFILES["muse-glimmer-30b"]
    lm_zipf = compute_lm_head_bytes(muse, "no_mode_c_tail", "zipf_native") / GIB
    lm_bf16 = compute_lm_head_bytes(muse, "no_mode_c_tail", "vllm_bf16_dequant") / GIB
    assert lm_zipf == pytest.approx(0.750, abs=0.01)
    assert lm_bf16 == pytest.approx(2.505, abs=0.01)
    assert (lm_bf16 - lm_zipf) == pytest.approx(1.755, abs=0.02)

    r32 = plan_vram_tier(muse, 32.0, lm_head_mode="zipf_native")
    assert r32.vision_gpu_gib == pytest.approx(3.580, abs=0.02)
    assert (r32.weights_gpu_gib + r32.compensators_gpu_gib + r32.vision_gpu_gib) == pytest.approx(21.95, abs=0.08)

    # Strict gpu_memory_utilization enforcement
    for util in (0.90, 0.85, 0.75):
        r = plan_vram_tier(muse, 24.0, gpu_memory_utilization=util)
        assert r.feasible is True
        assert r.usable_vram_gib == pytest.approx(24.0 * util, abs=0.01)
        assert r.total_gpu_gib <= r.usable_vram_gib + 1e-3

    with pytest.raises(ValueError):
        plan_vram_tier(muse, 24.0, gpu_memory_utilization=1.2)
    with pytest.raises(ValueError):
        plan_vram_tier(muse, 24.0, gpu_memory_utilization=0.05)
    with pytest.raises(ValueError):
        plan_vram_tier(muse, 24.0, lm_head_mode="bogus_mode")


def test_default_ctx_and_low_hkv_kv_floor():
    muse = BUILTIN_MODEL_PROFILES["muse-glimmer-30b"]
    q4 = BUILTIN_MODEL_PROFILES["qwen4-35b-a3b"]
    assert is_low_hkv_dense_or_swa(muse) is True
    assert is_low_hkv_dense_or_swa(q4) is False

    assert default_target_ctx(muse, 48.0) == 65536
    assert default_target_ctx(muse, 16.0) == 65536
    assert default_target_ctx(muse, 12.0) == 32768
    assert default_target_ctx(muse, 8.0) == 32768

    # Muse-30B MUST NEVER default below `fp8` KV on ANY tier, even with allow_manifold_kv=True!
    for shippable in (True, False):
        for r in build_vram_ladder(muse, vram_tiers_gb=(48, 32, 24, 16, 12, 8), shippable_only=shippable):
            assert r.kv_cache_dtype in ("bf16", "fp8"), f"Muse {r.tier_label} illegally defaulted to {r.kv_cache_dtype}"
            assert r.uses_manifold_kv is False
            assert r.default_ctx == (32768 if r.vram_gb <= 12.0 else 65536)
            assert r.max_ctx_manifold >= r.achieved_ctx

    # Qwen4 (hybrid GDN/QSA MoE): honest receipt non-PLE sizing puts compact at 13.72 GiB (16 GB bracket),
    # q2 at 11.88 GiB (14-16 GB long-ctx), and q2-xs at 8.67 GiB (12 GB all-GPU IN VRAM, zero MoE CPU offload).
    q4_16 = plan_vram_tier(q4, 16.0, shippable_only=False)
    assert q4_16.artifact_name == "compact"
    assert q4_16.cold_moe_cpu_offload_frac == 0.0
    q4_12 = plan_vram_tier(q4, 12.0, shippable_only=False)
    assert q4_12.artifact_name == "q2-xs"
    assert q4_12.cold_moe_cpu_offload_frac == 0.0
    assert q4_12.kv_cache_dtype in ("bf16", "fp8", "manifold_4b4b")
    assert q4_12.max_ctx_manifold >= q4_12.achieved_ctx


# =============================================================================
# 4. Artifact Deduplication, 5-Bracket Serve Matrix, Shippable Guard & CLI
# =============================================================================


def test_artifact_dedup_and_5_bracket_serve_matrix():
    for key in ("qwen4-35b-a3b", "muse-glimmer-30b"):
        # shippable_only=True -> strictly 1 artifact (`nl`) across all 5 brackets
        m_ship = build_serve_matrix(key, shippable_only=True)
        assert len(m_ship) == 5
        arts_ship = deduplicate_ladder_artifacts(m_ship)
        assert [a.artifact_name for a in arts_ship] == ["nl"]

        # Default (shippable_only=False) steps downward cleanly: nl -> compact -> q2 -> q2-xs!
        m_all = build_serve_matrix(key)
        arts_all = deduplicate_ladder_artifacts(m_all)
        art_names = [a.artifact_name for a in arts_all]
        by_tier = {r.tier_label: r for r in m_all}
        assert by_tier["32GB"].artifact_name == "nl"
        assert by_tier["24GB"].artifact_name == "nl"
        assert by_tier["16GB"].cold_moe_cpu_offload_frac == 0.0
        assert by_tier["16GB"].cpu_offload_layers == 0

        # Every artifact tier MUST have ONE invariant effective_gpu_bpw across all GPU columns,
        # strictly monotone (`nl > compact > q2 > q2-xs`)!
        bpw_by_art: Dict[str, set[float]] = {}
        for row in m_all:
            if row.feasible:
                bpw_by_art.setdefault(row.artifact_name, set()).add(row.effective_gpu_bpw)
        assert all(len(v) == 1 for v in bpw_by_art.values()), f"Inconsistent bpw across columns: {bpw_by_art}"
        ordered_bpws = [next(iter(bpw_by_art[a])) for a in art_names]
        assert ordered_bpws == sorted(ordered_bpws, reverse=True) and len(set(ordered_bpws)) == len(ordered_bpws)

        if key == "muse-glimmer-30b":
            assert art_names == ["nl", "compact", "q2", "q2-xs"]
            assert by_tier["16GB"].artifact_name == "compact"
            assert by_tier["12GB"].artifact_name == "q2"
            assert by_tier["12GB"].attn_precision == "fp8"
            assert by_tier["12GB"].cold_mode_c_n16 == 34
            assert by_tier["12GB"].weights_gpu_gib <= 10.4
            assert by_tier["8GB"].artifact_name == "q2-xs"
            assert by_tier["8GB"].attn_precision == "nvfp4"
            assert by_tier["8GB"].compensator_rank == 32
            for t in ("32GB", "24GB", "16GB", "12GB", "8GB"):
                assert by_tier[t].cpu_offload_layers == 0
                assert by_tier[t].cold_moe_cpu_offload_frac == 0.0
                assert "--cpu-offload-layers" not in by_tier[t].xe_serve_cmd
                assert "--kv-quant fp8" not in by_tier[t].xe_serve_cmd
                assert "--kv-cache-dtype" not in by_tier[t].xe_serve_cmd
                assert "--ctx-len" not in by_tier[t].xe_serve_cmd
                assert "--max-seq" in by_tier[t].xe_serve_cmd
            for t in ("32GB", "24GB", "12GB", "8GB"):
                assert by_tier[t].offload_embed_tokens is False
        else:
            # Honest receipt sizing for Qwen4-35B-A3B: 32/24 GB -> nl, 16 GB -> compact (all-GPU),
            # 12 GB -> q2-xs (all-GPU, cold_moe_cpu_offload_frac=0.0), 8 GB -> q2-xs + moe_cache fallback.
            assert art_names == ["nl", "compact", "q2-xs"]
            assert by_tier["16GB"].artifact_name == "compact"
            assert by_tier["16GB"].offload_embed_tokens is False
            assert by_tier["12GB"].artifact_name == "q2-xs"
            assert by_tier["12GB"].cold_moe_cpu_offload_frac == 0.0
            assert "--moe-cache-slots" not in by_tier["12GB"].xe_serve_cmd
            # 8 GB physically exceeds 7.20 GiB for 35.3B + GDN FP8 -> explicit fallback on q2-xs
            assert by_tier["8GB"].artifact_name == "q2-xs"
            assert by_tier["8GB"].effective_gpu_bpw == by_tier["12GB"].effective_gpu_bpw
            assert by_tier["8GB"].moe_cache_frac < 1.0 and by_tier["8GB"].moe_cache_slots > 0
            assert "FRANK_MOE_CACHE_FRAC=" in by_tier["8GB"].serve_cmd
            assert "--moe-cache-slots" in by_tier["8GB"].xe_serve_cmd

        txt = format_serve_matrix(m_all)
        assert f"Distinct HF artifacts ({len(art_names)}): nl/ (near-lossless)," in txt
        assert "vllm:" in txt and "xe-serve:" in txt

    # Small dense 7B model where `compact` saves < 2.5 GiB -> NEVER emits redundant `compact`!
    small_7b = ModelArchitectureProfile(
        name="Small-7B",
        model_type="llama",
        num_layers=32,
        num_full_attn_layers=32,
        num_gdn_layers=0,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=32000,
        max_context=32768,
        attn_params=32 * 4 * 4096 * 4096,
        spine_fp8_params=2 * 3 * 11008 * 4096,
        spine_bf16_params=32 * 4 * 4096,
        interior_mlp_params=30 * 3 * 11008 * 4096,
        lm_head_params=32000 * 4096,
        embed_tokens_params=32000 * 4096,
        compensable_linear_count=90,
        compensable_avg_n_plus_k=4096 + 11008,
    )
    small_ladder = build_vram_ladder(small_7b, vram_tiers_gb=(24, 16, 12, 8), shippable_only=False)
    assert [a.artifact_name for a in deduplicate_ladder_artifacts(small_ladder)] == ["nl"]


def test_cli_ladder_flags_and_hf_card(capsys):
    rc = frank_cli_main(
        [
            "ladder",
            "muse-glimmer-30b",
            "--vram-tiers",
            "48,32,24,16,12,8",
            "--gpu-memory-utilization",
            "0.90",
            "--lm-head-mode",
            "vllm_bf16_dequant",
            "--no-shippable-only",
            "--json",
        ]
    )
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 6
    assert all(r["gpu_memory_utilization"] == 0.90 for r in rows)
    assert all(r["lm_head_mode"] == "vllm_bf16_dequant" for r in rows)
    assert all(r["kv_cache_dtype"] in ("bf16", "fp8") for r in rows)

    rc2 = frank_cli_main(
        ["ladder", "qwen4-35b-a3b", "--vram-tiers", "32,24,16,12,8", "--shippable-only", "--serve-matrix"]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Distinct HF artifacts (1): nl/" in out2
    assert "xe-serve" in out2

    lad = build_vram_ladder("qwen4-35b-a3b", vram_tiers_gb=(32, 24, 16, 12, 8), shippable_only=True)
    card = render_hf_ladder_card(
        lad[0],
        repo_id="darioooooo0o/Qwen4-35B-A3B-Frank",
        base_model_id="Qwen/Qwen4-35B-A3B",
        all_tiers=lad,
    )
    assert "5-Bracket Serve Matrix" in card
    assert "FRANK_HOST_MMAP_PLE=1" in card
    assert "xe-serve" in card


# =============================================================================
# 5. hf_quantize.py Fixes: L1954 Fisher/RMS Cold-Expert Ranking & L4659 Hybrid 3D MoE
# =============================================================================


def test_rank_2d_experts_by_importance_adversarial():
    exp_map = {
        0: ["model.layers.1.mlp.experts.0.gate_proj", "model.layers.1.mlp.experts.0.down_proj"],
        1: ["model.layers.1.mlp.experts.1.gate_proj", "model.layers.1.mlp.experts.1.down_proj"],
        2: ["model.layers.1.mlp.experts.2.gate_proj", "model.layers.1.mlp.experts.2.down_proj"],
        3: ["model.layers.1.mlp.experts.3.gate_proj", "model.layers.1.mlp.experts.3.down_proj"],
    }
    # Deliberately invert magnitudes relative to integer IDs: experts 2 & 3 are 10x larger than 0 & 1!
    weights: Dict[str, torch.Tensor] = {}
    for eid, scale in ((0, 0.01), (1, 0.02), (2, 0.50), (3, 1.00)):
        for lin in exp_map[eid]:
            weights[f"{lin}.weight"] = torch.full((32, 32), scale, dtype=torch.float32)

    # 1. Fallback weight RMS norm (no calib): MUST rank [3, 2, 1, 0], NOT [0, 1, 2, 3]!
    ranked_w = _rank_2d_experts_by_importance(exp_map, weights)
    assert ranked_w == [3, 2, 1, 0]

    # 2. Calibration activation RMS overrides weight norm (make expert 1 have huge activation RMS)
    x_ref = {
        exp_map[0][0]: torch.full((8, 32), 0.01),
        exp_map[1][0]: torch.full((8, 32), 500.0),
        exp_map[2][0]: torch.full((8, 32), 0.1),
        exp_map[3][0]: torch.full((8, 32), 0.1),
    }
    ranked_act = _rank_2d_experts_by_importance(exp_map, weights, x_ref_map=x_ref)
    assert ranked_act[0] == 1

    # 3. Calibration Fisher overrides activation RMS (plus adversarial NaN/Inf resilience!)
    row_fisher = {
        exp_map[0][0]: torch.tensor([float("nan"), float("inf"), 100.0, 200.0]),  # finite sum = 300
        exp_map[1][0]: torch.full((4,), 1.0),                                    # sum = 4
        exp_map[2][0]: torch.full((4,), 500.0),                                  # sum = 2000 (hottest!)
        exp_map[3][0]: torch.full((4,), 10.0),                                   # sum = 40
    }
    ranked_f = _rank_2d_experts_by_importance(exp_map, weights, x_ref_map=x_ref, row_fisher_map=row_fisher)
    assert ranked_f == [2, 0, 3, 1]


def test_select_compact_nvfp4_moe_layers_preserves_l0_fp8():
    scores = {0: 10.0, 1: 0.2, 2: 0.1, 3: 5.0, 4: 0.3, 5: 0.4}
    chosen = _select_compact_nvfp4_moe_layers(6, scores, promoted_moe_fp8_layers={0}, k_nvfp4=2)
    assert 0 not in chosen  # L0 Law-5 spine stays FP8!
    assert chosen == {5, 3}  # Last edge layer (5) + highest-error interior layer (3)!

    # Deterministic fallback when moe_3d_scores is empty
    chosen_fb = _select_compact_nvfp4_moe_layers(40, {}, promoted_moe_fp8_layers={0}, k_nvfp4=2)
    assert 0 not in chosen_fb
    assert len(chosen_fb) == 2
    assert 39 in chosen_fb and 1 in chosen_fb


class _Tiny3DMoELayer(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 32, num_experts: int = 4, weight_scale: float = 0.05):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)

        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)  # FP32 router (Law 5)
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(inter, hidden, bias=False)
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * weight_scale)
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * weight_scale)


class _Tiny3DMoEModel(nn.Module):
    def __init__(self, num_layers: int = 6, hidden: int = 64, inter: int = 32, num_experts: int = 4):
        super().__init__()
        self.config = type(
            "_Cfg",
            (),
            {
                "model_type": "qwen4_moe",
                "hidden_size": hidden,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": hidden // 4,
                "vocab_size": 128,
                "num_experts": num_experts,
                "tie_word_embeddings": False,
                "to_dict": lambda self: {
                    "model_type": "qwen4_moe",
                    "hidden_size": hidden,
                    "num_hidden_layers": num_layers,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": hidden // 4,
                    "vocab_size": 128,
                    "num_experts": num_experts,
                    "tie_word_embeddings": False,
                },
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(128, hidden)
        # Make layer 3 have a sharp outlier scale so NVFP4 sensitivity ranking deterministically picks L3 + L5!
        self.model.layers = nn.ModuleList(
            [
                _Tiny3DMoELayer(
                    hidden=hidden,
                    inter=inter,
                    num_experts=num_experts,
                    weight_scale=(5.0 if i == 3 else 0.05),
                )
                for i in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(hidden, 128, bias=False)


def test_compact_preset_hybrid_3d_moe_inmemory_and_streaming(tmp_path: Path):
    """Verify `compact` preset on 3D MoE preserves Law-5 spine (L0 FP8, shared FP8, routers FP32),
    keeps top-2 sensitive/edge layers (L3, L5) in NVFP4, and packs remaining interior layers (L1, L2, L4)
    in Mode-C 0x3600 n16=44 — identically across BOTH in-memory AND streaming paths!
    """
    assert "compact" in QUANTIZE_PRESETS
    torch.manual_seed(42)
    m = _Tiny3DMoEModel(num_layers=6, hidden=64, inter=32, num_experts=4).eval()

    # 1. In-memory path
    out_mem = tmp_path / "compact_mem"
    rep_mem = quantize_hf_model(m, out_mem, preset="compact", calib_mode="online", device="cpu", verbose=False)
    assert rep_mem.manifest["preset"] == "compact"
    assert rep_mem.manifest["compact_nvfp4_moe_layers"] == [3, 5]

    hdr_mem, _, _ = read_frk1_header(out_mem / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr_mem["tensors"]}

    # Law-5 spine 100% intact
    assert by_name["model.layers.0.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.FP8_BLK128)
    assert by_name["model.layers.0.mlp.experts.down_proj"]["mode"] == int(FrankMode.FP8_BLK128)
    for li in range(6):
        assert by_name[f"model.layers.{li}.mlp.gate.weight"]["extra_meta"]["role"] == "fp32_router"
        assert by_name[f"model.layers.{li}.mlp.shared_expert.down_proj.weight"]["mode"] == int(FrankMode.FP8_BLK128)
        assert by_name[f"model.layers.{li}.self_attn.q_proj.weight"]["mode"] == int(FrankMode.FP8_BLK128)

    # Layer-wise hybrid 3D MoE: L3 & L5 -> NVFP4, L1/L2/L4 -> Mode-C 0x3600!
    for li in (3, 5):
        assert by_name[f"model.layers.{li}.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_N_NVFP4)
        assert by_name[f"model.layers.{li}.mlp.experts.down_proj"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    for li in (1, 2, 4):
        assert by_name[f"model.layers.{li}.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_C_SLAB)
        assert by_name[f"model.layers.{li}.mlp.experts.down_proj"]["mode"] == int(FrankMode.MODE_C_SLAB)
        assert by_name[f"model.layers.{li}.mlp.experts.gate_up_proj"]["extra_meta"]["role"] == "moe_packed_3d_mode_c"

    # Full frank inspect verification (SHA-256 + all 6 laws + R141)
    insp = inspect_frank_dir(out_mem)
    assert insp["sha256_verified"] is True and insp["all_6_laws_verified"] is True

    # 2. Streaming safetensors path parity!
    from safetensors.torch import save_file

    src_dir = tmp_path / "src_3d_moe"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(m.config.to_dict()), encoding="utf-8")
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, str(src_dir / "model.safetensors"))

    out_stream = tmp_path / "compact_stream"
    rep_stream = quantize_hf_model(
        src_dir,
        out_stream,
        preset="compact",
        calib_mode="online",
        streaming=True,
        device="cpu",
        verbose=False,
    )
    assert rep_stream.manifest["compact_nvfp4_moe_layers"] == [3, 5]
    hdr_s, _, _ = read_frk1_header(out_stream / "model.frk1", verify_sha256=True)
    by_name_s = {t["name"]: t for t in hdr_s["tensors"]}
    assert by_name_s["model.layers.0.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.FP8_BLK128)
    for li in (3, 5):
        assert by_name_s[f"model.layers.{li}.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    for li in (1, 2, 4):
        assert by_name_s[f"model.layers.{li}.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_C_SLAB)


def test_2d_cold_expert_ranking_end_to_end(tmp_path: Path):
    """End-to-end check that 2D MoE cold experts are selected by weight/calib importance, NOT integer ID."""

    class _Tiny2DMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type(
                "_Cfg",
                (),
                {
                    "model_type": "mixtral",
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "num_experts": 4,
                    "tie_word_embeddings": False,
                    "to_dict": lambda self: {
                        "model_type": "mixtral",
                        "hidden_size": 64,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 16,
                        "vocab_size": 128,
                        "num_experts": 4,
                        "tie_word_embeddings": False,
                    },
                },
            )()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(128, 64)
            self.model.layers = nn.ModuleList()
            for li in range(2):
                layer = nn.Module()
                layer.mlp = nn.Module()
                layer.mlp.gate = nn.Linear(64, 4, bias=False)
                layer.mlp.experts = nn.ModuleList()
                for eid in range(4):
                    exp = nn.Module()
                    # Make experts 2 & 3 100x stronger than experts 0 & 1!
                    scale = 1.0 if eid >= 2 else 0.01
                    exp.w1 = nn.Linear(64, 32, bias=False)
                    exp.w2 = nn.Linear(32, 64, bias=False)
                    with torch.no_grad():
                        exp.w1.weight.mul_(scale)
                        exp.w2.weight.mul_(scale)
                    layer.mlp.experts.append(exp)
                self.model.layers.append(layer)
            self.lm_head = nn.Linear(64, 128, bias=False)

    torch.manual_seed(7)
    m = _Tiny2DMoE().eval()
    out_dir = tmp_path / "moe2d_compact"
    quantize_hf_model(
        m,
        out_dir,
        preset="compact",
        hot_expert_fraction=0.5,
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    hdr, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}
    # Layer 1: low-importance experts 0 & 1 MUST be cold (Mode-C), high-importance experts 2 & 3 MUST stay hot (NVFP4)!
    assert by_name["model.layers.1.mlp.experts.0.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
    assert by_name["model.layers.1.mlp.experts.1.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
    assert by_name["model.layers.1.mlp.experts.2.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_name["model.layers.1.mlp.experts.3.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    # Layer 0 w1 (gate_proj) MUST still be spine-protected even for cold experts 0 & 1!
    assert by_name["model.layers.0.mlp.experts.0.w1.weight"]["mode"] != int(FrankMode.MODE_C_SLAB)


def test_dense_compact_emits_mode_c_slab_inmemory_streaming_and_multitier(tmp_path: Path):
    """Regression test for #353 #1: dense `preset='compact'` must emit MODE_C_SLAB (n16=48) on
    interior MLP layers, keep attention & edge layers protected, fit BF16 SVD compensators in
    full-calib streaming, and pass all 6 laws across in-memory, streaming, and multi-tier paths!
    """
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from frank.hf_quantize import quantize_hf_model_multi_tier

    torch.manual_seed(19)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    m = Qwen2ForCausalLM(cfg).eval()

    def _assert_dense_compact_frk1(out_dir: Path, expect_svd: bool = False) -> None:
        hdr, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
        by_name = {t["name"]: t for t in hdr["tensors"]}
        # Attention stays FP8 across all layers
        for li in range(6):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                assert by_name[f"model.layers.{li}.self_attn.{proj}.weight"]["mode"] == int(FrankMode.FP8_BLK128)
        # Edge layers (L0, L5) stay protected (FP8 or MXFP6, NEVER Mode-C!)
        for li in (0, 5):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                assert by_name[f"model.layers.{li}.mlp.{proj}.weight"]["mode"] in (
                    int(FrankMode.FP8_BLK128),
                    int(FrankMode.MODE_M_MXFP6_H32),
                )
        # Interior MLP layers (L1..L4) MUST be MODE_C_SLAB with n16=48!
        for li in (1, 2, 3, 4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tmeta = by_name[f"model.layers.{li}.mlp.{proj}.weight"]
                assert tmeta["mode"] == int(FrankMode.MODE_C_SLAB), f"L{li}.{proj} expected MODE_C_SLAB, got {tmeta['mode']}"
                assert tmeta["extra_meta"]["role"] == "dense_mlp_mode_c"
                assert int(tmeta["extra_meta"]["n16"]) == 48
        if expect_svd:
            comp_keys = [k for k in by_name if k.endswith(".frank_comp")]
            assert len(comp_keys) >= 4, f"Expected BF16 SVD compensators on dense compact MLPs, got {comp_keys}"
        insp = inspect_frank_dir(out_dir)
        assert insp["sha256_verified"] is True and insp["all_6_laws_verified"] is True

    # 1. In-memory path
    out_mem = tmp_path / "dense_compact_mem"
    quantize_hf_model(
        m,
        out_mem,
        preset="compact",
        mode="nvfp4",
        attn_precision="fp8",
        allow_cold_mode_c=True,
        cold_mode_c_n16=48,
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    _assert_dense_compact_frk1(out_mem, expect_svd=False)

    # Save safetensors checkpoint for streaming & multi-tier paths
    src_dir = tmp_path / "src_dense_6l"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
        str(src_dir / "model.safetensors"),
    )

    # 2. Streaming path (online)
    out_stream = tmp_path / "dense_compact_stream"
    quantize_hf_model(
        src_dir,
        out_stream,
        preset="compact",
        calib_mode="online",
        streaming=True,
        device="cpu",
        verbose=False,
    )
    _assert_dense_compact_frk1(out_stream, expect_svd=False)

    # 3. Streaming path (full calib + BF16 SVD compensators fitted against dequantize_mode_c)
    out_stream_svd = tmp_path / "dense_compact_stream_svd"
    quantize_hf_model(
        src_dir,
        out_stream_svd,
        preset="compact",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=32,
        compensator_rank=8,
        polish_steps=0,
        streaming=True,
        device="cpu",
        verbose=False,
    )
    _assert_dense_compact_frk1(out_stream_svd, expect_svd=True)

    # 4. Multi-tier single-pass path (nl + compact simultaneously)
    prof = load_model_profile(src_dir)
    rec_nl = plan_vram_tier(prof, 24.0, shippable_only=True)
    rec_cmp = plan_vram_tier(prof, 24.0, shippable_only=False)
    # Build explicit compact recipe for multi-tier check (small 6L model fits 24GB under nl)
    from dataclasses import replace

    rec_cmp_explicit = replace(
        rec_cmp,
        regime_name="compact",
        artifact_name="compact",
        preset="compact",
        allow_cold_mode_c=True,
        cold_mode_c_n16=48,
        compensator_rank=0,
    )
    mt_reps = quantize_hf_model_multi_tier(
        src_dir,
        [
            {"tier_label": "nl", "out_dir": tmp_path / "mt_nl", "recipe": rec_nl},
            {"tier_label": "compact", "out_dir": tmp_path / "mt_compact", "recipe": rec_cmp_explicit},
        ],
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    assert set(mt_reps.keys()) == {"nl", "compact"}
    _assert_dense_compact_frk1(tmp_path / "mt_compact", expect_svd=False)
    hdr_nl, _, _ = read_frk1_header(tmp_path / "mt_nl" / "model.frk1", verify_sha256=True)
    by_nl = {t["name"]: t for t in hdr_nl["tensors"]}
    assert by_nl["model.layers.2.mlp.gate_proj.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)


def test_multi_tier_3d_moe_metadata_and_2d_moe_cold_ranking(tmp_path: Path):
    """Regression test for #353 #2: `quantize_hf_model_multi_tier` records `compact_nvfp4_moe_layers`
    in 3D MoE metadata AND ranks/quantizes 2D MoE cold experts by importance!
    """
    from dataclasses import replace
    from safetensors.torch import save_file
    from frank.hf_quantize import quantize_hf_model_multi_tier

    # Part A: 3D MoE multi-tier
    torch.manual_seed(42)
    m3d = _Tiny3DMoEModel(num_layers=6, hidden=64, inter=32, num_experts=4).eval()
    src_3d = tmp_path / "src_mt_3d"
    src_3d.mkdir()
    (src_3d / "config.json").write_text(json.dumps(m3d.config.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m3d.state_dict().items()},
        str(src_3d / "model.safetensors"),
    )
    p3d = load_model_profile(src_3d)
    r_nl = plan_vram_tier(p3d, 24.0, shippable_only=True)
    r_cmp = replace(r_nl, regime_name="compact", artifact_name="compact", preset="compact", allow_cold_mode_c=True, cold_mode_c_n16=44)
    reps_3d = quantize_hf_model_multi_tier(
        src_3d,
        [
            {"tier_label": "nl", "out_dir": tmp_path / "mt3d_nl", "recipe": r_nl},
            {"tier_label": "compact", "out_dir": tmp_path / "mt3d_cmp", "recipe": r_cmp},
        ],
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    assert reps_3d["compact"].manifest["compact_nvfp4_moe_layers"] == [3, 5]
    hdr_c, _, _ = read_frk1_header(tmp_path / "mt3d_cmp" / "model.frk1", verify_sha256=True)
    assert hdr_c["metadata"]["compact_nvfp4_moe_layers"] == [3, 5]
    by_c = {t["name"]: t for t in hdr_c["tensors"]}
    assert by_c["model.layers.0.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.FP8_BLK128)
    assert by_c["model.layers.3.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_c["model.layers.5.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_c["model.layers.1.mlp.experts.gate_up_proj"]["mode"] == int(FrankMode.MODE_C_SLAB)

    # Part B: 2D MoE multi-tier (experts 2 & 3 have 100x stronger weights than experts 0 & 1)
    src_2d = tmp_path / "src_mt_2d"
    src_2d.mkdir()
    cfg_2d = {
        "model_type": "mixtral",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "num_experts": 4,
        "tie_word_embeddings": False,
    }
    (src_2d / "config.json").write_text(json.dumps(cfg_2d), encoding="utf-8")
    torch.manual_seed(11)
    sd_2d: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
    }
    for li in range(2):
        sd_2d[f"model.layers.{li}.mlp.gate.weight"] = torch.randn(4, 64, dtype=torch.bfloat16)
        for eid in range(4):
            sc = 1.0 if eid >= 2 else 0.01
            sd_2d[f"model.layers.{li}.mlp.experts.{eid}.w1.weight"] = (torch.randn(32, 64) * sc).to(torch.bfloat16)
            sd_2d[f"model.layers.{li}.mlp.experts.{eid}.w2.weight"] = (torch.randn(64, 32) * sc).to(torch.bfloat16)
    save_file(sd_2d, str(src_2d / "model.safetensors"))

    p2d = load_model_profile(src_2d)
    r2_nl = plan_vram_tier(p2d, 24.0, shippable_only=True)
    r2_cmp = replace(r2_nl, regime_name="compact", artifact_name="compact", preset="compact", allow_cold_mode_c=True, cold_mode_c_n16=44)
    quantize_hf_model_multi_tier(
        src_2d,
        [
            {"tier_label": "nl", "out_dir": tmp_path / "mt2d_nl", "recipe": r2_nl},
            {"tier_label": "compact", "out_dir": tmp_path / "mt2d_cmp", "recipe": r2_cmp},
        ],
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    hdr_2c, _, _ = read_frk1_header(tmp_path / "mt2d_cmp" / "model.frk1", verify_sha256=True)
    by_2c = {t["name"]: t for t in hdr_2c["tensors"]}
    assert by_2c["model.layers.1.mlp.experts.0.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
    assert by_2c["model.layers.1.mlp.experts.1.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
    assert by_2c["model.layers.1.mlp.experts.2.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_2c["model.layers.1.mlp.experts.3.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)


def test_streaming_2d_expert_ranking_uses_cached_calib_over_weight_rms(tmp_path: Path):
    """Regression test for #353 #3: streaming 2D cold-expert ranking must honor cached `x_ref` /
    `row_fisher` over fallback weight RMS!
    """
    from safetensors.torch import save_file
    from frank.hf_quantize import SafetensorsShardReader, _compute_calib_cache_dir

    src_2d = tmp_path / "src_stream_2d"
    src_2d.mkdir()
    cfg_2d = {
        "model_type": "mixtral",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "num_experts": 4,
        "tie_word_embeddings": False,
    }
    (src_2d / "config.json").write_text(json.dumps(cfg_2d), encoding="utf-8")
    torch.manual_seed(23)
    sd_2d: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
    }
    for li in range(2):
        sd_2d[f"model.layers.{li}.mlp.gate.weight"] = torch.randn(4, 64, dtype=torch.bfloat16)
        for eid in range(4):
            # Weights make experts 2 & 3 100x stronger, so weight-RMS fallback would put 0 & 1 cold
            sc = 1.0 if eid >= 2 else 0.01
            sd_2d[f"model.layers.{li}.mlp.experts.{eid}.w1.weight"] = (torch.randn(32, 64) * sc).to(torch.bfloat16)
            sd_2d[f"model.layers.{li}.mlp.experts.{eid}.w2.weight"] = (torch.randn(64, 32) * sc).to(torch.bfloat16)
    save_file(sd_2d, str(src_2d / "model.safetensors"))

    # Pre-populate calib_cache where Fisher / activation RMS makes experts 0 & 1 HOT instead of 2 & 3!
    cache_root = tmp_path / "calib_cache"
    reader = SafetensorsShardReader(src_2d)
    cdir = _compute_calib_cache_dir(
        cache_root, reader, calib_mode="full", calib_data=None, calib_max_samples=4, calib_seq_len=32
    )
    cdir.mkdir(parents=True, exist_ok=True)
    x_ref_by_layer = {
        1: {
            "model.layers.1.mlp.experts.0.w1": torch.full((8, 64), 5000.0),
            "model.layers.1.mlp.experts.1.w1": torch.full((8, 64), 4000.0),
            "model.layers.1.mlp.experts.2.w1": torch.full((8, 64), 0.001),
            "model.layers.1.mlp.experts.3.w1": torch.full((8, 64), 0.001),
        }
    }
    row_fisher_by_layer = {
        1: {
            "model.layers.1.mlp.experts.0.w2": torch.full((64,), 1000.0),
            "model.layers.1.mlp.experts.1.w2": torch.full((64,), 900.0),
            "model.layers.1.mlp.experts.2.w2": torch.full((64,), 0.1),
            "model.layers.1.mlp.experts.3.w2": torch.full((64,), 0.1),
        }
    }
    torch.save(
        {"x_ref_by_layer": x_ref_by_layer, "row_fisher_by_layer": row_fisher_by_layer, "h_bf16": None},
        str(cdir / "calib_activations.pt"),
    )

    out_dir = tmp_path / "stream_2d_calib"
    quantize_hf_model(
        src_2d,
        out_dir,
        preset="compact",
        hot_expert_fraction=0.5,
        calib_mode="full",
        calib_cache=cache_root,
        calib_max_samples=4,
        calib_seq_len=32,
        polish_steps=0,
        streaming=True,
        device="cpu",
        verbose=False,
    )
    hdr, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}
    # Calibration Fisher/x_ref MUST override weight RMS: 0 & 1 stay HOT (NVFP4), 2 & 3 go COLD (MODE_C_SLAB)!
    assert by_name["model.layers.1.mlp.experts.0.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_name["model.layers.1.mlp.experts.1.w2.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
    assert by_name["model.layers.1.mlp.experts.2.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
    assert by_name["model.layers.1.mlp.experts.3.w2.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)


def test_builtin_inkling2_mini_and_mistral5_nano_profiles(tmp_path: Path):
    """Verify M2 profiles and HF/params config parsers for Inkling-2-Mini and Mistral 5 Nano."""
    assert "inkling-2-mini" in BUILTIN_MODEL_PROFILES
    assert "mistral-5-nano" in BUILTIN_MODEL_PROFILES

    ink_prof = BUILTIN_MODEL_PROFILES["inkling-2-mini"]
    assert ink_prof.model_type == "inkling2_loop"
    assert ink_prof.is_moe is True
    assert ink_prof.num_layers == 24
    assert ink_prof.num_experts == 128
    assert ink_prof.compact_nvfp4_layers == 3

    m5_prof = BUILTIN_MODEL_PROFILES["mistral-5-nano"]
    assert m5_prof.model_type == "nemochonk"
    assert m5_prof.is_moe is True
    assert m5_prof.num_gdn_layers == 32

    # Parse Inkling-2-Mini style config
    ink_cfg = {
        "model_type": "inkling2_loop",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 1152,
        "vocab_size": 201024,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
    }
    parsed_ink = profile_from_hf_config(ink_cfg, name="Inkling-2-Mini")
    assert parsed_ink.model_type == "inkling2_loop"
    assert parsed_ink.num_layers == 24
    assert parsed_ink.compact_nvfp4_layers == 3
    assert parsed_ink.num_experts == 128

    # Parse Mistral 5 Nano params.json directory without config.json
    m5_dir = tmp_path / "m5_nano"
    m5_dir.mkdir()
    params = {
        "dim": 4096,
        "n_layers": 16,
        "head_dim": 128,
        "hidden_dim": 14336,
        "n_heads": 32,
        "n_kv_heads": 8,
        "vocab_size": 131072,
        "hybrid_layer_pattern": "M-*-EM-*-EM-*-EM",
        "gdp": {"n_qk_heads": 16, "n_v_heads": 32, "qk_head_dim": 128, "v_head_dim": 128, "conv_kernel": 4, "num_householder": 2},
        "dsa": {"topk": 2048, "n_heads": 32, "head_dim": 128, "sharing": ["full"] * 16},
        "residual": {"wide_residual": {"num_residuals": 3}},
        "moe": {"num_experts": 128, "num_experts_per_tok": 4, "num_shared_experts": 1, "expert_latent_dim": 256, "expert_hidden_dim": 2048},
    }
    (m5_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    loaded_m5 = load_model_profile(m5_dir)
    assert loaded_m5.model_type == "nemochonk"
    assert loaded_m5.is_moe is True
    assert loaded_m5.num_gdn_layers == 4
    assert loaded_m5.num_experts == 128


def test_inkling2_compact_savings_override_and_mistral5_serve_matrix():
    """Verify <15 GiB compact_min_savings_gib keeps compact/ on Inkling-2-Mini while Small-7B stays single-tier,
    Inkling-2-Mini fits 32..8 GB ALL-GPU IN VRAM via pure-VRAM Q2/Q2-XS,
    and Mistral 5 Nano fits 32 GB ALL-GPU IN VRAM (no --moe-cpu-cold) while <= 24 GB emits
    --expert-vram-slots / --moe-cpu-cold auto / --moe-host-gb (never --moe-cache-slots).
    """
    ink_prof = BUILTIN_MODEL_PROFILES["inkling-2-mini"]
    ladder_ink = build_vram_ladder(ink_prof)
    arts_ink = deduplicate_ladder_artifacts(ladder_ink)
    names_ink = {r.artifact_name for r in arts_ink}
    # Compact must NOT be deduplicated away on <15 GiB Inkling-2-Mini, and 8 GB uses q2-xs IN VRAM
    assert "nl" in names_ink
    assert "compact" in names_ink
    assert "q2" in names_ink
    assert "q2-xs" in names_ink
    bpw_ink = [r.effective_gpu_bpw for r in arts_ink]
    assert bpw_ink == sorted(bpw_ink, reverse=True) and len(set(bpw_ink)) == 4
    for row_ink in ladder_ink:
        if row_ink.vram_gb in (32.0, 24.0, 16.0, 12.0, 8.0):
            assert row_ink.cold_moe_cpu_offload_frac == 0.0
            assert row_ink.cpu_offload_layers == 0
            assert row_ink.offload_embed_tokens is False
            assert "--moe-cache-slots" not in row_ink.xe_serve_cmd

    small_prof = ModelArchitectureProfile(
        name="Small-7B",
        model_type="llama",
        num_layers=32,
        num_full_attn_layers=32,
        num_gdn_layers=0,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=32000,
        max_context=32768,
        attn_params=32 * 4 * 4096 * 4096,
        interior_mlp_params=30 * 3 * 4096 * 11008,
        spine_fp8_params=2 * 3 * 4096 * 11008,
        lm_head_params=32000 * 4096,
        embed_tokens_params=32000 * 4096,
    )
    ladder_small = build_vram_ladder(small_prof, shippable_only=False)
    arts_small = deduplicate_ladder_artifacts(ladder_small)
    assert [r.artifact_name for r in arts_small] == ["nl"]

    m5_prof = load_model_profile("mistral-5-nano")
    # Default serve matrix for >=40B MoE automatically starts at 64GB+ -> 48GB -> 32GB -> 24/16/12GB!
    matrix_default = build_serve_matrix(m5_prof, shippable_only=False)
    by_m5_def = {r.tier_label: r for r in matrix_default}
    assert [r.tier_label for r in matrix_default] == ["64GB", "48GB", "32GB", "24GB", "16GB", "12GB"]
    assert by_m5_def["64GB"].feasible is True
    assert by_m5_def["64GB"].artifact_name == "nl"
    assert by_m5_def["64GB"].offload_embed_tokens is False
    assert by_m5_def["64GB"].cold_moe_cpu_offload_frac == 0.0

    assert by_m5_def["48GB"].feasible is True
    assert by_m5_def["48GB"].artifact_name == "compact"
    assert by_m5_def["48GB"].cold_mode_c_n16 == 40
    assert by_m5_def["48GB"].offload_embed_tokens is False
    assert by_m5_def["48GB"].cold_moe_cpu_offload_frac == 0.0
    assert (by_m5_def["48GB"].weights_gpu_gib + by_m5_def["48GB"].vision_gpu_gib) <= 40.5

    assert by_m5_def["32GB"].feasible is True
    assert by_m5_def["32GB"].artifact_name == "q2"
    assert by_m5_def["32GB"].offload_embed_tokens is False
    assert by_m5_def["32GB"].cold_moe_cpu_offload_frac == 0.0
    assert by_m5_def["24GB"].feasible is True
    assert by_m5_def["24GB"].artifact_name == "q2-xs"
    assert by_m5_def["24GB"].cold_moe_cpu_offload_frac == 0.0

    matrix = build_serve_matrix(m5_prof, brackets_gb=(8.0, 12.0, 16.0, 24.0, 32.0))
    assert len(matrix) == 5
    by_m5 = {r.tier_label: r for r in matrix}
    # 32 GB (B70) fits ALL-GPU IN VRAM at q2, and 24 GB fits ALL-GPU IN VRAM at q2-xs (zero MoE CPU offload!)
    assert by_m5["32GB"].feasible is True
    assert by_m5["32GB"].artifact_name == "q2"
    assert by_m5["32GB"].cold_moe_cpu_offload_frac == 0.0
    assert by_m5["32GB"].offload_embed_tokens is False
    assert "--moe-cpu-cold" not in by_m5["32GB"].xe_serve_cmd
    assert "--moe-cache-slots" not in by_m5["32GB"].xe_serve_cmd
    assert by_m5["24GB"].feasible is True
    assert by_m5["24GB"].artifact_name == "q2-xs"
    assert by_m5["24GB"].cold_moe_cpu_offload_frac == 0.0
    assert "--moe-cpu-cold" not in by_m5["24GB"].xe_serve_cmd
    # Invariant bpw across all feasible Mistral 5 Nano brackets using q2-xs
    m5_q2xs_bpws = {r.effective_gpu_bpw for r in matrix if r.feasible and r.artifact_name == "q2-xs"}
    assert len(m5_q2xs_bpws) == 1

    offloaded_checked = 0
    for row in matrix:
        cmd = row.xe_serve_cmd
        assert "--moe-cache-slots" not in cmd
        if row.feasible and row.cold_moe_cpu_offload_frac > 0:
            assert row.vram_gb < 24.0
            assert "--expert-vram-slots" in cmd
            assert "--moe-cpu-cold auto" in cmd
            assert "--moe-host-gb" in cmd
            host_gb_val = int(cmd.split("--moe-host-gb ")[1].split()[0])
            assert 4 <= host_gb_val < 62
            offloaded_checked += 1
    assert offloaded_checked >= 2


def test_offline_flagship_aliases_and_zero_drift_against_receipts(monkeypatch):
    """Verify all flagship slugs/aliases load offline without HF Hub calls and match
    `results/*_frank_receipt.json` (`effective_bpw`, artifact tiers, and weight GiB) with zero drift.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    alias_pairs = [
        ("muse-glimmer-1.5-30b", "muse_glimmer"),
        ("MUSE-GLIMMER-1.5-30B", "muse_glimmer"),
        ("glimmer-1.5-30b", "muse_glimmer"),
        ("meta-models/muse-glimmer-1.5-30b", "muse_glimmer"),
        ("thinkingmachines/inkling-2-mini", "inkling2_loop"),
        ("qwen/qwen4-35b-a3b", "qwen4_moe"),
        ("mistralai/nemochonk-nano-95b-a7b-preview", "nemochonk"),
    ]
    for slug, expected_type in alias_pairs:
        prof = load_model_profile(slug)
        assert prof.model_type == expected_type

    res_dir = Path(__file__).resolve().parent.parent / "results"
    receipt_map = {
        "inkling-2-mini": res_dir / "inkling2_mini_frank_receipt.json",
        "muse-glimmer-1.5-30b": res_dir / "muse_glimmer_30b_frank_receipt.json",
        "qwen4-35b-a3b": res_dir / "qwen4_35b_a3b_frank_receipt.json",
        "mistral-5-nano": res_dir / "mistral_5_nano_frank_receipt.json",
    }
    for slug, rpath in receipt_map.items():
        receipt = json.loads(rpath.read_text(encoding="utf-8"))
        by_receipt_tier = {t["tier"]: t for t in receipt["tiers"]}
        vram_override = (32.0, 24.0, 16.0, 14.0, 12.0, 8.0) if slug == "qwen4-35b-a3b" else None
        ladder = build_vram_ladder(slug, vram_tiers_gb=vram_override)
        arts = deduplicate_ladder_artifacts(ladder)
        assert [a.artifact_name for a in arts] == [t["tier"] for t in receipt["tiers"]]
        for row in ladder:
            if row.feasible:
                expected_bpw = float(by_receipt_tier[row.artifact_name]["byte_accounting"]["effective_bpw"])
                assert row.effective_gpu_bpw == pytest.approx(expected_bpw, abs=1e-4)
                assert "--max-seq" in row.xe_serve_cmd
                assert "--ctx-len" not in row.xe_serve_cmd
                assert "--kv-cache-dtype" not in row.xe_serve_cmd
        # All-GPU weight + host PLE parity against exact receipt `total_counted_bytes`
        prof = load_model_profile(slug)
        for tname, t_entry in by_receipt_tier.items():
            rec_total_gib = float(t_entry["byte_accounting"]["total_counted_bytes"]) / GIB
            reg = next(r for r in _WEIGHT_REGIMES if r.artifact_name == tname)
            rank = (32 if reg.name == "q2-xs" else 64) if (not prof.is_moe and prof.compensable_linear_count > 0) else 0
            from frank.vram_ladder import _compute_gpu_weight_bytes

            lm_b, comp_b, vis_b, ple_b, ple_h = _compute_gpu_weight_bytes(
                prof,
                reg,
                offload_engram_ple=(prof.engram_ple_params > 0),
                offload_vision=False,
                offload_embed_tokens=False,
                compensator_rank=rank,
            )
            assert (lm_b + comp_b + vis_b + ple_b + ple_h) / GIB == pytest.approx(rec_total_gib, abs=0.01)

    # Mistral 5 Nano default ladder (vram_tiers_gb=None) includes 64GB -> nl, 48GB -> compact, 32GB -> q2, 24GB -> q2-xs
    # and emits ./Mistral-5-Nano-Frank/... in CLI recipes.
    m5_ladder = build_vram_ladder("mistral-5-nano", vram_tiers_gb=None)
    assert [r.tier_label for r in m5_ladder] == ["64GB", "48GB", "32GB", "24GB", "16GB", "12GB"]
    m5_by = {r.tier_label: r for r in m5_ladder}
    assert m5_by["64GB"].artifact_name == "nl"
    assert "./Mistral-5-Nano-Frank/nl" in m5_by["64GB"].xe_serve_cmd
    assert m5_by["48GB"].artifact_name == "compact"
    assert "./Mistral-5-Nano-Frank/compact" in m5_by["48GB"].xe_serve_cmd
    assert (m5_by["48GB"].weights_gpu_gib + m5_by["48GB"].vision_gpu_gib) == pytest.approx(35.281, abs=0.05)
    assert m5_by["32GB"].artifact_name == "q2"
    assert "./Mistral-5-Nano-Frank/q2" in m5_by["32GB"].xe_serve_cmd
    assert (m5_by["32GB"].weights_gpu_gib + m5_by["32GB"].vision_gpu_gib) == pytest.approx(24.06, abs=0.1)
    assert m5_by["24GB"].artifact_name == "q2-xs"
    assert "./Mistral-5-Nano-Frank/q2-xs" in m5_by["24GB"].xe_serve_cmd
    assert (m5_by["24GB"].weights_gpu_gib + m5_by["24GB"].vision_gpu_gib) == pytest.approx(20.587, abs=0.1)


