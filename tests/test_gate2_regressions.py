"""Gate 2 adversarial regression tests for Six-Law spine, FRK1 manifest, and T << K shrinkage."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import struct

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig

from frank.calibrate import schur_replay_mxfp_quantize
from frank.cli import verify_frank_dir
from frank.container import PREAMBLE_FMT, PREAMBLE_SIZE, save_frk1
from frank.hf_quantize import quantize_hf_model_multi_tier
from frank.laws import FrankMode
from frank.mode_m import quantize_mxfp4, quantize_mxfp6
from frank.mode_n import quantize_nvfp4
from frank.vram_ladder import plan_vram_tier, profile_from_hf_config


def _repack_frk1_header(frk1_path: Path, mutate_header_fn) -> None:
    raw = frk1_path.read_bytes()
    magic, header_len, _, _, _ = struct.unpack(PREAMBLE_FMT, raw[:PREAMBLE_SIZE])
    hdr = json.loads(raw[PREAMBLE_SIZE : PREAMBLE_SIZE + header_len].decode("utf-8"))
    payload_align = int(hdr.get("payload_alignment", 128))
    old_payload_start = ((PREAMBLE_SIZE + header_len + payload_align - 1) // payload_align) * payload_align
    payload = raw[old_payload_start:]
    mutate_header_fn(hdr)
    new_hdr_bytes = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    new_payload_start = ((PREAMBLE_SIZE + len(new_hdr_bytes) + payload_align - 1) // payload_align) * payload_align
    new_pad = new_payload_start - (PREAMBLE_SIZE + len(new_hdr_bytes))
    new_total = new_payload_start + len(payload)
    new_pre = struct.pack(
        PREAMBLE_FMT,
        magic,
        len(new_hdr_bytes),
        hashlib.sha256(new_hdr_bytes).digest(),
        hashlib.sha256(payload).digest(),
        new_total,
    )
    frk1_path.write_bytes(new_pre + new_hdr_bytes + (b"\x00" * new_pad) + payload)


def test_multitier_preserves_law5_fp32_spine_and_passes_verify(tmp_path: Path) -> None:
    """Bug 1 regression: quantize_hf_model_multi_tier must keep Law-5 fp32_spine tensors in float32."""
    cfg_dict = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=7,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    ).to_dict()
    src_dir = tmp_path / "src_boundary"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    torch.manual_seed(123)
    st = {
        "model.embed_tokens.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "model.layers.6.middle_cycle_cross_pass_0.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "attn_res.queries": torch.randn(64, 64, dtype=torch.float32) * 0.05,
        "indexer.k_cache_scale": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "attention_connection_logits": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "routed_expert_norm": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "A_log": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
        "dt_bias": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
    }
    for i in range(7):
        st[f"model.layers.{i}.input_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        st[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            st[f"model.layers.{i}.self_attn.{p}.weight"] = torch.randn(64, 64, dtype=torch.bfloat16) * 0.05
        st[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
        st[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
        st[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
    save_file(st, str(src_dir / "model.safetensors"))

    prof = profile_from_hf_config(cfg_dict, name="boundary_test")
    base_rec = plan_vram_tier(prof, vram_gb=12.0, shippable_only=False)
    rec_q2 = replace(
        base_rec,
        artifact_name="q2",
        preset="q2",
        base_mode="MODE_N_NVFP4",
        attn_precision="fp8",
        allow_cold_mode_c=True,
        cold_mode_c_n16=32,
        lm_head_policy="no_mode_c_tail",
    )
    out_q2 = tmp_path / "mt_q2"
    quantize_hf_model_multi_tier(
        src_dir,
        [{"tier_label": "mt_q2", "out_dir": out_q2, "recipe": rec_q2}],
        calib_mode="online",
        device="cpu",
        dtype=torch.bfloat16,
        verbose=False,
    )
    rep = verify_frank_dir(out_q2)
    assert rep["all_6_laws_verified"] is True


@pytest.mark.parametrize("bad_group_size", [7, 64])
def test_verify_rejects_poisoned_group_size_in_frk1_manifest(tmp_path: Path, bad_group_size: int) -> None:
    """Bug 2 regression: verify_frank_dir must reject invalid group_size for MODE_N_NVFP4."""
    w = torch.randn(32, 64) * 0.05
    q = quantize_nvfp4(w)
    meta = {
        "preset": "near-lossless",
        "mode": "MODE_N_NVFP4",
        "calib_mode": "online",
        "model_type": "llama",
        "laws": {
            "domain_precision": {"gdn_state_dtype": "bf16", "gdn_state_error_feedback": True, "router_dtype": "fp32", "k_proj_bias_dtype": "fp32"},
            "verify_path": {"m1_act_quant": "bf16", "m_verify_act_quant": "bf16", "m_verify_max": 16, "is_native_qat_checkpoint": False},
            "r141_prefill": {"k_dim": 64, "rotated_a8_prefill": False, "act_quant_group_size": 128, "in_scales_dtype": "fp16"},
        },
    }
    save_frk1(tmp_path / "model.frk1", {"model.layers.0.self_attn.q_proj.weight": q}, metadata=meta)

    def _poison_gs(hdr: dict) -> None:
        hdr["tensors"][0]["group_size"] = bad_group_size

    _repack_frk1_header(tmp_path / "model.frk1", _poison_gs)
    with pytest.raises(Exception):
        verify_frank_dir(tmp_path)


@pytest.mark.parametrize("bits", [4, 6])
def test_schur_replay_mxfp_t_lt_k_unseen_mse_bounded_by_rtn(bits: int) -> None:
    """Bug 3 regression: rank-deficient T=512 << K=2048 Schur-Replay MXFP must not regress unseen-token MSE vs H32 RTN."""
    torch.manual_seed(2027)
    k_dim = 2048
    t_cal = 512
    u_sub = torch.randn(k_dim, 64) * (1.0 / math.sqrt(64))
    x_cal = torch.randn(t_cal, 64) @ u_sub.T + 0.05 * torch.randn(t_cal, k_dim)
    x_unseen = torch.randn(512, k_dim) * 0.5
    w = torch.randn(128, k_dim) * 0.05

    res = schur_replay_mxfp_quantize(w, x_cal, bits=bits, rot_seed=1337)
    w_rtn = (quantize_mxfp4(w, rot_seed=1337) if bits == 4 else quantize_mxfp6(w, rot_seed=1337)).dequantize()
    w_opt = res.qtensor.dequantize()

    mse_rtn = float(((x_unseen @ w.T) - (x_unseen @ w_rtn.T)).pow(2).mean().item())
    mse_opt = float(((x_unseen @ w.T) - (x_unseen @ w_opt.T)).pow(2).mean().item())
    assert mse_opt <= mse_rtn, f"MXFP{bits} T={t_cal}<<K={k_dim} unseen MSE regressed: opt={mse_opt:.6e} > rtn={mse_rtn:.6e}"
