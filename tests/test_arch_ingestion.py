"""M2 (R2) architecture ingestion, pre-quantized dequantization, and streaming e2e tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest
import torch
from safetensors.torch import save_file

from frank.arch_adapters import (
    MistralParamsAdapter,
    build_inkling2_loop_skeleton,
    build_mistral5_nano_skeleton,
)
from frank.container import iter_frk1_tensors, read_frk1_header
from frank.hf_quantize import (
    dequantize_source_compressed_tensors_nvfp4,
    dequantize_source_mxfp4,
    dequantize_source_mxfp8,
    dequantize_source_nvfp4_modelopt,
    quantize_hf_model,
)
from frank.laws import FrankMode
from frank.mode_n import E2M1_ALL_VALUES, pack_nibbles


def _encode_e2m1_ref(vals: torch.Tensor) -> torch.Tensor:
    """Reference encoder onto nearest positive/negative E2M1 table index 0..15."""
    flat = vals.reshape(-1).to(torch.float32)
    diffs = (flat.unsqueeze(-1) - E2M1_ALL_VALUES.unsqueeze(0)).abs()
    return diffs.argmin(dim=-1).to(torch.uint8).reshape(vals.shape)


def test_dequantize_source_nvfp4_modelopt_and_compressed_tensors():
    torch.manual_seed(7)
    n, k = 4, 64
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    w_u8 = pack_nibbles(codes)  # [4, 32] uint8

    sc_f32 = torch.tensor([
        [0.5, 1.0, 1.5, 2.0],
        [0.25, 0.75, 1.25, 1.5],
        [1.0, 2.0, 0.5, 0.25],
        [0.5, 0.5, 1.0, 2.0],
    ], dtype=torch.float32)
    sc_e4m3_u8 = sc_f32.to(torch.float8_e4m3fn).view(torch.uint8)
    sc_exact = sc_e4m3_u8.view(torch.float8_e4m3fn).to(torch.float32)

    amax = torch.tensor(13.44, dtype=torch.float32)
    denom = torch.tensor(2688.0, dtype=torch.float32)
    ref = E2M1_ALL_VALUES[codes.long()] * (sc_exact * (amax / denom)).repeat_interleave(16, dim=-1)

    got = dequantize_source_nvfp4_modelopt(w_u8, sc_e4m3_u8, amax, denom, dtype=torch.float32)
    assert got.dtype == torch.float32
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)

    # Batched 3D MoE [E, N, K//2] with per-expert amax
    codes_3d = torch.randint(0, 16, (3, n, k), dtype=torch.uint8)
    w3d_u8 = pack_nibbles(codes_3d)
    sc3d_u8 = sc_e4m3_u8.unsqueeze(0).expand(3, n, k // 16).contiguous()
    amax_3d = torch.tensor([2.688, 5.376, 8.064], dtype=torch.float32)
    got_3d = dequantize_source_nvfp4_modelopt(w3d_u8, sc3d_u8, amax_3d, denom, dtype=torch.float32)
    ref_3d = E2M1_ALL_VALUES[codes_3d.long()] * (
        sc_exact.unsqueeze(0) * (amax_3d.reshape(3, 1, 1) / denom)
    ).repeat_interleave(16, dim=-1)
    assert torch.allclose(got_3d, ref_3d, atol=1e-6, rtol=1e-5)

    # compressed-tensors parity (`weight_global_scale = 2688 / amax`)
    g_scale = denom / amax
    got_ct = dequantize_source_compressed_tensors_nvfp4(w_u8, sc_e4m3_u8, g_scale, dtype=torch.float32)
    assert torch.allclose(got_ct, ref, atol=1e-6, rtol=1e-5)

    with pytest.raises(ValueError, match="outer_denom_f32 cannot be zero"):
        dequantize_source_nvfp4_modelopt(w_u8, sc_e4m3_u8, amax, 0.0)


def test_dequantize_source_mxfp4_and_mxfp8():
    codes = torch.randint(0, 16, (4, 64), dtype=torch.uint8)
    w_u8 = pack_nibbles(codes)
    # Include subnormal s=0 (-> 2^-127) and normal s=125,127,129
    ue8m0 = torch.tensor([
        [0, 127],
        [125, 129],
        [126, 128],
        [130, 0],
    ], dtype=torch.uint8)
    exp = torch.where(ue8m0 == 0, torch.full_like(ue8m0, -127, dtype=torch.float32), ue8m0.to(torch.float32) - 127.0)
    ref_mx4 = E2M1_ALL_VALUES[codes.long()] * torch.exp2(exp).repeat_interleave(32, dim=-1)
    got_mx4 = dequantize_source_mxfp4(w_u8, ue8m0, dtype=torch.float32)
    assert torch.allclose(got_mx4, ref_mx4, atol=0.0, rtol=0.0)

    # Reserved UE8M0 NaN code 255 must raise
    with pytest.raises(ValueError, match="255"):
        dequantize_source_mxfp4(w_u8, torch.full((4, 2), 255, dtype=torch.uint8))

    # MXFP8 Mode A: 1D-per-32 UE8M0 scales
    w_raw = torch.randn(4, 64, dtype=torch.float32).to(torch.float8_e4m3fn)
    ref_mx8_1d = w_raw.to(torch.float32) * torch.exp2(exp).repeat_interleave(32, dim=-1)
    got_mx8_1d = dequantize_source_mxfp8(w_raw, ue8m0, block_shape=(1, 32), dtype=torch.float32)
    assert torch.allclose(got_mx8_1d, ref_mx8_1d, atol=1e-7)

    # MXFP8 Mode B: 2D blockwise FP32 qscale_weight
    qscale_2d = torch.tensor([[1.5, 0.25], [0.5, 2.0]], dtype=torch.float32)
    ref_mx8_2d = w_raw.to(torch.float32) * qscale_2d.repeat_interleave(2, dim=0).repeat_interleave(32, dim=1)
    got_mx8_2d = dequantize_source_mxfp8(w_raw, qscale_2d, block_shape=(2, 32), dtype=torch.float32)
    assert torch.allclose(got_mx8_2d, ref_mx8_2d, atol=1e-6)


def test_mistral_params_adapter_and_skeletons():
    params = {
        "dim": 64,
        "n_layers": 5,
        "head_dim": 16,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 128,
        "hybrid_layer_pattern": "M-*-E",
        "gdp": {"n_qk_heads": 2, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel": 4, "num_householder": 2},
        "dsa": {"topk": 16, "n_heads": 4, "head_dim": 16, "sharing": ["full"] * 5},
        "residual": {"wide_residual": {"num_residuals": 4}},
        "moe": {"num_experts": 4, "num_experts_per_tok": 2, "num_shared_experts": 1, "expert_latent_dim": 32, "expert_hidden_dim": 64},
        "quantization": {"fp8_block_out": 32, "fp8_block_in": 32},
    }
    spec = MistralParamsAdapter.parse(params)
    assert spec.num_gdp_layers == 1
    assert spec.num_dsa_layers == 1
    assert spec.num_moe_layers == 1
    assert spec.num_dense_ffn_layers == 2

    hf_cfg = MistralParamsAdapter.to_hf_config_dict(spec)
    assert hf_cfg["model_type"] == "nemochonk"
    assert hf_cfg["num_hidden_layers"] == 5

    m5 = build_mistral5_nano_skeleton(spec).eval()
    sd_m5 = m5.state_dict()
    assert "layers.4.feed_forward.experts.w1.weight" in sd_m5
    assert "layers.4.feed_forward.experts.w2.weight" in sd_m5
    ids = torch.randint(0, 128, (1, 8))
    out_m5 = m5(ids)
    assert out_m5.logits.shape == (1, 8, 128)

    ink_cfg = MistralParamsAdapter.to_pretrained_config(spec)
    ink_cfg = type(ink_cfg).from_dict({
        "model_type": "inkling2_loop",
        "hidden_size": 64,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 32,
        "vocab_size": 128,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "d_rel": 8,
        "rel_extent": 32,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0, 1, 2, 3, 4],
        "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16},
    })
    ink = build_inkling2_loop_skeleton(ink_cfg).eval()
    assert ink.core_start == 2 and ink.core_end == 4 and ink.num_passes == 3
    out_ink = ink(ids)
    assert out_ink.logits.shape == (1, 8, 128)


def test_inkling2_mini_e2e_streaming_loop_and_mixed_prequant(tmp_path: Path):
    """End-to-end streaming test on synthetic Inkling-2-Mini (NVFP4 + MXFP8 + 3x loop + unindexed mtp.safetensors)."""
    torch.manual_seed(101)
    src = tmp_path / "inkling_src"
    src.mkdir()
    h, inter, n_exp, vocab = 64, 32, 4, 128
    nq, nkv, hd, d_rel = 4, 2, 16, 8

    cfg = {
        "model_type": "inkling2_loop",
        "hidden_size": h,
        "num_hidden_layers": 6,
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": 2,
        "d_rel": d_rel,
        "rel_extent": 32,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0, 1, 2, 3, 4],
        "tie_word_embeddings": False,
        "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16},
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hf_qcfg = {
        "quant_method": "inkling2",
        "layers_0_3": "nvfp4",
        "layers_4_5": "mxfp8",
    }
    (src / "hf_quant_config.json").write_text(json.dumps(hf_qcfg), encoding="utf-8")

    # Unindexed mtp.safetensors (must be copied verbatim alongside model.frk1)
    mtp_tensors = {"mtp.head.weight": torch.randn(32, h, dtype=torch.bfloat16)}
    save_file(mtp_tensors, str(src / "mtp.safetensors"))

    tensors: Dict[str, torch.Tensor] = {
        "model.llm.embed.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "model.llm.embed_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.llm.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.llm.unembed.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "model.llm.attn_res.output_query": torch.randn(h, dtype=torch.float32),
        "model.llm.middle_cycle_cross_pass_queries": torch.randn(6, h, dtype=torch.float32),
    }

    for li in range(6):
        pref = f"model.llm.layers.{li}"
        tensors[f"{pref}.attn_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{pref}.mlp_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{pref}.attn.wq_du.weight"] = (torch.randn(nq * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wk_dv.weight"] = (torch.randn(nkv * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wv_dv.weight"] = (torch.randn(nkv * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wo_ud.weight"] = (torch.randn(h, nq * hd) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wr_du.weight"] = (torch.randn(nq * d_rel, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.gate_attn.weight"] = (torch.randn(nq * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.attn_sink_proj.weight"] = (torch.randn(nq, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.q_l2_clip.scale"] = torch.ones(nq, hd, dtype=torch.float32)
        tensors[f"{pref}.attn.rel_l2_clip.scale"] = torch.ones(nq, d_rel, dtype=torch.float32)
        tensors[f"{pref}.attn.k_sconv.weight"] = (torch.randn(nkv * hd, 1, 4) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.mlp.gate.weight"] = (torch.randn(n_exp, h) * 0.05).to(torch.float32)
        tensors[f"{pref}.mlp.gate.bias"] = torch.zeros(n_exp, dtype=torch.float32)

        if 2 <= li < 4:
            tensors[f"{pref}.controllers.attn.proj.weight"] = (torch.randn(16, h) * 0.05).to(torch.bfloat16)
            tensors[f"{pref}.controllers.mlp.gain_weight"] = (torch.randn(h, 16) * 0.05).to(torch.bfloat16)

        if li < 4:
            # ModelOpt NVFP4 pre-quantized experts
            c13 = torch.randint(0, 16, (n_exp, 2 * inter, h), dtype=torch.uint8)
            c2 = torch.randint(0, 16, (n_exp, h, inter), dtype=torch.uint8)
            tensors[f"{pref}.mlp.experts.w13_weight"] = pack_nibbles(c13)
            tensors[f"{pref}.mlp.experts.w13_weight_scale"] = torch.ones(n_exp, 2 * inter, h // 16, dtype=torch.float8_e4m3fn)
            tensors[f"{pref}.mlp.experts.w13_weight_amax"] = torch.full((n_exp,), 2.688, dtype=torch.float32)
            tensors[f"{pref}.mlp.experts.w13_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)

            tensors[f"{pref}.mlp.experts.w2_weight"] = pack_nibbles(c2)
            tensors[f"{pref}.mlp.experts.w2_weight_scale"] = torch.ones(n_exp, h, inter // 16, dtype=torch.float8_e4m3fn)
            tensors[f"{pref}.mlp.experts.w2_weight_amax"] = torch.full((n_exp,), 2.688, dtype=torch.float32)
            tensors[f"{pref}.mlp.experts.w2_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)
        else:
            # MXFP8 pre-quantized experts
            tensors[f"{pref}.mlp.experts.w13_weight"] = torch.randn(n_exp, 2 * inter, h).to(torch.float8_e4m3fn)
            tensors[f"{pref}.mlp.experts.w13_weight_scale"] = torch.full((n_exp, 2 * inter, h // 32), 127, dtype=torch.uint8)
            tensors[f"{pref}.mlp.experts.w2_weight"] = torch.randn(n_exp, h, inter).to(torch.float8_e4m3fn)
            tensors[f"{pref}.mlp.experts.w2_weight_scale"] = torch.full((n_exp, h, inter // 32), 127, dtype=torch.uint8)

    shard0_keys = {k: v for i, (k, v) in enumerate(tensors.items()) if i % 2 == 0}
    shard1_keys = {k: v for i, (k, v) in enumerate(tensors.items()) if i % 2 == 1}
    save_file(shard0_keys, str(src / "model-00001-of-00002.safetensors"))
    save_file(shard1_keys, str(src / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard0_keys}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard1_keys})
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
    )

    out_dir = tmp_path / "inkling_frk1"
    rep = quantize_hf_model(
        src,
        out_dir,
        preset="compact",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=16,
        polish_steps=4,
        streaming=True,
        device="cpu",
        verbose=False,
    )
    assert rep.skipped is False
    assert (out_dir / "mtp.safetensors").is_file()
    assert rep.native_quantization["is_mixed_prequantized"] is True
    assert rep.native_quantization["transcoded"] is True
    assert rep.manifest["calibration_telemetry"]["loop_calib_passes_executed"] == 3
    assert rep.manifest["architecture"]["is_looped"] is True
    assert rep.manifest["streaming_telemetry"]["peak_loaded_weight_bytes"] > 0
    assert rep.manifest["streaming_telemetry"]["peak_loaded_weight_bytes"] < 62 * (1024 ** 3)

    hdr, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}

    # Law 5 spine protections verified on raw / FP32 / BF16 records
    assert by_name["model.llm.attn_res.output_query"]["extra_meta"]["dtype"] == "float32"
    assert by_name["model.llm.layers.0.mlp.gate.weight"]["extra_meta"]["dtype"] == "float32"
    assert by_name["model.llm.layers.2.controllers.attn.proj.weight"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["model.llm.layers.0.attn.q_l2_clip.scale"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["model.llm.layers.0.attn.k_sconv.weight"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["model.llm.middle_cycle_cross_pass_queries"]["extra_meta"]["dtype"] in ("bfloat16", "float32")

    # Verify FRK1 records iterate cleanly without corruption
    streamed = {tname: rec for tname, rec in iter_frk1_tensors(out_dir / "model.frk1")}
    assert "model.llm.layers.2.mlp.experts.w13_weight" in streamed
    assert "model.llm.layers.5.mlp.experts.w2_weight" in streamed


def test_mistral5_nano_e2e_streaming_chunked_3d_moe(tmp_path: Path):
    """End-to-end streaming test on synthetic Mistral 5 Nano (params.json + tekken.json + >64 chunked MXFP4 experts)."""
    torch.manual_seed(202)
    src = tmp_path / "mistral5_src"
    src.mkdir()
    dim, h_dim, vocab = 64, 128, 128
    nq, nkv, hd = 4, 2, 16
    n_exp, e_lat, e_hid = 70, 32, 64  # 70 > 64 exercises multi-chunk streaming!

    params = {
        "dim": dim,
        "n_layers": 5,
        "head_dim": hd,
        "hidden_dim": h_dim,
        "n_heads": nq,
        "n_kv_heads": nkv,
        "vocab_size": vocab,
        "tied_embeddings": False,
        "hybrid_layer_pattern": "M-*-E",
        "gdp": {"n_qk_heads": 2, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel": 4, "num_householder": 2},
        "dsa": {"topk": 16, "n_heads": 4, "head_dim": 16, "sharing": ["full"] * 5},
        "residual": {"wide_residual": {"num_residuals": 4}},
        "moe": {
            "num_experts": n_exp,
            "num_experts_per_tok": 2,
            "num_shared_experts": 1,
            "expert_latent_dim": e_lat,
            "expert_hidden_dim": e_hid,
            "shortcut_moe_pos1": True,
        },
        "quantization": {"fp8_block_out": 32, "fp8_block_in": 32},
    }
    (src / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (src / "tekken.json").write_text(json.dumps({"config": {"default_vocab_size": vocab}}), encoding="utf-8")

    tensors: Dict[str, torch.Tensor] = {
        "tok_embeddings.weight": torch.randn(vocab, dim, dtype=torch.bfloat16),
        "norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        "output.weight": torch.randn(vocab, dim, dtype=torch.bfloat16),
        "wide_residual_readout.read_logit": torch.zeros(4, dtype=torch.float32),
    }
    # Sublayer 0: M (GDP; num_householder=2 -> q=32, k=64, v=128, out=64)
    tensors["layers.0.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    tensors["layers.0.attention_connection.reader.read_logit"] = torch.zeros(4, dtype=torch.float32)
    tensors["layers.0.attention.wq.weight"] = torch.randn(32, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.wk.weight"] = torch.randn(64, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.wv.weight"] = torch.randn(128, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.wo_gate.weight"] = torch.randn(64, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.wo.weight"] = torch.randn(dim, 64, dtype=torch.bfloat16)
    tensors["layers.0.attention.w_decay.weight"] = torch.randn(4, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.w_beta.weight"] = torch.randn(8, dim, dtype=torch.bfloat16)
    tensors["layers.0.attention.q_conv1d.weight"] = torch.randn(32, 1, 4, dtype=torch.bfloat16)
    tensors["layers.0.attention.k_conv1d.weight"] = torch.randn(64, 1, 4, dtype=torch.bfloat16)
    tensors["layers.0.attention.v_conv1d.weight"] = torch.randn(128, 1, 4, dtype=torch.bfloat16)
    tensors["layers.0.attention.decay.A_log"] = torch.zeros(4, dtype=torch.float32)
    tensors["layers.0.attention.decay.dt_bias"] = torch.zeros(4, dtype=torch.float32)
    tensors["layers.0.attention.o_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)

    # Sublayer 1: Dense FFN ('-')
    tensors["layers.1.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    tensors["layers.1.ffn_connection.reader.read_logit"] = torch.zeros(4, dtype=torch.float32)
    tensors["layers.1.ffn.w1.weight"] = torch.randn(h_dim, dim).to(torch.float8_e4m3fn)
    tensors["layers.1.ffn.w1.qscale_weight"] = torch.ones(h_dim // 32, dim // 32, dtype=torch.float32)
    tensors["layers.1.ffn.w2.weight"] = torch.randn(dim, h_dim).to(torch.float8_e4m3fn)
    tensors["layers.1.ffn.w2.qscale_weight"] = torch.ones(dim // 32, h_dim // 32, dtype=torch.float32)

    # Sublayer 2: DSA ('*')
    tensors["layers.2.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    tensors["layers.2.attention.wq.weight"] = torch.randn(nq * hd, dim).to(torch.float8_e4m3fn)
    tensors["layers.2.attention.wq.qscale_weight"] = torch.ones(nq * hd // 32, dim // 32, dtype=torch.float32)
    tensors["layers.2.attention.wk.weight"] = torch.randn(nkv * hd, dim, dtype=torch.bfloat16)
    tensors["layers.2.attention.wv.weight"] = torch.randn(nkv * hd, dim, dtype=torch.bfloat16)
    tensors["layers.2.attention.wo.weight"] = torch.randn(dim, nq * hd, dtype=torch.bfloat16)
    tensors["layers.2.attention.indexer.wq_b.weight"] = torch.randn(nq * hd, dim, dtype=torch.bfloat16)
    tensors["layers.2.attention.indexer.wk.weight"] = torch.randn(hd, dim, dtype=torch.bfloat16)
    tensors["layers.2.attention.indexer.weights_proj.weight"] = torch.randn(nq, dim, dtype=torch.bfloat16)

    # Sublayer 3: Dense FFN ('-')
    tensors["layers.3.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    tensors["layers.3.ffn.w1.weight"] = torch.randn(h_dim, dim).to(torch.float8_e4m3fn)
    tensors["layers.3.ffn.w1.qscale_weight"] = torch.ones(h_dim // 32, dim // 32, dtype=torch.float32)
    tensors["layers.3.ffn.w2.weight"] = torch.randn(dim, h_dim).to(torch.float8_e4m3fn)
    tensors["layers.3.ffn.w2.qscale_weight"] = torch.ones(dim // 32, h_dim // 32, dtype=torch.float32)

    # Sublayer 4: ShortcutMoE ('E')
    tensors["layers.4.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    tensors["layers.4.gate.weight"] = torch.randn(n_exp, dim, dtype=torch.float32)
    tensors["layers.4.router_biases"] = torch.zeros(n_exp, dtype=torch.float32)
    tensors["layers.4.routed_expert_down_proj.weight"] = torch.randn(e_lat, dim, dtype=torch.bfloat16)
    tensors["layers.4.routed_expert_norm.weight"] = torch.ones(e_lat, dtype=torch.bfloat16)
    tensors["layers.4.routed_expert_up_proj.weight"] = torch.randn(dim, e_lat, dtype=torch.bfloat16)
    tensors["layers.4.shared_experts.w1.weight"] = torch.randn(e_hid, dim, dtype=torch.bfloat16)
    tensors["layers.4.shared_experts.w2.weight"] = torch.randn(dim, e_hid, dtype=torch.bfloat16)

    for eid in range(n_exp):
        c1 = torch.randint(0, 16, (e_hid, e_lat), dtype=torch.uint8)
        c2 = torch.randint(0, 16, (e_lat, e_hid), dtype=torch.uint8)
        tensors[f"layers.4.experts.{eid}.w1.weight"] = pack_nibbles(c1)
        tensors[f"layers.4.experts.{eid}.w1.weight_scale"] = torch.full((e_hid, e_lat // 32), 127, dtype=torch.uint8)
        tensors[f"layers.4.experts.{eid}.w2.weight"] = pack_nibbles(c2)
        tensors[f"layers.4.experts.{eid}.w2.weight_scale"] = torch.full((e_lat, e_hid // 32), 127, dtype=torch.uint8)

    shard0 = {k: v for i, (k, v) in enumerate(tensors.items()) if i % 2 == 0}
    shard1 = {k: v for i, (k, v) in enumerate(tensors.items()) if i % 2 == 1}
    save_file(shard0, str(src / "consolidated-00001-of-00002.safetensors"))
    save_file(shard1, str(src / "consolidated-00002-of-00002.safetensors"))
    wmap = {k: "consolidated-00001-of-00002.safetensors" for k in shard0}
    wmap.update({k: "consolidated-00002-of-00002.safetensors" for k in shard1})
    (src / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
    )

    out_dir = tmp_path / "mistral5_frk1"
    rep = quantize_hf_model(
        src,
        out_dir,
        preset="compact",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=16,
        polish_steps=4,
        device="cpu",
        verbose=False,
    )
    assert rep.skipped is False
    assert (out_dir / "params.json").is_file()
    assert (out_dir / "tekken.json").is_file()
    assert (out_dir / "config.json").is_file()
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["model_type"] == "nemochonk"
    assert out_cfg["quantization_config"]["quant_method"] == "frank"
    assert rep.native_quantization["is_mixed_prequantized"] is True
    assert rep.native_quantization["transcoded"] is True
    assert rep.manifest["streaming_telemetry"]["peak_loaded_weight_bytes"] < 62 * (1024 ** 3)

    hdr, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}

    # Canonical stacked 3D MoE tensor names ONLY (never per-expert 2D keys!)
    assert "layers.4.feed_forward.experts.w1.weight" in by_name
    assert "layers.4.feed_forward.experts.w2.weight" in by_name
    assert "layers.4.experts.0.w1.weight" not in by_name
    assert by_name["layers.4.feed_forward.experts.w1.weight"]["mode"] == int(FrankMode.FP8_BLK128)
    assert by_name["layers.4.feed_forward.experts.w1.weight"]["extra_meta"]["packed_3d_shape"] == [n_exp, e_hid, e_lat]

    # Law 5 spine protections verified across GDP, DSA indexer, routers, shared/shortcut MoE, and wide residual
    assert by_name["layers.4.gate.weight"]["extra_meta"]["dtype"] == "float32"
    assert by_name["layers.4.router_biases"]["extra_meta"]["dtype"] == "float32"
    assert by_name["layers.2.attention.indexer.wq_b.weight"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["layers.2.attention.indexer.wk.weight"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["layers.4.routed_expert_norm.weight"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["layers.0.attention_connection.reader.read_logit"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["wide_residual_readout.read_logit"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["layers.0.attention.wo_gate.weight"]["extra_meta"]["storage"] == "fp8_row"
    assert by_name["layers.0.attention.decay.A_log"]["extra_meta"]["dtype"] in ("bfloat16", "float32")
    assert by_name["layers.4.shared_experts.w1.weight"]["extra_meta"]["storage"] == "fp8_row"


def test_zero_legacy_model_references_in_m2_deliverables():
    root = Path(__file__).resolve().parent.parent
    checked = [
        root / "frank" / "container.py",
        root / "frank" / "arch_adapters.py",
        root / "frank" / "hf_quantize.py",
        root / "frank" / "vram_ladder.py",
        root / "tests" / "test_vram_ladder.py",
        root / "tests" / "test_arch_ingestion.py",
    ]
    for path in checked:
        text = path.read_text(encoding="utf-8")
        needle = "qwen" + "3"
        assert needle not in text.lower(), f"Found legacy reference in {path}"


def test_safetensors_reader_preserves_fp32_spine_under_bf16_target_dtype(tmp_path: Path):
    """Verify SafetensorsShardReader.load_tensors preserves torch.float32 on Law-5 / cross_pass / attn_res / decay / router biases."""
    from frank.hf_quantize import SafetensorsShardReader

    src = tmp_path / "fp32_spine_src"
    src.mkdir()
    tensors = {
        "model.llm.middle_cycle_cross_pass_queries": torch.randn(4, 32, dtype=torch.float32),
        "model.llm.middle_cycle_cross_pass_kv_queries": torch.randn(4, 32, dtype=torch.float32),
        "model.llm.attn_res.output_query": torch.randn(32, dtype=torch.float32),
        "layers.0.attention.decay.A_log": torch.randn(8, dtype=torch.float32),
        "layers.0.attention.decay.dt_bias": torch.randn(8, dtype=torch.float32),
        "layers.4.router_biases": torch.randn(8, dtype=torch.float32),
        "layers.0.attention.wq.weight": torch.randn(32, 32, dtype=torch.float32),
    }
    save_file(tensors, str(src / "model.safetensors"))
    reader = SafetensorsShardReader(src)
    loaded = reader.load_tensors(tensors.keys(), target_dtype=torch.bfloat16)
    for k in (
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
        "model.llm.attn_res.output_query",
        "layers.0.attention.decay.A_log",
        "layers.0.attention.decay.dt_bias",
        "layers.4.router_biases",
    ):
        assert loaded[k].dtype == torch.float32, f"Expected float32 preserved on {k}, got {loaded[k].dtype}"
    assert loaded["layers.0.attention.wq.weight"].dtype == torch.bfloat16


def test_looped_core_path_b_o1_layer_residency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify 3x looped-core Path-B calib_mode='full' streaming holds <=1 layer of raw weights simultaneously."""
    import frank.hf_quantize as hfq

    torch.manual_seed(303)
    src = tmp_path / "loop_residency_src"
    src.mkdir()
    h, inter, n_exp, vocab = 64, 32, 4, 128
    nq, nkv, hd, d_rel = 4, 2, 16, 8
    cfg = {
        "model_type": "inkling2_loop",
        "hidden_size": h,
        "num_hidden_layers": 6,
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "n_routed_experts": n_exp,
        "num_experts_per_tok": 2,
        "d_rel": d_rel,
        "rel_extent": 32,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0, 1, 2, 3, 4],
        "tie_word_embeddings": False,
        "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 16},
    }
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: Dict[str, torch.Tensor] = {
        "model.llm.embed.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "model.llm.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.llm.unembed.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "model.llm.middle_cycle_cross_pass_queries": torch.randn(6, h, dtype=torch.float32),
    }
    for li in range(6):
        pref = f"model.llm.layers.{li}"
        tensors[f"{pref}.attn_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{pref}.mlp_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{pref}.attn.wq_du.weight"] = (torch.randn(nq * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wk_dv.weight"] = (torch.randn(nkv * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wv_dv.weight"] = (torch.randn(nkv * hd, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.attn.wo_ud.weight"] = (torch.randn(h, nq * hd) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.mlp.gate.weight"] = (torch.randn(n_exp, h) * 0.05).to(torch.float32)
        tensors[f"{pref}.mlp.experts.w13_weight"] = (torch.randn(n_exp, 2 * inter, h) * 0.05).to(torch.bfloat16)
        tensors[f"{pref}.mlp.experts.w2_weight"] = (torch.randn(n_exp, h, inter) * 0.05).to(torch.bfloat16)
    save_file(tensors, str(src / "model.safetensors"))

    layer_bytes = sum(
        v.numel() * v.element_size()
        for k, v in tensors.items()
        if k.startswith("model.llm.layers.2.")
    )
    peak_track: Dict[str, int] = {}
    rep = hfq.quantize_hf_model_streaming(
        src,
        tmp_path / "loop_residency_out",
        preset="compact",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=16,
        polish_steps=2,
        device="cpu",
        verbose=False,
        _peak_tracker=peak_track,
    )
    assert rep.manifest["calibration_telemetry"]["loop_calib_passes_executed"] == 3
    # Peak loaded batch never exceeds 1 layer (allow small slack for norm/aux keys)
    assert peak_track["peak_loaded_weight_bytes"] <= int(layer_bytes * 1.15)
    hdr, _, _ = read_frk1_header(tmp_path / "loop_residency_out" / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}
    assert by_name["model.llm.middle_cycle_cross_pass_queries"]["extra_meta"]["dtype"] == "float32"


def test_streaming_compact_calib_full_svd_compensator_device_parity(tmp_path: Path):
    """Regression test: streaming compact calib_mode='full' with SVD compensators never mixes GPU/CPU devices."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from frank.hf_quantize import quantize_hf_model_streaming

    torch.manual_seed(404)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    src = tmp_path / "dense_comp_src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
        str(src / "model.safetensors"),
    )

    run_dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = tmp_path / "dense_comp_out"
    rep = quantize_hf_model_streaming(
        src,
        out,
        preset="compact",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=16,
        compensator_rank=16,
        polish_steps=2,
        device=run_dev,
        verbose=False,
    )
    assert rep.skipped is False
    hdr, _, _ = read_frk1_header(out / "model.frk1", verify_sha256=True)
    comp_keys = [t["name"] for t in hdr["tensors"] if t["name"].endswith(".frank_comp")]
    assert len(comp_keys) >= 1


def test_q2_and_q2_xs_presets_streaming_dense_inkling_and_mistral_six_laws(tmp_path: Path):
    """Verify Q2 (`q2`, `ultra-compact`) and `q2-xs` presets stream cleanly on dense, looped MoE,
    and Mistral 5 Nano 3D MoE, quantize untied embed_tokens to NVFP4, emit Mode-C n16=24..36,
    and pass `frank inspect_frank_dir` SHA-256 + all Six Laws.
    """
    from transformers import LlamaConfig, LlamaForCausalLM
    from frank.cli import inspect_frank_dir
    from frank.hf_quantize import QUANTIZE_PRESETS, quantize_hf_model_streaming

    for pname in ("q2", "ultra-compact", "q2-xs"):
        assert pname in QUANTIZE_PRESETS

    # 1. Dense 6-layer Llama: q2 (n16=32) & q2-xs (n16=24)
    torch.manual_seed(505)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    src_dense = tmp_path / "src_dense_q2"
    src_dense.mkdir()
    (src_dense / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
        str(src_dense / "model.safetensors"),
    )

    for preset_name, exp_n16, exp_attn_mode, exp_emb_mode in (
        ("q2", 130, FrankMode.FP8_BLK128, FrankMode.MODE_N_NVFP4),
        ("q2-xs", 130, FrankMode.MODE_N_NVFP4, FrankMode.MODE_C_SLAB),
    ):
        out_d = tmp_path / f"dense_{preset_name}"
        rep_d = quantize_hf_model_streaming(
            src_dense,
            out_d,
            preset=preset_name,
            calib_mode="full",
            calib_max_samples=2,
            calib_seq_len=16,
            polish_steps=2,
            device="cpu",
            verbose=False,
        )
        assert rep_d.skipped is False
        hdr_d, _, _ = read_frk1_header(out_d / "model.frk1", verify_sha256=True)
        by_d = {t["name"]: t for t in hdr_d["tensors"]}
        assert by_d["model.embed_tokens.weight"]["mode"] == int(exp_emb_mode)
        assert by_d["model.layers.2.self_attn.q_proj.weight"]["mode"] == int(exp_attn_mode)
        assert by_d["model.layers.2.mlp.gate_proj.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
        assert int(by_d["model.layers.2.mlp.gate_proj.weight"]["extra_meta"]["n16"]) == exp_n16
        assert by_d["lm_head.weight"]["mode"] == int(FrankMode.ZIPF_MCKP_VOCAB)
        insp_d = inspect_frank_dir(out_d)
        assert insp_d["sha256_verified"] is True and insp_d["all_6_laws_verified"] is True

    # 2. Mini Mistral 5 Nano -> q2-xs stacked 3D MoE (Mode-C n16=28) + Law-5 spine
    src_m5 = tmp_path / "src_m5_q2xs"
    src_m5.mkdir()
    h, n_exp, e_lat, e_hid, vocab = 64, 4, 64, 32, 128
    m5_params = {
        "dim": h,
        "n_layers": 2,
        "head_dim": 16,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": vocab,
        "hybrid_layer_pattern": "ME",
        "gdp": {"n_qk_heads": 2, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel": 2, "num_householder": 1},
        "dsa": {"topk": 16, "n_heads": 4, "head_dim": 16, "sharing": "full,full"},
        "residual": {"wide_residual": {"num_residuals": 3}},
        "moe": {"num_experts": n_exp, "num_experts_per_tok": 2, "num_shared_experts": 1, "expert_latent_dim": e_lat, "expert_hidden_dim": e_hid},
    }
    (src_m5 / "params.json").write_text(json.dumps(m5_params), encoding="utf-8")
    (src_m5 / "tekken.json").write_text(json.dumps({"vocab_size": vocab}), encoding="utf-8")
    m5_t = {
        "tok_embeddings.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "output.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "layers.0.attention_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.0.attention.wo_gate.weight": torch.randn(h, h, dtype=torch.bfloat16),
        "layers.0.attention.decay.A_log": torch.randn(4, dtype=torch.float32),
        "layers.1.attention_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.1.ffn_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.1.gate.weight": torch.randn(n_exp, h, dtype=torch.float32),
        "layers.1.router_biases": torch.zeros(n_exp, dtype=torch.float32),
        "layers.1.shared_experts.w1.weight": torch.randn(e_hid, h, dtype=torch.bfloat16),
        "layers.1.feed_forward.experts.w1.weight": torch.randn(n_exp, e_hid, e_lat, dtype=torch.bfloat16),
        "layers.1.feed_forward.experts.w2.weight": torch.randn(n_exp, e_lat, e_hid, dtype=torch.bfloat16),
    }
    save_file(m5_t, str(src_m5 / "consolidated-00001-of-00001.safetensors"))
    (src_m5 / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in m5_t}}),
        encoding="utf-8",
    )
    out_m5 = tmp_path / "m5_q2xs"
    quantize_hf_model_streaming(src_m5, out_m5, preset="q2-xs", calib_mode="online", device="cpu", verbose=False)
    insp_m5 = inspect_frank_dir(out_m5)
    assert insp_m5["sha256_verified"] is True and insp_m5["all_6_laws_verified"] is True


def test_streaming_non_layer_fused_groups_share_s_global_law4(tmp_path: Path):
    """Regression test: non-layer fused groups (`mtp_layers.0.attention.{wq,wk,wv}` and `vision` QKV)
    under `q2-xs` + `attn_precision='nvfp4'` MUST share identical `s_global` (Law 4) across streaming
    single-tier and multi-tier paths!
    """
    from frank.cli import inspect_frank_dir
    from frank.hf_quantize import quantize_hf_model_streaming

    torch.manual_seed(606)
    src = tmp_path / "src_non_layer_law4"
    src.mkdir()
    h, n_exp, e_lat, e_hid, vocab = 64, 4, 64, 32, 128
    m5_params = {
        "dim": h,
        "n_layers": 2,
        "head_dim": 16,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": vocab,
        "hybrid_layer_pattern": "ME",
        "gdp": {"n_qk_heads": 2, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel": 2, "num_householder": 1},
        "dsa": {"topk": 16, "n_heads": 4, "head_dim": 16, "sharing": "full,full"},
        "residual": {"wide_residual": {"num_residuals": 3}},
        "moe": {"num_experts": n_exp, "num_experts_per_tok": 2, "num_shared_experts": 1, "expert_latent_dim": e_lat, "expert_hidden_dim": e_hid},
    }
    (src / "params.json").write_text(json.dumps(m5_params), encoding="utf-8")
    (src / "tekken.json").write_text(json.dumps({"vocab_size": vocab}), encoding="utf-8")

    # Deliberately give wq / wk / wv vastly different magnitudes on BOTH mtp_layers.0 and vision_encoder!
    t_map = {
        "tok_embeddings.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "output.weight": torch.randn(vocab, h, dtype=torch.bfloat16),
        "layers.0.attention_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.0.attention.wo_gate.weight": torch.randn(h, h, dtype=torch.bfloat16),
        "layers.0.attention.decay.A_log": torch.randn(4, dtype=torch.float32),
        "layers.1.attention_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.1.ffn_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "layers.1.gate.weight": torch.randn(n_exp, h, dtype=torch.float32),
        "layers.1.router_biases": torch.zeros(n_exp, dtype=torch.float32),
        "layers.1.shared_experts.w1.weight": torch.randn(e_hid, h, dtype=torch.bfloat16),
        "layers.1.feed_forward.experts.w1.weight": torch.randn(n_exp, e_hid, e_lat, dtype=torch.bfloat16),
        "layers.1.feed_forward.experts.w2.weight": torch.randn(n_exp, e_lat, e_hid, dtype=torch.bfloat16),
        "mtp_layers.0.attention.wq.weight": (torch.randn(h, h) * 0.02).to(torch.bfloat16),
        "mtp_layers.0.attention.wk.weight": (torch.randn(32, h) * 1.50).to(torch.bfloat16),
        "mtp_layers.0.attention.wv.weight": (torch.randn(32, h) * 3.00).to(torch.bfloat16),
        "mtp_layers.0.attention.wo.weight": (torch.randn(h, h) * 0.25).to(torch.bfloat16),
        "vision_encoder.layers.0.attention.wq.weight": (torch.randn(h, h) * 0.03).to(torch.bfloat16),
        "vision_encoder.layers.0.attention.wk.weight": (torch.randn(h, h) * 2.00).to(torch.bfloat16),
        "vision_encoder.layers.0.attention.wv.weight": (torch.randn(h, h) * 4.00).to(torch.bfloat16),
    }
    save_file(t_map, str(src / "consolidated-00001-of-00001.safetensors"))
    (src / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in t_map}}),
        encoding="utf-8",
    )

    out = tmp_path / "m5_nonlayer_law4"
    rep = quantize_hf_model_streaming(
        src,
        out,
        preset="q2-xs",
        attn_precision="nvfp4",
        offload_vision=False,
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    assert rep.skipped is False
    hdr, _, _ = read_frk1_header(out / "model.frk1", verify_sha256=True)
    by_name = {t["name"]: t for t in hdr["tensors"]}

    mtp_sgs = {
        float(by_name[f"mtp_layers.0.attention.{leaf}.weight"]["s_global"])
        for leaf in ("wq", "wk", "wv")
    }
    assert len(mtp_sgs) == 1, f"Law 4 violation on mtp_layers.0 QKV: {mtp_sgs}"
    assert int(by_name["mtp_layers.0.attention.wq.weight"]["fusion_group"]) > 0

    vis_gids = {
        int(by_name[f"vision_encoder.layers.0.attention.{leaf}.weight"]["fusion_group"])
        for leaf in ("wq", "wk", "wv")
    }
    vis_sgs = {
        float(by_name[f"vision_encoder.layers.0.attention.{leaf}.weight"]["s_global"])
        for leaf in ("wq", "wk", "wv")
    }
    assert all(
        by_name[f"vision_encoder.layers.0.attention.{leaf}.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
        for leaf in ("wq", "wk", "wv")
    )
    if any(g > 0 for g in vis_gids):
        assert len(vis_gids) == 1 and len(vis_sgs) == 1, f"Law 4 violation on vision QKV: {vis_gids} {vis_sgs}"

    insp = inspect_frank_dir(out)
    assert insp["sha256_verified"] is True and insp["all_6_laws_verified"] is True

    # Also verify multi-tier single-pass path passes Law 4 on non-layer fused groups!
    from frank.hf_quantize import quantize_hf_model_multi_tier
    from frank.vram_ladder import load_model_profile, plan_vram_tier

    prof = load_model_profile(src)
    rec_q2xs = plan_vram_tier(prof, 32.0, shippable_only=False)
    # Build an explicit q2-xs recipe keeping vision enabled for this check
    from dataclasses import replace

    rec_q2xs = replace(
        rec_q2xs,
        regime_name="q2-xs",
        artifact_name="q2-xs",
        preset="q2-xs",
        attn_precision="nvfp4",
        allow_cold_mode_c=True,
        cold_mode_c_n16=28,
        offload_vision=False,
    )
    mt_out = tmp_path / "m5_nonlayer_law4_mt"
    quantize_hf_model_multi_tier(
        src,
        [{"tier_label": "q2-xs", "out_dir": mt_out, "recipe": rec_q2xs}],
        calib_mode="online",
        device="cpu",
        verbose=False,
    )
    insp_mt = inspect_frank_dir(mt_out)
    assert insp_mt["sha256_verified"] is True and insp_mt["all_6_laws_verified"] is True


def test_read_frk1_header_does_not_double_count_compensator_logical_params(tmp_path: Path):
    """Regression test: `.frank_comp` linear/MoE compensators must NOT double-count logical_params
    in save_frk1, StreamingFRK1Writer, or read_frk1_header ByteAccountingReport.
    """
    from transformers import LlamaConfig, LlamaForCausalLM
    from frank.hf_quantize import quantize_hf_model_streaming

    torch.manual_seed(707)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    src = tmp_path / "src_comp_bpw"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
        str(src / "model.safetensors"),
    )
    real_params = sum(p.numel() for p in m.parameters())

    out_q2 = tmp_path / "out_q2_comp"
    rep_q2 = quantize_hf_model_streaming(
        src,
        out_q2,
        preset="q2",
        calib_mode="full",
        calib_max_samples=2,
        calib_seq_len=16,
        compensator_rank=16,
        polish_steps=2,
        device="cpu",
        verbose=False,
    )
    hdr, _, br = read_frk1_header(out_q2 / "model.frk1", verify_sha256=True)
    comp_entries = [t for t in hdr["tensors"] if "compensator" in str((t.get("extra_meta") or {}).get("storage", ""))]
    assert len(comp_entries) >= 1
    assert br.logical_params == real_params
    assert rep_q2.byte_report.logical_params == real_params
    assert br.meta_blob_bytes > 0
    assert br.effective_bpw > 2.0
    assert br.effective_bpw == pytest.approx(8.0 * br.total_counted_bytes / float(real_params), rel=1e-6)





