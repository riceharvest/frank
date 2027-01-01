"""End-to-end production tests for Frank HF quantizer, streaming loader, vLLM plugin, CLI, and benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

import frank
from frank import (
    FRK1IntegrityError,
    FrankLinear,
    FrankLinearMethod,
    FrankMode,
    FrankQuantizationConfig,
    FrankZipfEmbedding,
    ZipfMCKPLMHead,
    build_serve_plan,
    detect_hf_architecture,
    inspect_frank_dir,
    load_frank_model,
    load_unispec_hot_vocab_ids,
    quantize_hf_model,
    register_vllm_quant,
)
from frank.bench_real_model import benchmark_real_model, discover_local_hf_model
from frank.cli import main as frank_cli_main, serve_main as frank_serve_main
from frank.container import read_frk1_header
from frank.mode_c import quantize_mode_c
from frank.mode_m import quantize_mxfp4, quantize_mxfp6
from frank.mode_n import quantize_int4_uint4b8, quantize_nvfp4
from frank.vllm_quant import reset_registration


def _make_tiny_qwen2(seed: int = 123, tie_word_embeddings: bool = True, inject_k_bias: bool = True) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.float32)
    if inject_k_bias:
        with torch.no_grad():
            # Inject realistic Qwen2.5-style extreme k_proj.bias (+316.0) on layer 0
            model.model.layers[0].self_attn.k_proj.bias.zero_()
            model.model.layers[0].self_attn.k_proj.bias[3] = 316.0
            model.model.layers[0].self_attn.k_proj.bias[19] = -142.5
    model.eval()
    return model


def _make_tiny_llama(seed: int = 456, tie_word_embeddings: bool = False) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = LlamaForCausalLM(cfg).to(torch.float32)
    model.eval()
    return model


class _TinyHybridMoEBlock(nn.Module):
    """Minimal MoE + GDN + shared_expert + hyper_conn block to verify Law 2, Law 5 & ICE5 spine protection."""

    def __init__(self, hidden: int = 64, num_experts: int = 4):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_qkvz = nn.Linear(hidden, hidden, bias=False)
        self.linear_attn.ssm_out = nn.Linear(hidden, hidden, bias=False)
        self.hyper_conn = nn.Linear(hidden, hidden, bias=False)
        self.block_attn_res = nn.Linear(hidden, hidden, bias=False)
        self.block_sparse_moe = nn.Module()
        self.block_sparse_moe.gate = nn.Linear(hidden, num_experts, bias=False)
        self.block_sparse_moe.shared_expert = nn.ModuleDict(
            {"gate_proj": nn.Linear(hidden, hidden, bias=False), "down_proj": nn.Linear(hidden, hidden, bias=False)}
        )
        self.block_sparse_moe.experts = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "gate_proj": nn.Linear(hidden, hidden, bias=False),
                        "up_proj": nn.Linear(hidden, hidden, bias=False),
                        "down_proj": nn.Linear(hidden, hidden, bias=False),
                    }
                )
                for _ in range(num_experts)
            ]
        )


class _TinyHybridMoEModel(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden: int = 64, num_layers: int = 1):
        super().__init__()
        self.config = type(
            "HybridCfg",
            (),
            {
                "model_type": "hybrid_moe",
                "hidden_size": hidden,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": vocab_size,
                "tie_word_embeddings": False,
                "to_dict": lambda self: {
                    "model_type": "hybrid_moe",
                    "hidden_size": hidden,
                    "num_hidden_layers": num_layers,
                    "vocab_size": vocab_size,
                },
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.model.layers = nn.ModuleList([_TinyHybridMoEBlock(hidden=hidden, num_experts=4) for _ in range(num_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            x = blk.input_layernorm(h)
            h = h + blk.linear_attn.ssm_out(blk.linear_attn.in_proj_qkvz(x))
            h = h + 0.05 * blk.hyper_conn(x) + 0.05 * blk.block_attn_res(x)
            # Route through FP32 gate & experts + always-active shared_expert
            g = torch.softmax(blk.block_sparse_moe.gate(h.to(torch.float32)), dim=-1).to(h.dtype)
            e_out = blk.block_sparse_moe.shared_expert["down_proj"](
                torch.sigmoid(blk.block_sparse_moe.shared_expert["gate_proj"](h))
            )
            for i, exp in enumerate(blk.block_sparse_moe.experts):
                e_out = e_out + g[..., i : i + 1] * exp["down_proj"](
                    exp["gate_proj"](h) * torch.sigmoid(exp["up_proj"](h))
                )
            h = h + e_out
        h = self.model.norm(h)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()


class TestFrankLinearAndModules:
    @pytest.mark.parametrize("mode", ["nvfp4", "int4", "mxfp4", "mxfp6", "mode_c"])
    def test_frank_linear_m1_m16_bit_consistent_and_prefill(self, mode: str):
        torch.manual_seed(7)
        w = torch.randn(48, 64, dtype=torch.float32) * 0.25
        bias = torch.randn(48, dtype=torch.float32) * 0.05
        if mode == "nvfp4":
            qt = quantize_nvfp4(w)
        elif mode == "int4":
            qt = quantize_int4_uint4b8(w, group_size=32)
        elif mode == "mxfp4":
            qt = quantize_mxfp4(w, rot_seed=1337)
        elif mode == "mxfp6":
            qt = quantize_mxfp6(w, rot_seed=1337)
        else:
            qt = quantize_mode_c(w, n16=48)

        layer = FrankLinear(qt, bias=bias, use_triton=False)
        x = torch.randn(24, 64, dtype=torch.float32)

        # Law 6: M=1 vs M=8 vs M=16 MUST be bit-exact (0.0 diff)
        y1 = layer(x[0:1])
        y8 = layer(x[0:8])
        y16 = layer(x[0:16])
        assert (y1[0] - y8[0]).abs().max().item() == 0.0
        assert (y1[0] - y16[0]).abs().max().item() == 0.0

        # Prefill M=24 (>16) must closely match M=1
        y24 = layer(x)
        assert (y1[0] - y24[0]).abs().max().item() < 1e-4

        # CUDA Triton path check when CUDA is available
        if torch.cuda.is_available() and mode != "mode_c":
            layer_cu = FrankLinear(qt, bias=bias, use_triton=True).cuda()
            x_cu = x.cuda()
            yc1 = layer_cu(x_cu[0:1])
            yc8 = layer_cu(x_cu[0:8])
            assert (yc1[0] - yc8[0]).abs().max().item() == 0.0
            assert (yc1[0].cpu() - y1[0]).abs().max().item() < 1e-4


class TestHFQuantizeAndStreamingLoader:
    def test_qwen2_online_full_absorb_rv_kbias_unispec_and_generate(self, tmp_path: Path):
        model = _make_tiny_qwen2(seed=101, tie_word_embeddings=True, inject_k_bias=True)
        arch = detect_hf_architecture(model)
        assert arch.model_type == "qwen2"
        assert arch.num_layers == 2
        assert len(arch.fusion_groups) == 4  # 2 layers x (QKV + GateUp)
        assert len(arch.k_proj_biases) == 2
        assert len(arch.vo_pairs) == 2
        assert arch.tie_word_embeddings is True

        # Save UniSpec hot vocab IDs file
        hot_ids_file = tmp_path / "unispec_hot.json"
        pinned_ids = [0, 1, 7, 42, 127, 250]
        hot_ids_file.write_text(json.dumps({"hot_vocab_ids": pinned_ids}), encoding="utf-8")

        # 1. Quantize Path A Online with --absorb-manifold-kv + UniSpec hot vocab
        out_online = tmp_path / "qwen2_nvfp4_online"
        rep = quantize_hf_model(
            model,
            out_online,
            mode="nvfp4",
            calib_mode="online",
            absorb_manifold_kv=True,
            rv_seed=77,
            unispec_hot_vocab=hot_ids_file,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert (out_online / "model.frk1").is_file()
        assert (out_online / "frank_manifest.json").is_file()
        assert (out_online / "config.json").is_file()
        assert rep.absorbed_manifold_rv["enabled"] is True
        assert rep.absorbed_manifold_rv["deleted_online_gemms_per_layer"] == 2
        assert rep.unispec_hot_vocab_count == len(pinned_ids)
        assert len(rep.k_proj_bias_layers) == 2
        assert rep.compression_ratio > 1.5

        cfg_saved = json.loads((out_online / "config.json").read_text(encoding="utf-8"))
        assert cfg_saved["quantization_config"]["quant_method"] == "frank"
        assert cfg_saved["quantization_config"]["absorbed_manifold_rv"] is True

        # 2. Stream-load directly onto target device (zero meta params left)
        load_dev = "cuda" if torch.cuda.is_available() else "cpu"
        loaded = load_frank_model(out_online, device=load_dev, dtype=torch.float32, verify_sha256=True)

        # Verify FrankLinear & ZipfMCKPLMHead & tied FrankZipfEmbedding are live!
        q0 = loaded.model.layers[0].self_attn.q_proj
        k0 = loaded.model.layers[0].self_attn.k_proj
        v0 = loaded.model.layers[0].self_attn.v_proj
        assert isinstance(q0, FrankLinear)
        assert isinstance(k0, FrankLinear)
        assert isinstance(v0, FrankLinear)
        # Law 4: QKV fused group shares ONE identical s_global
        assert q0.fusion_group > 0
        assert q0.fusion_group == k0.fusion_group == v0.fusion_group
        assert q0.s_global == k0.s_global == v0.s_global

        # Verify k_proj.bias (+316.0) preserved exact FP32 & ManifoldKV c_fast metadata exposed
        kb_key = "model.layers.0.self_attn.k_proj.bias"
        assert kb_key in loaded.k_proj_biases
        assert loaded.k_proj_biases[kb_key]["bias_fp32"].dtype == torch.float32
        assert abs(float(loaded.k_proj_biases[kb_key]["bias_fp32"][3].item()) - 316.0) < 1e-5
        assert 3 in loaded.k_proj_biases[kb_key]["peak_channel_indices"]
        assert loaded.absorbed_manifold_rv["enabled"] is True

        # Verify ZipfMCKPLMHead Tier-0 UniSpec pinning & hot-only fast path
        assert isinstance(loaded.lm_head, ZipfMCKPLMHead)
        assert isinstance(loaded.model.embed_tokens, FrankZipfEmbedding)
        t0_set = set(loaded.lm_head.tier0_vocab_ids.tolist())
        assert set(pinned_ids).issubset(t0_set)

        h_probe = torch.randn(2, 64, device=load_dev, dtype=torch.float32)
        hot_logits, hot_ids = loaded.lm_head.forward_hot_only(h_probe)
        full_logits = loaded.lm_head(h_probe)
        assert (hot_logits - full_logits[:, hot_ids]).abs().max().item() < 1e-4

        # Verify row-sparse embed_lookup across Tier 0, Tier 1, AND Tier 2 matches full dequantize exactly!
        all_ids = torch.arange(256, device=load_dev, dtype=torch.long)
        sparse_emb = loaded.lm_head.embed_lookup(all_ids, dtype=torch.float32)
        # Reconstruct full lm_head weight by running identity basis
        eye_h = torch.eye(64, device=load_dev, dtype=torch.float32)
        full_w_t = loaded.lm_head(eye_h)  # [64, 256]
        assert (sparse_emb - full_w_t.T).abs().max().item() < 1e-4

        # Verify forward() and generate() work end-to-end and logits stay finite and close to BF16/FP32 ref
        inp = torch.tensor([[1, 7, 42, 19, 5]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(inp).logits
            q_logits = loaded(inp.to(load_dev)).logits.cpu()
        assert torch.isfinite(q_logits).all()
        cos_sim = torch.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, ref_logits.shape[-1]),
            q_logits.reshape(-1, q_logits.shape[-1]),
            dim=-1,
        ).mean().item()
        assert cos_sim > 0.90, f"Expected high logit cosine similarity after R_v absorption + NVFP4, got {cos_sim}"

        gen_out = loaded.generate(inp.to(load_dev), max_new_tokens=5, do_sample=False)
        assert gen_out.shape == (1, 10)

        # Verify no-zipf-mckp + tie_word_embeddings=True and non-32-multiple hidden_size load cleanly!
        out_no_zipf = tmp_path / "qwen2_tied_no_zipf"
        quantize_hf_model(
            model,
            out_no_zipf,
            mode="nvfp4",
            use_zipf_mckp=False,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        loaded_nz = load_frank_model(out_no_zipf, device="cpu", dtype=torch.float32, verify_sha256=True)
        assert isinstance(loaded_nz.lm_head, FrankLinear)
        assert loaded_nz.lm_head.mode == FrankMode.FP8_BLK128
        with torch.no_grad():
            nz_logits = loaded_nz(inp).logits
        assert torch.isfinite(nz_logits).all()
        nz_gen = loaded_nz.generate(inp, max_new_tokens=3, do_sample=False)
        assert nz_gen.shape == (1, 8)

        # Non-32-multiple hidden_size=48 with tie_word_embeddings=True
        torch.manual_seed(77)
        cfg_48 = Qwen2Config(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_key_value_heads=1,
            max_position_embeddings=256,
            tie_word_embeddings=True,
        )
        m48 = Qwen2ForCausalLM(cfg_48).to(torch.float32).eval()
        out_48 = tmp_path / "qwen2_h48_tied"
        quantize_hf_model(m48, out_48, mode="nvfp4", device="cpu", dtype=torch.float32, verbose=False)
        loaded_48 = load_frank_model(out_48, device="cpu", dtype=torch.float32, verify_sha256=True)
        with torch.no_grad():
            out48 = loaded_48(torch.tensor([[1, 2, 3]], dtype=torch.long)).logits
        assert torch.isfinite(out48).all()

        # 3. Verify Path B Full Calibration (Schur Replay + Qronos + row_fisher + +0 B Forward-KL polish)
        out_full = tmp_path / "qwen2_nvfp4_full"
        calib_ids = torch.randint(0, 256, (3, 24), dtype=torch.long)
        rep_full = quantize_hf_model(
            model,
            out_full,
            mode="nvfp4",
            calib_mode="full",
            calib_input_ids=calib_ids,
            polish_steps=12,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep_full.polish_result is not None
        assert rep_full.polish_result.extra_bytes_added == 0
        assert rep_full.polish_result.final_loss <= rep_full.polish_result.initial_loss + 1e-5
        loaded_full = load_frank_model(out_full, device="cpu", dtype=torch.float32, verify_sha256=True)
        with torch.no_grad():
            out_l = loaded_full(inp).logits
        assert torch.isfinite(out_l).all()

    @pytest.mark.parametrize("mode", ["int4", "mxfp4", "mxfp6"])
    def test_llama_modes_end_to_end_streaming_load(self, tmp_path: Path, mode: str):
        model = _make_tiny_llama(seed=202, tie_word_embeddings=False)
        out_dir = tmp_path / f"llama_{mode}"
        rep = quantize_hf_model(
            model,
            out_dir,
            mode=mode,
            calib_mode="online",
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep.byte_report.total_counted_bytes > 0
        loaded = load_frank_model(out_dir, device="cpu", dtype=torch.float32, verify_sha256=True)
        inp = torch.tensor([[3, 12, 55, 9]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(inp).logits
            q_logits = loaded(inp).logits
        assert torch.isfinite(q_logits).all()
        cos = torch.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, 256), q_logits.reshape(-1, 256), dim=-1
        ).mean().item()
        assert cos > 0.90

    def test_llama_nonstandard_head_dim_and_absorb_rv(self, tmp_path: Path):
        torch.manual_seed(303)
        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,  # 4 * 32 = 128 != hidden_size (64)
            max_position_embeddings=512,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(cfg).to(torch.float32).eval()
        out_dir = tmp_path / "llama_nvfp4_rv"
        rep = quantize_hf_model(
            model,
            out_dir,
            mode="nvfp4",
            calib_mode="online",
            absorb_manifold_kv=True,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep.absorbed_manifold_rv["enabled"] is True
        assert rep.absorbed_manifold_rv["head_dim"] == 32
        assert len(rep.absorbed_manifold_rv["layers"]) == 2
        load_dev = "cuda" if torch.cuda.is_available() else "cpu"
        loaded = load_frank_model(out_dir, device=load_dev, dtype=torch.float32, verify_sha256=True)
        inp = torch.tensor([[1, 5, 19, 44]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(inp).logits
            q_logits = loaded(inp.to(load_dev)).logits.cpu()
        assert torch.isfinite(q_logits).all()
        cos = torch.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, 256), q_logits.reshape(-1, 256), dim=-1
        ).mean().item()
        assert cos > 0.90
        gen = loaded.generate(inp.to(load_dev), max_new_tokens=4, do_sample=False)
        assert gen.shape == (1, 8)

    def test_hybrid_moe_gdn_law2_law5_and_feed_calib(self, tmp_path: Path):
        torch.manual_seed(99)
        model = _TinyHybridMoEModel(vocab_size=128, hidden=64)
        arch = detect_hf_architecture(model)
        assert arch.is_moe is True
        assert arch.is_hybrid_gdn is True
        assert "model.layers.0.block_sparse_moe.gate" in arch.moe_routers
        assert len(arch.gdn_protected_modules) == 2

        out_dir = tmp_path / "hybrid_moe"
        calib_ids = torch.randint(0, 128, (3, 20), dtype=torch.long)
        rep = quantize_hf_model(
            model,
            out_dir,
            mode="nvfp4",
            calib_mode="full",
            calib_input_ids=calib_ids,
            allow_cold_mode_c=True,
            hot_expert_fraction=0.5,
            max_batch_m=16,
            polish_steps=5,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep.feed_reports_count >= 1

        # Inspect FRK1 tensor records directly: verify router=FP32, GDN>=FP8, cold experts=MODE_C_SLAB
        header, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
        by_name = {t["name"]: t for t in header["tensors"]}
        assert by_name["model.layers.0.block_sparse_moe.gate.weight"]["extra_meta"]["role"] == "fp32_router"
        assert by_name["model.layers.0.block_sparse_moe.gate.weight"]["blobs"][0]["dtype"] == "float32"
        assert by_name["model.layers.0.linear_attn.ssm_out.weight"]["mode"] == int(FrankMode.FP8_BLK128)
        assert by_name["model.layers.0.linear_attn.ssm_out.weight"]["extra_meta"]["role"] == "gdn_fp8_ef"
        # 50% hot -> NVFP4, 50% cold (ranked by Fisher/RMS importance) -> MODE_C_SLAB (Law 2)
        exp_modes = [
            by_name[f"model.layers.0.block_sparse_moe.experts.{i}.gate_proj.weight"]["mode"]
            for i in range(4)
        ]
        assert exp_modes.count(int(FrankMode.MODE_N_NVFP4)) == 2
        assert exp_modes.count(int(FrankMode.MODE_C_SLAB)) == 2

    def test_frk1_tamper_rejected_by_loader_and_inspect(self, tmp_path: Path):
        model = _make_tiny_qwen2(seed=7)
        out_dir = tmp_path / "tamper_test"
        quantize_hf_model(model, out_dir, mode="int4", calib_mode="online", device="cpu", verbose=False)

        frk1_path = out_dir / "model.frk1"
        raw = bytearray(frk1_path.read_bytes())
        raw[-17] ^= 0xFF
        frk1_path.write_bytes(bytes(raw))

        with pytest.raises(FRK1IntegrityError):
            load_frank_model(out_dir, device="cpu", verify_sha256=True)
        assert frank_cli_main(["inspect", str(out_dir)]) == 1

    def test_unispec_hot_vocab_file_formats_and_edge_cases(self, tmp_path: Path):
        txt_p = tmp_path / "ids.txt"
        txt_p.write_text("# comment\n5\n-1\n5\n9999\n12\n", encoding="utf-8")
        assert load_unispec_hot_vocab_ids(txt_p, vocab_size=256) == [5, 12]

        pt_p = tmp_path / "ids.pt"
        torch.save(torch.tensor([3, 8, 3, 500]), pt_p)
        assert load_unispec_hot_vocab_ids(pt_p, vocab_size=256) == [3, 8]

        with pytest.raises(FileNotFoundError):
            load_unispec_hot_vocab_ids(tmp_path / "missing.json", vocab_size=256)


class TestVLLMPluginAndCLI:
    def test_vllm_quant_config_and_linear_method_graceful_without_vllm(self):
        reset_registration()
        res = register_vllm_quant()
        assert res.method_name == "frank"
        # Whether vLLM is installed or not, register() MUST NOT raise!
        assert isinstance(res.vllm_available, bool)

        cfg = FrankQuantizationConfig.from_config(
            {
                "quantization_config": {
                    "quant_method": "frank",
                    "mode": "MODE_N_NVFP4",
                    "absorbed_manifold_rv": True,
                }
            }
        )
        assert cfg.get_name() == "frank"
        assert cfg.mode == FrankMode.MODE_N_NVFP4
        assert cfg.absorbed_manifold_rv is True
        assert "frank_manifest.json" in cfg.get_config_filenames()

        # Law 5 protection: router & lm_head must NOT get quantized
        lin_router = nn.Linear(64, 8, bias=False)
        lin_proj = nn.Linear(64, 32, bias=False)
        assert not isinstance(cfg.get_quant_method(lin_router, "model.layers.0.mlp.router"), FrankLinearMethod)
        assert not isinstance(cfg.get_quant_method(lin_proj, "lm_head"), FrankLinearMethod)

        method = cfg.get_quant_method(lin_proj, "model.layers.0.self_attn.q_proj")
        assert isinstance(method, FrankLinearMethod)

        # Full lifecycle: create_weights -> load BF16 -> process_weights_after_loading -> apply (M=1, M=8, M=24)
        holder = nn.Module()
        method.create_weights(
            holder,
            input_size_per_partition=64,
            output_partition_sizes=[32],
            input_size=64,
            output_size=32,
            params_dtype=torch.bfloat16,
        )
        with torch.no_grad():
            holder.weight.copy_(torch.randn(32, 64, dtype=torch.bfloat16) * 0.2)
        method.process_weights_after_loading(holder)
        assert not hasattr(holder, "weight")  # BF16 freed!
        assert hasattr(holder, "frank_w_packed")

        x = torch.randn(24, 64, dtype=torch.bfloat16)
        y1 = method.apply(holder, x[0:1])
        y8 = method.apply(holder, x[0:8])
        y24 = method.apply(holder, x)
        assert (y1[0] - y8[0]).abs().max().item() == 0.0  # Law 6 bit-consistent verify!
        assert (y1[0].float() - y24[0].float()).abs().max().item() < 1e-2

    def test_cli_quantize_inspect_and_frank_serve_dry_run(self, tmp_path: Path, capsys):
        # Save a tiny HF model to disk so `frank quantize <path>` runs end-to-end
        src_dir = tmp_path / "tiny_qwen2_hf"
        model = _make_tiny_qwen2(seed=33)
        model.save_pretrained(src_dir)

        out_dir = tmp_path / "tiny_qwen2_frk1"
        rc = frank_cli_main(
            [
                "quantize",
                str(src_dir),
                "--out",
                str(out_dir),
                "--mode-n",
                "nvfp4",
                "--calib-mode",
                "online",
                "--absorb-manifold-kv",
                "--device",
                "cpu",
            ]
        )
        assert rc == 0

        # `frank inspect --json` verifies SHA-256, all 6 laws, R141, and B=16/32/64 @ 128K..900K
        rc_i = frank_cli_main(["inspect", str(out_dir), "--json"])
        assert rc_i == 0
        out_txt = capsys.readouterr().out
        # Last JSON blob from inspect
        json_start = out_txt.find("{")
        info = json.loads(out_txt[json_start:])
        assert info["sha256_verified"] is True
        assert info["all_6_laws_verified"] is True
        assert info["r141_verified"] is True
        assert info["absorbed_manifold_rv"]["enabled"] is True
        combos = {(r["batch_size"], r["context_len"]) for r in info["unified_vram_budgets"]}
        assert combos == {(16, 131072), (16, 900000), (32, 131072), (32, 900000), (64, 131072), (64, 900000)}

        # `frank-serve --profile agent-parallel-longctx --dry-run` wires all 3 layers!
        env_vars, vllm_argv, summary = build_serve_plan(
            str(out_dir),
            profile="agent-parallel-longctx",
            extra_vllm_args=["--port", "8088"],
        )
        assert "--quantization" in vllm_argv and "frank" in vllm_argv
        assert "--kv-cache-dtype" in vllm_argv and "manifold_4b_s4d2b" in vllm_argv
        assert env_vars["MANIFOLD_KV"] == "manifold_4b_s4d2b"
        assert env_vars["MANIFOLD_KV_PROFILE"] == "agent-parallel-longctx"
        assert env_vars["MANIFOLD_KV_ABSORBED_RV"] == "1"
        assert env_vars["UNISPEC_PROFILE"] == "agent-parallel"
        assert "--port" in vllm_argv and "8088" in vllm_argv

        rc_s = frank_serve_main([str(out_dir), "--profile", "agent-parallel-longctx", "--dry-run"])
        assert rc_s == 0
        serve_line = capsys.readouterr().out
        assert "MANIFOLD_KV_ABSORBED_RV=1" in serve_line
        assert "UNISPEC_PROFILE=agent-parallel" in serve_line
        assert "--quantization frank" in serve_line

        # Without absorption, MANIFOLD_KV_ABSORBED_RV must NOT be set
        out_no_abs = tmp_path / "tiny_qwen2_no_abs"
        quantize_hf_model(model, out_no_abs, mode="int4", absorb_manifold_kv=False, device="cpu", verbose=False)
        env2, _, _ = build_serve_plan(str(out_no_abs), profile="agent-parallel-longctx")
        assert "MANIFOLD_KV_ABSORBED_RV" not in env2


class TestRealModelBenchmarkHarness:
    def test_benchmark_real_model_on_tiny_qwen2_all_methods(self, tmp_path: Path):
        model = _make_tiny_qwen2(seed=55)
        rep = benchmark_real_model(
            model,
            methods=(
                "frank_lossless_max",
                "frank_near_lossless",
                "frank_int4",
                "frank_nvfp4",
                "frank_mxfp4",
                "rtn_int4",
                "rtn_nvfp4",
                "fp8",
            ),
            calib_mode="online",
            num_turns=10,
            tokens_per_turn=6,
            decode_steps=4,
            device="cpu",
            dtype=torch.float32,
            work_dir=tmp_path / "bench_work",
        )
        assert rep["num_turns"] == 10
        by_m = {r["method"]: r for r in rep["results"]}
        assert set(by_m.keys()) == {
            "bf16_ref",
            "frank_lossless_max",
            "frank_near_lossless",
            "frank_int4",
            "frank_nvfp4",
            "frank_mxfp4",
            "rtn_int4",
            "rtn_nvfp4",
            "fp8",
        }
        for name, r in by_m.items():
            assert r["disk_bytes"] > 0
            assert r["vram_bytes"] > 0
            assert r["decode_tok_s"] > 0
            assert "decode_cuda_graph_tok_s" in r
            assert 0.0 <= r["top1_match_rate"] <= 1.0
            assert 0.0 <= r["tool_arg_flip_rate"] <= 1.0
            assert r["mean_kl"] >= 0.0
            assert 0.0 <= r["mean_tv"] <= r["cvar_10pct_tv"] <= r["cvar_1pct_tv"] <= 1.0
            assert r["answer_nats"] >= 0.0 and 0.0 < r["survival_prob"] <= 1.0
            assert 0.0 <= r["confident_flip_rate"] <= 1.0
            assert 0.0 <= r["preserved_continuations"] <= 1.0
            assert r["geomean_ldd"] is not None and r["geomean_ldd"] >= 0.0
            assert r["frac_ldd_lt_1"] is not None and 0.0 <= r["frac_ldd_lt_1"] <= 1.0
            assert isinstance(r["bootstrap_se"], dict) and "mean_tv" in r["bootstrap_se"]
        assert "bf16_batch_vs_decode_noise_floor" in rep
        nf = rep["bf16_batch_vs_decode_noise_floor"]
        assert nf["num_positions"] > 0 and 0.0 <= nf["mean_tv"] <= 1.0
        # Frank NVFP4 (4/6 + +/-2 ULP + protected lm_head) should beat or match naive RTN NVFP4 on KL
        assert by_m["frank_nvfp4"]["mean_kl"] <= by_m["rtn_nvfp4"]["mean_kl"] + 0.05
        # lossless-max should achieve lower or equal KL than naive RTN INT4
        assert by_m["frank_lossless_max"]["mean_kl"] <= by_m["rtn_int4"]["mean_kl"] + 0.05

        # Auto-discovery helper should run safely without raising
        found = discover_local_hf_model()
        assert found is None or isinstance(found, Path)


class TestKIndexEmpiricalGuardsAndEngramMmap:
    def test_w4a4_ptq_cliff_blocked_and_gated_to_native_qat(self, tmp_path: Path):
        from frank import NonCompositionLawError

        model = _make_tiny_qwen2(seed=71)
        # PTQ W4A4 (nvfp4/mxfp4 activations without native_qat=True) MUST be rejected!
        with pytest.raises(NonCompositionLawError) as exc_info:
            quantize_hf_model(
                model,
                tmp_path / "bad_w4a4",
                mode="nvfp4",
                act_quant="nvfp4",
                native_qat=False,
                device="cpu",
                verbose=False,
            )
        assert exc_info.value.law_id == 6

        # Native QAT checkpoint explicitly unlocks W4A4
        rep = quantize_hf_model(
            model,
            tmp_path / "ok_qat_w4a4",
            mode="nvfp4",
            act_quant="nvfp4",
            native_qat=True,
            device="cpu",
            verbose=False,
        )
        assert rep.manifest["act_quant"] == "nvfp4"
        assert rep.manifest["native_qat"] is True

    def test_attention_precision_elevation_mxfp6_and_fp8(self, tmp_path: Path):
        model = _make_tiny_qwen2(seed=72)
        out_elev = tmp_path / "attn_elev"
        quantize_hf_model(
            model,
            out_elev,
            mode="nvfp4",
            attn_precision="elevated",
            device="cpu",
            verbose=False,
        )
        loaded = load_frank_model(out_elev, device="cpu", dtype=torch.float32)
        # Attention q/k/v/o elevated to MXFP6 (6.25 bpw), MLP stays Mode-N NVFP4 (4.50 bpw)!
        assert loaded.model.layers[0].self_attn.q_proj.mode == FrankMode.MODE_M_MXFP6_H32
        assert loaded.model.layers[0].self_attn.o_proj.mode == FrankMode.MODE_M_MXFP6_H32
        assert loaded.model.layers[0].mlp.gate_proj.mode == FrankMode.MODE_N_NVFP4
        assert loaded.model.layers[0].mlp.down_proj.mode == FrankMode.MODE_N_NVFP4

        # FP8 elevation option
        out_fp8 = tmp_path / "attn_fp8"
        quantize_hf_model(
            model,
            out_fp8,
            mode="int4",
            attn_precision="fp8",
            device="cpu",
            verbose=False,
        )
        loaded_fp8 = load_frank_model(out_fp8, device="cpu", dtype=torch.float32)
        assert loaded_fp8.model.layers[0].self_attn.q_proj.mode == FrankMode.FP8_BLK128
        assert loaded_fp8.model.layers[0].mlp.gate_proj.mode == FrankMode.MODE_N_INT4_G128

    def test_engram_ple_4bit_quantize_and_zero_vram_host_mmap(self, tmp_path: Path):
        from frank import FrankHostMmapEmbedding

        torch.manual_seed(73)
        model = _make_tiny_qwen2(seed=73)
        # Attach a realistic Engram/PLE lookup table to the HF model
        engram_tbl = nn.Embedding(512, 64)
        model.model.engram_tables = engram_tbl

        arch = detect_hf_architecture(model)
        assert "model.engram_tables" in arch.engram_ple_modules

        out_dir = tmp_path / "qwen2_engram"
        rep = quantize_hf_model(model, out_dir, mode="nvfp4", device="cpu", verbose=False)
        assert "model.engram_tables.weight" in rep.manifest["engram_ple_tables"]

        # Verify FRK1 stored Engram as 4-bit (~3.5x smaller than BF16) with 4 KiB alignment
        header, payload_start, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
        engram_rec = next(t for t in header["tensors"] if t["name"] == "model.engram_tables.weight")
        assert engram_rec["extra_meta"]["role"] == "engram_ple_4bit_mmap"
        assert engram_rec["extra_meta"]["policy"] == "gaterq_x2_non_zipf"
        assert engram_rec["extra_meta"]["zipf_tiering_forbidden"] is True
        assert engram_rec["extra_meta"]["host_mmap_eligible"] is True
        assert rep.manifest["post_weight_quant_kv_calib_required"] is True
        assert rep.manifest["a8_activation_policy"] == {"dense": "dynamic_group_128", "moe": "dynamic_token"}
        wp_blob = next(b for b in engram_rec["blobs"] if b["name"] == "w_packed")
        ws_blob = next(b for b in engram_rec["blobs"] if b["name"] == "w_scales")
        assert (payload_start + wp_blob["rel_offset"]) % 4096 == 0
        bf16_engram_bytes = 512 * 64 * 2
        quant_engram_bytes = wp_blob["nbytes"] + ws_blob["nbytes"]
        assert bf16_engram_bytes / quant_engram_bytes >= 3.4

        # Mount via FrankHostMmapEmbedding directly from FRK1 -> 0 GPU bytes, accurate row lookup!
        mmap_mod = FrankHostMmapEmbedding(
            frk1_path=out_dir / "model.frk1",
            w_packed_abs_offset=payload_start + wp_blob["rel_offset"],
            w_packed_nbytes=wp_blob["nbytes"],
            w_scales_abs_offset=payload_start + ws_blob["rel_offset"],
            w_scales_nbytes=ws_blob["nbytes"],
            num_embeddings=512,
            embedding_dim=64,
            group_size=engram_rec["group_size"],
            dtype=torch.float32,
        )
        try:
            assert sum(p.numel() for p in mmap_mod.parameters()) == 0
            assert sum(b.numel() for b in mmap_mod.buffers()) == 0
            q_ids = torch.tensor([[0, 17, 255, 511]], dtype=torch.long)
            if torch.cuda.is_available():
                q_ids = q_ids.cuda()
            got = mmap_mod(q_ids)
            assert got.device == q_ids.device
            ref = engram_tbl(q_ids.cpu())
            cos = torch.nn.functional.cosine_similarity(got.cpu().reshape(-1, 64), ref.reshape(-1, 64), dim=-1).mean().item()
            assert cos > 0.99
        finally:
            mmap_mod.close()


class TestQualityPresets:
    @pytest.mark.parametrize("arch_kind", ["qwen2", "llama"])
    def test_preset_bpw_and_kl_mse_ordering_cpu(self, tmp_path: Path, arch_kind: str):
        """Verify strict bpw & near-lossless MSE/KL ordering: lossless-max < near-lossless < balanced < max-compress."""
        import torch.nn.functional as F

        torch.manual_seed(808 if arch_kind == "qwen2" else 909)
        if arch_kind == "qwen2":
            cfg = Qwen2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                tie_word_embeddings=True,
            )
            model = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
        else:
            cfg = LlamaConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                max_position_embeddings=256,
                tie_word_embeddings=True,
            )
            model = LlamaForCausalLM(cfg).to(torch.float32).eval()

        eval_ids = torch.randint(0, 256, (2, 16), dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(eval_ids).logits
            ref_log_p = F.log_softmax(ref_logits, dim=-1)
            ref_p = ref_log_p.exp()

        presets = ("lossless-max", "near-lossless", "balanced", "max-compress")
        stats = {}
        for p_name in presets:
            out_p = tmp_path / f"{arch_kind}_{p_name}"
            rep = quantize_hf_model(
                model,
                out_p,
                preset=p_name,
                calib_input_ids=eval_ids,
                polish_steps=10,
                device="cpu",
                dtype=torch.float32,
                verbose=False,
            )
            loaded = load_frank_model(out_p, device="cpu", dtype=torch.float32, verify_sha256=True)
            with torch.no_grad():
                q_logits = loaded(eval_ids).logits
                q_log_p = F.log_softmax(q_logits, dim=-1)
            mse = float((ref_logits - q_logits).pow(2).mean().item())
            kl = float((ref_p * (ref_log_p - q_log_p)).sum(dim=-1).mean().clamp(min=0.0).item())
            stats[p_name] = {
                "bpw": rep.byte_report.payload_plus_scales_bpw,
                "eff_bpw": rep.byte_report.effective_bpw,
                "bytes": rep.byte_report.total_counted_bytes,
                "mse": mse,
                "kl": kl,
                "loaded": loaded,
                "rep": rep,
            }

        # Exact bpw / size ordering: lossless-max > near-lossless > balanced > max-compress
        assert stats["lossless-max"]["bpw"] > stats["near-lossless"]["bpw"]
        assert stats["near-lossless"]["bpw"] > stats["balanced"]["bpw"]
        assert stats["balanced"]["bpw"] > stats["max-compress"]["bpw"]

        # Exact near-lossless MSE & KL ordering: lossless-max < near-lossless < balanced < max-compress
        assert stats["lossless-max"]["mse"] < stats["near-lossless"]["mse"]
        assert stats["near-lossless"]["mse"] < stats["balanced"]["mse"]
        assert stats["balanced"]["mse"] < stats["max-compress"]["mse"]

        assert stats["lossless-max"]["kl"] < stats["near-lossless"]["kl"]
        assert stats["near-lossless"]["kl"] < stats["balanced"]["kl"]
        assert stats["balanced"]["kl"] < stats["max-compress"]["kl"]

        # Verify exact per-layer mode contracts for lossless-max & near-lossless
        lm_max = stats["lossless-max"]["loaded"]
        assert lm_max.model.layers[0].self_attn.q_proj.mode == FrankMode.FP8_BLK128
        assert lm_max.model.layers[1].mlp.gate_proj.mode == FrankMode.MODE_M_MXFP6_H32
        assert lm_max.lm_head.n_tier0 == 256 and lm_max.lm_head.n_tier1 == 0 and lm_max.lm_head.n_tier2 == 0

        nl = stats["near-lossless"]["loaded"]
        assert nl.model.layers[0].self_attn.q_proj.mode == FrankMode.FP8_BLK128
        # L0 & last layer (L3) MLP elevated to MXFP6; interior L1/L2 gate_proj stay Mode-N NVFP4
        assert nl.model.layers[0].mlp.gate_proj.mode == FrankMode.MODE_M_MXFP6_H32
        assert nl.model.layers[3].mlp.gate_proj.mode == FrankMode.MODE_M_MXFP6_H32
        assert nl.model.layers[1].mlp.gate_proj.mode == FrankMode.MODE_N_NVFP4
        assert nl.model.layers[2].mlp.gate_proj.mode == FrankMode.MODE_N_NVFP4
        # At least one interior down_proj elevated to MXFP6 via Fisher-top selection
        mid_down_modes = {nl.model.layers[1].mlp.down_proj.mode, nl.model.layers[2].mlp.down_proj.mode}
        assert FrankMode.MODE_M_MXFP6_H32 in mid_down_modes
        # Zero Mode-C tail in lm_head + Path B +0 B Forward-KL polish executed
        assert nl.lm_head.n_tier2 == 0
        assert stats["near-lossless"]["rep"].polish_result is not None
        assert stats["near-lossless"]["rep"].polish_result.extra_bytes_added == 0

        mc = stats["max-compress"]["loaded"]
        assert mc.model.layers[0].self_attn.q_proj.mode == FrankMode.MODE_M_MXFP4_H32
        assert mc.model.layers[1].mlp.gate_proj.mode == FrankMode.MODE_M_MXFP4_H32

    def test_presets_moe_cold_expert_routing_and_cli(self, tmp_path: Path, capsys):
        torch.manual_seed(42)
        moe = _TinyHybridMoEModel(vocab_size=128, hidden=64, num_layers=2)
        calib_ids = torch.randint(0, 128, (2, 12), dtype=torch.long)

        # lossless-max:
        #   - ICE5 spine protected: shared_expert >= FP8, hyper_conn/block_attn_res >= BF16/FP8,
        #     linear_attn >= FP8, Layer-0 MoE gate_proj/up_proj elevated (MXFP6, never 4b/Mode-C)!
        #   - Deeper Layer-1 cold MoE experts -> NVFP4 (never Mode-C), hot experts -> MXFP6
        out_lm = tmp_path / "moe_lossless_max"
        quantize_hf_model(moe, out_lm, preset="lossless-max", device="cpu", verbose=False)
        h_lm, _, _ = read_frk1_header(out_lm / "model.frk1", verify_sha256=True)
        m_lm = {t["name"]: t["mode"] for t in h_lm["tensors"]}
        roles_lm = {t["name"]: t.get("extra_meta", {}).get("role", "") for t in h_lm["tensors"]}
        assert m_lm["model.layers.0.block_sparse_moe.shared_expert.gate_proj.weight"] == int(FrankMode.FP8_BLK128)
        assert roles_lm["model.layers.0.hyper_conn.weight"] == "hyper_conn_bf16_protected"
        assert roles_lm["model.layers.0.block_attn_res.weight"] == "hyper_conn_bf16_protected"
        assert m_lm["model.layers.0.linear_attn.in_proj_qkvz.weight"] == int(FrankMode.FP8_BLK128)
        assert m_lm["model.layers.0.block_sparse_moe.experts.0.gate_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)
        assert m_lm["model.layers.0.block_sparse_moe.experts.3.gate_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)
        assert m_lm["model.layers.0.block_sparse_moe.experts.3.up_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)
        l1_lm_modes = [m_lm[f"model.layers.1.block_sparse_moe.experts.{i}.gate_proj.weight"] for i in range(4)]
        assert int(FrankMode.MODE_M_MXFP6_H32) in l1_lm_modes
        assert int(FrankMode.MODE_N_NVFP4) in l1_lm_modes
        assert set(l1_lm_modes) == {int(FrankMode.MODE_M_MXFP6_H32), int(FrankMode.MODE_N_NVFP4)}

        # near-lossless: Layer-0 MoE gate/up elevated (MXFP6), shared_expert FP8, Layer-1 cold MoE -> MXFP4
        out_nl = tmp_path / "moe_near_lossless"
        quantize_hf_model(moe, out_nl, preset="near-lossless", calib_input_ids=calib_ids, polish_steps=4, device="cpu", verbose=False)
        h_nl, _, _ = read_frk1_header(out_nl / "model.frk1", verify_sha256=True)
        m_nl = {t["name"]: t["mode"] for t in h_nl["tensors"]}
        assert m_nl["model.layers.0.block_sparse_moe.shared_expert.gate_proj.weight"] == int(FrankMode.FP8_BLK128)
        assert m_nl["model.layers.0.block_sparse_moe.experts.3.gate_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)
        assert m_nl["model.layers.0.block_sparse_moe.experts.3.up_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)
        l1_nl_modes = [m_nl[f"model.layers.1.block_sparse_moe.experts.{i}.gate_proj.weight"] for i in range(4)]
        assert int(FrankMode.MODE_M_MXFP4_H32) in l1_nl_modes

        # max-compress: Layer-1 cold MoE experts -> Mode-C 0x3600 slab; shared_expert never Mode-C!
        out_mc = tmp_path / "moe_max_compress"
        quantize_hf_model(moe, out_mc, preset="max-compress", device="cpu", verbose=False)
        h_mc, _, _ = read_frk1_header(out_mc / "model.frk1", verify_sha256=True)
        m_mc = {t["name"]: t["mode"] for t in h_mc["tensors"]}
        l1_mc_modes = [m_mc[f"model.layers.1.block_sparse_moe.experts.{i}.gate_proj.weight"] for i in range(4)]
        assert int(FrankMode.MODE_C_SLAB) in l1_mc_modes
        assert m_mc["model.layers.0.block_sparse_moe.shared_expert.gate_proj.weight"] == int(FrankMode.MODE_M_MXFP6_H32)

        # CLI `frank quantize --preset near-lossless --calib-data <traces.jsonl>` + online warning check
        src_dir = tmp_path / "qwen2_cli_src"
        _make_tiny_qwen2(seed=11).save_pretrained(src_dir)
        calib_jsonl = tmp_path / "reasoning_traces.jsonl"
        calib_jsonl.write_text(
            json.dumps({"text": '{"tool":"read_file","arguments":{"path":"/src/app.py","readonly":true}}'}) + "\n"
            + json.dumps({"messages": [{"role": "user", "content": "Solve step by step"}, {"role": "assistant", "content": "Step 1: verify invariants."}]}) + "\n",
            encoding="utf-8",
        )
        calib_txt = tmp_path / "reasoning_traces.txt"
        calib_txt.write_text("Trace one: inspect invariants.\n\nTrace two: verify tool arguments.\n", encoding="utf-8")

        from frank import load_calib_texts_from_file

        assert len(load_calib_texts_from_file(calib_jsonl)) == 2
        assert len(load_calib_texts_from_file(calib_txt)) == 2

        out_cli = tmp_path / "qwen2_cli_nl"
        rc = frank_cli_main(
            [
                "quantize",
                str(src_dir),
                "--out",
                str(out_cli),
                "--preset",
                "near-lossless",
                "--calib-data",
                str(calib_jsonl),
                "--calib-samples",
                "2",
                "--calib-seq-len",
                "16",
                "--polish-steps",
                "5",
                "--device",
                "cpu",
            ]
        )
        assert rc == 0
        rc_i = frank_cli_main(["inspect", str(out_cli), "--json"])
        assert rc_i == 0
        out_txt = capsys.readouterr().out
        info = json.loads(out_txt[out_txt.find("{") :])
        assert info["preset"] == "near-lossless"
        assert info["calib_mode"] == "full"
        assert info["sha256_verified"] is True
        assert info["all_6_laws_verified"] is True

        # Online mode (no calibration/imatrix) must emit an explicit UserWarning for long-horizon reasoning
        with pytest.warns(UserWarning, match="zero-calibration '--calib-mode online'"):
            quantize_hf_model(
                _make_tiny_qwen2(seed=12),
                tmp_path / "online_warn_check",
                mode="int4",
                calib_mode="online",
                device="cpu",
                verbose=False,
            )


class TestNativeQuantizedCheckpoints:
    @staticmethod
    def _quantize_to_block_fp8(w: torch.Tensor, blk: tuple[int, int] = (32, 32)):
        n, k = w.shape
        bn, bk = blk
        nb = (n + bn - 1) // bn
        kb = (k + bk - 1) // bk
        wf = w.detach().to(torch.float32)
        scales = torch.empty((nb, kb), dtype=torch.float32)
        out_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn)
        for i in range(nb):
            r0, r1 = i * bn, min((i + 1) * bn, n)
            for j in range(kb):
                c0, c1 = j * bk, min((j + 1) * bk, k)
                sub = wf[r0:r1, c0:c1]
                sc = float(sub.abs().max().item()) / 448.0
                sc = max(sc, 1e-8)
                scales[i, j] = sc
                out_fp8[r0:r1, c0:c1] = (sub / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return out_fp8, scales

    def test_detect_and_dequant_native_fp8_block_and_passthrough(self, tmp_path: Path):
        from frank import dequantize_native_fp8_block, detect_native_quantization

        # 1. Non-divisible arbitrary block_size (64, 128) exactness check
        torch.manual_seed(17)
        w_arb = torch.randn(130, 192, dtype=torch.float32) * 0.5
        w_fp8_arb, sc_arb = self._quantize_to_block_fp8(w_arb, blk=(64, 128))
        w_deq = dequantize_native_fp8_block(w_fp8_arb, sc_arb, block_size=(64, 128))
        assert w_deq.shape == (130, 192)
        assert (w_deq - w_arb).abs().max().item() < 0.08

        # 2. Build a native Block-FP8 Qwen2 model (with float8_e4m3fn weights + weight_scale_inv)
        model = _make_tiny_qwen2(seed=44, tie_word_embeddings=True, inject_k_bias=True)
        model.config.quantization_config = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [32, 32],
        }
        orig_attn_deq = {}
        for mod_name, mod in list(model.named_modules()):
            if isinstance(mod, nn.Linear) and mod_name != "lm_head":
                wf8, sc_inv = self._quantize_to_block_fp8(mod.weight.data, blk=(32, 32))
                if mod_name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")):
                    orig_attn_deq[mod_name] = dequantize_native_fp8_block(wf8, sc_inv, block_size=(32, 32))
                mod.weight = nn.Parameter(wf8, requires_grad=False)
                mod.register_buffer("weight_scale_inv", sc_inv)

        info = detect_native_quantization(model)
        assert info.kind == "native_fp8_block"
        assert info.is_native_fp8 is True
        assert info.is_native_fp4_qat is False
        assert info.weight_block_size == (32, 32)
        assert len(info.native_fp8_weights) == 14  # 2 layers x 7 linears

        # 3. Quantize native FP8 model with `near-lossless` (online for speed):
        #    Attention q/k/v/o MUST pass through bit-exact (0.0 diff, ZERO double-quant!)
        #    while MLP is cleanly dequantized on-the-fly and compressed to Frank!
        out_dir = tmp_path / "native_fp8_to_frank"
        rep = quantize_hf_model(
            model,
            out_dir,
            preset="near-lossless",
            calib_mode="online",
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep.skipped is False
        assert rep.native_quantization["kind"] == "native_fp8_block"

        header, _, _ = read_frk1_header(out_dir / "model.frk1", verify_sha256=True)
        by_name = {t["name"]: t for t in header["tensors"]}
        assert by_name["model.layers.0.self_attn.q_proj.weight"]["extra_meta"]["storage"] == "fp8_block"
        assert by_name["model.layers.0.self_attn.q_proj.weight"]["extra_meta"]["passthrough"] is True
        assert by_name["model.layers.1.mlp.gate_proj.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
        # Ensure stray weight_scale_inv tensors were NOT duplicated as raw records
        assert not any(k.endswith("weight_scale_inv") for k in by_name)

        # Load back & verify 0.0 exact diff on pass-through FP8 attention weights + live generate()
        loaded = load_frank_model(out_dir, device="cpu", dtype=torch.float32, verify_sha256=True)
        q0_mod = loaded.model.layers[0].self_attn.q_proj
        assert isinstance(q0_mod, FrankLinear)
        assert q0_mod.fp8_storage == "fp8_block"
        assert (q0_mod.dequantize_weight(torch.float32) - orig_attn_deq["model.layers.0.self_attn.q_proj"]).abs().max().item() == 0.0

        inp = torch.tensor([[1, 5, 11, 23]], dtype=torch.long)
        with torch.no_grad():
            logits = loaded(inp).logits
        assert torch.isfinite(logits).all()
        gen = loaded.generate(inp, max_new_tokens=3, do_sample=False)
        assert gen.shape == (1, 7)

    def test_native_fp4_qat_skip_guard_and_force_requant(self, tmp_path: Path):
        from frank import detect_native_quantization

        # 1. Detect native NVFP4+MXFP8 QAT from config dict (e.g. Inkling-2-Mini)
        cfg_dict = {
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "kv_cache_quant_algo": "FP8",
            }
        }
        info = detect_native_quantization(cfg_dict)
        assert info.kind == "native_fp4_qat"
        assert info.is_native_fp4_qat is True
        assert info.is_native_qat_checkpoint is True

        # 2. Live model annotated as native FP4-QAT: skip guard warns & skips without --force-requant
        model = _make_tiny_qwen2(seed=88)
        model.config.quantization_config = {"quant_method": "nvfp4", "is_qat": True}

        out_skip = tmp_path / "fp4_qat_skip"
        with pytest.warns(UserWarning, match="already native FP4-QAT"):
            rep_skip = quantize_hf_model(
                model,
                out_skip,
                preset="balanced",
                device="cpu",
                dtype=torch.float32,
                verbose=False,
            )
        assert rep_skip.skipped is True
        assert not (out_skip / "model.frk1").exists()
        saved_manifest = json.loads((out_skip / "frank_manifest.json").read_text(encoding="utf-8"))
        assert saved_manifest["skipped"] is True
        assert saved_manifest["is_native_qat_checkpoint"] is True

        # 3. With force_requant=True: auto-enables is_native_qat_checkpoint=True (unlocking W4A4!)
        out_force = tmp_path / "fp4_qat_force"
        rep_force = quantize_hf_model(
            model,
            out_force,
            mode="nvfp4",
            act_quant="nvfp4",  # would fail Law 6 without auto-detected is_native_qat_checkpoint=True!
            force_requant=True,
            device="cpu",
            dtype=torch.float32,
            verbose=False,
        )
        assert rep_force.skipped is False
        assert (out_force / "model.frk1").is_file()
        assert rep_force.manifest["native_qat"] is True
        assert rep_force.manifest["laws"]["verify_path"]["is_native_qat_checkpoint"] is True


class TestCUDAGraphDecodeAndFastKernels:
    def test_load_time_finite_validation_and_optional_forward_validation(self):
        from frank import quantize_nvfp4

        w = torch.randn(32, 64, dtype=torch.float32) * 0.2
        qt = quantize_nvfp4(w)
        bad_bias = torch.zeros(32, dtype=torch.float32)
        bad_bias[0] = float("nan")
        with pytest.raises(ValueError):
            FrankLinear(qt, bias=bad_bias)

        mod = FrankLinear(qt)
        with pytest.raises(ValueError):
            mod.set_bias(bad_bias)

        x_bad = torch.zeros(2, 64, dtype=torch.float32)
        x_bad[0, 0] = float("inf")
        with pytest.raises(ValueError):
            mod(x_bad, validate_inputs=True)

    def test_vllm_frank_linear_torch_compile_fullgraph_and_absorbed_rv_loader(self, tmp_path: Path):
        """Verify `frank::linear` compiles cleanly with `torch.compile(fullgraph=True)` across M<=16 and M>16."""
        from types import SimpleNamespace
        from frank.vllm_quant import FrankModelLoader

        torch.manual_seed(4040)
        qcfg = FrankQuantizationConfig(mode=FrankMode.MODE_N_NVFP4)
        lmethod = FrankLinearMethod(qcfg, prefix="model.layers.0.self_attn.q_proj")
        holder = nn.Module()
        lmethod.create_weights(holder, 64, [32], 64, 32, torch.bfloat16)
        with torch.no_grad():
            holder.weight.copy_(torch.randn(32, 64, dtype=torch.bfloat16) * 0.2)
        lmethod.process_weights_after_loading(holder)
        bias = torch.randn(32, dtype=torch.bfloat16) * 0.05

        def fn(x_in: torch.Tensor) -> torch.Tensor:
            return lmethod.apply(holder, x_in, bias=bias)

        compiled_fn = torch.compile(fn, fullgraph=True, dynamic=True)
        for m in (1, 4, 24):
            x = torch.randn(m, 64, dtype=torch.bfloat16)
            y_eager = fn(x)
            y_comp = compiled_fn(x)
            assert (y_eager - y_comp).abs().max().item() == 0.0

        # Verify FrankModelLoader propagates absorbed_manifold_rv automatically
        model = _make_tiny_qwen2(seed=41)
        out_dir = tmp_path / "frk1_abs_rv"
        quantize_hf_model(
            model, out_dir, mode="int4", absorb_manifold_kv=True, device="cpu", dtype=torch.float32, verbose=False
        )
        dummy_model = nn.Module()
        loaded_names = []
        dummy_model.load_weights = lambda weights: loaded_names.extend(n for n, _ in weights)
        loader = FrankModelLoader.__new__(FrankModelLoader)
        loader.load_weights(dummy_model, SimpleNamespace(model=str(out_dir), dtype=torch.bfloat16))
        assert dummy_model.absorbed_manifold_rv is True
        assert len(loaded_names) > 0

    def test_vllm_loader_zero_double_quant_and_preset_spine_preservation(self, tmp_path: Path):
        """Verify FrankModelLoader + FrankQuantizationConfig preserve FRK1 bit-exact (0.0 diff, zero double-quant)
        including fused qkv_proj/gate_up_proj, near-lossless FP8 attention, lossless-max BF16 attention, and modern spine."""
        from types import SimpleNamespace
        from frank.container import load_frk1
        from frank.vllm_quant import FrankModelLoader

        # 1. Verify FrankQuantizationConfig honors preset, attn_precision, and modern spine protection
        cfg_lm_bf16 = FrankQuantizationConfig.from_config(
            {"quantization_config": {"preset": "lossless-max", "mode": "MODE_M_MXFP6_H32", "attn_precision": "bf16"}}
        )
        cfg_nl_fp8 = FrankQuantizationConfig.from_config(
            {"quantization_config": {"preset": "near-lossless", "mode": "MODE_N_NVFP4", "attn_precision": "fp8"}}
        )
        lin = nn.Linear(64, 64, bias=False)
        # lossless-max with attn_precision="bf16" -> unquantized BF16 attention
        assert not isinstance(cfg_lm_bf16.get_quant_method(lin, "model.layers.0.self_attn.qkv_proj"), FrankLinearMethod)
        assert not isinstance(cfg_lm_bf16.get_quant_method(lin, "model.layers.0.self_attn.o_proj"), FrankLinearMethod)
        # near-lossless with attn_precision="fp8" -> FP8_BLK128 (fp8_row) attention
        qm_qkv = cfg_nl_fp8.get_quant_method(lin, "model.layers.0.self_attn.qkv_proj")
        assert isinstance(qm_qkv, FrankLinearMethod) and qm_qkv.layer_mode == FrankMode.FP8_BLK128
        # Modern spine protection consistent with #105
        qm_se = cfg_nl_fp8.get_quant_method(lin, "model.layers.0.block_sparse_moe.shared_expert.gate_proj")
        assert isinstance(qm_se, FrankLinearMethod) and qm_se.layer_mode == FrankMode.FP8_BLK128
        for protected_name in (
            "model.layers.0.hyper_conn",
            "model.layers.0.mhc_mixer",
            "model.layers.0.attn_res",
            "model.layers.0.block_attn_res",
            "model.layers.0.linear_attn.in_proj_qkvz",
            "model.layers.0.gdn.ssm_out",
            "model.layers.0.block_sparse_moe.router",
        ):
            assert not isinstance(cfg_nl_fp8.get_quant_method(lin, protected_name), FrankLinearMethod)
        # Layer-0 MoE gate/up elevated to MXFP6
        qm_l0_moe = cfg_nl_fp8.get_quant_method(lin, "model.layers.0.block_sparse_moe.experts.3.gate_proj")
        assert isinstance(qm_l0_moe, FrankLinearMethod) and qm_l0_moe.layer_mode == FrankMode.MODE_M_MXFP6_H32

        # 2. End-to-end ZERO-double-quant test with fused vLLM `qkv_proj` + `gate_up_proj` + `o_proj` + `down_proj`
        model = _make_tiny_qwen2(seed=77)
        out_nl = tmp_path / "qwen2_nl_fp8"
        quantize_hf_model(
            model, out_nl, preset="near-lossless", attn_precision="fp8", calib_mode="online", device="cpu", dtype=torch.float32, verbose=False
        )
        cfg_saved = json.loads((out_nl / "config.json").read_text(encoding="utf-8"))
        qcfg_saved = cfg_saved["quantization_config"]
        assert qcfg_saved["preset"] == "near-lossless"
        assert qcfg_saved["attn_precision"] == "fp8"
        assert qcfg_saved["cold_moe_mode"] == "mxfp4"

        vllm_qcfg = FrankQuantizationConfig.from_config(cfg_saved)
        frk1_tensors, _, _ = load_frk1(out_nl / "model.frk1")

        # Build a minimal vLLM-style fused-layer model matching Qwen2 layer 1 (qkv_proj=64+32+32=128, gate_up_proj=128+128=256)
        class _FakeVLLMLayer(nn.Module):
            def __init__(self, prefix: str, in_f: int, out_f: int, qcfg: FrankQuantizationConfig):
                super().__init__()
                self.quant_method = qcfg.get_quant_method(nn.Linear(in_f, out_f, bias=False), prefix)
                if isinstance(self.quant_method, FrankLinearMethod):
                    self.quant_method.create_weights(self, in_f, [out_f], in_f, out_f, torch.bfloat16)
                else:
                    self.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.bfloat16), requires_grad=False)

        vllm_shell = nn.Module()
        vllm_shell.model = nn.Module()
        vllm_shell.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        l1 = vllm_shell.model.layers[1]
        l1.self_attn = nn.Module()
        l1.self_attn.qkv_proj = _FakeVLLMLayer("model.layers.1.self_attn.qkv_proj", 64, 128, vllm_qcfg)
        l1.self_attn.o_proj = _FakeVLLMLayer("model.layers.1.self_attn.o_proj", 64, 64, vllm_qcfg)
        l1.mlp = nn.Module()
        l1.mlp.gate_up_proj = _FakeVLLMLayer("model.layers.1.mlp.gate_up_proj", 64, 256, vllm_qcfg)
        l1.mlp.down_proj = _FakeVLLMLayer("model.layers.1.mlp.down_proj", 128, 64, vllm_qcfg)

        remaining_seen = []
        vllm_shell.load_weights = lambda weights: remaining_seen.extend(n for n, _ in weights)

        loader = FrankModelLoader.__new__(FrankModelLoader)
        loader.load_weights(vllm_shell, SimpleNamespace(model=str(out_nl), dtype=torch.bfloat16))
        for mod in (l1.self_attn.qkv_proj, l1.self_attn.o_proj, l1.mlp.gate_up_proj, l1.mlp.down_proj):
            mod.quant_method.process_weights_after_loading(mod)

        # Verify ZERO double-quant: exact bit-identical packed bytes & scales vs model.frk1!
        assert l1.self_attn.qkv_proj._frank_preloaded_frk1 is True
        assert l1.self_attn.qkv_proj._frank_mode == FrankMode.FP8_BLK128
        expected_qkv_p = torch.cat(
            [
                {b.name: b.tensor for b in frk1_tensors[f"model.layers.1.self_attn.{p}_proj.weight"].blobs}["w_fp8"]
                for p in ("q", "k", "v")
            ],
            dim=0,
        )
        assert torch.equal(l1.self_attn.qkv_proj.frank_w_packed, expected_qkv_p)

        assert l1.mlp.gate_up_proj._frank_preloaded_frk1 is True
        assert l1.mlp.gate_up_proj._frank_mode == FrankMode.MODE_N_NVFP4
        expected_gu_p = torch.cat(
            [
                frk1_tensors["model.layers.1.mlp.gate_proj.weight"].w_packed,
                frk1_tensors["model.layers.1.mlp.up_proj.weight"].w_packed,
            ],
            dim=0,
        )
        assert torch.equal(l1.mlp.gate_up_proj.frank_w_packed, expected_gu_p)
        # Forward parity: fused vLLM FP8 qkv_proj & NVFP4 gate_up_proj execute cleanly with 0.0 diff vs FRK1!
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        y_qkv = l1.self_attn.qkv_proj.quant_method.apply(l1.self_attn.qkv_proj, x)
        y_qkv_ref = torch.cat(
            [FrankLinear(frk1_tensors[f"model.layers.1.self_attn.{p}_proj.weight"])(x) for p in ("q", "k", "v")],
            dim=-1,
        )
        assert (y_qkv.float() - y_qkv_ref.float()).abs().max().item() < 1e-4
        y_gu = l1.mlp.gate_up_proj.quant_method.apply(l1.mlp.gate_up_proj, x)
        y_gu_ref = torch.cat(
            [FrankLinear(frk1_tensors[f"model.layers.1.mlp.{p}_proj.weight"])(x) for p in ("gate", "up")],
            dim=-1,
        )
        assert (y_gu - y_gu_ref).abs().max().item() == 0.0

        # 3. Verify lossless-max with attn_precision="bf16" preserves attention as unquantized BF16!
        out_lm = tmp_path / "qwen2_lm_bf16"
        quantize_hf_model(
            model, out_lm, preset="lossless-max", attn_precision="bf16", calib_mode="online", device="cpu", dtype=torch.bfloat16, verbose=False
        )
        cfg_lm = json.loads((out_lm / "config.json").read_text(encoding="utf-8"))
        assert cfg_lm["quantization_config"]["preset"] == "lossless-max"
        assert cfg_lm["quantization_config"]["attn_precision"] == "bf16"
        vllm_qcfg_lm = FrankQuantizationConfig.from_config(cfg_lm)
        assert not isinstance(vllm_qcfg_lm.get_quant_method(lin, "model.layers.0.self_attn.qkv_proj"), FrankLinearMethod)
        assert vllm_qcfg_lm.get_quant_method(lin, "model.layers.0.mlp.gate_up_proj").layer_mode == FrankMode.MODE_M_MXFP6_H32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_graph_capture_replay_frank_linear_zipf_and_vllm_method(self):
        from frank import (
            FrankZipfEmbedding,
            quantize_int4_uint4b8,
            quantize_mode_c,
            quantize_mxfp4,
            quantize_mxfp6,
            quantize_nvfp4,
            quantize_zipf_mckp_vocab,
        )
        from frank.container import make_fp8_block_frk1_record, make_fp8_row_frk1_record
        from frank.zipf_mckp import _quantize_signed_e4m3_rows

        device = torch.device("cuda")
        torch.manual_seed(2026)

        # 1. All FrankLinear modes: zero host syncs + exact CUDA-graph replay + Law 6 M=1..16 == 0.0
        n, k = 128, 128
        w = torch.randn(n, k, device=device, dtype=torch.float32) * 0.2
        bias = torch.randn(n, device=device, dtype=torch.bfloat16) * 0.05
        fp8_p, fp8_s = _quantize_signed_e4m3_rows(w.cpu())
        fp8_row_rec = make_fp8_row_frk1_record("fp8_row", fp8_p, fp8_s)
        wf8_b = (w.cpu() / (w.cpu().abs().max().clamp(min=1e-6) / 448.0)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sc_b = torch.full((2, 2), float(w.cpu().abs().max().item() / 448.0), dtype=torch.float32)
        fp8_blk_rec = make_fp8_block_frk1_record("fp8_blk", wf8_b, sc_b, block_size=(64, 64))

        linears = [
            FrankLinear(quantize_nvfp4(w), bias=bias).to(device),
            FrankLinear(quantize_int4_uint4b8(w, group_size=128), bias=bias).to(device),
            FrankLinear(quantize_mxfp4(w, rot_seed=19), bias=bias).to(device),
            FrankLinear(quantize_mxfp6(w, rot_seed=19), bias=bias).to(device),
            FrankLinear(fp8_row_rec, bias=bias).to(device),
            FrankLinear(fp8_blk_rec, bias=bias).to(device),
            FrankLinear(quantize_mode_c(w, n16=48), bias=bias).to(device),
            FrankLinear(quantize_mode_c(w, n16=44), bias=bias).to(device),
        ]

        # 2. ZipfMCKPLMHead (3-tier: FP8 + NVFP4 + Mode-C n48) + tied FrankZipfEmbedding
        v = 256
        wv = torch.randn(v, k, dtype=torch.float32) * 0.15
        bv = torch.randn(v, dtype=torch.bfloat16) * 0.05
        qv = quantize_zipf_mckp_vocab(wv, tier0_size=32, tier1_size=64, tier0_dtype="fp8", tier1_mode="nvfp4", tier2_n16=48)
        lm_head = ZipfMCKPLMHead(qv, bias=bv).to(device)
        tied_emb = FrankZipfEmbedding(lm_head, dtype=torch.bfloat16)

        # 3. vLLM FrankLinearMethod across NVFP4, INT4, MXFP4, MXFP6
        vllm_pairs = []
        for mode in (
            FrankMode.MODE_N_NVFP4,
            FrankMode.MODE_N_INT4_G128,
            FrankMode.MODE_M_MXFP4_H32,
            FrankMode.MODE_M_MXFP6_H32,
        ):
            qcfg = FrankQuantizationConfig(mode=mode, rot_seed=23)
            lmethod = FrankLinearMethod(qcfg, prefix=f"test.{mode.name}")
            holder = nn.Module()
            lmethod.create_weights(holder, k, [n], k, n, torch.bfloat16)
            with torch.no_grad():
                holder.weight.copy_(w.to(torch.bfloat16))
            holder.to(device)
            lmethod.process_weights_after_loading(holder)
            vllm_pairs.append((lmethod, holder))

        static_x = torch.randn(4, k, device=device, dtype=torch.bfloat16)
        static_ids = torch.tensor([[0, 17, 100, 255]], device=device, dtype=torch.long)

        def _run_all(x_in: torch.Tensor, ids_in: torch.Tensor):
            outs = [mod(x_in) for mod in linears]
            outs.append(lm_head(x_in))
            outs.append(tied_emb(ids_in))
            for lmethod, holder in vllm_pairs:
                outs.append(lmethod.apply(holder, x_in, bias=bias))
            return outs

        # Warmup on side stream (compiles all Triton kernels)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                _ = _run_all(static_x, static_ids)
        torch.cuda.current_stream().wait_stream(s)

        # Pre-stage mutated inputs on GPU BEFORE enabling strict zero-sync enforcement
        new_x = torch.randn(4, k, device=device, dtype=torch.bfloat16)
        new_ids = torch.tensor([[5, 42, 180, 250]], device=device, dtype=torch.long)

        # Enforce ZERO host syncs during capture AND replay via PyTorch sync debug mode!
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                static_outs = _run_all(static_x, static_ids)

            # Mutate inputs in-place and replay graph (strictly zero host syncs!)
            static_x.copy_(new_x)
            static_ids.copy_(new_ids)
            g.replay()

            with torch.no_grad():
                eager_outs = _run_all(new_x, new_ids)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)

        torch.cuda.synchronize(device)
        assert len(static_outs) == len(eager_outs)
        for idx, (o_cg, o_eg) in enumerate(zip(static_outs, eager_outs)):
            diff = (o_cg - o_eg).abs().max().item()
            assert diff == 0.0, f"CUDA-graph replay mismatch on module #{idx}: {diff}"

        # Law 6 bit-exact M=1 vs M=4 check for vLLM FrankLinearMethod
        with torch.no_grad():
            for lmethod, holder in vllm_pairs:
                y1 = lmethod.apply(holder, new_x[0:1], bias=bias)
                y4 = lmethod.apply(holder, new_x, bias=bias)
                assert (y1[0] - y4[0]).abs().max().item() == 0.0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_graph_decode_runner_exact_parity_and_bench_presets_cuda(self, tmp_path: Path):
        from transformers import StaticCache
        from frank import CUDAGraphDecodeRunner, enable_cuda_graph_decode

        device = torch.device("cuda")
        torch.manual_seed(3030)
        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        base = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()

        # Verify CUDAGraphDecodeRunner bit-exact replay parity on real FRK1 model (3-tier Zipf + tied embed)
        out_dir = tmp_path / "llama_cg_int4"
        quantize_hf_model(
            base, out_dir, mode="int4", calib_mode="online", device="cuda", dtype=torch.bfloat16, verbose=False
        )
        q_model = load_frank_model(out_dir, device="cuda", dtype=torch.bfloat16, verify_sha256=True)

        runner = enable_cuda_graph_decode(q_model, max_cache_len=64, dtype=torch.bfloat16)
        assert isinstance(q_model.cuda_graph_runner, CUDAGraphDecodeRunner)
        assert runner.is_captured is True

        prompt = torch.tensor([[1, 7, 19, 42]], device=device, dtype=torch.long)
        prefill_logits = runner.prefill(prompt)
        tok0 = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Eager reference using StaticCache on the exact same quantized model
        sc_ref = StaticCache(config=q_model.config, max_cache_len=64)
        with torch.no_grad():
            o_ref0 = q_model(input_ids=prompt, cache=sc_ref, use_cache=True).logits
            assert (prefill_logits - o_ref0).abs().max().item() == 0.0

            cur_tok = tok0.clone()
            for step_idx in range(4):
                pos = 4 + step_idx
                pid = torch.tensor([[pos]], device=device, dtype=torch.long)
                mask = torch.full((1, 1, 1, 64), float("-inf"), device=device, dtype=torch.bfloat16)
                mask[..., : pos + 1] = 0.0
                ref_l = q_model(
                    input_ids=cur_tok, position_ids=pid, attention_mask=mask, cache=sc_ref, use_cache=True
                ).logits
                cg_l = runner.step(cur_tok)
                assert (cg_l - ref_l).abs().max().item() == 0.0
                cur_tok = cg_l[:, -1, :].argmax(dim=-1, keepdim=True)

        # Verify runner.close() deterministically resets CUDA graph & detaches from model
        runner.close()
        assert runner.is_captured is False
        assert runner._graph is None
        assert runner.cache is None
        assert getattr(q_model, "cuda_graph_runner", None) is None

        # Verify bench_real_model CUDA-graph timing on lossless-max & near-lossless arms!
        rep = benchmark_real_model(
            base,
            methods=("frank_lossless_max", "frank_near_lossless", "rtn_nvfp4", "fp8"),
            calib_mode="online",
            num_turns=4,
            tokens_per_turn=6,
            decode_steps=6,
            device="cuda",
            dtype=torch.bfloat16,
            work_dir=tmp_path / "bench_cg",
            measure_cuda_graph=True,
        )
        by_m = {r["method"]: r for r in rep["results"]}
        assert set(by_m.keys()) == {"bf16_ref", "frank_lossless_max", "frank_near_lossless", "rtn_nvfp4", "fp8"}
        for mname, r in by_m.items():
            assert r["decode_tok_s"] > 0.0
            assert r["decode_cuda_graph_tok_s"] is not None and r["decode_cuda_graph_tok_s"] > 0.0

    def test_streaming_multishard_bit_exact_parity_and_o1_layer_residency(self, tmp_path: Path):
        """Verify multi-shard safetensors streaming matches non-streaming bit-for-bit (0.0 diff),
        keeps peak tensor residency O(1 layer), and supports Path-B block-to-block calibration."""
        from frank.container import load_frk1
        from frank.hf_quantize import quantize_hf_model_streaming
        from frank.zipf_mckp import ZipfMCKPVocab

        dev = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Build a 4-layer Qwen2 model and save across >= 3 safetensors shards
        torch.manual_seed(4242)
        cfg2 = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        m2 = Qwen2ForCausalLM(cfg2).to(torch.bfloat16).eval()
        with torch.no_grad():
            for li, lyr in enumerate(m2.model.layers):
                lyr.self_attn.k_proj.bias.fill_(0.0)
                lyr.self_attn.k_proj.bias[0] = 15.0 + float(li)

        src_q2 = tmp_path / "qwen2_multishard"
        m2.save_pretrained(str(src_q2), safe_serialization=True, max_shard_size="120KB")
        assert (src_q2 / "model.safetensors.index.json").is_file()
        shard_files = sorted(src_q2.glob("model-*.safetensors"))
        assert len(shard_files) >= 3, f"Expected >=3 shards, got {len(shard_files)}"

        # 2. Quantize both non-streaming and streaming (near-lossless online + absorb_manifold_kv)
        out_nonstream = tmp_path / "q2_nonstream"
        out_stream = tmp_path / "q2_stream"
        peak_info: dict = {}

        rep_ns = quantize_hf_model(
            src_q2,
            out_nonstream,
            preset="near-lossless",
            calib_mode="online",
            absorb_manifold_kv=True,
            device=dev,
            dtype=torch.bfloat16,
            streaming=False,
            verbose=False,
        )
        rep_st = quantize_hf_model_streaming(
            src_q2,
            out_stream,
            preset="near-lossless",
            calib_mode="online",
            absorb_manifold_kv=True,
            device=dev,
            dtype=torch.bfloat16,
            verbose=False,
            _peak_tracker=peak_info,
        )

        # Verify O(1 layer) peak tensor residency (strictly < 50% of full 4-layer model weights!)
        assert peak_info["num_shards"] == len(shard_files)
        assert peak_info["peak_loaded_weight_bytes"] > 0
        assert peak_info["peak_loaded_weight_bytes"] < 0.50 * peak_info["total_checkpoint_param_bytes"], (
            f"Peak residency exceeded O(1 layer): {peak_info}"
        )
        assert rep_st.manifest["streaming_telemetry"]["streaming"] is True
        assert rep_st.bf16_baseline_bytes == rep_ns.bf16_baseline_bytes

        # 3. Verify BIT-EXACT (0.0 diff) parity across every tensor in model.frk1!
        t_ns, meta_ns, _ = load_frk1(out_nonstream / "model.frk1", reconstruct_typed=True)
        t_st, meta_st, _ = load_frk1(out_stream / "model.frk1", reconstruct_typed=True)
        assert set(t_ns.keys()) == set(t_st.keys()), f"Key mismatch: {set(t_ns.keys()) ^ set(t_st.keys())}"

        for k in sorted(t_ns.keys()):
            a, b = t_ns[k], t_st[k]
            assert type(a) is type(b), f"Type mismatch on {k}: {type(a)} vs {type(b)}"
            if isinstance(a, ZipfMCKPVocab):
                assert torch.equal(a.tier0_weight, b.tier0_weight), f"{k} tier0_weight diff"
                assert torch.equal(a.allocation.perm, b.allocation.perm), f"{k} perm diff"
                if a.tier0_scales is not None:
                    assert torch.equal(a.tier0_scales, b.tier0_scales), f"{k} tier0_scales diff"
                if a.tier1_weight is not None:
                    assert torch.equal(a.tier1_weight.w_packed, b.tier1_weight.w_packed), f"{k} tier1 w_packed diff"
                    assert torch.equal(a.tier1_weight.w_scales, b.tier1_weight.w_scales), f"{k} tier1 w_scales diff"
                    assert float(getattr(a.tier1_weight, "s_global", 1.0)) == float(getattr(b.tier1_weight, "s_global", 1.0))
            elif hasattr(a, "w_packed"):
                assert torch.equal(a.w_packed, b.w_packed), f"{k} w_packed diff"
                assert torch.equal(a.w_scales, b.w_scales), f"{k} w_scales diff"
                assert float(getattr(a, "s_global", 1.0)) == float(getattr(b, "s_global", 1.0)), f"{k} s_global diff"
            elif hasattr(a, "blobs"):
                assert len(a.blobs) == len(b.blobs)
                for ba, bb in zip(a.blobs, b.blobs):
                    assert ba.name == bb.name
                    assert torch.equal(ba.tensor, bb.tensor), f"{k}.{ba.name} diff"

        # Verify loaded model logits are 0.0 bit-identical!
        lm_ns = load_frank_model(out_nonstream, device="cpu", dtype=torch.float32, verify_sha256=True)
        lm_st = load_frank_model(out_stream, device="cpu", dtype=torch.float32, verify_sha256=True)
        test_ids = torch.tensor([[1, 9, 17, 42, 77, 105]], dtype=torch.long)
        with torch.no_grad():
            logits_ns = lm_ns(input_ids=test_ids).logits
            logits_st = lm_st(input_ids=test_ids).logits
        assert (logits_ns - logits_st).abs().max().item() == 0.0

        # 4. Verify Path-B streaming block-to-block calibration on multi-shard Llama + CLI `--streaming`
        torch.manual_seed(4343)
        cfg_l = LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
            tie_word_embeddings=True,
        )
        m_l = LlamaForCausalLM(cfg_l).to(torch.bfloat16).eval()
        src_ll = tmp_path / "llama_multishard"
        m_l.save_pretrained(str(src_ll), safe_serialization=True, max_shard_size="90KB")
        assert (src_ll / "model.safetensors.index.json").is_file()

        out_ll_full = tmp_path / "llama_stream_full"
        peak_ll: dict = {}
        calib_ids = torch.randint(0, 256, (3, 24), dtype=torch.long)
        rep_ll = quantize_hf_model_streaming(
            src_ll,
            out_ll_full,
            preset="near-lossless",
            calib_mode="full",
            calib_input_ids=calib_ids,
            polish_steps=8,
            absorb_manifold_kv=True,
            device=dev,
            dtype=torch.bfloat16,
            verbose=False,
            _peak_tracker=peak_ll,
        )
        assert rep_ll.polish_result is not None
        assert peak_ll["peak_loaded_weight_bytes"] < 0.60 * peak_ll["total_checkpoint_param_bytes"]
        ll_loaded = load_frank_model(out_ll_full, device="cpu", dtype=torch.float32, verify_sha256=True)
        with torch.no_grad():
            ll_logits = ll_loaded(input_ids=test_ids).logits
        assert torch.isfinite(ll_logits).all()

        # 5. CLI `--streaming --max-ram-gib` wiring check
        out_cli = tmp_path / "q2_cli_stream"
        rc = frank_cli_main(
            [
                "quantize",
                str(src_q2),
                "--out",
                str(out_cli),
                "--mode-n",
                "int4",
                "--calib-mode",
                "online",
                "--streaming",
                "--max-ram-gib",
                "1.0",
                "--device",
                dev,
            ]
        )
        assert rc == 0
        m_cli = json.loads((out_cli / "frank_manifest.json").read_text(encoding="utf-8"))
        assert m_cli["streaming_telemetry"]["streaming"] is True
        assert inspect_frank_dir(out_cli)["sha256_verified"] is True


def test_load_frank_model_preserves_nondefault_rope_theta(tmp_path):
    """Regression: transformers 5.x stores rope_theta in config.rope_parameters and drops
    self.rope_init_fn on RotaryEmbedding. load_frank_model MUST preserve exact non-default
    inv_freq & original_inv_freq (1_000_000.0) rather than falling back to 10_000.0 or zeros.
    """
    torch.manual_seed(123)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
    )
    ref = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    src = tmp_path / "llama_rope1m"
    ref.save_pretrained(str(src), safe_serialization=True)
    # Reload via from_pretrained so inv_freq matches standard HF FP32 non-persistent buffer init
    ref = LlamaForCausalLM.from_pretrained(str(src), torch_dtype=torch.bfloat16).eval()

    out = tmp_path / "llama_rope1m_frank"
    quantize_hf_model(
        src,
        out,
        preset="lossless-max",
        calib_mode="online",
        device="cpu",
        dtype=torch.bfloat16,
        verbose=False,
    )
    loaded = load_frank_model(out, device="cpu", dtype=torch.bfloat16, verify_sha256=True)

    inv_ref = ref.model.rotary_emb.inv_freq.float()
    inv_got = loaded.model.rotary_emb.inv_freq.float()
    assert (inv_ref - inv_got).abs().max().item() == 0.0, (
        f"inv_freq drifted: ref[1]={inv_ref[1].item():.6e} vs got[1]={inv_got[1].item():.6e}"
    )
    if hasattr(ref.model.rotary_emb, "original_inv_freq"):
        orig_ref = ref.model.rotary_emb.original_inv_freq.float()
        orig_got = loaded.model.rotary_emb.original_inv_freq.float()
        assert (orig_ref - orig_got).abs().max().item() == 0.0, (
            f"original_inv_freq drifted: max_diff={(orig_ref - orig_got).abs().max().item()}"
        )

    # Verify long-position (pos=500..515) logits stay tightly aligned to BF16 reference
    ids = torch.randint(0, 256, (1, 16), dtype=torch.long)
    pos = torch.arange(500, 516, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        logits_ref = ref(input_ids=ids, position_ids=pos).logits.float()
        logits_got = loaded(input_ids=ids, position_ids=pos).logits.float()
    cos = torch.nn.functional.cosine_similarity(
        logits_ref.reshape(-1), logits_got.reshape(-1), dim=0
    ).item()
    assert cos > 0.99, f"Long-position RoPE logits diverged (cos={cos:.4f})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton M=1..64 + Split-K + CUDAGraph test")
def test_triton_splitk_and_m1_to_m64_fp16_bf16_cudagraph():
    """Verify all 5 fused Triton GEMM modes across M in {1, 8, 16, 32, 64}, both float16 and
    bfloat16, Split-K shapes (N<=1024, K>=2048) & standard shapes, Law-6 bit-exactness (M=1..16),
    and CUDA graph capture+replay at M=32 with zero HBM dequant fallback.
    """
    from frank.kernels import (
        fast_fp8_row_gemm,
        fast_int4_gemm,
        fast_mxfp4_gemm,
        fast_mxfp6_gemm,
        fast_nvfp4_gemm,
    )
    from frank.mode_m import dequantize_mx, quantize_mxfp4, quantize_mxfp6
    from frank.mode_n import (
        decode_ue4m3,
        dequantize_int4_uint4b8,
        dequantize_nvfp4,
        quantize_int4_uint4b8,
        quantize_nvfp4,
    )
    from frank.zipf_mckp import _quantize_signed_e4m3_rows

    dev = torch.device("cuda")
    torch.manual_seed(77)

    # Test both standard shape (split_k=1) and down_proj/o_proj Split-K shape (N<=1024, K>=2048)
    shapes = [(128, 128), (256, 2048)]
    dtypes = [torch.float16, torch.bfloat16]

    for n_out, k_in in shapes:
        w = torch.randn(n_out, k_in, device=dev, dtype=torch.float32) * 0.04
        q_nv4 = quantize_nvfp4(w)
        w_nv4 = dequantize_nvfp4(q_nv4, dtype=torch.float32)

        q_i4 = quantize_int4_uint4b8(w)
        w_i4 = dequantize_int4_uint4b8(q_i4, dtype=torch.float32)

        q_mx4 = quantize_mxfp4(w, rot_seed=19)
        w_mx4 = dequantize_mx(q_mx4, dtype=torch.float32, undo_rotation=True)

        q_mx6 = quantize_mxfp6(w, rot_seed=23)
        w_mx6 = dequantize_mx(q_mx6, dtype=torch.float32, undo_rotation=True)

        fp8_codes, fp8_scales = _quantize_signed_e4m3_rows(w)
        fp8_sign = torch.where((fp8_codes & 0x80) != 0, -1.0, 1.0)
        w_fp8 = fp8_sign * decode_ue4m3(fp8_codes & 0x7F, validate=False) * fp8_scales.float().unsqueeze(-1)

        cases = [
            (
                "nvfp4",
                w_nv4,
                lambda x, q=q_nv4, n=n_out, k=k_in: fast_nvfp4_gemm(
                    x, q.w_packed, q.w_scales, float(q.s_global), n, k
                ),
            ),
            (
                "int4",
                w_i4,
                lambda x, q=q_i4, n=n_out, k=k_in: fast_int4_gemm(
                    x, q.w_packed, q.w_scales, int(q.group_size), n, k
                ),
            ),
            (
                "mxfp4",
                w_mx4,
                lambda x, q=q_mx4, n=n_out, k=k_in: fast_mxfp4_gemm(
                    x, q.w_packed, q.w_scales, int(q.rot_seed), n, k
                ),
            ),
            (
                "mxfp6",
                w_mx6,
                lambda x, q=q_mx6, n=n_out, k=k_in: fast_mxfp6_gemm(
                    x, q.w_packed, q.w_scales, int(q.rot_seed), n, k
                ),
            ),
            (
                "fp8_row",
                w_fp8,
                lambda x, c=fp8_codes, s=fp8_scales, n=n_out, k=k_in: fast_fp8_row_gemm(
                    x, c, s, n, k
                ),
            ),
        ]

        for dt in dtypes:
            x64 = torch.randn(64, k_in, device=dev, dtype=dt)
            tol = 5e-2 if dt == torch.bfloat16 else 1.5e-2
            for name, w_ref, fn in cases:
                y1 = fn(x64[:1])
                y8 = fn(x64[:8])
                y16 = fn(x64[:16])
                y32 = fn(x64[:32])
                y64 = fn(x64)

                # Law 6 bit-exactness across M=1..16 (same BLOCK_M=16 TC tile + deterministic Split-K)
                assert (y1[0] - y8[0]).abs().max().item() == 0.0, f"{name} {dt} ({n_out},{k_in}) M1!=M8"
                assert (y1[0] - y16[0]).abs().max().item() == 0.0, f"{name} {dt} ({n_out},{k_in}) M1!=M16"

                # Numerical parity against exact FP32 dequantized reference at all M
                for m_sz, ym in ((1, y1), (8, y8), (16, y16), (32, y32), (64, y64)):
                    assert ym.dtype == dt and ym.shape == (m_sz, n_out)
                    ref_y = torch.matmul(x64[:m_sz].float(), w_ref.t())
                    err = (ym.float() - ref_y).abs().max().item()
                    assert err < tol, f"{name} {dt} ({n_out},{k_in}) M={m_sz} err={err:.4e} >= {tol}"

            # CUDA Graph capture + replay at M=32 on Split-K shape for all 5 modes
            if k_in >= 2048:
                x_static = x64[:32].clone()
                for name, _, fn in cases:
                    # Warmup JIT outside graph capture
                    _ = fn(x_static)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        y_g = fn(x_static)
                    x_static.copy_(torch.randn(32, k_in, device=dev, dtype=dt))
                    g.replay()
                    torch.cuda.synchronize()
                    expected = fn(x_static)
                    assert (y_g - expected).abs().max().item() == 0.0, (
                        f"CUDAGraph mismatch for {name} {dt} at M=32"
                    )


class TestMarlinPTXAndLinearSVDCompensator:
    """Adversarial & parity tests for Frank vLLM Marlin PTX dispatch and X-weighted BF16 SVD compensators."""

    def test_linear_svd_compensator_heldout_and_adversarial_dead_channels(self, tmp_path: Path):
        import math
        from frank.compensator import FrankLinearCompensator, fit_linear_svd_compensator
        from frank.container import load_frk1, save_frk1
        from frank.mode_n import quantize_nvfp4

        torch.manual_seed(7)
        n, k = 128, 256
        w = torch.randn(n, k) * 0.04
        # Heavy-tailed weight + activation outliers + 10% completely DEAD (0.0) calibration channels!
        w_out = torch.ones(k)
        w_out[:8] = 6.0
        w = w * w_out.unsqueeze(0)
        x_cal = torch.randn(128, k)
        x_cal[:, :8] *= 8.0
        x_cal[:, -24:] = 0.0  # Adversarial dead calibration channels (must NOT explode 1/s_k on held-out!)

        qt = quantize_nvfp4(w)
        w_q = qt.dequantize(dtype=torch.float32)
        comp, stats = fit_linear_svd_compensator(w, w_q, x_cal=x_cal, rank=16, dtype=torch.bfloat16)
        assert comp is not None and stats["accepted"] == 1.0
        assert stats["final_mse"] < stats["initial_mse"] * 0.85

        # Held-out activations where previously-dead channels fire at full amplitude!
        x_test = torch.randn(64, k)
        x_test[:, :8] *= 8.0
        x_test[:, -24:] = torch.randn(64, 24) * 5.0
        y_ref = x_test @ w.T
        err_base = (y_ref - x_test @ w_q.T).pow(2).mean().item()
        err_comp = (y_ref - (x_test @ w_q.T + comp(x_test))).pow(2).mean().item()
        assert math.isfinite(err_comp) and err_comp < err_base

        # FRK1 container roundtrip
        p = tmp_path / "comp.frk1"
        save_frk1(p, {"layer.down_proj.frank_comp": comp.to_frk1_record("layer.down_proj.frank_comp")})
        loaded, _, _ = load_frk1(p, reconstruct_typed=True)
        c2 = loaded["layer.down_proj.frank_comp"]
        assert isinstance(c2, FrankLinearCompensator)
        assert torch.equal(c2.a_weight, comp.a_weight)
        assert torch.equal(c2.b_weight, comp.b_weight)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for vLLM Marlin PTX test")
    def test_vllm_marlin_ptx_all_modes_law6_and_compensator(self):
        from frank.vllm_quant import FrankLinearMethod, FrankQuantizationConfig, _marlin_enabled_for_device

        dev = torch.device("cuda")
        if not _marlin_enabled_for_device(dev):
            pytest.skip("vLLM CUDA Marlin PTX helpers unavailable in this venv")

        torch.manual_seed(11)
        n, k = 256, 256
        w_bf16 = (torch.randn(n, k, device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        bias = torch.randn(n, device=dev, dtype=torch.bfloat16) * 0.01
        x16 = torch.randn(16, k, device=dev, dtype=torch.bfloat16)

        for mode in (
            FrankMode.MODE_N_NVFP4,
            FrankMode.MODE_N_INT4_G128,
            FrankMode.MODE_M_MXFP4_H32,
            FrankMode.FP8_BLK128,
        ):
            cfg = FrankQuantizationConfig(mode=mode, rot_seed=1337)
            meth = FrankLinearMethod(cfg, prefix="test.proj", layer_mode=mode)
            layer = nn.Module()
            meth.create_weights(layer, k, [n], k, n, torch.bfloat16)
            layer.weight.data = w_bf16.clone()
            # Attach a small BF16 linear compensator before process_weights_after_loading
            comp_a = torch.randn(8, k, device=dev, dtype=torch.bfloat16) * 0.02
            comp_b = torch.randn(n, 8, device=dev, dtype=torch.bfloat16) * 0.02
            layer.register_buffer("frank_comp_a", comp_a)
            layer.register_buffer("frank_comp_b", comp_b)
            meth.process_weights_after_loading(layer)
            assert getattr(layer, "_frank_use_marlin", False) is True, f"Marlin not active for {mode}"
            assert "frank_w_packed" not in layer._buffers, "Raw frank_w_packed must be freed after Marlin repack"

            y1 = meth.apply(layer, x16[:1], bias=bias)
            y16 = meth.apply(layer, x16, bias=bias)
            assert y1.dtype == torch.bfloat16 and y16.shape == (16, n)
            # Law 6 bit-consistency M=1 vs M=16 on Marlin PTX
            assert (y1[0] - y16[0]).abs().max().item() == 0.0, f"Law 6 M1!=M16 mismatch on Marlin for {mode}"

            # Verify CUDA Graph capture + replay safety
            x_g = x16[:4].clone()
            _ = meth.apply(layer, x_g, bias=bias)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_g = meth.apply(layer, x_g, bias=bias)
            x_g.copy_(torch.randn(4, k, device=dev, dtype=torch.bfloat16))
            g.replay()
            torch.cuda.synchronize()
            ref_g = meth.apply(layer, x_g, bias=bias)
            assert (y_g - ref_g).abs().max().item() == 0.0, f"Marlin CUDAGraph mismatch for {mode}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for vLLM FusedMoE Marlin test")
    def test_vllm_fused_moe_3d_nvfp4_marlin_and_qwen4_ple_loader(self, tmp_path: Path):
        """End-to-end stock vLLM RoutedExperts 3D NVFP4 Marlin MoE, Layer-0 FP8, MXFP4 fallback, and Qwen4 PLE."""
        import socket
        import types

        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.distributed import init_distributed_environment, initialize_model_parallel
            from vllm.forward_context import set_forward_context
            from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
            from vllm.v1.worker.workspace import init_workspace_manager
        except Exception:
            pytest.skip("vLLM RoutedExperts/FusedMoEFactory unavailable in this venv")

        from frank.container import FRK1BlobSpec, FRK1TensorRecord, save_frk1, to_frk1_record
        from frank.mode_m import quantize_mxfp4
        from frank.mode_n import quantize_nvfp4
        from frank.vllm_quant import FrankFusedMoEMethod, FrankModelLoader, FrankQuantizationConfig
        from frank.zipf_mckp import _quantize_signed_e4m3_rows

        def _mk_rec(name: str, qt: Any, em: dict) -> FRK1TensorRecord:
            rec = to_frk1_record(name, qt)
            rec.extra_meta.update(em)
            return rec

        dev = torch.device("cuda:0")
        e_cnt, h_dim, i_dim, topk = 8, 256, 128, 2
        qcfg = FrankQuantizationConfig(preset="near-lossless", mode="MODE_N_NVFP4", is_prequantized=True)
        vcfg = VllmConfig()

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            free_port = sock.getsockname()[1]

        with set_current_vllm_config(vcfg):
            try:
                init_distributed_environment(1, 0, f"tcp://127.0.0.1:{free_port}", 0)
                initialize_model_parallel(1, 1)
            except AssertionError:
                pass
            try:
                init_workspace_manager(dev)
            except Exception:
                pass

            with torch.device(dev):
                class _MiniQwen4VLM(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.language_model = nn.Module()
                        self.language_model.model = nn.Module()
                        self.language_model.model.layers = nn.ModuleList()
                        for li in range(3):
                            blk = nn.Module()
                            blk.mlp = nn.Module()
                            blk.mlp.experts = FusedMoEFactory(
                                num_experts=e_cnt,
                                top_k=topk,
                                hidden_size=h_dim,
                                intermediate_size=i_dim,
                                params_dtype=torch.bfloat16,
                                quant_config=qcfg,
                                prefix=f"language_model.model.layers.{li}.mlp.experts",
                            )
                            self.language_model.model.layers.append(blk)
                        self.language_model.model.ngram_emb_0 = nn.Embedding(64, h_dim)
                        self.loaded_remaining: dict[str, tuple[int, ...]] = {}

                    def load_weights(self, weights) -> None:
                        for name, tensor in weights:
                            self.loaded_remaining[name] = tuple(tensor.shape)
                            if name == "model.language_model.ngram_embedding.shard_0.weight":
                                self.language_model.model.ngram_emb_0.weight.data.copy_(tensor.to(dev))
                            elif name.startswith("model.language_model.layers.0.mlp.experts."):
                                sub = name.split("mlp.experts.")[1]
                                list(self.language_model.model.layers[0].mlp.experts.load_weights([(sub, tensor)]))
                            elif name.startswith("model.language_model.layers.2.mlp.experts."):
                                sub = name.split("mlp.experts.")[1]
                                list(self.language_model.model.layers[2].mlp.experts.load_weights([(sub, tensor)]))

                m = _MiniQwen4VLM()

            # All 3 MoE layers route through FrankFusedMoEMethod:
            #   L0 (FP8-row) -> Marlin W8A16 FP8 MoE (1 B/param, 0 BF16 expansion!)
            #   L1 (NVFP4)   -> Marlin W4A16 NVFP4 MoE
            #   L2 (MXFP4)   -> lazy fallback materialization
            assert isinstance(m.language_model.model.layers[0].mlp.experts.routed_experts.quant_method, FrankFusedMoEMethod)
            assert isinstance(m.language_model.model.layers[1].mlp.experts.routed_experts.quant_method, FrankFusedMoEMethod)
            assert m.language_model.model.layers[0].mlp.experts.routed_experts.w13_weight.numel() == 0
            assert m.language_model.model.layers[1].mlp.experts.routed_experts.w13_weight.numel() == 0

            torch.manual_seed(0)
            w13_l0 = torch.randn(e_cnt, 2 * i_dim, h_dim) * 0.05
            w2_l0 = torch.randn(e_cnt, h_dim, i_dim) * 0.05
            c13_l0, s13_l0 = _quantize_signed_e4m3_rows(w13_l0.reshape(e_cnt * 2 * i_dim, h_dim))
            c2_l0, s2_l0 = _quantize_signed_e4m3_rows(w2_l0.reshape(e_cnt * h_dim, i_dim))
            rec_l0_13 = FRK1TensorRecord(
                name="model.language_model.layers.0.mlp.experts.gate_up_proj",
                mode=FrankMode.FP8_BLK128,
                logical_shape=(e_cnt * 2 * i_dim, h_dim),
                blobs=[FRK1BlobSpec("w_fp8", c13_l0, "weights", 128), FRK1BlobSpec("w_scales", s13_l0, "scales", 128)],
                extra_meta={"storage": "fp8_row", "packed_3d_shape": [e_cnt, 2 * i_dim, h_dim]},
            )
            rec_l0_2 = FRK1TensorRecord(
                name="model.language_model.layers.0.mlp.experts.down_proj",
                mode=FrankMode.FP8_BLK128,
                logical_shape=(e_cnt * h_dim, i_dim),
                blobs=[FRK1BlobSpec("w_fp8", c2_l0, "weights", 128), FRK1BlobSpec("w_scales", s2_l0, "scales", 128)],
                extra_meta={"storage": "fp8_row", "packed_3d_shape": [e_cnt, h_dim, i_dim]},
            )

            w13_l1 = torch.randn(e_cnt, 2 * i_dim, h_dim) * 0.05
            w2_l1 = torch.randn(e_cnt, h_dim, i_dim) * 0.05
            q13_l1 = quantize_nvfp4(w13_l1.reshape(e_cnt * 2 * i_dim, h_dim))
            q2_l1 = quantize_nvfp4(w2_l1.reshape(e_cnt * h_dim, i_dim))
            rec_l1_13 = _mk_rec("model.language_model.layers.1.mlp.experts.gate_up_proj", q13_l1, {"packed_3d_shape": [e_cnt, 2 * i_dim, h_dim]})
            rec_l1_2 = _mk_rec("model.language_model.layers.1.mlp.experts.down_proj", q2_l1, {"packed_3d_shape": [e_cnt, h_dim, i_dim]})

            w13_l2 = torch.randn(e_cnt, 2 * i_dim, h_dim) * 0.05
            w2_l2 = torch.randn(e_cnt, h_dim, i_dim) * 0.05
            q13_l2 = quantize_mxfp4(w13_l2.reshape(e_cnt * 2 * i_dim, h_dim))
            q2_l2 = quantize_mxfp4(w2_l2.reshape(e_cnt * h_dim, i_dim))
            rec_l2_13 = _mk_rec("model.language_model.layers.2.mlp.experts.gate_up_proj", q13_l2, {"packed_3d_shape": [e_cnt, 2 * i_dim, h_dim]})
            rec_l2_2 = _mk_rec("model.language_model.layers.2.mlp.experts.down_proj", q2_l2, {"packed_3d_shape": [e_cnt, h_dim, i_dim]})

            ple_w = torch.randn(64, h_dim) * 0.05
            rec_ple = _mk_rec("model.language_model.ngram_embedding.shard_0.weight", quantize_nvfp4(ple_w), {"role": "engram_ple_4bit_mmap"})

            save_frk1(
                tmp_path / "model.frk1",
                {
                    rec_l0_13.name: rec_l0_13,
                    rec_l0_2.name: rec_l0_2,
                    rec_l1_13.name: rec_l1_13,
                    rec_l1_2.name: rec_l1_2,
                    rec_l2_13.name: rec_l2_13,
                    rec_l2_2.name: rec_l2_2,
                    rec_ple.name: rec_ple,
                },
            )
            loader = FrankModelLoader(load_config=None)
            loader.load_weights(m, types.SimpleNamespace(model=str(tmp_path), dtype=torch.bfloat16))
            for mod in m.modules():
                qm = getattr(mod, "quant_method", None)
                if qm is not None and hasattr(qm, "process_weights_after_loading"):
                    qm.process_weights_after_loading(mod)

            # Both L0 (FP8 Marlin MoE!) and L1 (NVFP4 Marlin MoE!) attach directly without hitting remaining weights!
            assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in m.loaded_remaining
            assert "model.language_model.layers.0.mlp.experts.down_proj" not in m.loaded_remaining
            assert "model.language_model.layers.1.mlp.experts.gate_up_proj" not in m.loaded_remaining
            assert "model.language_model.layers.1.mlp.experts.down_proj" not in m.loaded_remaining
            assert m.loaded_remaining["model.language_model.ngram_embedding.shard_0.weight"] == (64, h_dim)
            assert m.language_model.model.layers[0].mlp.experts.routed_experts._frank_moe_preloaded is True
            assert m.language_model.model.layers[0].mlp.experts.routed_experts.quant_method._active_kind == "fp8"
            assert m.language_model.model.layers[1].mlp.experts.routed_experts._frank_moe_preloaded is True
            assert m.language_model.model.layers[1].mlp.experts.routed_experts.quant_method._active_kind == "nvfp4"

            runner_l0 = m.language_model.model.layers[0].mlp.experts
            runner_l1 = m.language_model.model.layers[1].mlp.experts
            from frank.zipf_mckp import _dequantize_signed_e4m3_rows
            w13_ref0 = _dequantize_signed_e4m3_rows(c13_l0, s13_l0).to(device=dev, dtype=torch.bfloat16).view(e_cnt, 2 * i_dim, h_dim)
            w2_ref0 = _dequantize_signed_e4m3_rows(c2_l0, s2_l0).to(device=dev, dtype=torch.bfloat16).view(e_cnt, h_dim, i_dim)
            w13_ref = q13_l1.dequantize(torch.bfloat16).to(dev).view(e_cnt, 2 * i_dim, h_dim)
            w2_ref = q2_l1.dequantize(torch.bfloat16).to(dev).view(e_cnt, h_dim, i_dim)

            with set_forward_context(None, vcfg):
                for m_sz in (1, 4, 16):
                    x = torch.randn(m_sz, h_dim, device=dev, dtype=torch.bfloat16) * 0.5
                    rl = torch.randn(m_sz, e_cnt, device=dev, dtype=torch.bfloat16)
                    with torch.no_grad():
                        out1 = runner_l1(x, rl)
                        out0 = runner_l0(x, rl)
                        out2 = m.language_model.model.layers[2].mlp.experts(x, rl)
                        assert torch.isfinite(out0).all() and torch.isfinite(out2).all()
                        # Check exact SwiGLU parity on BOTH L0 (Marlin FP8 MoE) and L1 (Marlin NVFP4 MoE)!
                        for runner_cur, out_cur, r13, r2 in (
                            (runner_l0, out0, w13_ref0, w2_ref0),
                            (runner_l1, out1, w13_ref, w2_ref),
                        ):
                            tw, tids = runner_cur.router.select_experts(x, rl)
                            ref = torch.zeros_like(x)
                            for t in range(m_sz):
                                for k_i in range(topk):
                                    eid = int(tids[t, k_i].item())
                                    gu = torch.nn.functional.linear(x[t : t + 1], r13[eid])
                                    g_p, u_p = gu.chunk(2, dim=-1)
                                    act = torch.nn.functional.silu(g_p.float()) * u_p.float()
                                    y = torch.nn.functional.linear(act.to(torch.bfloat16), r2[eid])
                                    ref[t : t + 1] += (y.float() * tw[t, k_i].float()).to(torch.bfloat16)
                            rel_l2 = (out_cur.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
                            assert rel_l2.item() < 0.025, f"MoE parity failed: rel_l2={rel_l2.item():.6f}"

                x_cg = torch.randn(4, h_dim, device=dev, dtype=torch.bfloat16) * 0.5
                rl_cg = torch.randn(4, e_cnt, device=dev, dtype=torch.bfloat16)
                # Attach per-expert BF16 outer compensator onto L1 Marlin NVFP4 MoE and verify CUDA graph replay == 0.0!
                from frank.compensator import FrankMoEOuterCompensator
                mcomp_l1 = FrankMoEOuterCompensator(
                    torch.randn(e_cnt, 8, h_dim, dtype=torch.bfloat16) * 0.01,
                    torch.randn(e_cnt, h_dim, 8, dtype=torch.bfloat16) * 0.01,
                )
                assert runner_l1.routed_experts.quant_method.attach_frk1_moe_compensator(runner_l1.routed_experts, mcomp_l1)
                with torch.no_grad():
                    eager = runner_l1(x_cg, rl_cg).clone()
                    for _ in range(3):
                        _ = runner_l1(x_cg, rl_cg)
                    torch.cuda.synchronize()
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        cg_out = runner_l1(x_cg, rl_cg)
                    cg.replay()
                    torch.cuda.synchronize()
                    assert (cg_out.float() - eager.float()).abs().max().item() == 0.0

                # Verify GPU-resident 3D Mode-C (2.75 bpw) active-expert MoE execution (0 BF16 expansion!)
                from frank.mode_c import quantize_mode_c
                mc13 = quantize_mode_c(w13_l1.float(), n16=44)
                mc2 = quantize_mode_c(w2_l1.float(), n16=44)
                with torch.device(dev):
                    runner_mc = FusedMoEFactory(
                        num_experts=e_cnt, top_k=topk, hidden_size=h_dim, intermediate_size=i_dim,
                        params_dtype=torch.bfloat16, quant_config=qcfg,
                        prefix="language_model.model.layers.3.mlp.experts",
                    )
                assert runner_mc.routed_experts.quant_method.attach_frk1_mode_c_experts(runner_mc.routed_experts, mc13, mc2)
                assert runner_mc.routed_experts.w13_weight.numel() == 0  # 0 BF16 expansion!
                with torch.no_grad():
                    out_mc = runner_mc(x_cg, rl_cg)
                    assert torch.isfinite(out_mc).all() and out_mc.shape == x_cg.shape

    def test_vram_ladder_math_and_host_mmap_ple_mount(self, tmp_path: Path):
        """Verify exact VRAM-tier ladder math, PLE/vision offload invariants, and 0-GPU-VRAM PLE mounting."""
        import types
        from frank.cli import main as frank_cli_main
        from frank.container import save_frk1, to_frk1_record
        from frank.hf_loader import FrankHostMmapEmbedding
        from frank.mode_n import quantize_int4_uint4b8
        from frank.vllm_quant import FrankModelLoader
        from frank.vram_ladder import build_vram_ladder, format_vram_ladder

        # 1. Verify strict VRAM budgets, 100% Marlin-pure preference, & Engram/PLE host-mmap on Qwen4-35B-A3B & Muse-30B
        for key in ("qwen4-35b-a3b", "muse-glimmer-30b"):
            ladder = build_vram_ladder(key, vram_tiers_gb=(80, 48, 32, 24, 16, 12))
            assert len(ladder) == 6
            txt = format_vram_ladder(ladder)
            assert "Frank VRAM-Tier Quant Ladder" in txt
            for r in ladder:
                if r.feasible:
                    assert r.total_gpu_gib <= r.vram_gb + 1e-3, f"{key} {r.tier_label} exceeded VRAM!"
                    assert r.achieved_ctx >= 8192
                    assert r.quantize_cmd and r.serve_cmd

        # Qwen4-35B-A3B must offload its 9.84 GiB 4-bit Engram/PLE to host on >=12GB and stay Marlin-pure on >=24GB!
        # Reconciled Q2-XS fits 16GB all-in-VRAM (offload_vision=False, offload_embed_tokens=False), while 12GB offloads vision+embed_tokens.
        q4_ladder = {r.tier_label: r for r in build_vram_ladder("qwen4-35b-a3b", vram_tiers_gb=(48, 32, 24, 16, 12))}
        assert q4_ladder["24GB"].feasible is True
        assert q4_ladder["24GB"].marlin_pure is True
        assert q4_ladder["32GB"].marlin_pure is True
        assert q4_ladder["48GB"].marlin_pure is True
        assert q4_ladder["24GB"].offload_engram_ple is True
        assert q4_ladder["24GB"].ple_gpu_gib == 0.0
        assert q4_ladder["24GB"].ple_host_gib > 9.0
        assert q4_ladder["16GB"].artifact_name == "q2-xs"
        assert q4_ladder["16GB"].offload_engram_ple is True
        assert q4_ladder["16GB"].offload_vision is False
        assert q4_ladder["16GB"].offload_embed_tokens is False
        assert q4_ladder["12GB"].artifact_name == "q2-xs"
        assert q4_ladder["12GB"].offload_vision is True
        assert q4_ladder["12GB"].offload_embed_tokens is True
        assert q4_ladder["24GB"].achieved_ctx >= 65536
        assert q4_ladder["24GB"].max_ctx_manifold >= 262144  # >=256k max context on 24GB via PLE offload + ManifoldKV!
        assert q4_ladder["48GB"].quality_score >= q4_ladder["32GB"].quality_score >= q4_ladder["24GB"].quality_score
        # Strictly downward-only ceiling at `nl` (zero upward `fisher_fp8_frac` expansion!)
        assert q4_ladder["24GB"].fisher_fp8_frac == 0.0
        assert q4_ladder["32GB"].fisher_fp8_frac == 0.0
        # Offloading vision on 24GB directly frees GPU weight VRAM vs keeping vision on GPU
        q4_24_novis = build_vram_ladder("qwen4-35b-a3b", vram_tiers_gb=(24,), offload_vision=True)[0]
        q4_24_vis = build_vram_ladder("qwen4-35b-a3b", vram_tiers_gb=(24,), offload_vision=False)[0]
        assert q4_24_novis.offload_vision is True and q4_24_vis.offload_vision is False
        assert q4_24_novis.weights_gpu_gib <= q4_24_vis.weights_gpu_gib + 1e-6

        # CLI `frank ladder` smoke check
        assert frank_cli_main(["ladder", "qwen4-35b-a3b", "--vram-tiers", "48,32,24,16,12"]) == 0

        # 2. Verify `quantize_hf_model(..., target_vram_gb=24)` writes `vram_recipe` ledger into manifest
        torch.manual_seed(7)
        tiny_cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        tiny_m = Qwen2ForCausalLM(tiny_cfg).eval()
        out_dir = tmp_path / "tiny_24g"
        rep = quantize_hf_model(tiny_m, out_dir, target_vram_gb=24.0, calib_mode="online", device="cpu", verbose=False)
        assert "vram_recipe" in rep.manifest
        assert rep.manifest["vram_recipe"]["vram_gb"] == 24.0
        assert rep.manifest["vram_recipe"]["feasible"] is True

        # 3. Verify FrankModelLoader mounts 4-bit GateRQ Engram/PLE (0 GPU B) AND CPU-offloaded untied embed_tokens!
        from frank.vllm_quant import FrankCPUOffloadEmbedding
        from frank.container import make_raw_frk1_record

        torch.manual_seed(13)
        ple_w = torch.randn(128, 64) * 0.05
        emb_w = torch.randn(256, 64) * 0.05
        q_ple = quantize_int4_uint4b8(ple_w, group_size=32)
        rec_ple = to_frk1_record("model.language_model.ngram_embedding.shard_0.weight", q_ple)
        rec_ple.extra_meta.update({"role": "engram_ple_4bit_mmap"})
        rec_emb = make_raw_frk1_record("model.language_model.embed_tokens.weight", emb_w.to(torch.bfloat16))
        ple_dir = tmp_path / "ple_vllm"
        ple_dir.mkdir()
        save_frk1(
            ple_dir / "model.frk1",
            {rec_ple.name: rec_ple, rec_emb.name: rec_emb},
            metadata={"vram_recipe": {"offload_embed_tokens": True}},
        )

        class _DummyVLLMWithPLE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = nn.Module()
                self.language_model.model = nn.Module()
                self.language_model.model.embed_tokens = nn.Embedding(256, 64)
                self.language_model.model.ngram_embedding = nn.Module()
                self.language_model.model.ngram_embedding.shard_0 = nn.Embedding(128, 64)
                self.remaining: list[str] = []

            def load_weights(self, weights) -> None:
                for name, _ in weights:
                    self.remaining.append(name)

        dm = _DummyVLLMWithPLE()
        loader = FrankModelLoader(load_config=None)
        loader.load_weights(dm, types.SimpleNamespace(model=str(ple_dir), dtype=torch.bfloat16))
        mounted = dm.language_model.model.ngram_embedding.shard_0
        mounted_emb = dm.language_model.model.embed_tokens
        assert isinstance(mounted, FrankHostMmapEmbedding)
        assert isinstance(mounted_emb, FrankCPUOffloadEmbedding)
        assert dm._frank_host_mmap_ple_count == 1
        assert dm._frank_embed_tokens_cpu_offloaded is True
        assert "model.language_model.ngram_embedding.shard_0.weight" not in dm.remaining
        assert "model.language_model.embed_tokens.weight" not in dm.remaining
        assert sum(p.numel() for p in mounted.parameters()) == 0
        assert mounted_emb.weight.device.type == "cpu"
        q_ids = torch.tensor([[0, 17, 63, 127]], dtype=torch.long)
        got = mounted(q_ids).float()
        ref = ple_w[q_ids]
        cos = torch.nn.functional.cosine_similarity(got.reshape(-1, 64), ref.reshape(-1, 64), dim=-1).mean().item()
        assert cos > 0.99
        got_emb = mounted_emb(q_ids).float()
        assert torch.allclose(got_emb, emb_w.to(torch.bfloat16)[q_ids].float())
        mounted.close()

        # 4. Verify FrankMoEOuterCompensator fitting + FRK1 roundtrip + HF ladder card renderer
        from frank.compensator import FrankMoEOuterCompensator, fit_moe_outer_svd_compensator
        from frank.container import load_frk1
        from frank.mode_n import quantize_nvfp4
        from frank.vram_ladder import render_hf_ladder_card

        torch.manual_seed(29)
        e_c, h_c, i_c = 4, 64, 64
        w13_c = torch.randn(e_c, 2 * i_c, h_c) * 0.08
        w2_c = torch.randn(e_c, h_c, i_c) * 0.08
        q13_c = quantize_nvfp4(w13_c.reshape(e_c * 2 * i_c, h_c)).dequantize(torch.float32).view(e_c, 2 * i_c, h_c)
        q2_c = quantize_nvfp4(w2_c.reshape(e_c * h_c, i_c)).dequantize(torch.float32).view(e_c, h_c, i_c)
        x_cal = torch.randn(48, h_c)
        mcomp, mstats = fit_moe_outer_svd_compensator(w13_c, w2_c, q13_c, q2_c, x_cal, rank=8)
        assert mcomp is not None and mstats["accepted_experts"] >= 1.0 and mstats["rel_reduction"] > 0.03
        mc_p = tmp_path / "moe_comp.frk1"
        save_frk1(mc_p, {"layer.0.mlp.experts.frank_moe_comp": mcomp.to_frk1_record("layer.0.mlp.experts.frank_moe_comp")})
        loaded_mc, _, _ = load_frk1(mc_p, reconstruct_typed=True)
        mcomp2 = loaded_mc["layer.0.mlp.experts.frank_moe_comp"]
        assert isinstance(mcomp2, FrankMoEOuterCompensator)
        assert torch.equal(mcomp2.a_weight, mcomp.a_weight)

        card = render_hf_ladder_card(
            q4_ladder["24GB"],
            repo_id="darioooooo0o/Qwen4-35B-A3B-Frank-24GB",
            base_model_id="Qwen/Qwen4-35B-A3B",
            all_tiers=list(q4_ladder.values()),
        )
        assert "FRANK_HOST_MMAP_PLE=1" in card and "darioooooo0o/Qwen4-35B-A3B-Frank-24GB" in card
        assert "https://github.com/riceharvest/frank" in card and "@imdariotoo" in card

    def test_vllm_parity_fixes_pinned_embed_sharded_ple_hf_resolve_and_attn_gate(self, tmp_path: Path):
        """Regression tests for vLLM parity fixes (output_gate_proj, gate_up_proj no-spike, pinned offload embed, sharded PLE, HF resolve, model_type)."""
        import types
        from frank.container import save_frk1, to_frk1_record
        from frank.hf_loader import FrankShardedHostMmapEmbedding
        from frank.mode_n import dequantize_int4_uint4b8, quantize_int4_uint4b8, quantize_nvfp4
        from frank.vllm_quant import (
            FrankCPUOffloadEmbedding,
            FrankLinearMethod,
            FrankModelLoader,
            FrankQuantizationConfig,
            _is_vllm_attention_prefix,
        )

        # 1. MuseGlimmer `output_gate_proj` must be recognized as an attention projection
        assert _is_vllm_attention_prefix("model.layers.0.self_attn.output_gate_proj") is True
        qcfg_bf16 = FrankQuantizationConfig(preset="lossless-max", mode="FP8_BLK128", attn_precision="bf16", is_prequantized=True)
        assert qcfg_bf16._is_layer_protected("model.layers.0.self_attn.output_gate_proj") is True
        qcfg_fp8 = FrankQuantizationConfig(preset="near-lossless", mode="MODE_N_NVFP4", attn_precision="fp8", is_prequantized=True)
        assert qcfg_fp8._is_layer_protected("model.layers.0.self_attn.output_gate_proj") is False
        assert qcfg_fp8._resolve_layer_mode("model.layers.0.self_attn.output_gate_proj") == FrankMode.FP8_BLK128

        # 2. `gate_up_proj` must NOT call `_materialize_fallback_weight` before direct FRK1 attach
        torch.manual_seed(3)
        w_g = torch.randn(64, 64) * 0.05
        w_u = torch.randn(64, 64) * 0.05
        q_gu = quantize_nvfp4(torch.cat([w_g, w_u], dim=0))
        q_g = type(q_gu)(w_packed=q_gu.w_packed[:64].clone(), w_scales=q_gu.w_scales[:64].clone(), s_global=q_gu.s_global, shape=(64, 64), group_size=q_gu.group_size)
        q_u = type(q_gu)(w_packed=q_gu.w_packed[64:].clone(), w_scales=q_gu.w_scales[64:].clone(), s_global=q_gu.s_global, shape=(64, 64), group_size=q_gu.group_size)
        gu_dir = tmp_path / "gu_nospike"
        gu_dir.mkdir()
        save_frk1(
            gu_dir / "model.frk1",
            {
                "model.layers.0.mlp.gate_proj.weight": to_frk1_record("model.layers.0.mlp.gate_proj.weight", q_g),
                "model.layers.0.mlp.up_proj.weight": to_frk1_record("model.layers.0.mlp.up_proj.weight", q_u),
            },
        )
        fallback_calls = []

        class _SpyLinearMethod(FrankLinearMethod):
            def _materialize_fallback_weight(self, layer: nn.Module) -> None:
                fallback_calls.append(self.prefix)
                super()._materialize_fallback_weight(layer)

        spy_m = _SpyLinearMethod(qcfg_fp8, prefix="model.layers.0.mlp.gate_up_proj", layer_mode=FrankMode.MODE_N_NVFP4)
        gu_layer = nn.Module()
        spy_m.create_weights(gu_layer, 64, [64, 64], 64, 128, torch.bfloat16)
        gu_layer.quant_method = spy_m

        class _MiniGU(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Module()])
                self.model.layers[0].mlp = nn.Module()
                self.model.layers[0].mlp.gate_up_proj = gu_layer
                self.rem: list[str] = []

            def load_weights(self, ws) -> None:
                for n, _ in ws:
                    self.rem.append(n)

        mini_gu = _MiniGU()
        FrankModelLoader(load_config=None).load_weights(mini_gu, types.SimpleNamespace(model=str(gu_dir), dtype=torch.bfloat16))
        assert fallback_calls == [], f"gate_up_proj unexpectedly materialized fallback BF16 weight: {fallback_calls}"
        assert mini_gu.rem == [] and getattr(gu_layer, "_frank_preloaded_frk1", False) is True

        # 3. `FrankCPUOffloadEmbedding`: 0 B GPU VRAM, adversarial OOB/negative/empty IDs, CUDAGraph & fullgraph compile
        w_emb = torch.randn(512, 128, dtype=torch.bfloat16)
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if dev.type == "cuda":
            torch.cuda.synchronize()
            v0 = torch.cuda.memory_allocated(dev)
        off_emb = FrankCPUOffloadEmbedding(w_emb, out_dtype=torch.bfloat16)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(dev) == v0
            assert off_emb.weight.is_pinned()
            # Calling `.to("cuda")` and `.to_empty(device="cuda")` must keep `weight` pinned on CPU (0 GPU VRAM)!
            off_emb.to(dev)
            off_emb.to_empty(device=dev)
            torch.cuda.synchronize()
            assert off_emb.weight.device.type == "cpu" and off_emb.weight.is_pinned()
            assert torch.cuda.memory_allocated(dev) == v0
        adv_ids = torch.tensor([[-1, 0, 511, 512], [7, 9999, 42, -5]], device=dev, dtype=torch.long).T
        got_adv = off_emb(adv_ids)
        assert got_adv.shape == (4, 2, 128) and got_adv.device == dev
        for r_i in range(4):
            for c_i in range(2):
                tid = int(adv_ids[r_i, c_i].item())
                if 0 <= tid < 512:
                    assert (got_adv[r_i, c_i].cpu() - w_emb[tid]).abs().max().item() == 0.0
                else:
                    assert got_adv[r_i, c_i].abs().max().item() == 0.0
        assert off_emb(torch.empty((0,), device=dev, dtype=torch.long)).shape == (0, 128)
        if dev.type == "cuda":
            g_ids = torch.tensor([1, 511, -1, 512], device=dev, dtype=torch.long)
            _ = off_emb(g_ids)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                g_out = off_emb(g_ids)
            g_ids.copy_(torch.tensor([500, 0, 999, 13], device=dev, dtype=torch.long))
            cg.replay()
            torch.cuda.synchronize()
            assert (g_out[0].cpu() - w_emb[500]).abs().max().item() == 0.0
            assert g_out[2].abs().max().item() == 0.0

        # 4. Sharded vLLM Qwen4 PLE host-mmap mounting (`FrankShardedHostMmapEmbedding`)
        ple_dir = tmp_path / "sharded_ple"
        ple_dir.mkdir()
        shard_refs = []
        ple_recs = {}
        for si, nrows in enumerate((24, 24, 16)):
            qi = quantize_int4_uint4b8(torch.randn(nrows, 128) * 0.1, group_size=128)
            shard_refs.append(dequantize_int4_uint4b8(qi, dtype=torch.bfloat16))
            rec = to_frk1_record(f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight", qi)
            rec.extra_meta["role"] = "engram_ple_4bit_mmap"
            ple_recs[rec.name] = rec
        save_frk1(ple_dir / "model.frk1", ple_recs)

        class _FakeVLLMPle(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
                self.model.layers[1].ple = nn.Module()
                self.model.layers[1].ple.ple_embedding = nn.Module()
                self.model.layers[1].ple.ple_embedding.ngram_embedding = nn.Module()
                self.rem: list[str] = []

            def load_weights(self, ws) -> None:
                for n, _ in ws:
                    self.rem.append(n)

        fp = _FakeVLLMPle()
        FrankModelLoader(load_config=None).load_weights(fp, types.SimpleNamespace(model=str(ple_dir), dtype=torch.bfloat16))
        assert fp._frank_host_mmap_ple_count == 3 and fp.rem == []
        sh_mod = fp.model.layers[1].ple.ple_embedding.ngram_embedding
        assert isinstance(sh_mod, FrankShardedHostMmapEmbedding)
        assert sh_mod.supports_prefetch is False and sh_mod.org_vocab_size == 64
        full_ref = torch.cat(shard_refs, dim=0)
        q_ids = torch.tensor([[0, 23, 24, 47, 48, 63, -1, 64]], device=dev, dtype=torch.long)
        got_sh = sh_mod(q_ids)
        assert got_sh.shape == (1, 8, 128) and got_sh.device == dev
        for j, tid in enumerate(q_ids[0].tolist()):
            if 0 <= tid < 64:
                assert (got_sh[0, j].cpu() - full_ref[tid]).abs().max().item() == 0.0
            else:
                assert got_sh[0, j].abs().max().item() == 0.0
        assert sh_mod(torch.empty((0, 4), device=dev, dtype=torch.long)).shape == (0, 4, 128)
        # Verify vLLM Qwen4ExpPLELayer hooks: `.dequantize(...)` and `.bind_file_shards()`
        deq_same = sh_mod.dequantize(got_sh, torch.bfloat16)
        assert deq_same is got_sh
        deq_f32 = sh_mod.dequantize(got_sh, torch.float32)
        assert deq_f32.dtype == torch.float32 and torch.equal(deq_f32, got_sh.float())
        assert sh_mod.bind_file_shards() is None
        sh_mod.close()

        # 5. `FrankModelLoader._resolve_frk1_path`: HF Hub resolution + FRANK_TIER traversal & missing-tier rejection
        import os as _os
        import huggingface_hub
        orig_dl = huggingface_hub.hf_hub_download
        seen_calls = []
        fake_f = tmp_path / "hub_nl.frk1"
        fake_f.write_bytes(b"FRK1")

        def _fake_hf_dl(repo_id, filename, revision=None, cache_dir=None):
            seen_calls.append((repo_id, filename, revision, cache_dir))
            if filename == "nl/model.frk1":
                return str(fake_f)
            raise FileNotFoundError(filename)

        huggingface_hub.hf_hub_download = _fake_hf_dl
        orig_tier = _os.environ.pop("FRANK_TIER", None)
        try:
            ldr = FrankModelLoader(load_config=types.SimpleNamespace(download_dir=str(tmp_path)))
            p_res = ldr._resolve_frk1_path(types.SimpleNamespace(model="darioooooo0o/Muse-Glimmer-1.5-30B-Frank", revision="main"))
            assert Path(p_res) == fake_f
            assert [c[1] for c in seen_calls] == ["model.frk1", "nl/model.frk1"]

            # Path traversal in FRANK_TIER must raise ValueError
            safe_root = tmp_path / "tier_root"
            safe_root.mkdir()
            (safe_root / "model.frk1").write_bytes(b"FRK1")
            evil_dir = tmp_path / "evil_tier"
            evil_dir.mkdir()
            (evil_dir / "model.frk1").write_bytes(b"FRK1")
            for bad_tier in ("../evil_tier", "/etc", "a/b", "a\\b", ".."):
                _os.environ["FRANK_TIER"] = bad_tier
                with pytest.raises(ValueError, match="Invalid FRANK_TIER"):
                    ldr._resolve_frk1_path(types.SimpleNamespace(model=str(safe_root)))
            # Explicit nonexistent FRANK_TIER must raise FileNotFoundError (NOT silently load root model.frk1!)
            _os.environ["FRANK_TIER"] = "nonexistent_tier"
            with pytest.raises(FileNotFoundError, match="FRANK_TIER"):
                ldr._resolve_frk1_path(types.SimpleNamespace(model=str(safe_root)))
            # When mdir itself IS the named tier directory, `mdir/model.frk1` resolves cleanly
            _os.environ["FRANK_TIER"] = "tier_root"
            assert Path(ldr._resolve_frk1_path(types.SimpleNamespace(model=str(safe_root)))) == safe_root / "model.frk1"
        finally:
            huggingface_hub.hf_hub_download = orig_dl
            if orig_tier is None:
                _os.environ.pop("FRANK_TIER", None)
            else:
                _os.environ["FRANK_TIER"] = orig_tier

        # 6. Streaming quantizer preserves `model_type` & `text_config.model_type` on unknown config fallback
        from safetensors.torch import save_file
        from frank.hf_quantize import quantize_hf_model_streaming

        unk_src = tmp_path / "unk_qwen4_src"
        unk_out = tmp_path / "unk_qwen4_out"
        unk_src.mkdir()
        (unk_src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["UnknownFutureMoeForConditionalGeneration"],
                    "model_type": "unknown_future_moe",
                    "text_config": {
                        "model_type": "unknown_future_moe_text",
                        "hidden_size": 64,
                        "num_hidden_layers": 1,
                        "vocab_size": 128,
                    },
                }
            ),
            encoding="utf-8",
        )
        save_file(
            {
                "model.language_model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.02,
                "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
                "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.02,
            },
            str(unk_src / "model.safetensors"),
        )
        quantize_hf_model_streaming(
            str(unk_src), str(unk_out), preset="near-lossless", calib_mode="online", device="cpu", dtype=torch.bfloat16, verbose=False
        )
        out_cfg = json.loads((unk_out / "config.json").read_text(encoding="utf-8"))
        assert out_cfg["model_type"] == "unknown_future_moe"
        assert out_cfg["text_config"]["model_type"] == "unknown_future_moe_text"
        assert out_cfg["quantization_config"]["quant_method"] == "frank"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for vLLM MXFP4 MoE Marlin test")
    def test_vllm_mxfp4_h32_3d_moe_marlin_parity_and_cudagraph(self, tmp_path: Path):
        """3D MXFP4 (+ H_32) MoE experts direct-attach via Marlin PTX with zero BF16 spike, zero double-quant, and CUDAGraph parity."""
        import socket
        import types

        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.distributed import init_distributed_environment, initialize_model_parallel
            from vllm.forward_context import set_forward_context
            from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
            from vllm.v1.worker.workspace import init_workspace_manager
        except Exception:
            pytest.skip("vLLM FusedMoEFactory unavailable in this venv")

        from frank.container import save_frk1, to_frk1_record
        from frank.mode_m import dequantize_mx, quantize_mxfp4
        from frank.vllm_quant import FrankModelLoader, FrankQuantizationConfig, _marlin_enabled_for_device

        dev = torch.device("cuda:0")
        if not _marlin_enabled_for_device(dev):
            pytest.skip("vLLM Marlin unavailable on this GPU")

        e_cnt, h_dim, i_dim, topk = 8, 256, 128, 2
        qcfg = FrankQuantizationConfig(preset="balanced", mode="MODE_M_MXFP4_H32", rot_seed=1337, is_prequantized=True)
        vcfg = VllmConfig()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        with set_current_vllm_config(vcfg):
            try:
                init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0)
                initialize_model_parallel(1, 1)
            except AssertionError:
                pass
            try:
                init_workspace_manager(dev)
            except Exception:
                pass

            for li_rot, rot_seed in enumerate((0, 1337)):
                torch.manual_seed(41 + rot_seed)
                q13 = quantize_mxfp4(torch.randn(e_cnt * 2 * i_dim, h_dim) * 0.05, rot_seed=rot_seed)
                q2 = quantize_mxfp4(torch.randn(e_cnt * h_dim, i_dim) * 0.05, rot_seed=rot_seed)
                r13 = to_frk1_record(f"model.language_model.layers.{li_rot}.mlp.experts.gate_up_proj", q13)
                r13.extra_meta["packed_3d_shape"] = [e_cnt, 2 * i_dim, h_dim]
                r2 = to_frk1_record(f"model.language_model.layers.{li_rot}.mlp.experts.down_proj", q2)
                r2.extra_meta["packed_3d_shape"] = [e_cnt, h_dim, i_dim]
                tdir = tmp_path / f"mx_rot_{rot_seed}"
                tdir.mkdir()
                save_frk1(tdir / "model.frk1", {r13.name: r13, r2.name: r2})

                with torch.device(dev):
                    class _MiniMxMoE(nn.Module):
                        def __init__(self, layer_i: int) -> None:
                            super().__init__()
                            self.model = nn.Module()
                            self.model.layers = nn.ModuleList([nn.Module() for _ in range(layer_i + 1)])
                            self.model.layers[layer_i].mlp = nn.Module()
                            self.model.layers[layer_i].mlp.experts = FusedMoEFactory(
                                num_experts=e_cnt,
                                top_k=topk,
                                hidden_size=h_dim,
                                intermediate_size=i_dim,
                                params_dtype=torch.bfloat16,
                                quant_config=qcfg,
                                prefix=f"model.layers.{layer_i}.mlp.experts",
                            )
                            self.rem: list[str] = []

                        def load_weights(self, ws) -> None:
                            for n, _ in ws:
                                self.rem.append(n)

                    mm = _MiniMxMoE(li_rot)

                FrankModelLoader(load_config=None).load_weights(mm, types.SimpleNamespace(model=str(tdir), dtype=torch.bfloat16))
                assert mm.rem == [], f"MXFP4 MoE experts should direct-attach without fallback: {mm.rem}"
                re_mod = mm.model.layers[li_rot].mlp.experts.routed_experts
                assert re_mod._frank_moe_preloaded is True
                assert re_mod.quant_method._active_kind == "mxfp4"
                re_mod.quant_method.process_weights_after_loading(re_mod)

                w13_ref = dequantize_mx(q13, dtype=torch.float32, undo_rotation=True).to(dev).view(e_cnt, 2 * i_dim, h_dim)
                w2_ref = dequantize_mx(q2, dtype=torch.float32, undo_rotation=True).to(dev).view(e_cnt, h_dim, i_dim)
                runner = mm.model.layers[li_rot].mlp.experts
                with set_forward_context(None, vcfg):
                    for m_sz in (1, 4, 16, 32):
                        x = torch.randn(m_sz, h_dim, device=dev, dtype=torch.bfloat16) * 0.5
                        rl = torch.randn(m_sz, e_cnt, device=dev, dtype=torch.bfloat16)
                        with torch.no_grad():
                            out = runner(x, rl)
                            tw, tids = runner.router.select_experts(x, rl)
                            ref = torch.zeros(m_sz, h_dim, device=dev, dtype=torch.float32)
                            for t in range(m_sz):
                                for ki in range(topk):
                                    eid = int(tids[t, ki].item())
                                    gu = torch.nn.functional.linear(x[t : t + 1].float(), w13_ref[eid])
                                    gp, up = gu.chunk(2, dim=-1)
                                    act = torch.nn.functional.silu(gp) * up
                                    y = torch.nn.functional.linear(act, w2_ref[eid])
                                    ref[t : t + 1] += y * tw[t, ki].float()
                            rel = (out.float() - ref).norm().item() / ref.norm().clamp_min(1e-6).item()
                            assert rel < 0.015, f"MXFP4 MoE rot_seed={rot_seed} M={m_sz} rel={rel:.6f}"
                    # Verify empty-batch M=0 guard (zero Marlin Invalid MNK crash!)
                    x0 = torch.empty((0, h_dim), device=dev, dtype=torch.bfloat16)
                    rl0 = torch.empty((0, e_cnt), device=dev, dtype=torch.bfloat16)
                    with torch.no_grad():
                        out0 = runner(x0, rl0)
                        assert out0.shape == (0, h_dim) and out0.dtype == torch.bfloat16
                    # Verify CUDAGraph capture + replay
                    xg = torch.randn(4, h_dim, device=dev, dtype=torch.bfloat16) * 0.5
                    rlg = torch.randn(4, e_cnt, device=dev, dtype=torch.bfloat16)
                    _ = runner(xg, rlg)
                    torch.cuda.synchronize()
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        og = runner(xg, rlg)
                    xg.copy_(torch.randn(4, h_dim, device=dev, dtype=torch.bfloat16) * 0.5)
                    cg.replay()
                    torch.cuda.synchronize()
                    assert (og - runner(xg, rlg)).abs().max().item() == 0.0


class TestStage2VLLMKernelUnlocks:
    """Comprehensive GPU + CPU parity, CUDAGraph, compile, and residency tests for Stage 2 vLLM unlocks."""

    def test_stage2_zipf_lm_head_native_vllm_parity_compile_cudagraph_and_real_frk1(self, tmp_path: Path):
        """Deliverable 1: Native compressed Zipf-MCKP `lm_head` (0 BF16 vocab dequant), ParallelLMHead, compile, CUDAGraph, & real FRK1."""
        import gc
        import socket
        import types
        from frank.container import FRK1BlobSpec, FRK1TensorRecord, _bytes_to_tensor, from_frk1_record, read_frk1_header, save_frk1
        from frank.mode_n import NVFP4Tensor, dequantize_nvfp4
        from frank.vllm_quant import (
            FrankModelLoader,
            FrankQuantizationConfig,
            FrankZipfLMHead,
            FrankZipfLMHeadMethod,
            FrankZipfTiedEmbedding,
        )
        from frank.zipf_mckp import _dequantize_signed_e4m3_rows, quantize_zipf_mckp_vocab

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

        # 1. Synthetic 3-tier Zipf (FP8 + NVFP4 + Mode-C n44/n48), plus BF16 tier0 + INT4 tier1 + Split-K shape + padded vocab!
        for case_idx, (v_sz, h_sz, t0_dt, t1_mode, t2_n16, out_v) in enumerate([
            (256, 128, "fp8", "nvfp4", 48, 256),
            (256, 128, "fp8", "nvfp4", 44, 320),   # padded out_vocab_size > vocab_size + n16=44
            (192, 128, "bf16", "int4", 48, 192),   # BF16 tier0 + INT4 tier1
            (256, 2048, "fp8", "nvfp4", 48, 256),  # Split-K shape (N_tier <= 1024, K >= 2048)
        ]):
            torch.manual_seed(500 + case_idx)
            w = torch.randn(v_sz, h_sz, dtype=torch.float32) * 0.08
            bias = torch.randn(out_v, dtype=torch.bfloat16) * 0.02
            if out_v > v_sz:
                bias[v_sz:] = 0.0
            vocab = quantize_zipf_mckp_vocab(
                w, tier0_size=32, tier1_size=128, tier0_dtype=t0_dt, tier1_mode=t1_mode, tier2_n16=t2_n16
            )
            w_ref = vocab.dequantize(dtype=torch.float32)

            # Test both CPU and CUDA (when available)
            for run_dev in ([torch.device("cpu"), dev] if dev.type == "cuda" else [torch.device("cpu")]):
                lm = FrankZipfLMHead(vocab, device=run_dev, out_vocab_size=out_v, bias=bias)
                assert lm.counted_bytes() < v_sz * h_sz * 2  # strictly compressed vs BF16!
                for m in (0, 1, 4, 16):
                    x = torch.randn(m, h_sz, device=run_dev, dtype=torch.bfloat16) * 0.5
                    with torch.no_grad():
                        y = lm(x)
                    assert y.shape == (m, out_v) and y.dtype == torch.bfloat16 and y.device == run_dev
                    if m > 0:
                        y_ref = torch.matmul(x.cpu().float(), w_ref.T) + bias[:v_sz].float()
                        rel_err = (y[:, :v_sz].cpu().float() - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item()
                        assert rel_err < 0.005, f"Zipf case {case_idx} dev={run_dev} M={m} rel_err={rel_err}"
                        if out_v > v_sz:
                            assert y[:, v_sz:].abs().max().item() == 0.0

                # Tied embed_lookup parity across all 3 tiers
                probe_ids = torch.tensor([[0, 15, 50, 150, v_sz - 1]], device=run_dev, dtype=torch.long)
                emb = lm.embed_lookup(probe_ids, dtype=torch.float32)
                assert (emb.cpu() - w_ref[probe_ids.cpu()]).abs().max().item() < 1e-4

        # 2. FrankModelLoader native Zipf attachment onto vLLM ParallelLMHead (or mock lm_head) with ZERO BF16 dequant!
        torch.manual_seed(601)
        v_ld, h_ld = 256, 128
        w_ld = torch.randn(v_ld, h_ld, dtype=torch.float32) * 0.1
        qv_ld = quantize_zipf_mckp_vocab(w_ld, tier0_size=32, tier1_size=128, tier0_dtype="fp8", tier1_mode="nvfp4", tier2_n16=48)
        z_dir = tmp_path / "zipf_loader_test"
        z_dir.mkdir()
        save_frk1(
            z_dir / "model.frk1",
            {"lm_head.weight": qv_ld.to_frk1_record("lm_head.weight")},
            metadata={"architecture": {"lm_head_name": "lm_head", "embed_tokens_name": "model.embed_tokens", "tied_embed_tokens_source": "lm_head"}},
        )

        class _MockLMModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(v_ld, h_ld)
                self.lm_head = nn.Linear(h_ld, v_ld, bias=False).to(dev)
                self.rem: list[str] = []

            def load_weights(self, ws) -> None:
                for n, _ in ws:
                    self.rem.append(n)

        mm = _MockLMModel()
        FrankModelLoader(load_config=None).load_weights(mm, types.SimpleNamespace(model=str(z_dir), dtype=torch.bfloat16))
        assert mm._frank_zipf_lm_head_attached is True
        assert isinstance(mm.lm_head, FrankZipfLMHead)
        assert isinstance(mm.model.embed_tokens, FrankZipfTiedEmbedding)
        assert mm.rem == [], f"Zipf lm_head should NOT fall back to BF16 remaining_weights: {mm.rem}"

        # Also test real vLLM ParallelLMHead + LogitsProcessor when vLLM is installed in this venv
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.distributed import init_distributed_environment, initialize_model_parallel
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
            _has_vllm_lm = True
        except Exception:
            _has_vllm_lm = False

        if _has_vllm_lm and dev.type == "cuda":
            vcfg = VllmConfig()
            qcfg = FrankQuantizationConfig(preset="near-lossless", mode="MODE_N_NVFP4", is_prequantized=True)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            with set_current_vllm_config(vcfg):
                try:
                    init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0)
                    initialize_model_parallel(1, 1)
                except AssertionError:
                    pass
                with torch.device(dev):
                    class _VllmLMHolder(nn.Module):
                        def __init__(self) -> None:
                            super().__init__()
                            self.lm_head = ParallelLMHead(v_ld, h_ld, params_dtype=torch.bfloat16, quant_config=qcfg, prefix="lm_head")
                            self.rem: list[str] = []

                        def load_weights(self, ws) -> None:
                            for n, _ in ws:
                                self.rem.append(n)

                    vh = _VllmLMHolder()
                assert isinstance(vh.lm_head.quant_method, FrankZipfLMHeadMethod)
                assert vh.lm_head.weight.numel() == 0  # 0-byte placeholder!
                FrankModelLoader(load_config=None).load_weights(vh, types.SimpleNamespace(model=str(z_dir), dtype=torch.bfloat16))
                assert vh._frank_zipf_lm_head_attached is True and vh.rem == []
                assert "weight" not in vh.lm_head._parameters  # 0 BF16 bytes on GPU!
                lp = LogitsProcessor(v_ld)
                x_lp = torch.randn(4, h_ld, device=dev, dtype=torch.bfloat16) * 0.5
                logits_lp = lp._get_logits(x_lp, vh.lm_head, None)
                y_ref_lp = torch.matmul(x_lp.cpu().float(), qv_ld.dequantize(torch.float32).T)
                rel_lp = (logits_lp.cpu().float() - y_ref_lp).norm().item() / y_ref_lp.norm().clamp_min(1e-6).item()
                assert rel_lp < 0.005

        # 3. Verify torch.compile(fullgraph=True) + zero-sync CUDAGraph on CUDA + REAL Qwen4-NL & Muse-NL lm_head tensors!
        if dev.type == "cuda":
            # Compiled + CUDAGraph check on synthetic 3-tier Zipf
            lm_cg = FrankZipfLMHead(qv_ld, device=dev)
            comp_fn = torch.compile(lambda inp: lm_cg(inp), fullgraph=True, dynamic=True)
            for m_c in (0, 1, 4, 16):
                xc = torch.randn(m_c, h_ld, device=dev, dtype=torch.bfloat16) * 0.5
                assert torch.equal(comp_fn(xc), lm_cg(xc))
            xg = torch.randn(4, h_ld, device=dev, dtype=torch.bfloat16) * 0.5
            _ = lm_cg(xg)
            torch.cuda.synchronize()
            prev_sync = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    yg = lm_cg(xg)
                xn = torch.randn(4, h_ld, device=dev, dtype=torch.bfloat16) * 0.5
                xg.copy_(xn)
                cg.replay()
                yeg = lm_cg(xn)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            torch.cuda.synchronize()
            assert (yg - yeg).abs().max().item() == 0.0

            # Real model.frk1 lm_head checks (when local cache files exist)
            real_models = [
                ("qwen4-nl", Path("/home/dario/.cache/frank_b70_eval/qwen4-nl/nl/model.frk1"), 0.35),
                ("muse-nl", Path("/home/dario/.cache/frank_b70_eval/muse-nl/model.frk1"), 0.85),
            ]
            for label, fpath, max_gib in real_models:
                if not fpath.is_file():
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                v0 = torch.cuda.memory_allocated(dev)
                real_lm = FrankZipfLMHead.from_frk1(fpath, device=dev)
                torch.cuda.synchronize()
                used_gib = (torch.cuda.memory_allocated(dev) - v0) / (1024**3)
                assert used_gib < max_gib, f"{label} Zipf VRAM {used_gib:.3f} GiB >= {max_gib}"

                # Chunked exact reference matmul (0 RAM spike on 62 GiB host!)
                hdr, pstart, _ = read_frk1_header(fpath, verify_sha256=False)
                tm = next(t for t in hdr["tensors"] if int(t["mode"]) == int(FrankMode.ZIPF_MCKP_VOCAB))
                with fpath.open("rb") as fh:
                    blobs = []
                    for bd in tm["blobs"]:
                        fh.seek(pstart + int(bd["rel_offset"]))
                        raw = fh.read(int(bd["nbytes"]))
                        blobs.append(FRK1BlobSpec(str(bd["name"]), _bytes_to_tensor(memoryview(raw), str(bd["dtype"]), bd["shape"]), str(bd["kind"]), int(bd["alignment"])))
                v_cpu = from_frk1_record(FRK1TensorRecord(
                    name=str(tm["name"]), mode=FrankMode(int(tm["mode"])),
                    logical_shape=tuple(int(d) for d in tm["logical_shape"]), blobs=blobs,
                    fusion_group=int(tm["fusion_group"]), rot_seed=int(tm["rot_seed"]),
                    s_global=float(tm["s_global"]), group_size=int(tm["group_size"]),
                    superblock_size=int(tm["superblock_size"]), extra_meta=dict(tm.get("extra_meta", {})),
                ))
                perm_c = v_cpu.allocation.perm
                o0, o1, o2, _ = v_cpu.allocation.tier_offsets
                for m_r in (0, 1, 4, 16):
                    xr = torch.randn(m_r, real_lm.hidden_size, device=dev, dtype=torch.bfloat16) * 0.25
                    with torch.no_grad():
                        yr = real_lm(xr)
                    assert yr.shape == (m_r, real_lm.vocab_size)
                    if m_r in (1, 4):
                        x_cf = xr.cpu().float()
                        y_ref_r = torch.empty((m_r, real_lm.vocab_size), dtype=torch.float32)
                        y_ref_r[:, perm_c[:o1]] = x_cf @ _dequantize_signed_e4m3_rows(v_cpu.tier0_weight, v_cpu.tier0_scales).T
                        t1_w = v_cpu.tier1_weight
                        n1_r = o2 - o1
                        for r0 in range(0, n1_r, 16384):
                            r1 = min(r0 + 16384, n1_r)
                            sub_nv = NVFP4Tensor(
                                w_packed=t1_w.w_packed[r0:r1], w_scales=t1_w.w_scales[r0:r1],
                                s_global=t1_w.s_global, shape=(r1 - r0, real_lm.hidden_size), group_size=t1_w.group_size,
                            )
                            y_ref_r[:, perm_c[o1 + r0 : o1 + r1]] = x_cf @ dequantize_nvfp4(sub_nv, dtype=torch.float32, validate=False).T
                        rel_r = (yr.cpu().float() - y_ref_r).norm().item() / y_ref_r.norm().clamp_min(1e-6).item()
                        assert rel_r < 0.005, f"{label} M={m_r} rel_err={rel_r}"

                # CUDAGraph capture + replay on real tensor
                xr_g = torch.randn(1, real_lm.hidden_size, device=dev, dtype=torch.bfloat16) * 0.25
                with torch.no_grad():
                    _ = real_lm(xr_g)
                torch.cuda.synchronize()
                cg_r = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_r), torch.no_grad():
                    yr_g = real_lm(xr_g)
                xr_n = torch.randn(1, real_lm.hidden_size, device=dev, dtype=torch.bfloat16) * 0.25
                xr_g.copy_(xr_n)
                cg_r.replay()
                torch.cuda.synchronize()
                assert (yr_g - real_lm(xr_n)).abs().max().item() == 0.0
                del real_lm, v_cpu, cg_r, yr_g
                gc.collect()
                torch.cuda.empty_cache()

    def test_stage2_mode_c_fused_moe_and_dense_linear_cudagraph_and_parity(self, tmp_path: Path):
        """Deliverable 2: CUDA-graph-safe fused Mode-C 0x3600 MoE (`frank::mode_c_moe`) + dense (`frank::mode_c_linear`)."""
        import types
        from frank.container import save_frk1, to_frk1_record
        from frank.mode_c import dequantize_mode_c, quantize_mode_c
        from frank.vllm_quant import FrankLinearMethod, FrankModelLoader, FrankQuantizationConfig

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        run_devs = [torch.device("cpu"), dev] if dev.type == "cuda" else [torch.device("cpu")]

        # 1. Fused 3D Mode-C MoE (`frank::mode_c_moe`): n16=44 & n16=48, M=0,1,4,16,32, OOB/expert_map, CUDAGraph & compile
        for n16 in (44, 48):
            torch.manual_seed(700 + n16)
            e_cnt, h_dim, i_dim, topk = 8, 128, 64, 2
            w13 = torch.randn(e_cnt, 2 * i_dim, h_dim, dtype=torch.float32) * 0.06
            w2 = torch.randn(e_cnt, h_dim, i_dim, dtype=torch.float32) * 0.06
            mc13 = quantize_mode_c(w13, n16=n16)
            mc2 = quantize_mode_c(w2, n16=n16)
            w13_ref = dequantize_mode_c(mc13, dtype=torch.float32)
            w2_ref = dequantize_mode_c(mc2, dtype=torch.float32)

            for rdev in run_devs:
                s13, sc13 = mc13.slab_payload.to(rdev), mc13.row_scales.to(rdev)
                s2, sc2 = mc2.slab_payload.to(rdev), mc2.row_scales.to(rdev)
                use_tri = rdev.type == "cuda"
                for apply_on_in in (False, True):
                    for m in (0, 1, 4, 16, 32):
                        x = torch.randn(m, h_dim, device=rdev, dtype=torch.bfloat16) * 0.5
                        tids = torch.randint(0, e_cnt, (m, topk), device=rdev, dtype=torch.int32)
                        tw = torch.softmax(torch.randn(m, topk, device=rdev, dtype=torch.float32), dim=-1)
                        out = torch.ops.frank.mode_c_moe(
                            x, s13, sc13, s2, sc2, tw, tids, None,
                            n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes,
                            i_dim, h_dim, apply_on_in, use_tri,
                        )
                        assert out.shape == (m, h_dim) and out.dtype == torch.bfloat16
                        if m > 0:
                            ref = torch.zeros(m, h_dim, dtype=torch.float32)
                            xf_c = x.cpu().float()
                            tw_c = tw.cpu().float()
                            tids_c = tids.cpu()
                            for t in range(m):
                                for ki in range(topk):
                                    eid = int(tids_c[t, ki].item())
                                    xt = xf_c[t : t + 1] * (tw_c[t, ki] if apply_on_in else 1.0)
                                    gu = torch.nn.functional.linear(xt, w13_ref[eid])
                                    gp, up = gu.chunk(2, dim=-1)
                                    act = (torch.nn.functional.silu(gp) * up).to(torch.bfloat16).float()
                                    ye = torch.nn.functional.linear(act, w2_ref[eid])
                                    ref[t : t + 1] += ye if apply_on_in else (ye * tw_c[t, ki])
                            rel = (out.cpu().float() - ref).norm().item() / ref.norm().clamp_min(1e-6).item()
                            assert rel < 0.005, f"mode_c_moe n16={n16} dev={rdev} apply_on_in={apply_on_in} M={m} rel={rel}"

                # Adversarial: negative (-1) AND >= len(emap) global IDs with expert_map (zero OOB, zero wrap-around!)
                emap = torch.tensor([0, -1, 1, -1, 2, 3], device=rdev, dtype=torch.int32)
                x_ep = torch.randn(3, h_dim, device=rdev, dtype=torch.bfloat16) * 0.5
                tids_ep = torch.tensor([[-1, 0], [2, 99], [-5, 6]], device=rdev, dtype=torch.int32)
                tw_ep = torch.full((3, 2), 0.5, device=rdev, dtype=torch.float32)
                out_ep = torch.ops.frank.mode_c_moe(
                    x_ep, s13, sc13, s2, sc2, tw_ep, tids_ep, emap,
                    n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes,
                    i_dim, h_dim, False, use_tri,
                )
                # Row 2 has ONLY invalid/OOB IDs (-5, 6 >= len(emap)) -> MUST be exact 0.0!
                assert out_ep[2].abs().max().item() == 0.0
                # Row 0: (-1 invalid, 0 -> local 0); Row 1: (2 -> local 1, 99 invalid) -> match single-expert ref!
                ref_ep = torch.zeros(3, h_dim, dtype=torch.float32)
                for row_i, local_e in ((0, 0), (1, 1)):
                    gu_e = torch.nn.functional.linear(x_ep[row_i : row_i + 1].cpu().float(), w13_ref[local_e])
                    gp_e, up_e = gu_e.chunk(2, dim=-1)
                    act_e = (torch.nn.functional.silu(gp_e) * up_e).to(torch.bfloat16).float()
                    ref_ep[row_i : row_i + 1] = torch.nn.functional.linear(act_e, w2_ref[local_e]) * 0.5
                rel_ep = (out_ep.cpu().float() - ref_ep).norm().item() / ref_ep.norm().clamp_min(1e-6).item()
                assert rel_ep < 0.005, f"expert_map negative/OOB parity failed (dev={rdev}, n16={n16}): rel={rel_ep}"

                if rdev.type == "cuda":
                    # Law 6 bit-exactness M=1 vs M=16 + torch.compile(fullgraph=True) + zero-sync CUDAGraph
                    x16 = torch.randn(16, h_dim, device=rdev, dtype=torch.bfloat16) * 0.5
                    tids16 = torch.randint(0, e_cnt, (16, topk), device=rdev, dtype=torch.int32)
                    tw16 = torch.softmax(torch.randn(16, topk, device=rdev, dtype=torch.float32), dim=-1)
                    y1 = torch.ops.frank.mode_c_moe(x16[:1], s13, sc13, s2, sc2, tw16[:1], tids16[:1], None, n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes, i_dim, h_dim, False, True)
                    y16 = torch.ops.frank.mode_c_moe(x16, s13, sc13, s2, sc2, tw16, tids16, None, n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes, i_dim, h_dim, False, True)
                    assert (y1[0] - y16[0]).abs().max().item() == 0.0

                    comp_moe = torch.compile(
                        lambda xin, twin, tidin: torch.ops.frank.mode_c_moe(
                            xin, s13, sc13, s2, sc2, twin, tidin, None,
                            n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes,
                            i_dim, h_dim, False, True,
                        ),
                        fullgraph=True,
                        dynamic=True,
                    )
                    assert (comp_moe(x16[:4], tw16[:4], tids16[:4]) - y16[:4]).abs().max().item() == 0.0

                    xg = x16[:4].clone()
                    twg = tw16[:4].clone()
                    tidg = tids16[:4].clone()
                    _ = torch.ops.frank.mode_c_moe(xg, s13, sc13, s2, sc2, twg, tidg, None, n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes, i_dim, h_dim, False, True)
                    torch.cuda.synchronize()
                    prev_sync = torch.cuda.get_sync_debug_mode()
                    try:
                        torch.cuda.set_sync_debug_mode("error")
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg):
                            og = torch.ops.frank.mode_c_moe(xg, s13, sc13, s2, sc2, twg, tidg, None, n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes, i_dim, h_dim, False, True)
                        xn = torch.randn(4, h_dim, device=rdev, dtype=torch.bfloat16) * 0.5
                        tidn = torch.randint(0, e_cnt, (4, topk), device=rdev, dtype=torch.int32)
                        xg.copy_(xn)
                        tidg.copy_(tidn)
                        cg.replay()
                        oeg = torch.ops.frank.mode_c_moe(xn, s13, sc13, s2, sc2, twg, tidn, None, n16, n16, mc13.unpadded_expert_bytes, mc2.unpadded_expert_bytes, i_dim, h_dim, False, True)
                    finally:
                        torch.cuda.set_sync_debug_mode(prev_sync)
                    torch.cuda.synchronize()
                    assert (og - oeg).abs().max().item() == 0.0

        # 2. Dense `frank::mode_c_linear` + fused `gate_up_proj` bit-exact Mode-C concat in FrankModelLoader!
        torch.manual_seed(750)
        n_g, k_g = 64, 128
        wg = torch.randn(n_g, k_g, dtype=torch.float32) * 0.08
        wu = torch.randn(n_g, k_g, dtype=torch.float32) * 0.08
        mcg = quantize_mode_c(wg, n16=48)
        mcu = quantize_mode_c(wu, n16=48)
        mc_dir = tmp_path / "dense_mode_c_gu"
        mc_dir.mkdir()
        save_frk1(
            mc_dir / "model.frk1",
            {
                "model.layers.0.mlp.gate_proj.weight": to_frk1_record("model.layers.0.mlp.gate_proj.weight", mcg),
                "model.layers.0.mlp.up_proj.weight": to_frk1_record("model.layers.0.mlp.up_proj.weight", mcu),
            },
        )
        qcfg_mc = FrankQuantizationConfig(mode=FrankMode.MODE_C_SLAB, is_prequantized=True)
        lm_gu = FrankLinearMethod(qcfg_mc, prefix="model.layers.0.mlp.gate_up_proj", layer_mode=FrankMode.MODE_C_SLAB)
        gu_mod = nn.Module()
        lm_gu.create_weights(gu_mod, k_g, [n_g, n_g], k_g, 2 * n_g, torch.bfloat16)
        gu_mod.to(dev)
        gu_mod.quant_method = lm_gu

        class _MiniDenseMC(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Module()])
                self.model.layers[0].mlp = nn.Module()
                self.model.layers[0].mlp.gate_up_proj = gu_mod
                self.rem: list[str] = []

            def load_weights(self, ws) -> None:
                for n, _ in ws:
                    self.rem.append(n)

        mdc = _MiniDenseMC()
        FrankModelLoader(load_config=None).load_weights(mdc, types.SimpleNamespace(model=str(mc_dir), dtype=torch.bfloat16))
        assert mdc.rem == [] and gu_mod._frank_preloaded_frk1 is True and gu_mod._frank_mode == FrankMode.MODE_C_SLAB

        w_gu_ref = torch.cat([dequantize_mode_c(mcg, torch.float32), dequantize_mode_c(mcu, torch.float32)], dim=0)
        bias_gu = torch.randn(2 * n_g, device=dev, dtype=torch.bfloat16) * 0.02
        for m in (0, 1, 4, 16, 32):
            xd = torch.randn(m, k_g, device=dev, dtype=torch.bfloat16) * 0.5
            yd = lm_gu.apply(gu_mod, xd, bias=bias_gu)
            assert yd.shape == (m, 2 * n_g)
            if m > 0:
                yref = torch.matmul(xd.cpu().float(), w_gu_ref.T) + bias_gu.cpu().float()
                rel = (yd.cpu().float() - yref).norm().item() / yref.norm().clamp_min(1e-6).item()
                assert rel < 0.005

        if dev.type == "cuda":
            xd_g = torch.randn(4, k_g, device=dev, dtype=torch.bfloat16) * 0.5
            _ = lm_gu.apply(gu_mod, xd_g, bias=bias_gu)
            torch.cuda.synchronize()
            cg_d = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_d):
                yd_g = lm_gu.apply(gu_mod, xd_g, bias=bias_gu)
            xd_n = torch.randn(4, k_g, device=dev, dtype=torch.bfloat16) * 0.5
            xd_g.copy_(xd_n)
            cg_d.replay()
            torch.cuda.synchronize()
            assert (yd_g - lm_gu.apply(gu_mod, xd_n, bias=bias_gu)).abs().max().item() == 0.0

    def test_stage2_moe_cache_and_cpu_offload_layers_residency_and_exact_parity(self, tmp_path: Path, monkeypatch):
        """Deliverable 3: `FrankMoECache` (pinned host RAM hot/cold experts) + `FRANK_CPU_OFFLOAD_LAYERS` (0 permanent GPU VRAM, 0.0 diff)."""
        import socket
        import types
        from frank.container import save_frk1, to_frk1_record
        from frank.mode_c import quantize_mode_c
        from frank.mode_n import quantize_nvfp4
        from frank.vllm_quant import (
            FrankFusedMoEMethod,
            FrankLinearMethod,
            FrankMoECache,
            FrankModelLoader,
            FrankQuantizationConfig,
            extract_layer_index,
            offload_frank_linear_to_cpu,
            parse_cpu_offload_layers,
            release_frank_scratch_buffers,
            resolve_moe_cache_num_gpu_experts,
        )

        # 1. Parser unit & adversarial tests
        assert extract_layer_index("model.layers.39.mlp.down_proj") == 39
        assert extract_layer_index("language_model.model.layers.0.self_attn.qkv_proj") == 0
        assert extract_layer_index("lm_head") is None
        assert parse_cpu_offload_layers("13", num_layers=52) == (False, set(range(39, 52)))
        assert parse_cpu_offload_layers("0.25", num_layers=52) == (False, set(range(39, 52)))
        assert parse_cpu_offload_layers("0,2,5-7", num_layers=10) == (False, {0, 2, 5, 6, 7})
        assert parse_cpu_offload_layers("1:4", num_layers=10) == (False, {1, 2, 3})
        assert parse_cpu_offload_layers("all", num_layers=10) == (True, set())
        assert parse_cpu_offload_layers("0", num_layers=10) == (False, set())
        assert resolve_moe_cache_num_gpu_experts(256, cache_frac=0.25) == 64
        assert resolve_moe_cache_num_gpu_experts(256, gpu_experts=0) == 0
        assert resolve_moe_cache_num_gpu_experts(256, cache_frac=1.0) is None

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

        # 2. `FRANK_CPU_OFFLOAD_LAYERS` via FrankModelLoader on a 2-layer model (L0 GPU, L1 pinned CPU!)
        torch.manual_seed(801)
        h_l = 128
        w0 = quantize_nvfp4(torch.randn(h_l, h_l) * 0.06)
        w1 = quantize_nvfp4(torch.randn(h_l, h_l) * 0.06)
        off_dir = tmp_path / "offload_2l"
        off_dir.mkdir()
        save_frk1(
            off_dir / "model.frk1",
            {
                "model.layers.0.mlp.down_proj.weight": to_frk1_record("model.layers.0.mlp.down_proj.weight", w0),
                "model.layers.1.mlp.down_proj.weight": to_frk1_record("model.layers.1.mlp.down_proj.weight", w1),
            },
            metadata={"architecture": {"num_layers": 2}},
        )
        qcfg_l = FrankQuantizationConfig(mode=FrankMode.MODE_N_NVFP4, is_prequantized=True)

        def _build_2l_model():
            class _TwoLayer(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.layers = nn.ModuleList()
                    for li in range(2):
                        blk = nn.Module()
                        blk.mlp = nn.Module()
                        dp = nn.Module()
                        qm = FrankLinearMethod(qcfg_l, prefix=f"model.layers.{li}.mlp.down_proj")
                        qm.create_weights(dp, h_l, [h_l], h_l, h_l, torch.bfloat16)
                        dp.to(dev)
                        dp.quant_method = qm
                        blk.mlp.down_proj = dp
                        self.model.layers.append(blk)
                    self.rem: list[str] = []

                def load_weights(self, ws) -> None:
                    for n, _ in ws:
                        self.rem.append(n)

            return _TwoLayer()

        release_frank_scratch_buffers()
        monkeypatch.delenv("FRANK_CPU_OFFLOAD_LAYERS", raising=False)
        m_all_gpu = _build_2l_model()
        FrankModelLoader(load_config=None).load_weights(m_all_gpu, types.SimpleNamespace(model=str(off_dir), dtype=torch.bfloat16))

        monkeypatch.setenv("FRANK_CPU_OFFLOAD_LAYERS", "1")  # offload last 1 layer -> layer 1!
        m_offload = _build_2l_model()
        FrankModelLoader(load_config=None).load_weights(m_offload, types.SimpleNamespace(model=str(off_dir), dtype=torch.bfloat16))

        assert m_offload._frank_cpu_offloaded_linear_count == 1
        l0_off = m_offload.model.layers[0].mlp.down_proj
        l1_off = m_offload.model.layers[1].mlp.down_proj
        assert not getattr(l0_off, "_frank_cpu_offloaded", False)
        assert getattr(l1_off, "_frank_cpu_offloaded", False) is True
        # 0 permanent GPU VRAM on offloaded layer, AND survives .to("cuda") / .to_empty(device="cuda")!
        assert sum(b.numel() * b.element_size() for b in l1_off.buffers() if b.is_cuda) == 0
        assert l1_off._frank_cpu_offload.cpu_bytes() > 0
        if dev.type == "cuda":
            l1_off.to(dev)
            l1_off.to_empty(device=dev)
            assert sum(b.numel() * b.element_size() for b in l1_off.buffers() if b.is_cuda) == 0

        for m_sz in (0, 1, 8):
            x_l = torch.randn(m_sz, h_l, device=dev, dtype=torch.bfloat16) * 0.5
            y_gpu = m_all_gpu.model.layers[1].mlp.down_proj.quant_method.apply(m_all_gpu.model.layers[1].mlp.down_proj, x_l)
            y_off = l1_off.quant_method.apply(l1_off, x_l)
            assert y_off.shape == (m_sz, h_l)
            if m_sz > 0:
                assert (y_gpu - y_off).abs().max().item() == 0.0

        # 3. `FrankMoECache` with Mode-C (CPU + CUDA) AND adversarial hotness (NaN/Inf) + K=0 (100% cold)
        torch.manual_seed(802)
        e_m, h_m, i_m, topk_m = 8, 128, 64, 2
        w13_m = torch.randn(e_m, 2 * i_m, h_m) * 0.05
        w2_m = torch.randn(e_m, h_m, i_m) * 0.05
        mc13_m = quantize_mode_c(w13_m, n16=44)
        mc2_m = quantize_mode_c(w2_m, n16=44)
        hot_scores = [0.1, float("nan"), 9.5, 0.2, 8.0, float("inf"), 0.3, 7.0]  # non-finite -> -inf, top 3 = (2, 4, 7)!

        def _make_mc_moe_layer(k_gpu_arg):
            lyr = nn.Module()
            lyr.num_experts = e_m
            lyr.hidden_size = h_m
            lyr.intermediate_size_per_partition = i_m
            lyr.params_dtype = torch.bfloat16
            lyr.apply_router_weight_on_input = False
            lyr.activation = "silu"
            lyr.expert_map = None
            lyr.register_parameter("w13_weight", nn.Parameter(torch.empty((0,), device=dev, dtype=torch.bfloat16), requires_grad=False))
            lyr.register_parameter("w2_weight", nn.Parameter(torch.empty((0,), device=dev, dtype=torch.bfloat16), requires_grad=False))
            meth = FrankFusedMoEMethod.__new__(FrankFusedMoEMethod)
            meth.quant_config = qcfg_l
            meth.moe = types.SimpleNamespace(is_act_and_mul=True)
            meth.prefix = "test.mc_cache"
            meth._active_kind = "mode_c"
            meth.moe_kernel = None
            assert meth.attach_frk1_mode_c_experts(lyr, mc13_m, mc2_m, expert_hotness=hot_scores, gpu_experts=k_gpu_arg)
            return meth, lyr

        meth_full, lyr_full = _make_mc_moe_layer(None)
        meth_k3, lyr_k3 = _make_mc_moe_layer(3)
        meth_k0, lyr_k0 = _make_mc_moe_layer(0)

        c3: FrankMoECache = lyr_k3.frank_moe_cache
        c0: FrankMoECache = lyr_k0.frank_moe_cache
        assert c3.hot_expert_ids == (2, 4, 7)
        assert c3.cold_store.gpu_bytes() == 0 and c3.cold_store.cpu_bytes() > 0
        assert c0.num_gpu_experts == 0 and c0.cold_store.gpu_bytes() == 0 and c0.cold_store.cpu_bytes() > c3.cold_store.cpu_bytes()

        x_m = torch.randn(4, h_m, device=dev, dtype=torch.bfloat16) * 0.5
        tw_m = torch.softmax(torch.randn(4, topk_m, device=dev, dtype=torch.float32), dim=-1)
        # Pure hit on (2, 4, 7)
        tids_hit = torch.tensor([[2, 4], [4, 7], [7, 2], [2, 7]], device=dev, dtype=torch.int32)
        y_ref_hit = meth_full.apply(lyr_full, x_m, tw_m, tids_hit)
        y_k3_hit = meth_k3.apply(lyr_k3, x_m, tw_m, tids_hit)
        y_k0_hit = meth_k0.apply(lyr_k0, x_m, tw_m, tids_hit)
        assert (y_ref_hit - y_k3_hit).abs().max().item() == 0.0 and c3.hits == 1 and c3.misses == 0
        assert (y_ref_hit - y_k0_hit).abs().max().item() == 0.0 and c0.misses == 1
        # Mixed hot + cold miss
        tids_miss = torch.tensor([[0, 2], [1, 5], [3, 6], [4, 0]], device=dev, dtype=torch.int32)
        y_ref_miss = meth_full.apply(lyr_full, x_m, tw_m, tids_miss)
        y_k3_miss = meth_k3.apply(lyr_k3, x_m, tw_m, tids_miss)
        assert (y_ref_miss - y_k3_miss).abs().max().item() == 0.0 and c3.misses == 1
        # Empty batch M=0
        assert meth_k3.apply(lyr_k3, x_m[:0], tw_m[:0], tids_miss[:0]).shape == (0, h_m)
        # Adversarial: negative (-1) & >= len(emap) global IDs with expert_map on FrankMoECache (zero wrap/OOB!)
        emap_c = torch.tensor([0, -1, 1, -1, 2, 3], device=dev, dtype=torch.int32)
        lyr_full.expert_map = emap_c
        lyr_k3.expert_map = emap_c
        tids_oob = torch.tensor([[-1, 0], [2, 99], [-3, 6], [4, -1]], device=dev, dtype=torch.int32)
        y_ref_oob = meth_full.apply(lyr_full, x_m, tw_m, tids_oob)
        y_k3_oob = meth_k3.apply(lyr_k3, x_m, tw_m, tids_oob)
        assert y_ref_oob[2].abs().max().item() == 0.0 and y_k3_oob[2].abs().max().item() == 0.0
        assert (y_ref_oob - y_k3_oob).abs().max().item() == 0.0
        # All-invalid batch returns exact zeros
        tids_all_bad = torch.tensor([[-1, 99], [1, 3], [-2, 6], [100, -5]], device=dev, dtype=torch.int32)
        assert meth_k3.apply(lyr_k3, x_m, tw_m, tids_all_bad).abs().max().item() == 0.0
        lyr_full.expert_map = None
        lyr_k3.expert_map = None

        # Standalone FrankLinearMethod.process_weights_after_loading honors integer & fractional FRANK_CPU_OFFLOAD_LAYERS!
        qcfg_nl = FrankQuantizationConfig.from_config({"num_hidden_layers": 4, "quantization_config": {"mode": "MODE_N_NVFP4"}})
        assert qcfg_nl.num_layers == 4
        for spec_env, expect_l1, expect_l3 in (("2", False, True), ("0.25", False, True)):
            monkeypatch.setenv("FRANK_CPU_OFFLOAD_LAYERS", spec_env)
            for li_s, exp_off in ((1, expect_l1), (3, expect_l3)):
                m_s = FrankLinearMethod(qcfg_nl, prefix=f"model.layers.{li_s}.mlp.down_proj")
                l_s = nn.Module()
                m_s.create_weights(l_s, h_l, [h_l], h_l, h_l, torch.bfloat16)
                with torch.no_grad():
                    l_s.weight.copy_(torch.randn(h_l, h_l, dtype=torch.bfloat16) * 0.05)
                l_s.to(dev)
                m_s.process_weights_after_loading(l_s)
                assert bool(getattr(l_s, "_frank_cpu_offloaded", False)) is exp_off
                if exp_off:
                    assert sum(b.numel() * b.element_size() for b in l_s.buffers() if b.is_cuda) == 0

        # 4. `FrankMoECache` on vLLM Marlin NVFP4 + FP8 MoE on CUDA (0.0 diff + env FRANK_MOE_CACHE_FRAC!)
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.distributed import init_distributed_environment, initialize_model_parallel
            from vllm.forward_context import set_forward_context
            from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
            from vllm.v1.worker.workspace import init_workspace_manager
            _has_vllm_moe = True
        except Exception:
            _has_vllm_moe = False

        if _has_vllm_moe and dev.type == "cuda":
            e_v, h_v, i_v, topk_v = 16, 256, 128, 4
            vcfg = VllmConfig()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            with set_current_vllm_config(vcfg):
                try:
                    init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0)
                    initialize_model_parallel(1, 1)
                except AssertionError:
                    pass
                try:
                    init_workspace_manager(dev)
                except Exception:
                    pass
                torch.manual_seed(803)
                w13_v = torch.randn(e_v, 2 * i_v, h_v) * 0.05
                w2_v = torch.randn(e_v, h_v, i_v) * 0.05
                q13_v = quantize_nvfp4(w13_v.reshape(e_v * 2 * i_v, h_v))
                q2_v = quantize_nvfp4(w2_v.reshape(e_v * h_v, i_v))
                with torch.device(dev):
                    rf = FusedMoEFactory(num_experts=e_v, top_k=topk_v, hidden_size=h_v, intermediate_size=i_v, params_dtype=torch.bfloat16, quant_config=qcfg_l, prefix="s2.full")
                    rc = FusedMoEFactory(num_experts=e_v, top_k=topk_v, hidden_size=h_v, intermediate_size=i_v, params_dtype=torch.bfloat16, quant_config=qcfg_l, prefix="s2.cache")
                monkeypatch.delenv("FRANK_MOE_CACHE_FRAC", raising=False)
                monkeypatch.delenv("FRANK_MOE_GPU_EXPERTS", raising=False)
                rf.routed_experts.quant_method.attach_frk1_experts(rf.routed_experts, q13_v, q2_v)
                monkeypatch.setenv("FRANK_MOE_CACHE_FRAC", "0.25")  # 4/16 hot on GPU, 12/16 pinned CPU!
                rc.routed_experts.quant_method.attach_frk1_experts(rc.routed_experts, q13_v, q2_v)
                vc: FrankMoECache = rc.routed_experts.frank_moe_cache
                assert vc.num_gpu_experts == 4 and vc.cold_store.gpu_bytes() == 0 and vc.cold_store.cpu_bytes() > 0
                assert vc.gpu_bytes() < vc.cpu_bytes()
                # Verify .to("cuda") keeps cold experts pinned on CPU
                g0 = vc.gpu_bytes()
                rc.to(dev)
                assert vc.gpu_bytes() == g0 and vc.cold_store.gpu_bytes() == 0

                with set_forward_context(None, vcfg):
                    xv = torch.randn(4, h_v, device=dev, dtype=torch.bfloat16) * 0.5
                    twv = torch.softmax(torch.randn(4, topk_v, device=dev, dtype=torch.float32), dim=-1)
                    tid_h = torch.tensor([[0, 1, 2, 3]] * 4, device=dev, dtype=torch.int32)
                    tid_m = torch.tensor([[0, 5, 10, 15], [1, 6, 11, 14], [2, 7, 12, 13], [3, 8, 9, 4]], device=dev, dtype=torch.int32)
                    assert (
                        rf.routed_experts.quant_method.apply(rf.routed_experts, xv, twv, tid_h)
                        - rc.routed_experts.quant_method.apply(rc.routed_experts, xv, twv, tid_h)
                    ).abs().max().item() == 0.0
                    assert (
                        rf.routed_experts.quant_method.apply(rf.routed_experts, xv, twv, tid_m)
                        - rc.routed_experts.quant_method.apply(rc.routed_experts, xv, twv, tid_m)
                    ).abs().max().item() == 0.0
                    assert vc.hits == 1 and vc.misses == 1
        release_frank_scratch_buffers()


class TestM3RuntimeIntegrationAndArchLoaders:
    """M3 (R3): Inkling-2-Mini & Mistral 5 Nano round-trip loading, HF Hub resolution, vLLM prefix mapping, and unsupported-op diagnostics."""

    def test_inkling2_and_mistral5_roundtrip_load_frank_model_and_hub_subfolder(self, tmp_path: Path):
        from safetensors.torch import save_file
        import huggingface_hub
        from frank import FrankModel
        from frank.arch_adapters import (
            MistralParamsAdapter,
            build_inkling2_loop_skeleton,
            build_mistral5_nano_skeleton,
        )
        from frank.mode_n import pack_nibbles

        # ------------------------------------------------------------------
        # 1. Synthetic Inkling-2-Mini (embed/unembed, 3x looped controllers, attn_res, mtp.safetensors)
        # ------------------------------------------------------------------
        torch.manual_seed(9101)
        ink_src = tmp_path / "inkling_src"
        ink_src.mkdir()
        h, inter, n_exp, vocab = 64, 32, 4, 128
        nq, nkv, hd, d_rel, rel_ext, sconv_k = 4, 2, 16, 8, 32, 4
        gate_rank = 16
        ink_cfg = {
            "architectures": ["Inkling2LoopForConditionalGeneration"],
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
            "rel_extent": rel_ext,
            "sconv_kernel_size": sconv_k,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "tie_word_embeddings": False,
            "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": gate_rank},
        }
        (ink_src / "config.json").write_text(json.dumps(ink_cfg), encoding="utf-8")
        (ink_src / "hf_quant_config.json").write_text(
            json.dumps({"quant_method": "inkling2", "layers_0_3": "nvfp4", "layers_4_5": "mxfp8"}),
            encoding="utf-8",
        )
        save_file({"mtp.head.weight": torch.randn(32, h, dtype=torch.bfloat16)}, str(ink_src / "mtp.safetensors"))

        # Populate every parameter of Inkling2LoopSkeleton so zero meta tensors remain on load
        from transformers import PretrainedConfig

        ink_ref = build_inkling2_loop_skeleton(PretrainedConfig.from_dict(ink_cfg))
        ink_sd: dict[str, torch.Tensor] = {}
        for pname, param in ink_ref.named_parameters():
            if "experts.w13_weight" in pname or "experts.w2_weight" in pname:
                continue
            if "norm" in pname or "scale" in pname:
                ink_sd[pname] = torch.ones(param.shape, dtype=torch.float32 if param.dtype == torch.float32 else torch.bfloat16)
            elif "queries" in pname or "gate.bias" in pname:
                ink_sd[pname] = torch.randn(param.shape, dtype=torch.float32) * 0.02
            else:
                dt = torch.float32 if "gate.weight" in pname else torch.bfloat16
                ink_sd[pname] = (torch.randn(param.shape) * 0.05).to(dt)
        for li in range(6):
            pref = f"model.llm.layers.{li}.mlp.experts"
            if li < 4:
                c13 = torch.randint(0, 16, (n_exp, 2 * inter, h), dtype=torch.uint8)
                c2 = torch.randint(0, 16, (n_exp, h, inter), dtype=torch.uint8)
                ink_sd[f"{pref}.w13_weight"] = pack_nibbles(c13)
                ink_sd[f"{pref}.w13_weight_scale"] = torch.ones(n_exp, 2 * inter, h // 16, dtype=torch.float8_e4m3fn)
                ink_sd[f"{pref}.w13_weight_amax"] = torch.full((n_exp,), 2.688, dtype=torch.float32)
                ink_sd[f"{pref}.w13_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)
                ink_sd[f"{pref}.w2_weight"] = pack_nibbles(c2)
                ink_sd[f"{pref}.w2_weight_scale"] = torch.ones(n_exp, h, inter // 16, dtype=torch.float8_e4m3fn)
                ink_sd[f"{pref}.w2_weight_amax"] = torch.full((n_exp,), 2.688, dtype=torch.float32)
                ink_sd[f"{pref}.w2_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)
            else:
                ink_sd[f"{pref}.w13_weight"] = (torch.randn(n_exp, 2 * inter, h) * 0.05).to(torch.float8_e4m3fn)
                ink_sd[f"{pref}.w13_weight_scale"] = torch.full((n_exp, 2 * inter, h // 32), 127, dtype=torch.uint8)
                ink_sd[f"{pref}.w2_weight"] = (torch.randn(n_exp, h, inter) * 0.05).to(torch.float8_e4m3fn)
                ink_sd[f"{pref}.w2_weight_scale"] = torch.full((n_exp, h, inter // 32), 127, dtype=torch.uint8)
        save_file(ink_sd, str(ink_src / "model.safetensors"))

        ink_repo = tmp_path / "inkling_frk1_repo"
        ink_nl = ink_repo / "nl"
        quantize_hf_model(
            ink_src,
            ink_nl,
            preset="near-lossless",
            calib_mode="online",
            streaming=True,
            device="cpu",
            dtype=torch.bfloat16,
            verbose=False,
        )
        assert (ink_nl / "mtp.safetensors").is_file()

        # Load via FrankModel.from_pretrained with subfolder="nl"
        ink_loaded = FrankModel.from_pretrained(ink_repo, subfolder="nl", device="cpu", dtype=torch.float32, verify_sha256=True)
        assert not [n for n, p in ink_loaded.named_parameters() if p.is_meta]
        assert not [n for n, b in ink_loaded.named_buffers() if b.is_meta]
        assert isinstance(ink_loaded.model.llm.layers[0].attn.wq_du, FrankLinear)
        assert ink_loaded.model.llm.attn_res.output_query.dtype == torch.float32
        assert Path(ink_loaded.frank_mtp_path).name == "mtp.safetensors"
        inp_ids = torch.tensor([[1, 5, 19, 44]], dtype=torch.long)
        with torch.no_grad():
            ink_logits = ink_loaded(inp_ids).logits
        assert ink_logits.shape == (1, 4, vocab) and torch.isfinite(ink_logits).all()

        # Also verify mocked HF Hub repo ID loading (`darioooooo0o/Inkling-2-Mini-Frank`, subfolder="nl")
        orig_hf_dl = huggingface_hub.hf_hub_download

        def _mock_hf_dl(repo_id, filename, revision=None, cache_dir=None):
            assert repo_id == "darioooooo0o/Inkling-2-Mini-Frank"
            p = ink_repo / filename
            if not p.is_file():
                raise FileNotFoundError(filename)
            return str(p)

        huggingface_hub.hf_hub_download = _mock_hf_dl
        try:
            ink_hub = load_frank_model(
                "darioooooo0o/Inkling-2-Mini-Frank",
                subfolder="nl",
                device="cpu",
                dtype=torch.float32,
                verify_sha256=True,
            )
            with torch.no_grad():
                hub_logits = ink_hub(inp_ids).logits
            assert torch.equal(hub_logits, ink_logits)
        finally:
            huggingface_hub.hf_hub_download = orig_hf_dl

        # ------------------------------------------------------------------
        # 2. Synthetic Mistral 5 Nano (params.json + stacked 3D feed_forward.experts.{w1,w2}.weight)
        # ------------------------------------------------------------------
        torch.manual_seed(9202)
        m5_src = tmp_path / "mistral5_src"
        m5_src.mkdir()
        dim, h_dim = 64, 128
        n_exp_m5, e_lat, e_hid = 8, 32, 64
        m5_params = {
            "dim": dim,
            "n_layers": 5,
            "head_dim": 16,
            "hidden_dim": h_dim,
            "n_heads": 4,
            "n_kv_heads": 2,
            "vocab_size": vocab,
            "tied_embeddings": False,
            "hybrid_layer_pattern": "M-*-E",
            "gdp": {"n_qk_heads": 2, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel": 4, "num_householder": 2},
            "dsa": {"topk": 16, "n_heads": 4, "head_dim": 16, "sharing": ["full"] * 5},
            "residual": {"wide_residual": {"num_residuals": 4}},
            "moe": {
                "num_experts": n_exp_m5,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "expert_latent_dim": e_lat,
                "expert_hidden_dim": e_hid,
                "shortcut_moe_pos1": True,
            },
            "quantization": {"fp8_block_out": 32, "fp8_block_in": 32},
        }
        (m5_src / "params.json").write_text(json.dumps(m5_params), encoding="utf-8")
        (m5_src / "tekken.json").write_text(json.dumps({"config": {"default_vocab_size": vocab}}), encoding="utf-8")

        m5_spec = MistralParamsAdapter.parse(m5_params)
        m5_ref = build_mistral5_nano_skeleton(m5_spec)
        m5_sd: dict[str, torch.Tensor] = {}
        for pname, param in m5_ref.named_parameters():
            if "feed_forward.experts." in pname:
                continue
            ckpt_name = pname.replace("._moe.", ".")
            if "norm" in ckpt_name:
                m5_sd[ckpt_name] = torch.ones(param.shape, dtype=torch.bfloat16)
            elif "logit" in ckpt_name or "decay." in ckpt_name or "router_biases" in ckpt_name:
                m5_sd[ckpt_name] = torch.zeros(param.shape, dtype=torch.float32)
            elif "gate.weight" in ckpt_name:
                m5_sd[ckpt_name] = (torch.randn(param.shape) * 0.05).to(torch.float32)
            else:
                m5_sd[ckpt_name] = (torch.randn(param.shape) * 0.05).to(torch.bfloat16)
        for eid in range(n_exp_m5):
            c1 = torch.randint(0, 16, (e_hid, e_lat), dtype=torch.uint8)
            c2 = torch.randint(0, 16, (e_lat, e_hid), dtype=torch.uint8)
            m5_sd[f"layers.4.experts.{eid}.w1.weight"] = pack_nibbles(c1)
            m5_sd[f"layers.4.experts.{eid}.w1.weight_scale"] = torch.full((e_hid, e_lat // 32), 127, dtype=torch.uint8)
            m5_sd[f"layers.4.experts.{eid}.w2.weight"] = pack_nibbles(c2)
            m5_sd[f"layers.4.experts.{eid}.w2.weight_scale"] = torch.full((e_lat, e_hid // 32), 127, dtype=torch.uint8)
        save_file(m5_sd, str(m5_src / "consolidated-00001-of-00001.safetensors"))
        (m5_src / "consolidated.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in m5_sd}}),
            encoding="utf-8",
        )

        m5_out = tmp_path / "mistral5_frk1_nl"
        quantize_hf_model(
            m5_src,
            m5_out,
            preset="compact",
            calib_mode="online",
            device="cpu",
            dtype=torch.bfloat16,
            verbose=False,
        )
        m5_loaded = FrankModel.from_pretrained(m5_out, device="cpu", dtype=torch.float32, verify_sha256=True)
        assert not [n for n, p in m5_loaded.named_parameters() if p.is_meta]
        assert not [n for n, b in m5_loaded.named_buffers() if b.is_meta]
        assert isinstance(m5_loaded.layers[0].attention.wq, FrankLinear)
        assert m5_loaded.layers[4].feed_forward.experts.w1.weight.shape == (n_exp_m5, e_hid, e_lat)
        assert m5_loaded.layers[4].feed_forward.experts.w2.weight.shape == (n_exp_m5, e_lat, e_hid)
        assert m5_loaded.layers[4].gate.weight.dtype == torch.float32
        with torch.no_grad():
            m5_logits = m5_loaded(inp_ids).logits
        assert m5_logits.shape == (1, 4, vocab) and torch.isfinite(m5_logits).all()

    def test_vllm_quant_inkling_mistral5_prefix_mapping_and_unsupported_diagnostics(self, tmp_path: Path, monkeypatch):
        import types
        from frank.container import save_frk1, to_frk1_record
        from frank.vllm_quant import (
            FrankCPUOffloadEmbedding,
            FrankFusedMoEMethod,
            FrankModelLoader,
            _is_vllm_attention_prefix,
            validate_vllm_arch_support,
        )

        # 1. Attention leaf & Law-5 spine protection checks for Inkling-2-Mini & Mistral 5 Nano
        for attn_p in (
            "model.llm.layers.0.attn.wq_du",
            "model.llm.layers.0.attn.wk_dv",
            "model.llm.layers.0.attn.wv_dv",
            "model.llm.layers.0.attn.wo_ud",
            "model.llm.layers.0.attn.wr_du",
            "model.llm.layers.0.attn.gate_attn",
            "layers.0.attention.wq",
            "layers.0.attention.wk",
            "layers.0.attention.wv",
            "layers.0.attention.wo",
        ):
            assert _is_vllm_attention_prefix(attn_p) is True

        qcfg = FrankQuantizationConfig(preset="near-lossless", mode="MODE_N_NVFP4", attn_precision="fp8", is_prequantized=True)
        dummy_lin = nn.Linear(64, 64, bias=False)
        for prot_p in (
            "model.llm.unembed",
            "output",
            "model.llm.layers.6.controllers.attn.down_weight",
            "model.llm.layers.0.attn.q_l2_clip.scale",
            "layers.2.attention.indexer.wq_b",
            "layers.0.attention.wo_gate",
            "layers.4.router_biases",
            "wide_residual_readout",
        ):
            assert qcfg._is_layer_protected(prot_p) is True, f"Expected Law-5 protection for {prot_p}"
        assert isinstance(qcfg.get_quant_method(dummy_lin, "model.llm.layers.0.attn.wq_du"), FrankLinearMethod)
        assert qcfg.get_quant_method(dummy_lin, "layers.0.attention.wq").layer_mode == FrankMode.FP8_BLK128

        # 2. vLLM FrankModelLoader prefix mapping for Inkling2 (`model.llm.layers.*`, `embed`, `unembed`)
        #    and Mistral 5 Nano (`layers.*`, `tok_embeddings`, `output`, `feed_forward.experts.{w1,w2}.weight`)
        torch.manual_seed(9303)
        from frank.mode_n import compute_shared_s_global

        w_wq = torch.randn(64, 64) * 0.05
        w_wk = torch.randn(64, 64) * 0.05
        w_wv = torch.randn(64, 64) * 0.05
        sg_qkv = compute_shared_s_global([w_wq, w_wk, w_wv])
        q_wq = quantize_nvfp4(w_wq, s_global=sg_qkv, fusion_group=1)
        q_wk = quantize_nvfp4(w_wk, s_global=sg_qkv, fusion_group=1)
        q_wv = quantize_nvfp4(w_wv, s_global=sg_qkv, fusion_group=1)
        q_wo = quantize_nvfp4(torch.randn(64, 64) * 0.05)
        q_w1 = quantize_nvfp4(torch.randn(4 * 64, 64) * 0.05)
        q_w2 = quantize_nvfp4(torch.randn(4 * 64, 64) * 0.05)
        r_w1 = to_frk1_record("layers.0.feed_forward.experts.w1.weight", q_w1)
        r_w1.extra_meta["packed_3d_shape"] = [4, 64, 64]
        r_w2 = to_frk1_record("layers.0.feed_forward.experts.w2.weight", q_w2)
        r_w2.extra_meta["packed_3d_shape"] = [4, 64, 64]

        m5_frk_dir = tmp_path / "m5_vllm_map"
        m5_frk_dir.mkdir()
        save_frk1(
            m5_frk_dir / "model.frk1",
            {
                "tok_embeddings.weight": to_frk1_record("tok_embeddings.weight", quantize_nvfp4(torch.randn(128, 64) * 0.05)),
                "layers.0.attention.wq.weight": to_frk1_record("layers.0.attention.wq.weight", q_wq),
                "layers.0.attention.wk.weight": to_frk1_record("layers.0.attention.wk.weight", q_wk),
                "layers.0.attention.wv.weight": to_frk1_record("layers.0.attention.wv.weight", q_wv),
                "layers.0.attention.wo.weight": to_frk1_record("layers.0.attention.wo.weight", q_wo),
                r_w1.name: r_w1,
                r_w2.name: r_w2,
            },
            metadata={"architecture": {"num_layers": 1}},
        )

        class _FakeVLLMMistral5(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(128, 64)
                self.model.layers = nn.ModuleList([nn.Module()])
                self.model.layers[0].attention = nn.Module()
                qkv_m = FrankLinearMethod(qcfg, prefix="model.layers.0.attention.qkv_proj")
                qkv_l = nn.Module()
                qkv_m.create_weights(qkv_l, 64, [64, 64, 64], 64, 192, torch.bfloat16)
                qkv_l.quant_method = qkv_m
                self.model.layers[0].attention.qkv_proj = qkv_l

                wo_m = FrankLinearMethod(qcfg, prefix="model.layers.0.attention.wo")
                wo_l = nn.Module()
                wo_m.create_weights(wo_l, 64, [64], 64, 64, torch.bfloat16)
                wo_l.quant_method = wo_m
                self.model.layers[0].attention.wo = wo_l
                self.rem: list[str] = []

            def load_weights(self, ws) -> None:
                for n, _ in ws:
                    self.rem.append(n)

        monkeypatch.setenv("FRANK_OFFLOAD_EMBED_TOKENS", "1")
        monkeypatch.setenv("FRANK_CPU_OFFLOAD_LAYERS", "1")
        fm5 = _FakeVLLMMistral5()
        FrankModelLoader(load_config=None).load_weights(fm5, types.SimpleNamespace(model=str(m5_frk_dir), dtype=torch.bfloat16))
        assert isinstance(fm5.model.embed_tokens, FrankCPUOffloadEmbedding)
        assert fm5.model.layers[0].attention.qkv_proj._frank_preloaded_frk1 is True
        assert fm5.model.layers[0].attention.wo._frank_preloaded_frk1 is True
        assert fm5._frank_cpu_offloaded_linear_count == 2

        # 3. Actionable NotImplementedError diagnostics for unsupported architectures & MoE activations
        with pytest.raises(NotImplementedError, match=r"xe-serve.*transformers|transformers.*xe-serve"):
            validate_vllm_arch_support(
                {"model_type": "nemochonk", "architectures": ["NemoChonkForConditionalGeneration"]},
                supported_archs=["LlamaForCausalLM", "Qwen2ForCausalLM"],
            )
        with pytest.raises(NotImplementedError, match=r"Inkling2LoopForConditionalGeneration.*xe-serve"):
            validate_vllm_arch_support(
                {"model_type": "inkling2_loop", "architectures": ["Inkling2LoopForConditionalGeneration"]},
                supported_archs=["LlamaForCausalLM", "Qwen2ForCausalLM"],
            )

        # Unsupported MoE activation (`squared_relu`) in FrankFusedMoEMethod
        moe_m = FrankFusedMoEMethod.__new__(FrankFusedMoEMethod)
        moe_m.prefix = "layers.4.feed_forward.experts"
        moe_m._active_kind = "nvfp4"
        moe_lyr = nn.Module()
        moe_lyr.activation = "squared_relu"
        with pytest.raises(NotImplementedError, match=r"squared_relu.*xe-serve"):
            moe_m.apply(
                moe_lyr,
                torch.randn(2, 64),
                torch.ones(2, 2),
                torch.zeros(2, 2, dtype=torch.long),
            )

    def test_q2_and_q2_xs_quantized_embed_and_mode_c_low_bpw_e2e_and_parity(self, tmp_path: Path):
        """Verify `q2` (n16=32..36) and `q2-xs` (n16=24..28) dense+MoE round-trip, NVFP4 embed_tokens, vLLM loader, and Triton Mode-C parity."""
        import types
        from frank import FrankModel, FrankQuantizedEmbedding
        from frank.mode_c import dequantize_mode_c
        from frank.vllm_quant import FrankModelLoader

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        inp = torch.tensor([[1, 7, 19, 44]], dtype=torch.long)

        # 1. Dense 4-layer Qwen2 untied (`tie_word_embeddings=False`) under `q2` and `q2-xs`
        torch.manual_seed(951)
        dense_cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
        dense_m = Qwen2ForCausalLM(dense_cfg).to(torch.float32).eval()
        for preset_name, expected_n16_set in (("q2", {32, 34, 36}), ("q2-xs", {24, 28})):
            out_d = tmp_path / f"dense_{preset_name}"
            rep_d = quantize_hf_model(
                dense_m,
                out_d,
                preset=preset_name,
                calib_mode="online",
                device="cpu",
                dtype=torch.float32,
                verbose=False,
            )
            assert rep_d.skipped is False
            hdr, _, _ = read_frk1_header(out_d / "model.frk1", verify_sha256=True)
            by_name = {t["name"]: t for t in hdr["tensors"]}
            emb_mode = int(by_name["model.embed_tokens.weight"]["mode"])
            assert emb_mode in (
                int(FrankMode.MODE_N_NVFP4),
                int(FrankMode.FP8_BLK128),
                int(FrankMode.MODE_C_SLAB),
            )
            # Check interior layer-1 MLP tensor uses Mode-C with expected low-bpw n16
            l1_gate_n16 = by_name["model.layers.1.mlp.gate_proj.weight"]["extra_meta"]["n16"]
            assert by_name["model.layers.1.mlp.gate_proj.weight"]["mode"] == int(FrankMode.MODE_C_SLAB)
            assert l1_gate_n16 in expected_n16_set

            loaded_d = FrankModel.from_pretrained(out_d, device=dev, dtype=torch.float32, verify_sha256=True)
            assert not [n for n, p in loaded_d.named_parameters() if p.is_meta]
            assert isinstance(loaded_d.model.embed_tokens, FrankQuantizedEmbedding)
            assert loaded_d.model.embed_tokens.mode == FrankMode(emb_mode)
            with torch.no_grad():
                logits_d = loaded_d(inp.to(dev)).logits
            assert logits_d.shape == (1, 4, 256) and torch.isfinite(logits_d).all()

            # vLLM FrankModelLoader attaches NVFP4 embed_tokens & Mode-C n16=32/24 linear cleanly
            qcfg_v = FrankQuantizationConfig.from_config(json.loads((out_d / "config.json").read_text(encoding="utf-8")))
            assert qcfg_v.attn_precision == ("fp8" if preset_name == "q2" else "nvfp4")

            class _MiniQ2VLLM(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = nn.Embedding(256, 64)
                    self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
                    self.model.layers[1].mlp = nn.Module()
                    m_g = FrankLinearMethod(qcfg_v, prefix="model.layers.1.mlp.gate_proj")
                    l_g = nn.Module()
                    m_g.create_weights(l_g, 64, [128], 64, 128, torch.bfloat16)
                    l_g.to(dev)
                    l_g.quant_method = m_g
                    self.model.layers[1].mlp.gate_proj = l_g
                    self.rem: list[str] = []

                def load_weights(self, ws) -> None:
                    for n, _ in ws:
                        self.rem.append(n)

            mv = _MiniQ2VLLM()
            FrankModelLoader(load_config=None).load_weights(mv, types.SimpleNamespace(model=str(out_d), dtype=torch.bfloat16))
            assert isinstance(mv.model.embed_tokens, FrankQuantizedEmbedding)
            assert mv.model.layers[1].mlp.gate_proj._frank_preloaded_frk1 is True
            assert mv.model.layers[1].mlp.gate_proj._frank_mode == FrankMode.MODE_C_SLAB
            assert mv.model.layers[1].mlp.gate_proj._frank_mode_c_n16 == l1_gate_n16
            y_v = mv.model.layers[1].mlp.gate_proj.quant_method.apply(
                mv.model.layers[1].mlp.gate_proj,
                torch.randn(2, 64, device=dev, dtype=torch.bfloat16),
            )
            assert y_v.shape == (2, 128) and torch.isfinite(y_v).all()

        # 2. Real HF MoE (`MixtralForCausalLM`) under `q2` (n16=32) and `q2-xs` (n16=28)
        from transformers import MixtralConfig, MixtralForCausalLM

        torch.manual_seed(952)
        moe_cfg = MixtralConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        moe_m = MixtralForCausalLM(moe_cfg).to(torch.float32).eval()
        for preset_name, expected_n16_set in (("q2", {32, 34, 36}), ("q2-xs", {28})):
            out_m = tmp_path / f"moe_{preset_name}"
            rep_m = quantize_hf_model(
                moe_m,
                out_m,
                preset=preset_name,
                calib_mode="online",
                device="cpu",
                dtype=torch.float32,
                verbose=False,
            )
            assert rep_m.skipped is False
            hdr_m, _, _ = read_frk1_header(out_m / "model.frk1", verify_sha256=True)
            by_m = {t["name"]: t for t in hdr_m["tensors"]}
            assert by_m["model.embed_tokens.weight"]["mode"] == int(FrankMode.MODE_N_NVFP4)
            # Check an interior MoE layer uses Mode-C at expected Q2/Q2-XS n16
            l2_exp = by_m["model.layers.2.mlp.experts.gate_up_proj"]
            assert l2_exp["mode"] == int(FrankMode.MODE_C_SLAB)
            assert l2_exp["extra_meta"]["n16"] in expected_n16_set

            loaded_m = load_frank_model(out_m, device=dev, dtype=torch.float32, verify_sha256=True)
            assert not [n for n, p in loaded_m.named_parameters() if p.is_meta]
            assert isinstance(loaded_m.model.embed_tokens, FrankQuantizedEmbedding)
            with torch.no_grad():
                logits_m = loaded_m(inp.to(dev)).logits
            assert logits_m.shape == (1, 4, 128) and torch.isfinite(logits_m).all()

        # 3. Mode-C Triton/CUDA & CPU parity across all Q2/Q2-XS n16 values {24, 28, 30, 32, 34, 36, 38}
        rdev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        use_tri = rdev.type == "cuda"
        for n16 in (24, 28, 30, 32, 34, 36, 38):
            torch.manual_seed(960 + n16)
            w = torch.randn(64, 128, dtype=torch.float32) * 0.08
            mc = quantize_mode_c(w, n16=n16)
            w_ref = dequantize_mode_c(mc, dtype=torch.float32)
            fl = FrankLinear(mc, use_triton=use_tri).to(rdev)
            x = torch.randn(4, 128, device=rdev, dtype=torch.bfloat16) * 0.5
            y = fl(x)
            y_ref = torch.matmul(x.cpu().float(), w_ref.T)
            rel = (y.cpu().float() - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item()
            assert rel < 0.005, f"Mode-C linear n16={n16} dev={rdev} rel_err={rel}"

            # 3D MoE `frank::mode_c_moe` parity for n16=32 (2.0 bpw) & n16=28 (1.75 bpw)
            if n16 in (28, 32):
                e_cnt, h_dim, i_dim, topk = 4, 128, 64, 2
                w13 = torch.randn(e_cnt, 2 * i_dim, h_dim, dtype=torch.float32) * 0.06
                w2 = torch.randn(e_cnt, h_dim, i_dim, dtype=torch.float32) * 0.06
                mc13 = quantize_mode_c(w13, n16=n16)
                mc2 = quantize_mode_c(w2, n16=n16)
                w13_r = dequantize_mode_c(mc13, dtype=torch.float32)
                w2_r = dequantize_mode_c(mc2, dtype=torch.float32)
                xm = torch.randn(4, h_dim, device=rdev, dtype=torch.bfloat16) * 0.5
                tids = torch.randint(0, e_cnt, (4, topk), device=rdev, dtype=torch.int32)
                tw = torch.softmax(torch.randn(4, topk, device=rdev, dtype=torch.float32), dim=-1)
                ym = torch.ops.frank.mode_c_moe(
                    xm,
                    mc13.slab_payload.to(rdev),
                    mc13.row_scales.to(rdev),
                    mc2.slab_payload.to(rdev),
                    mc2.row_scales.to(rdev),
                    tw,
                    tids,
                    None,
                    n16,
                    n16,
                    mc13.unpadded_expert_bytes,
                    mc2.unpadded_expert_bytes,
                    i_dim,
                    h_dim,
                    False,
                    use_tri,
                )
                ref_m = torch.zeros(4, h_dim, dtype=torch.float32)
                for t in range(4):
                    for ki in range(topk):
                        eid = int(tids[t, ki].cpu().item())
                        gu = torch.nn.functional.linear(xm[t : t + 1].cpu().float(), w13_r[eid])
                        gp, up = gu.chunk(2, dim=-1)
                        act = (torch.nn.functional.silu(gp) * up).to(torch.bfloat16).float()
                        ref_m[t : t + 1] += torch.nn.functional.linear(act, w2_r[eid]) * tw[t, ki].cpu().float()
                rel_m = (ym.cpu().float() - ref_m).norm().item() / ref_m.norm().clamp_min(1e-6).item()
                assert rel_m < 0.005, f"mode_c_moe n16={n16} dev={rdev} rel_err={rel_m}"

    def test_3d_moe_q2xs_stays_quantized_in_vram_and_matches_dense_dequant(self, tmp_path):
        from transformers import MixtralConfig, MixtralForCausalLM
        from frank import FrankQuantizedMoE3D, load_frank_model, quantize_hf_model

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        torch.manual_seed(971)
        cfg = MixtralConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=16,
            num_experts_per_tok=2,
            max_position_embeddings=64,
            tie_word_embeddings=False,
        )
        m = MixtralForCausalLM(cfg).to(torch.float32).eval()
        out_dir = tmp_path / "mixtral_q2xs_3d_vram"
        rep = quantize_hf_model(
            m,
            out_dir,
            preset="q2-xs",
            calib_mode="online",
            device="cpu",
            dtype=torch.bfloat16,
            verbose=False,
        )
        assert rep.skipped is False

        loaded = load_frank_model(out_dir, device=dev, dtype=torch.bfloat16, verify_sha256=True)
        assert not [n for n, p in loaded.named_parameters() if p.is_meta]
        assert not [n for n, b in loaded.named_buffers() if b.is_meta]
        sd = loaded.state_dict()
        assert sd and not any(t.is_meta for t in sd.values())

        total_q_bytes = 0
        total_bf16_bytes = 0
        q3d_count = 0
        mode_c_count = 0
        for layer in loaded.model.layers:
            exp = layer.mlp.experts
            for attr in ("gate_up_proj", "down_proj"):
                w_obj = getattr(exp, attr)
                assert isinstance(w_obj, FrankQuantizedMoE3D), f"Expected FrankQuantizedMoE3D for {attr}, got {type(w_obj)}"
                q3d_count += 1
                q_bytes = w_obj.counted_bytes()
                bf16_bytes = w_obj.numel() * 2
                assert q_bytes < bf16_bytes * 0.60, (
                    f"{attr} ({w_obj.storage_kind}) not compressed in VRAM: q_bytes={q_bytes} vs bf16_bytes={bf16_bytes}"
                )
                if w_obj.storage_kind == "mode_c":
                    mode_c_count += 1
                    assert q_bytes < bf16_bytes * 0.25, (
                        f"Mode-C {attr} not compressed enough: q_bytes={q_bytes} vs bf16_bytes={bf16_bytes}"
                    )
                total_q_bytes += q_bytes
                total_bf16_bytes += bf16_bytes
        assert q3d_count == 12
        assert mode_c_count >= 4
        assert total_q_bytes < total_bf16_bytes * 0.35, (
            f"Total 3D MoE VRAM too high: {total_q_bytes} vs bf16 {total_bf16_bytes}"
        )

        inp = torch.tensor([[3, 19, 44, 71]], dtype=torch.long, device=dev)
        with torch.no_grad():
            logits_lazy = loaded(inp).logits

        # Materialize dense BF16 weights on a separate instance and verify exact parity vs lazy on-demand dequant
        dense_ref = load_frank_model(out_dir, device=dev, dtype=torch.bfloat16, verify_sha256=False)
        for layer in dense_ref.model.layers:
            exp = layer.mlp.experts
            qmap = exp._modules.pop("_frank_q3d_map", None)
            assert qmap is not None
            for attr in ("gate_up_proj", "down_proj"):
                w_dense = qmap[attr].dequantize_weight(dtype=torch.bfloat16)
                exp.register_parameter(attr, torch.nn.Parameter(w_dense, requires_grad=False))
        with torch.no_grad():
            logits_dense = dense_ref(inp).logits

        assert torch.isfinite(logits_lazy).all()
        max_diff = (logits_lazy.float() - logits_dense.float()).abs().max().item()
        assert max_diff < 1e-4, f"Lazy 3D MoE logits diverged from dense BF16 dequant: max_diff={max_diff}"

    def test_quantized_embedding_preserves_muse_glimmer_embed_norm_and_embed_scale(self, tmp_path):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextNormedEmbedding
        from frank import FrankModel, FrankQuantizedEmbedding, load_frank_model, quantize_hf_model

        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        torch.manual_seed(985)
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            tie_word_embeddings=False,
        )
        m = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
        # Simulate MuseGlimmerTextNormedEmbedding (raw std ~0.0625 -> normalized RMS ~1.0)
        norm_emb = MuseGlimmerTextNormedEmbedding(128, 64, padding_idx=0, norm_eps=1e-5)
        with torch.no_grad():
            norm_emb.weight.copy_(torch.randn(128, 64) * 0.0625)
        m.model.embed_tokens = norm_emb

        out_dir = tmp_path / "muse_normed_emb_q2xs"
        quantize_hf_model(
            m,
            out_dir,
            preset="q2-xs",
            calib_mode="online",
            device="cpu",
            dtype=torch.bfloat16,
            verbose=False,
        )
        # Swap Qwen2 model's embed_tokens class in a custom test via _preserve_embedding_post_ops + live MuseGlimmerTextNormedEmbedding
        from frank.hf_loader import _preserve_embedding_post_ops
        loaded = load_frank_model(out_dir, device=dev, dtype=torch.bfloat16, verify_sha256=True)
        assert isinstance(loaded.model.embed_tokens, FrankQuantizedEmbedding)
        preserved = _preserve_embedding_post_ops(norm_emb, loaded.model.embed_tokens, dev)
        ids = torch.tensor([[3, 17, 42]], dtype=torch.long, device=dev)
        with torch.no_grad():
            y = preserved(ids)
        rms = y.float().pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2), f"Expected unit RMS from embed_norm, got {rms}"

        # Real 2-layer MuseGlimmerForConditionalGeneration skeleton check: verify load_frank_model preserves embed_norm automatically!
        from transformers import AutoConfig, AutoModelForImageTextToText
        from frank.container import save_frk1, make_raw_frk1_record
        from frank.mode_n import quantize_nvfp4
        from frank.zipf_mckp import quantize_zipf_mckp_vocab

        mg_cfg = AutoConfig.for_model(
            model_type="muse_glimmer",
            text_config={
                "model_type": "muse_glimmer_text",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "max_position_embeddings": 64,
                "layer_types": ["full_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0],
                "tie_word_embeddings": False,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 1.0,
                "final_logit_softcapping": 30.0,
            },
            vision_config={
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "layer_types": ["full_attention"],
                "patch_size": 14,
                "image_size": 28,
            },
        )
        mg_ref = AutoModelForImageTextToText.from_config(mg_cfg).to(torch.float32).eval()
        with torch.no_grad():
            mg_ref.model.language_model.embed_tokens.weight.copy_(
                torch.randn_like(mg_ref.model.language_model.embed_tokens.weight) * 0.0625
            )
            ref_emb_out = mg_ref.model.language_model.embed_tokens(ids.cpu())
        mg_dir = tmp_path / "muse_tiny_frk1"
        mg_dir.mkdir()
        cfg_dict = mg_cfg.to_dict()
        cfg_dict["architectures"] = ["MuseGlimmerForConditionalGeneration"]
        (mg_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
        tensors_mg = {}
        for pname, p in mg_ref.named_parameters():
            if pname == "model.language_model.embed_tokens.weight":
                tensors_mg[pname] = quantize_nvfp4(p.detach().float())
            elif pname == "lm_head.weight":
                tensors_mg[pname] = quantize_zipf_mckp_vocab(p.detach().float(), tier0_size=32, tier1_size=64, tier0_dtype="fp8", tier1_mode="nvfp4")
            else:
                tensors_mg[pname] = make_raw_frk1_record(pname, p.detach().to(torch.bfloat16), role="norm" if "norm" in pname else "raw")
        save_frk1(mg_dir / "model.frk1", tensors_mg, metadata={"format": "FRK1", "architecture": {"embed_tokens_name": "model.language_model.embed_tokens", "lm_head_name": "lm_head", "tie_word_embeddings": False}})

        mg_loaded = FrankModel.from_pretrained(mg_dir, device=dev, dtype=torch.bfloat16, verify_sha256=True)
        emb_loaded = mg_loaded.model.language_model.embed_tokens
        assert isinstance(emb_loaded, FrankQuantizedEmbedding)
        assert hasattr(emb_loaded, "embed_norm") and emb_loaded.embed_norm is not None
        with torch.no_grad():
            emb_out = emb_loaded(ids)
            emb_rms = emb_out.float().pow(2).mean(dim=-1).sqrt()
            assert torch.allclose(emb_rms, torch.ones_like(emb_rms), atol=2e-2), f"MuseGlimmer embed_norm missing! rms={emb_rms}"
            rel_emb = (emb_out.cpu().float() - ref_emb_out.float()).norm().item() / ref_emb_out.float().norm().clamp_min(1e-6).item()
            assert rel_emb < 0.08, f"MuseGlimmer embed_tokens parity diverged: rel_emb={rel_emb}"
            lg_mg = mg_loaded(input_ids=ids).logits
        assert lg_mg.shape == (1, 3, 128) and torch.isfinite(lg_mg).all()

    def test_zero_legacy_model_references_in_test_frank_prod(self):
        text = Path(__file__).read_text(encoding="utf-8").lower()
        needle = "qwen" + "3"
        assert needle not in text, f"Found legacy {needle} reference in {__file__}"










