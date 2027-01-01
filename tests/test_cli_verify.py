"""Milestone M4 (R4) tests for CLI UX (`quantize --preset auto`, `ladder`, `eval`, `serve`,
`inspect` raw Law-5 spine & Mode-C fixes, `verify` & `export_receipt.json`),
`scripts/bench_kindex_compare.py`, `README.md` byte budget, and zero legacy references.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest
import torch

from frank.cli import (
    build_export_receipt,
    inspect_frank_dir,
    main as frank_cli_main,
    resolve_auto_quantize_preset,
    run_verify_self_test,
    serve_main as frank_serve_main,
    validate_export_receipt,
    verify_frank_dir,
)
from frank.container import make_raw_frk1_record, save_frk1, to_frk1_record
from frank.laws import FrankMode, NonCompositionLawError
from frank.mode_c import quantize_mode_c
from frank.mode_n import quantize_nvfp4


def _write_minimal_frk1_dir(
    out_dir: Path,
    *,
    router_dtype: torch.dtype = torch.float32,
    controller_dtype: torch.dtype = torch.bfloat16,
    shared_gate_dtype: torch.dtype = torch.bfloat16,
    mode_c_role: str = "dense_mlp_mode_c",
    model_type: str = "llama",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    w_n = torch.randn(64, 64, dtype=torch.float32) * 0.05
    w_c = torch.randn(64, 64, dtype=torch.float32) * 0.05
    q_n = quantize_nvfp4(w_n)
    q_c = quantize_mode_c(w_c, n16=48)
    mc_rec = to_frk1_record("model.layers.1.mlp.up_proj.weight", q_c)
    mc_rec.extra_meta["role"] = mode_c_role

    tensors: Dict[str, object] = {
        "model.layers.1.mlp.down_proj.weight": q_n,
        "model.layers.1.mlp.up_proj.weight": mc_rec,
        "model.layers.0.mlp.gate.weight": make_raw_frk1_record(
            "model.layers.0.mlp.gate.weight",
            torch.randn(4, 64, dtype=router_dtype),
            role="fp32_router",
        ),
        "model.layers.2.controllers.attn.proj.weight": make_raw_frk1_record(
            "model.layers.2.controllers.attn.proj.weight",
            torch.randn(16, 64, dtype=controller_dtype),
            role="bf16_spine_protected",
        ),
        "model.layers.0.mlp.shared_expert_gate.weight": make_raw_frk1_record(
            "model.layers.0.mlp.shared_expert_gate.weight",
            torch.randn(1, 64, dtype=shared_gate_dtype),
            role="raw",
        ),
    }
    meta = {
        "preset": "compact",
        "mode": "MODE_N_NVFP4",
        "calib_mode": "online",
        "model_type": model_type,
        "architecture": {
            "vocab_size": 128,
            "hidden_size": 64,
            "num_layers": 4,
            "num_kv_heads": 2,
            "head_dim": 32,
        },
        "laws": {
            "domain_precision": {
                "gdn_state_dtype": "bf16",
                "gdn_state_error_feedback": True,
                "router_dtype": "fp32",
                "k_proj_bias_dtype": "fp32",
            },
            "verify_path": {
                "m1_act_quant": "bf16",
                "m_verify_act_quant": "bf16",
                "m_verify_max": 16,
                "is_native_qat_checkpoint": False,
            },
            "r141_prefill": {
                "k_dim": 64,
                "rotated_a8_prefill": False,
                "act_quant_group_size": 128,
                "in_scales_dtype": "fp16",
            },
        },
    }
    save_frk1(out_dir / "model.frk1", tensors, metadata=meta)


def test_inspect_frank_dir_raw_law5_spine_and_mode_c_roles(tmp_path: Path):
    # 1. Valid raw FP32 router + BF16 controller + BF16 shared_expert_gate + dense_mlp_mode_c
    good_dir = tmp_path / "good_dense_mc"
    _write_minimal_frk1_dir(good_dir, mode_c_role="dense_mlp_mode_c")
    insp = inspect_frank_dir(good_dir)
    assert insp["sha256_verified"] is True
    assert insp["all_6_laws_verified"] is True
    assert insp["law5_spine_verified_count"] == 2  # router + controller; shared_expert_gate is NOT falsely rejected

    # 2. Cold MoE Mode-C role also passes cleanly
    moe_dir = tmp_path / "good_moe_mc"
    _write_minimal_frk1_dir(moe_dir, mode_c_role="cold_moe_expert")
    assert inspect_frank_dir(moe_dir)["all_6_laws_verified"] is True

    # 3. Downgraded FP32 router -> bfloat16 must be rejected by Law 5
    bad_router = tmp_path / "bad_router"
    _write_minimal_frk1_dir(bad_router, router_dtype=torch.bfloat16)
    with pytest.raises(NonCompositionLawError) as exc_r:
        inspect_frank_dir(bad_router)
    assert exc_r.value.law_id == 5

    # 4. Downgraded BF16 controller -> float16 must be rejected by Law 5
    bad_ctrl = tmp_path / "bad_ctrl"
    _write_minimal_frk1_dir(bad_ctrl, controller_dtype=torch.float16)
    with pytest.raises(NonCompositionLawError) as exc_c:
        inspect_frank_dir(bad_ctrl)
    assert exc_c.value.law_id == 5


def test_verify_self_test_and_dir_with_export_receipt(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # 1. Fast offline --self-test (<5s)
    st = run_verify_self_test()
    assert st["ok"] is True
    assert st["elapsed_sec"] < 5.0
    assert len(st["laws_rejected_cleanly"]) == 6

    assert frank_cli_main(["verify", "--self-test", "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["ok"] is True

    # 2. Directory verify with valid canonical export_receipt.json
    mdir = tmp_path / "nl"
    _write_minimal_frk1_dir(mdir, model_type="muse_glimmer")
    (mdir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}), encoding="utf-8")

    receipt = build_export_receipt(
        model_id="darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
        base_model="meta-models/Muse-Glimmer-1.5-30B",
        tiers=[
            {
                "tier": "nl",
                "preset": "near-lossless",
                "laws_verified": True,
                "byte_accounting": {"total_counted_bytes": 1234, "effective_bpw": 5.16},
                "kindex_estimate": {"model_slug": "glimmer-1.5-30b", "score": 97.8},
            }
        ],
        root_dir=mdir,
        file_paths=["model.frk1", "config.json"],
    )
    (mdir / "export_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    v_ok = verify_frank_dir(mdir)
    assert v_ok["ok"] is True
    assert v_ok["export_receipt"]["sha256_verified"] is True
    assert v_ok["one_layer_parity"]["checked"] is True
    assert v_ok["one_layer_parity"]["law6_m1_m4_max_abs_diff"] <= 1e-4

    assert frank_cli_main(["verify", str(mdir), "--json"]) == 0
    v_cli = json.loads(capsys.readouterr().out)
    assert v_cli["ok"] is True

    # 3. Tampered config.json SHA-256 must fail verify cleanly (rc == 1)
    (mdir / "config.json").write_text(json.dumps({"model_type": "tampered"}), encoding="utf-8")
    assert frank_cli_main(["verify", str(mdir)]) == 1
    _ = capsys.readouterr()


def test_quantize_preset_auto_and_eval_and_serve_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    src = tmp_path / "tiny_llama"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    m = LlamaForCausalLM(cfg).eval()
    save_file(
        {k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
        str(src / "model.safetensors"),
    )

    auto_res = resolve_auto_quantize_preset(src, target_vram_gb=24.0)
    assert auto_res["arch_family"] == "dense"
    assert auto_res["preset"] in ("near-lossless", "compact", "q2", "q2-xs")

    # Tight-VRAM auto-selection across real model profiles picks q2 / q2-xs purely in-VRAM
    assert resolve_auto_quantize_preset("muse-glimmer-30b", target_vram_gb=12.0)["preset"] == "q2"
    assert resolve_auto_quantize_preset("muse-glimmer-30b", target_vram_gb=8.0)["preset"] == "q2-xs"
    assert resolve_auto_quantize_preset("qwen4-35b-a3b", target_vram_gb=12.0)["preset"] == "q2-xs"
    m5_32 = resolve_auto_quantize_preset("mistral-5-nano", target_vram_gb=32.0)
    assert m5_32["preset"] == "q2"
    assert m5_32["in_vram_pure"] is True
    m5_24 = resolve_auto_quantize_preset("mistral-5-nano", target_vram_gb=24.0)
    assert m5_24["preset"] == "q2-xs"
    assert m5_24["in_vram_pure"] is True

    out_q = tmp_path / "tiny_frk1"
    rc_q = frank_cli_main(
        [
            "quantize",
            str(src),
            "--out",
            str(out_q),
            "--preset",
            "auto",
            "--calib-mode",
            "online",
            "--target-vram",
            "24",
            "--device",
            "cpu",
        ]
    )
    assert rc_q == 0
    _ = capsys.readouterr()
    assert (out_q / "model.frk1").is_file()

    # `frank eval` (kindex + agentic against ref_model)
    eval_json = tmp_path / "eval_out.json"
    rc_e = frank_cli_main(
        [
            "eval",
            str(out_q),
            "--ref-model",
            str(src),
            "--suite",
            "agentic",
            "--turns",
            "4",
            "--out-json",
            str(eval_json),
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc_e == 0
    eval_rep = json.loads(capsys.readouterr().out)
    assert eval_rep["sha256_verified"] is True
    assert len(eval_rep["reference_eval"]["results"]) == 2
    assert eval_json.is_file()

    # `frank serve --dry-run` (vllm & xe-serve) and `frank-serve --dry-run`
    assert frank_cli_main(["serve", str(out_q), "--backend", "vllm", "--dry-run", "--json"]) == 0
    s_vllm = json.loads(capsys.readouterr().out)
    assert s_vllm["backend"] == "vllm"
    assert "--quantization" in s_vllm["vllm_argv"]

    assert frank_serve_main([str(out_q), "--backend", "vllm", "--dry-run", "--json"]) == 0
    s_fs = json.loads(capsys.readouterr().out)
    assert s_fs["backend"] == "vllm"

    # Mistral 5 Nano params.json directory -> xe-serve must emit --expert-vram-slots (never --moe-cache-slots)
    m5_dir = tmp_path / "m5_nano_frk"
    m5_dir.mkdir()
    m5_params = {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "vocab_size": 262144,
        "hybrid_layer_pattern": "M" * 32 + "*" * 8 + "E" * 28 + "-" * 4,
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel": 4, "num_householder": 3},
        "dsa": {"topk": 2048, "n_heads": 32, "head_dim": 128, "sharing": ["full"] * 72},
        "residual": {"wide_residual": {"num_residuals": 3}},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_hidden_dim": 4096},
    }
    (m5_dir / "params.json").write_text(json.dumps(m5_params), encoding="utf-8")
    assert frank_cli_main(["serve", str(m5_dir), "--backend", "auto", "--target-vram", "16", "--dry-run", "--json"]) == 0
    s_m5 = json.loads(capsys.readouterr().out)
    assert s_m5["backend"] == "xe-serve"
    xe_str = " ".join(s_m5["xe_serve_argv"])
    assert "--expert-vram-slots" in xe_str
    assert "--moe-cpu-cold auto" in xe_str
    assert "--moe-host-gb" in xe_str
    assert "--moe-cache-slots" not in xe_str


def test_ladder_serve_matrix_and_bench_kindex_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # 1. `frank ladder` defaults to pure-VRAM downward steps (`nl -> compact -> q2 -> q2-xs`)
    assert frank_cli_main(["ladder", "muse-glimmer-30b", "--serve-matrix"]) == 0
    muse_ladder = capsys.readouterr().out
    assert "nl+svd64" in muse_ladder
    assert "compact+svd64" in muse_ladder
    assert "q2+svd64" in muse_ladder
    assert "q2-xs+svd32" in muse_ladder

    # `frank ladder mistral-5-nano` without `--vram-tiers` includes 64GB nl/, 48GB compact/, 32GB q2-xs/, plus <=24GB fallback
    assert frank_cli_main(["ladder", "mistral-5-nano", "--serve-matrix"]) == 0
    ladder_out = capsys.readouterr().out
    assert "64GB+" in ladder_out and "48GB" in ladder_out and "32GB" in ladder_out
    assert "q2-xs" in ladder_out
    assert "--expert-vram-slots" in ladder_out
    assert "--moe-cpu-cold auto" in ladder_out
    assert "--moe-host-gb" in ladder_out
    assert "--moe-cache-slots" not in ladder_out

    # Explicit `--vram-tiers` still overrides cleanly
    assert frank_cli_main(["ladder", "mistral-5-nano", "--vram-tiers", "64,48,32,24", "--json"]) == 0
    m5_rows = json.loads(capsys.readouterr().out)
    assert [(int(r["vram_gb"]), r["artifact_name"]) for r in m5_rows] == [
        (64, "nl"),
        (48, "compact"),
        (32, "q2"),
        (24, "q2-xs"),
    ]

    # 2. `scripts/bench_kindex_compare.py` JSON + Markdown output synced to receipts
    from scripts.bench_kindex_compare import main as bench_cmp_main

    j_out = tmp_path / "kindex_cmp.json"
    m_out = tmp_path / "kindex_cmp.md"
    assert bench_cmp_main(["--json-out", str(j_out), "--markdown-out", str(m_out), "--format", "table"]) == 0
    _ = capsys.readouterr()
    cmp_data = json.loads(j_out.read_text(encoding="utf-8"))
    assert set(cmp_data["models"].keys()) == {
        "glimmer-1.5-30b",
        "qwen4-35b-a3b",
        "inkling-2-mini",
        "mistral-5-nano",
    }
    expected_tiers = {
        "glimmer-1.5-30b": ["nl", "compact", "q2", "q2-xs"],
        "qwen4-35b-a3b": ["nl", "compact", "q2", "q2-xs"],
        "inkling-2-mini": ["nl", "compact", "q2", "q2-xs"],
        "mistral-5-nano": ["nl", "compact", "q2", "q2-xs"],
    }
    for slug, m_entry in cmp_data["models"].items():
        assert [t["tier"] for t in m_entry["frank_tiers"]] == expected_tiers[slug]
    md_text = m_out.read_text(encoding="utf-8")
    assert "EXL3" in md_text and "FITQ2" in md_text and "STQ-Basalt" in md_text and "`q2/`" in md_text and "`q2-xs/`" in md_text


def test_zero_drift_across_receipts_kindex_ladder_and_docs():
    from frank.kindex import load_frank_receipt_profiles
    from frank.vram_ladder import build_vram_ladder

    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    receipt_profiles = load_frank_receipt_profiles(results_dir)
    est_4m = json.loads((results_dir / "kindex_estimates_4models.json").read_text(encoding="utf-8"))["models"]
    cmp_json = json.loads((results_dir / "kindex_cross_format_comparison.json").read_text(encoding="utf-8"))["models"]
    rtx_live = json.loads((results_dir / "rtx3060_vllm_frk1_live.json").read_text(encoding="utf-8"))

    readme_bytes = (root / "README.md").read_bytes()
    assert 15000 <= len(readme_bytes) <= 25000, f"README.md size={len(readme_bytes)} outside 15000..25000"
    readme_txt = readme_bytes.decode("utf-8")
    bench_txt = (root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    spec_txt = (root / "docs" / "format_spec.md").read_text(encoding="utf-8")

    receipt_files = {
        "glimmer-1.5-30b": "muse_glimmer_30b_frank_receipt.json",
        "qwen4-35b-a3b": "qwen4_35b_a3b_frank_receipt.json",
        "inkling-2-mini": "inkling2_mini_frank_receipt.json",
        "mistral-5-nano": "mistral_5_nano_frank_receipt.json",
    }
    ladder_keys = {
        "glimmer-1.5-30b": "muse-glimmer-30b",
        "qwen4-35b-a3b": "qwen4-35b-a3b",
        "inkling-2-mini": "inkling-2-mini",
        "mistral-5-nano": "mistral-5-nano",
    }

    for slug, rname in receipt_files.items():
        rdata = json.loads((results_dir / rname).read_text(encoding="utf-8"))
        cmp_by_tier = {t["tier"]: t for t in cmp_json[slug]["frank_tiers"]}
        ladder = build_vram_ladder(ladder_keys[slug], shippable_only=False)
        ladder_by_art = {r.artifact_name: r for r in ladder if r.feasible}

        for tier_rec in rdata["tiers"]:
            tname = tier_rec["tier"]
            bpw = float(tier_rec["byte_accounting"]["effective_bpw"])
            no_emb = float(tier_rec["kindex_estimate"]["no_emb_gb"])
            score = float(tier_rec["kindex_estimate"]["score"])

            assert receipt_profiles[slug][tname]["effective_bpw"] == pytest.approx(bpw, abs=1e-4)
            assert est_4m[slug]["frank"][tname]["effective_bpw"] == pytest.approx(bpw, abs=1e-4)
            assert est_4m[slug]["frank"][tname]["no_emb_gb"] == pytest.approx(no_emb, abs=1e-3)
            assert cmp_by_tier[tname]["effective_bpw"] == pytest.approx(bpw, abs=1e-4)
            assert cmp_by_tier[tname]["no_emb_gb"] == pytest.approx(no_emb, abs=1e-3)
            score_est4m = float(est_4m[slug]["frank"][tname]["score"])
            assert score_est4m == pytest.approx(score, abs=0.02)
            assert cmp_by_tier[tname]["kaibrix_est"] == pytest.approx(score_est4m, abs=1e-2)

            if tname in ladder_by_art:
                assert ladder_by_art[tname].effective_gpu_bpw == pytest.approx(bpw, abs=0.02)

            # Verify docs/benchmarks.md and README.md contain the exact ground-truth bpw & score
            assert f"{bpw:.4f}" in bench_txt
            assert f"{bpw:.2f}" in readme_txt
            assert f"{score_est4m:.2f}" in bench_txt
            assert f"{score_est4m:.2f}" in readme_txt

    # Verify mistral-5-nano 64/48/32/24 GB pure-VRAM defaults in build_vram_ladder
    m5_ladder = {int(r.vram_gb): r for r in build_vram_ladder("mistral-5-nano", shippable_only=False)}
    assert m5_ladder[64].artifact_name == "nl" and m5_ladder[64].cold_moe_cpu_offload_frac == 0.0
    assert m5_ladder[48].artifact_name == "compact" and m5_ladder[48].cold_moe_cpu_offload_frac == 0.0
    assert m5_ladder[32].artifact_name == "q2" and m5_ladder[32].cold_moe_cpu_offload_frac == 0.0
    assert m5_ladder[24].artifact_name == "q2-xs" and m5_ladder[24].cold_moe_cpu_offload_frac == 0.0

    # Verify RTX 3060 live receipt metrics are reflected accurately in README.md and docs/benchmarks.md
    vllm_tok = f"{rtx_live['vllm_live_cuda_graph']['tok_per_s']:.1f}"
    assert vllm_tok in readme_txt and vllm_tok in bench_txt
    assert f"{rtx_live['quantize_and_verify']['effective_bpw']:.3f}" in readme_txt

    for nav_tok in ("Install", "Supported Models", "Quick Start", "How Frank Works", "Benchmarks", "Verification"):
        assert nav_tok in readme_txt
    for model_tok in ("Muse-Glimmer-1.5-30B", "Qwen4-35B-A3B", "Inkling-2-Mini", "Mistral 5 Nano"):
        assert model_tok in readme_txt
    assert "--expert-vram-slots" in readme_txt
    assert "--moe-cpu-cold" in readme_txt
    assert "--moe-host-gb" in readme_txt
    assert "q2/" in readme_txt and "q2-xs/" in readme_txt
    for legacy_offload_tok in ("offload=8L", "offload=20L", "offload=32L", "moe_cache=40%", "moe_cache=60%", "moe_cache=20%"):
        assert legacy_offload_tok not in readme_txt, f"Unexpected primary offload token {legacy_offload_tok!r} in README.md"
    assert "q2-xs" in spec_txt

    # Zero --ctx-len / --kv-cache-dtype / Muse --kv-quant fp8 in docs and xe-serve commands from build_vram_ladder
    for doc_name, doc_txt in (("README.md", readme_txt), ("docs/benchmarks.md", bench_txt), ("docs/format_spec.md", spec_txt)):
        assert "--ctx-len" not in doc_txt, f"Unexpected --ctx-len in {doc_name}"
        assert "--kv-cache-dtype" not in doc_txt, f"Unexpected --kv-cache-dtype in {doc_name}"
        assert "--kv-quant fp8" not in doc_txt, f"Unexpected --kv-quant fp8 in {doc_name}"

    for slug, lkey in ladder_keys.items():
        for rec in build_vram_ladder(lkey, shippable_only=False):
            assert "--ctx-len" not in rec.xe_serve_cmd, f"Unexpected --ctx-len in {lkey} xe_serve_cmd"
            assert "--kv-cache-dtype" not in rec.xe_serve_cmd, f"Unexpected --kv-cache-dtype in {lkey} xe_serve_cmd"
            if lkey == "muse-glimmer-30b":
                assert "--kv-quant fp8" not in rec.xe_serve_cmd, "Muse xe_serve_cmd must never emit --kv-quant fp8"

    # Verify render_model_card_readme against receipts with zero hardcoded drift
    import importlib.util
    import sys
    import types
    if importlib.util.find_spec("matplotlib") is None:
        mpl = types.ModuleType("matplotlib")
        mpl.use = lambda *a, **kw: None
        mpl_plt = types.ModuleType("matplotlib.pyplot")
        mpl_patches = types.ModuleType("matplotlib.patches")
        mpl_patches.FancyBboxPatch = object
        mpl.pyplot = mpl_plt
        mpl.patches = mpl_patches
        sys.modules.setdefault("matplotlib", mpl)
        sys.modules.setdefault("matplotlib.pyplot", mpl_plt)
        sys.modules.setdefault("matplotlib.patches", mpl_patches)
    from scripts.publish_hf_catalog import render_model_card_readme

    for slug, rname in receipt_files.items():
        rdata = json.loads((results_dir / rname).read_text(encoding="utf-8"))
        tiers_data = {}
        for tr in rdata["tiers"]:
            tname = tr["tier"]
            ba = tr["byte_accounting"]
            tiers_data[tname] = {
                "tier": tname,
                "preset": tr["preset"],
                "disk_gb": round(float(ba["total_counted_bytes"]) / 1e9, 3),
                "disk_gib": round(float(ba["total_counted_bytes"]) / float(1024 ** 3), 3),
                "byte_accounting": ba,
                "kindex_estimate": tr["kindex_estimate"],
                "mode_breakdown": tr.get("mode_breakdown", []),
                "extra_metrics": tr.get("extra_metrics", {}),
            }
        card_md = render_model_card_readme(
            ladder_keys[slug],
            tiers_data,
            rdata,
            asset_relpath=f"assets/{ladder_keys[slug]}.png",
        )
        assert "--ctx-len" not in card_md
        assert "2.75–3.00" not in card_md and "2.75-3.00" not in card_md
        if ladder_keys[slug] == "muse-glimmer-30b":
            assert "--kv-quant fp8" not in card_md
        card_lines = card_md.splitlines()
        for idx, line in enumerate(card_lines[:-1]):
            if "xe-serve" in card_lines[idx + 1]:
                assert "--kv-cache-dtype" not in card_lines[idx + 1]
            if "pure-VRAM" in line:
                nxt = card_lines[idx + 1]
                assert "--expert-vram-slots" not in nxt
                assert "--moe-cache-slots" not in nxt
                assert "FRANK_OFFLOAD_EMBED_TOKENS" not in nxt
                assert "FRANK_HOST_MMAP_PLE" not in nxt
        for tr in rdata["tiers"]:
            assert f"{tr['byte_accounting']['effective_bpw']:.2f}" in card_md
            assert f"{tr['kindex_estimate']['score']:.1f}" in card_md

    needle = "qwen" + "3"
    targets = [
        root / "README.md",
        root / "docs" / "benchmarks.md",
        root / "docs" / "format_spec.md",
        root / "scripts" / "bench_kindex_compare.py",
        root / "scripts" / "estimate_kindex.py",
        root / "scripts" / "publish_hf_catalog.py",
        root / "tests" / "test_cli_verify.py",
        *sorted((root / "frank").glob("*.py")),
    ]
    for p in targets:
        assert p.is_file(), f"Missing target {p}"
        txt = p.read_text(encoding="utf-8").lower()
        assert needle not in txt, f"Found forbidden legacy model mention in {p}"
