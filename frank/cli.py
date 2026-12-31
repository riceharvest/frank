"""Frank Unified CLI (`frank`) and Full-Stack Daily-Driver Launcher (`frank-serve`).

Commands:
  - `frank quantize <hf_model> --out <dir> [--mode-n nvfp4|int4] [--mode-m mxfp4|mxfp6]
                     [--calib-mode online|full] [--absorb-manifold-kv]
                     [--unispec-hot-vocab <path>]`
  - `frank inspect <dir> [--json] [--vram-gb 24,48,80]`
  - `frank-serve <dir> [--profile agent-parallel-longctx] [--dry-run] [extra vllm args...]`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import torch

from . import __version__
from .codesign import ModelMemorySpec, allocate_unified_vram_budget
from .container import FRK1IntegrityError, read_frk1_header
from .hf_quantize import QUANTIZE_PRESETS, quantize_hf_model
from .vram_ladder import (
    DEFAULT_SERVE_BRACKETS_GB,
    DEFAULT_VRAM_TIERS_GB,
    VALID_LM_HEAD_MODES,
    build_hf_ladder_release,
    build_vram_ladder,
    format_serve_matrix,
    format_vram_ladder,
    render_hf_ladder_card,
)
from .laws import (
    DomainPrecisionSpec,
    LayerQuantSpec,
    NonCompositionLawError,
    FrankConfig,
    FrankMode,
    R141PrefillSpec,
    VerifyPathSpec,
    validate_frank_config,
)
from .vllm_quant import INSTALL_HINT, have_vllm, register as register_vllm_quant

_VLLM_CLI_MODULES = ("vllm.entrypoints.cli.main",)


SERVE_PROFILES: Dict[str, Dict[str, Any]] = {
    "agent-parallel-longctx": {
        "kv_cache_dtype": "manifold_4b_s4d2b",
        "manifold_profile": "agent-parallel-longctx",
        "unispec_profile": "agent-parallel",
        "enable_prefix_caching": True,
        "description": "Long-context parallel coding/tool agents (Frank + ManifoldKV v4 + UniSpec)",
    },
    "balanced": {
        "kv_cache_dtype": "manifold_4b4b",
        "manifold_profile": "balanced",
        "unispec_profile": "balanced",
        "enable_prefix_caching": True,
        "description": "Balanced quality/capacity profile for mixed workloads",
    },
    "throughput": {
        "kv_cache_dtype": "manifold_4b2b",
        "manifold_profile": "throughput",
        "unispec_profile": "agent-parallel",
        "enable_prefix_caching": True,
        "description": "High-batch parallel agent throughput profile",
    },
    "low-vram": {
        "kv_cache_dtype": "manifold_s4d_2b2b",
        "manifold_profile": "low-vram",
        "unispec_profile": "agent-parallel",
        "enable_prefix_caching": True,
        "description": "Ultra-compact 2-bit KV + Frank weights for consumer GPUs",
    },
}


def _shell_quote(arg: str) -> str:
    if arg and all(c.isalnum() or c in "-_/=.:,@" for c in arg):
        return arg
    return "'%s'" % arg.replace("'", "'\\''")


def inspect_frank_dir(
    model_dir: str | Path,
    *,
    vram_gb_options: Sequence[float] = (24.0, 48.0, 80.0),
    batches: Sequence[int] = (16, 32, 64),
    contexts: Sequence[int] = (131072, 900000),
) -> Dict[str, Any]:
    """Verify FRK1 SHA-256, all 6 laws, R141, and compute unified VRAM budgets."""
    mdir = Path(model_dir)
    frk1_path = mdir / "model.frk1"
    manifest_path = mdir / "frank_manifest.json"
    if not frk1_path.exists():
        raise FileNotFoundError(f"model.frk1 not found in {mdir}")

    # 1. Full streaming SHA-256 + alignment + Law 1 & Law 4 verification on model.frk1
    header_obj, _payload_start, byte_report = read_frk1_header(frk1_path, verify_sha256=True)
    metadata = dict(header_obj.get("metadata", {}))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    # 2. Reconstruct and re-verify ALL 6 non-composition laws + R141 from FRK1 header
    layer_specs: List[LayerQuantSpec] = []
    for tm in header_obj["tensors"]:
        mode = FrankMode(int(tm["mode"]))
        rot_seed = int(tm["rot_seed"])
        rot_kind = "none"
        rot_blk = 1
        if mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) and rot_seed != 0:
            rot_kind = "block_local_h32"
            rot_blk = 32
        layer_specs.append(
            LayerQuantSpec(
                name=str(tm["name"]),
                mode=mode,
                fusion_group=int(tm["fusion_group"]),
                s_global=float(tm["s_global"]),
                rotation_kind=rot_kind,
                rotation_block_size=rot_blk,
                rot_seed=rot_seed,
                is_cold_moe_expert=(mode == FrankMode.MODE_C_SLAB),
                max_batch_m=16,
                codec_family="mode_c" if mode == FrankMode.MODE_C_SLAB else "native",
                target_mma="register_unpack" if mode == FrankMode.MODE_C_SLAB else "auto",
            )
        )

    laws_meta = metadata.get("laws", {})
    dom_d = laws_meta.get("domain_precision", {})
    ver_d = laws_meta.get("verify_path", {})
    r141_d = laws_meta.get("r141_prefill", {})

    domain_spec = DomainPrecisionSpec(
        gdn_state_dtype=str(dom_d.get("gdn_state_dtype", "bf16")),
        gdn_state_error_feedback=bool(dom_d.get("gdn_state_error_feedback", True)),
        router_dtype=str(dom_d.get("router_dtype", "fp32")),
        k_proj_bias_dtype=str(dom_d.get("k_proj_bias_dtype", "fp32")),
        drafter_dtype=str(dom_d.get("drafter_dtype", "bf16")),
        drafter_params_millions=float(dom_d.get("drafter_params_millions", 50.0)),
    )
    verify_spec = VerifyPathSpec(
        m1_act_quant=str(ver_d.get("m1_act_quant", "bf16")),
        m_verify_act_quant=str(ver_d.get("m_verify_act_quant", "bf16")),
        m1_kernel_family=str(ver_d.get("m1_kernel_family", "unified_fp32_acc")),
        m_verify_kernel_family=str(ver_d.get("m_verify_kernel_family", "unified_fp32_acc")),
        m_verify_max=int(ver_d.get("m_verify_max", 16)),
        allow_digit_dpas_int16_in_verify=bool(ver_d.get("allow_digit_dpas_int16_in_verify", False)),
        is_native_qat_checkpoint=bool(ver_d.get("is_native_qat_checkpoint", False)),
    )
    r141_spec = R141PrefillSpec(
        k_dim=int(r141_d.get("k_dim", 1024)),
        rotated_a8_prefill=bool(r141_d.get("rotated_a8_prefill", False)),
        act_quant_group_size=int(r141_d.get("act_quant_group_size", 128)),
        in_scales_dtype=str(r141_d.get("in_scales_dtype", "fp16")),
        folded_d_is_non_unit=bool(r141_d.get("folded_d_is_non_unit", False)),
        in_scales_binarized=bool(r141_d.get("in_scales_binarized", False)),
    )
    fused_members = {int(k): list(v) for k, v in metadata.get("fusion_groups", {}).items()}

    cfg = FrankConfig(
        layers=tuple(layer_specs),
        verify_path=verify_spec,
        domain_precision=domain_spec,
        fused_group_members=fused_members,
        r141_prefill=r141_spec,
    )
    validate_frank_config(cfg)

    # 3. Unified VRAM budgets with ManifoldKV + UniSpec across B=16/32/64 at 128K..900K
    arch = metadata.get("architecture", {})
    vocab_size = int(arch.get("vocab_size", 32000) or 32000)
    hidden_size = int(arch.get("hidden_size", 2048) or 2048)
    num_layers = int(arch.get("num_layers", 24) or 24)
    num_kv_heads = int(arch.get("num_kv_heads", 8) or 8)
    head_dim = int(arch.get("head_dim", 128) or 128)
    vocab_params = vocab_size * hidden_size
    dense_params = max(1, byte_report.logical_params - vocab_params)

    mem_spec = ModelMemorySpec(
        dense_params=dense_params,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_attn_layers=max(1, num_layers),
        num_kv_heads=max(1, num_kv_heads),
        head_dim=max(16, head_dim),
        num_gdn_layers=int(arch.get("num_gdn_protected_modules", 0)),
        gdn_state_elems_per_layer=(hidden_size * 16 if arch.get("is_hybrid_gdn") else 0),
        unispec_drafter_bytes=48 * 1024 * 1024,  # UniSpec 48 MB drafter
    )

    vram_matrix: List[Dict[str, Any]] = []
    # Use the largest VRAM tier for feasibility planning, plus report exact bytes per (B, ctx)
    target_vram_bytes = int(max(vram_gb_options) * (1024 ** 3))
    for b in batches:
        for ctx in contexts:
            plan = allocate_unified_vram_budget(
                vram_budget_bytes=target_vram_bytes,
                spec=mem_spec,
                batch_size=int(b),
                context_len=int(ctx),
                activation_headroom_bytes=512 * 1024 * 1024,
            )
            # Compute exact stack total using ACTUAL counted FRK1 weight bytes + ManifoldKV + UniSpec
            actual_total_bytes = byte_report.total_counted_bytes + plan.kv_cache_bytes + plan.gdn_state_bytes + mem_spec.unispec_drafter_bytes
            vram_matrix.append(
                {
                    "batch_size": int(b),
                    "context_len": int(ctx),
                    "frank_weight_bytes": byte_report.total_counted_bytes,
                    "manifold_kv_preset": plan.manifold_kv_preset,
                    "manifold_kv_bytes": plan.kv_cache_bytes,
                    "gdn_state_dtype": plan.gdn_state_dtype,
                    "gdn_state_bytes": plan.gdn_state_bytes,
                    "unispec_drafter_bytes": mem_spec.unispec_drafter_bytes,
                    "total_stack_bytes": actual_total_bytes,
                    "total_stack_gib": round(actual_total_bytes / float(1024 ** 3), 3),
                    "fits_vram_gb": {
                        f"{int(g)}GB": (actual_total_bytes <= int(g * (1024 ** 3))) for g in vram_gb_options
                    },
                }
            )

    bf16_bytes = int(manifest.get("byte_accounting", {}).get("bf16_baseline_bytes", byte_report.logical_params * 2))
    return {
        "model_dir": str(mdir),
        "frk1_path": str(frk1_path),
        "sha256_verified": True,
        "all_6_laws_verified": True,
        "r141_verified": True,
        "preset": metadata.get("preset", "custom"),
        "mode": metadata.get("mode", "UNKNOWN"),
        "calib_mode": metadata.get("calib_mode", "unknown"),
        "attn_precision": metadata.get("attn_precision", "same"),
        "act_quant": metadata.get("act_quant", "bf16"),
        "engram_ple_tables_count": len(metadata.get("engram_ple_tables", [])),
        "model_type": metadata.get("model_type", "unknown"),
        "num_tensors": len(header_obj["tensors"]),
        "fusion_groups_count": len(fused_members),
        "k_proj_biases_count": len(metadata.get("k_proj_biases", {})),
        "absorbed_manifold_rv": metadata.get("absorbed_manifold_rv", {"enabled": False}),
        "unispec_hot_vocab_count": len(metadata.get("unispec_hot_vocab_ids", [])),
        "byte_accounting": {
            "total_counted_bytes": byte_report.total_counted_bytes,
            "weight_payload_bytes": byte_report.weight_payload_bytes,
            "scale_bytes": byte_report.scale_bytes,
            "meta_blob_bytes": byte_report.meta_blob_bytes,
            "padding_bytes": byte_report.header_padding_bytes + byte_report.blob_alignment_padding_bytes,
            "logical_params": byte_report.logical_params,
            "effective_bpw": round(byte_report.effective_bpw, 4),
            "payload_plus_scales_bpw": round(byte_report.payload_plus_scales_bpw, 4),
            "bf16_baseline_bytes": bf16_bytes,
            "compression_ratio_vs_bf16": round(
                bf16_bytes / float(max(1, byte_report.total_counted_bytes)), 4
            ),
        },
        "unified_vram_budgets": vram_matrix,
    }


def _cmd_quantize(ns: argparse.Namespace) -> int:
    mode_str: Optional[str] = None
    if ns.mode_m is not None:
        mode_str = ns.mode_m
    elif ns.mode_n is not None:
        mode_str = ns.mode_n

    dtype = torch.bfloat16 if ns.dtype == "bfloat16" else torch.float16
    quantize_hf_model(
        ns.hf_model,
        ns.out,
        preset=ns.preset,
        mode=mode_str,
        calib_mode=ns.calib_mode,
        attn_precision=ns.attn_precision,
        act_quant=ns.act_quant,
        native_qat=bool(ns.native_qat),
        force_requant=bool(ns.force_requant),
        absorb_manifold_kv=bool(ns.absorb_manifold_kv),
        rv_seed=int(ns.rv_seed),
        unispec_hot_vocab=ns.unispec_hot_vocab,
        allow_cold_mode_c=(True if ns.allow_cold_mode_c else None),
        max_batch_m=int(ns.max_batch_m),
        rot_seed=int(ns.rot_seed),
        calib_data=ns.calib_data,
        calib_cache=ns.calib_cache,
        calib_max_samples=int(ns.calib_samples),
        calib_seq_len=int(ns.calib_seq_len),
        polish_steps=int(ns.polish_steps),
        device=ns.device,
        dtype=dtype,
        use_zipf_mckp=(not ns.no_zipf_mckp),
        compensator_rank=ns.compensator_rank,
        target_vram_gb=ns.target_vram,
        target_ctx=ns.target_ctx,
        offload_vision=(True if ns.offload_vision else None),
        streaming=(True if ns.streaming else None),
        max_ram_gib=ns.max_ram_gib,
        verbose=True,
    )
    return 0


def _cmd_ladder(ns: argparse.Namespace) -> int:
    tiers = [float(x.strip()) for x in ns.vram_tiers.split(",") if x.strip()]
    ctx_raw = None if ns.ctx is None else str(ns.ctx).strip().lower()
    target_ctx = None if (ctx_raw is None or ctx_raw in ("auto", "default", "max")) else int(ns.ctx)
    off_vis = None if ns.offload_vision == "auto" else (ns.offload_vision == "always")
    off_ple = None if ns.offload_ple == "auto" else (ns.offload_ple == "always")
    recipes = build_vram_ladder(
        ns.model,
        vram_tiers_gb=tiers,
        target_ctx=target_ctx,
        min_ctx_ratio=float(ns.min_ctx_ratio),
        batch_size=int(ns.batch),
        allow_manifold_kv=(not ns.no_manifold_kv),
        offload_engram_ple=off_ple,
        offload_vision=off_vis,
        gpu_memory_utilization=float(ns.gpu_memory_utilization),
        lm_head_mode=str(ns.lm_head_mode),
        shippable_only=bool(ns.shippable_only),
    )
    if ns.json:
        print(json.dumps([r.to_dict() for r in recipes], indent=2))
    elif ns.serve_matrix:
        print(format_serve_matrix(recipes))
    else:
        print(format_vram_ladder(recipes))
    return 0


def _cmd_ladder_build(ns: argparse.Namespace) -> int:
    tiers = [float(x.strip()) for x in ns.vram_tiers.split(",") if x.strip()]
    ctx_raw = None if ns.ctx is None else str(ns.ctx).strip().lower()
    target_ctx = None if (ctx_raw is None or ctx_raw in ("auto", "default", "max")) else int(ns.ctx)
    dtype = torch.bfloat16 if ns.dtype == "bfloat16" else torch.float16
    res = build_hf_ladder_release(
        ns.model,
        ns.out_root,
        vram_tiers_gb=tiers,
        target_ctx=target_ctx,
        calib_mode=ns.calib_mode,
        calib_data=ns.calib_data,
        calib_cache=ns.calib_cache,
        push_hf_prefix=ns.push_hf_prefix,
        push_hf_repo=ns.push_hf_repo,
        cleanup_after_upload=bool(ns.cleanup_after_upload),
        device=ns.device,
        dtype=dtype,
        gpu_memory_utilization=float(ns.gpu_memory_utilization),
        lm_head_mode=str(ns.lm_head_mode),
        shippable_only=bool(ns.shippable_only),
        verbose=True,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_inspect(ns: argparse.Namespace) -> int:
    vram_gbs = [float(x.strip()) for x in ns.vram_gb.split(",") if x.strip()]
    try:
        info = inspect_frank_dir(ns.dir, vram_gb_options=vram_gbs)
    except (FileNotFoundError, FRK1IntegrityError, NonCompositionLawError) as exc:
        print(f"INSPECT FAILED: {exc}", file=sys.stderr)
        return 1

    if ns.json:
        print(json.dumps(info, indent=2))
        return 0

    ba = info["byte_accounting"]
    print(f"Frank FRK1 Inspect: {info['frk1_path']}")
    print(
        f"  Integrity: SHA-256 OK | All 6 Laws OK | R141 OK | mode={info['mode']} | calib={info['calib_mode']}"
    )
    print(
        f"  Counted bytes: {ba['total_counted_bytes']:,} B ({ba['total_counted_bytes'] / (1024**2):.2f} MiB) "
        f"vs BF16 {ba['bf16_baseline_bytes']:,} B ({ba['compression_ratio_vs_bf16']:.2f}x)"
    )
    print(
        f"  Bit-width: effective={ba['effective_bpw']:.3f} bpw | payload+scales={ba['payload_plus_scales_bpw']:.3f} bpw "
        f"| params={ba['logical_params']:,} | tensors={info['num_tensors']}"
    )
    print(
        f"  Co-design: fusion_groups={info['fusion_groups_count']} | k_proj_biases={info['k_proj_biases_count']} "
        f"| absorbed_rv={bool(info['absorbed_manifold_rv'].get('enabled', False))} "
        f"| unispec_hot_vocab={info['unispec_hot_vocab_count']}"
    )
    print("  Unified Stack VRAM (Frank + ManifoldKV + UniSpec 48MiB):")
    for row in info["unified_vram_budgets"]:
        fits = ",".join(k for k, ok in row["fits_vram_gb"].items() if ok) or "none"
        print(
            f"    B={row['batch_size']:2d} ctx={row['context_len']:6d} | kv={row['manifold_kv_preset']:15s} "
            f"| total={row['total_stack_gib']:7.2f} GiB | fits=[{fits}]"
        )
    return 0


def build_frank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frank",
        description="Frank (FRK1) production weight quantizer and inspector.",
    )
    parser.add_argument("--version", action="version", version=f"frank {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("quantize", help="Quantize a HuggingFace CausalLM to a FRK1 serving directory")
    p_q.add_argument("hf_model", help="Local path or HuggingFace repo ID")
    p_q.add_argument("--out", required=True, help="Output Frank serving directory")
    p_q.add_argument(
        "--preset",
        choices=tuple(QUANTIZE_PRESETS.keys()),
        default=None,
        help="Quality/compression preset: lossless-max (~6.3 bpw), near-lossless (~4.7-5.2 bpw), compact (Stage-2 Mode-C 0x3600), balanced, max-compress",
    )
    p_q.add_argument(
        "--mode-n",
        choices=("nvfp4", "int4"),
        default=None,
        help="Mode-N codec: nvfp4 or portable uint4b8 int4 (overrides preset base mode)",
    )
    p_q.add_argument(
        "--mode-m",
        choices=("mxfp4", "mxfp6", "fp8"),
        default=None,
        help="Optional Mode-M/FP8 codec (overrides --mode-n / preset): mxfp4, mxfp6, or fp8",
    )
    p_q.add_argument(
        "--calib-mode",
        choices=("online", "full"),
        default=None,
        help="Path A zero-calib ('online', <15s) or Path B ('full': Schur Replay + GPTAQ/Qronos + FEED + +0 B KL polish)",
    )
    p_q.add_argument(
        "--attn-precision",
        choices=("elevated", "mxfp6", "fp8", "bf16", "same"),
        default=None,
        help="Attention q/k/v/o precision policy: elevated (MXFP6 6.25bpw), fp8, bf16, mxfp6, or same",
    )
    p_q.add_argument(
        "--act-quant",
        choices=("bf16", "fp16", "fp8", "int8", "nvfp4", "mxfp4"),
        default="bf16",
        help="Activation precision (default bf16 W4A16; W4A4 nvfp4/mxfp4 requires --native-qat)",
    )
    p_q.add_argument(
        "--native-qat",
        action="store_true",
        help="Confirm checkpoint is native FP4-QAT trained (required to unlock W4A4 activation quant)",
    )
    p_q.add_argument(
        "--force-requant",
        action="store_true",
        help="Override the native FP4-QAT skip guard and force re-quantization",
    )
    p_q.add_argument(
        "--absorb-manifold-kv",
        action="store_true",
        help="Absorb RoPE-free ManifoldKV R_v/R_v^T into W_V/W_O (or MLA Q into W_DKV/W_UK/W_UV) before quantizing",
    )
    p_q.add_argument("--rv-seed", type=int, default=42, help="Deterministic Haar R_v seed for ManifoldKV absorption")
    p_q.add_argument(
        "--unispec-hot-vocab",
        default=None,
        help="Path to UniSpec HotVocabHead token ID list (.json/.pt/.npy/.txt) pinned to Tier 0",
    )
    p_q.add_argument("--allow-cold-mode-c", action="store_true", help="Allow Mode-C 0x3600 slabs for cold MoE experts (M<32)")
    p_q.add_argument("--max-batch-m", type=int, default=16, help="Max decode batch M for Law 2 validation")
    p_q.add_argument("--rot-seed", type=int, default=1337, help="Block-local H_32 seed for Mode-M")
    p_q.add_argument(
        "--calib-data",
        default=None,
        help="Path to domain-specific agentic/reasoning traces (.jsonl or .txt) for Path B calibration/imatrix",
    )
    p_q.add_argument(
        "--calib-cache",
        default=None,
        help="Reusable cache directory for sensitivity scores & Path-B calibration stats (avoids re-scanning BF16 models)",
    )
    p_q.add_argument("--calib-samples", type=int, default=8, help="Max calibration samples for --calib-mode full")
    p_q.add_argument("--calib-seq-len", type=int, default=128, help="Calibration sequence length")
    p_q.add_argument("--polish-steps", type=int, default=40, help="+0 B Forward-KL polish steps")
    p_q.add_argument("--device", default="auto", help="Device for calibration (auto|cpu|cuda)")
    p_q.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p_q.add_argument("--no-zipf-mckp", action="store_true", help="Disable Zipf-MCKP lm_head tiering")
    p_q.add_argument("--compensator-rank", type=int, default=None, help="BF16 SVD linear compensator rank (0 disables)")
    p_q.add_argument(
        "--target-vram",
        type=float,
        default=None,
        help="Target GPU VRAM tier in GB (e.g. 24, 32, 48): auto-solves highest-quality recipe + KV + offload ledger",
    )
    p_q.add_argument(
        "--target-ctx",
        type=int,
        default=None,
        help="Target context length to keep resident in VRAM with --target-vram (default: max model context)",
    )
    p_q.add_argument(
        "--offload-vision",
        action="store_true",
        help="Exclude/offload vision encoder tensors for LM-only VRAM recipes (frees 1-3 GB for higher LM precision)",
    )
    p_q.add_argument(
        "--streaming",
        action="store_true",
        help="Force O(1 layer) safetensors shard streaming (ideal for 30B-70B models in <4 GiB RAM/VRAM)",
    )
    p_q.add_argument(
        "--max-ram-gib",
        type=float,
        default=None,
        help="RAM/VRAM threshold (GiB) above which safetensors shard streaming auto-activates",
    )
    p_q.set_defaults(func=_cmd_quantize)

    p_l = sub.add_parser(
        "ladder",
        help="Compute downward-only VRAM-tier quantization ladder & 5-bracket serve matrix (48/32/24/16/12/8 GB)",
    )
    p_l.add_argument("model", help="HF repo ID, local model/config.json path, or built-in key (qwen4-35b-a3b, muse-glimmer-30b)")
    p_l.add_argument(
        "--vram-tiers",
        default=",".join(str(int(x)) for x in DEFAULT_VRAM_TIERS_GB),
        help="Comma-separated GPU VRAM tiers in GB (default: 48,32,24,16,12,8)",
    )
    p_l.add_argument("--ctx", default="auto", help="Target context length (integer or 'auto' for 64K / 32K<=12GB)")
    p_l.add_argument("--min-ctx-ratio", type=float, default=0.75, help="Minimum fraction of target_ctx preferred before dropping precision")
    p_l.add_argument("--batch", type=int, default=1, help="Concurrent batch size to reserve KV + GDN state for")
    p_l.add_argument("--no-manifold-kv", action="store_true", help="Restrict KV cache to BF16/FP8 only (no ManifoldKV)")
    p_l.add_argument("--offload-vision", choices=("auto", "always", "never"), default="auto")
    p_l.add_argument("--offload-ple", choices=("auto", "always", "never"), default="auto")
    p_l.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Usable GPU VRAM fraction (default: 0.90 matching stock vLLM)",
    )
    p_l.add_argument(
        "--lm-head-mode",
        choices=VALID_LM_HEAD_MODES,
        default="zipf_native",
        help="lm_head VRAM accounting mode: zipf_native or vllm_bf16_dequant (default: zipf_native)",
    )
    p_l.add_argument(
        "--shippable-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only recommend KL-verified shippable weight artifacts (use --no-shippable-only to include Stage-2 compact)",
    )
    p_l.add_argument(
        "--serve-matrix",
        action="store_true",
        help="Render the full 5-bracket serve matrix with ready-to-run vllm & xe-serve one-liners",
    )
    p_l.add_argument("--json", action="store_true", help="Emit full JSON recipes + VRAM ledgers")
    p_l.set_defaults(func=_cmd_ladder)

    p_lb = sub.add_parser(
        "ladder-build",
        help="Quantize distinct downward weight artifacts (nl/ + optional compact/), write HF README.md cards, and optionally upload",
    )
    p_lb.add_argument("model", help="Local path or HuggingFace repo ID")
    p_lb.add_argument("--out-root", required=True, help="Output root directory for deduplicated artifact folders")
    p_lb.add_argument(
        "--vram-tiers",
        default=",".join(str(int(x)) for x in DEFAULT_SERVE_BRACKETS_GB),
        help="Comma-separated GPU VRAM tiers in GB (default: 32,24,16,12,8)",
    )
    p_lb.add_argument("--ctx", default="auto", help="Target context length (integer or 'auto')")
    p_lb.add_argument("--calib-mode", choices=("online", "full"), default="online")
    p_lb.add_argument("--calib-data", default=None)
    p_lb.add_argument("--calib-cache", default=None, help="Reusable calibration + sensitivity cache directory")
    p_lb.add_argument("--push-hf-prefix", default=None, help="Optional per-artifact HF repo prefix (e.g. user/Model-Frank)")
    p_lb.add_argument("--push-hf-repo", default=None, help="Single HF repo ID hosting deduplicated folders (nl/, compact/)")
    p_lb.add_argument("--cleanup-after-upload", action="store_true", help="Delete each local artifact directory right after HF upload")
    p_lb.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_lb.add_argument("--lm-head-mode", choices=VALID_LM_HEAD_MODES, default="zipf_native")
    p_lb.add_argument(
        "--shippable-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only emit KL-verified shippable weight artifacts (use --no-shippable-only to include compact/)",
    )
    p_lb.add_argument("--device", default="auto")
    p_lb.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p_lb.set_defaults(func=_cmd_ladder_build)

    p_i = sub.add_parser("inspect", help="Verify FRK1 SHA-256, all 6 laws, R141, and unified VRAM budgets")
    p_i.add_argument("dir", help="Frank serving directory containing model.frk1")
    p_i.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_i.add_argument("--vram-gb", default="24,48,80", help="Comma-separated GPU VRAM tiers in GB")
    p_i.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_frank_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return int(ns.func(ns))


# =============================================================================
# `frank-serve`: Unified Frank + ManifoldKV v4 + UniSpec vLLM Launcher
# =============================================================================


def build_serve_plan(
    model_dir: str,
    *,
    profile: str = "agent-parallel-longctx",
    kv_cache_dtype: Optional[str] = None,
    enable_manifold_kv: bool = True,
    enable_unispec: bool = True,
    extra_vllm_args: Sequence[str] = (),
) -> Tuple[Dict[str, str], List[str], Dict[str, Any]]:
    """Construct exact environment variables and `vllm serve` argv for the unified stack."""
    if profile not in SERVE_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose from {sorted(SERVE_PROFILES)}")
    prof = SERVE_PROFILES[profile]

    mdir = Path(model_dir)
    manifest: Dict[str, Any] = {}
    manifest_path = mdir / "frank_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    absorbed_rv = bool(manifest.get("absorbed_manifold_rv", {}).get("enabled", False))
    k_bias_count = len(manifest.get("k_proj_biases", {}))
    hot_vocab_count = len(manifest.get("unispec_hot_vocab_ids", []))

    env_vars: Dict[str, str] = {
        "FRANK_QUANTIZATION": "1",
        "FRANK_PROFILE": profile,
    }
    vllm_argv: List[str] = ["serve", str(model_dir), "--quantization", "frank"]
    if (
        (mdir / "model.frk1").is_file()
        and not any(mdir.glob("*.safetensors"))
        and "--load-format" not in extra_vllm_args
    ):
        vllm_argv.extend(["--load-format", "frank"])

    eff_kv_dtype = kv_cache_dtype or str(prof["kv_cache_dtype"])
    if enable_manifold_kv:
        env_vars["MANIFOLD_KV"] = eff_kv_dtype
        env_vars["MANIFOLD_KV_PROFILE"] = str(prof["manifold_profile"])
        if absorbed_rv:
            env_vars["MANIFOLD_KV_ABSORBED_RV"] = "1"
        if k_bias_count > 0:
            env_vars["MANIFOLD_KV_C_FAST_BIAS"] = "1"
        vllm_argv.extend(["--kv-cache-dtype", eff_kv_dtype])

    if enable_unispec:
        env_vars["UNISPEC_PROFILE"] = str(prof["unispec_profile"])
        if hot_vocab_count > 0:
            env_vars["UNISPEC_HOT_VOCAB_ALIGNED"] = "1"

    if prof.get("enable_prefix_caching") and "--enable-prefix-caching" not in extra_vllm_args and "--no-enable-prefix-caching" not in extra_vllm_args:
        vllm_argv.append("--enable-prefix-caching")

    vllm_argv.extend(extra_vllm_args)

    summary = {
        "model": str(model_dir),
        "profile": profile,
        "quantization": "frank",
        "kv_cache_dtype": eff_kv_dtype if enable_manifold_kv else None,
        "absorbed_manifold_rv": absorbed_rv,
        "k_proj_biases_count": k_bias_count,
        "unispec_profile": str(prof["unispec_profile"]) if enable_unispec else None,
        "unispec_hot_vocab_count": hot_vocab_count,
        "env": env_vars,
        "vllm_argv": vllm_argv,
    }
    return env_vars, vllm_argv, summary


def build_serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frank-serve",
        description="Launch vLLM with Frank weights + ManifoldKV v4 + UniSpec.",
    )
    parser.add_argument("--version", action="version", version=f"frank-serve {__version__}")
    parser.add_argument("model_dir", help="Frank serving directory (or HF model ID)")
    parser.add_argument(
        "--profile",
        choices=tuple(SERVE_PROFILES.keys()),
        default="agent-parallel-longctx",
        help="Unified stack serving profile (default: agent-parallel-longctx)",
    )
    parser.add_argument("--kv-cache-dtype", default=None, help="Override ManifoldKV kv_cache_dtype")
    parser.add_argument("--no-manifold-kv", action="store_true", help="Disable ManifoldKV KV cache wiring")
    parser.add_argument("--no-unispec", action="store_true", help="Disable UniSpec wiring")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved env + vllm command and exit 0")
    parser.add_argument("--json", action="store_true", help="With --dry-run, emit JSON launch plan")
    return parser


def _exec_vllm(env_vars: Mapping[str, str], vllm_argv: List[str]) -> int:
    os.environ.update(env_vars)
    register_vllm_quant()

    for mod_path in _VLLM_CLI_MODULES:
        try:
            import importlib

            cli = importlib.import_module(mod_path)
            entry = getattr(cli, "main", None)
            if callable(entry):
                try:
                    rc = entry(vllm_argv)
                except SystemExit as exc:
                    return int(exc.code or 0)
                return int(rc or 0)
        except Exception:
            continue

    exe = shutil.which("vllm")
    if exe:
        os.execv(exe, [exe, *vllm_argv])  # pragma: no cover

    print(INSTALL_HINT, file=sys.stderr)
    return 2


def serve_main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        raw_args.remove("--")

    parser = build_serve_parser()
    ns, passthrough = parser.parse_known_args(raw_args)

    env_vars, vllm_argv, summary = build_serve_plan(
        ns.model_dir,
        profile=ns.profile,
        kv_cache_dtype=ns.kv_cache_dtype,
        enable_manifold_kv=(not ns.no_manifold_kv),
        enable_unispec=(not ns.no_unispec),
        extra_vllm_args=passthrough,
    )

    if ns.dry_run:
        if ns.json:
            print(json.dumps(summary, indent=2))
        else:
            env_prefix = " ".join(f"{k}={_shell_quote(v)}" for k, v in env_vars.items())
            cmd_str = " ".join(_shell_quote(a) for a in vllm_argv)
            print(f"{env_prefix} vllm {cmd_str}")
        return 0

    if not have_vllm():
        print(INSTALL_HINT, file=sys.stderr)
        return 2

    return _exec_vllm(env_vars, vllm_argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
