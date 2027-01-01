"""Frank Unified CLI (`frank`) and Full-Stack Daily-Driver Launcher (`frank-serve`).

Commands:
  - `frank inspect <dir_or_repo> [--json] [--vram-gb 24,48,80]`
  - `frank quantize <hf_model> --out <dir> [--preset auto|near-lossless|compact|...] ...`
  - `frank ladder <model> [--serve-matrix] [--vram-tiers 48,32,24,16,12,8] [--no-shippable-only]`
  - `frank ladder-build <model> --out-root <dir> ...`
  - `frank eval <frank_dir> [--ref-model <hf_model>] [--suite quantsep|agentic|kindex] [--out-json <path>]`
  - `frank serve <dir> [--backend auto|vllm|xe-serve] [--profile ...] [--dry-run]`
  - `frank verify [<dir>] [--self-test] [--json]`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import torch

from . import __version__
from .codesign import ModelMemorySpec, allocate_unified_vram_budget
from .container import (
    FRK1IntegrityError,
    iter_frk1_tensors,
    make_fp8_row_frk1_record,
    make_raw_frk1_record,
    read_frk1_header,
    save_frk1,
)
from .hf_quantize import QUANTIZE_PRESETS, quantize_hf_model
from .laws import (
    DomainPrecisionSpec,
    FrankConfig,
    FrankMode,
    Law5SpineSpec,
    LayerQuantSpec,
    NonCompositionLawError,
    R141PrefillSpec,
    VerifyPathSpec,
    assert_finite_weight,
    classify_law5_spine_role,
    validate_frank_config,
)
from .vllm_quant import INSTALL_HINT, have_vllm, register as register_vllm_quant
from .vram_ladder import (
    DEFAULT_SERVE_BRACKETS_GB,
    DEFAULT_VRAM_TIERS_GB,
    GIB,
    VALID_LM_HEAD_MODES,
    build_hf_ladder_release,
    build_vram_ladder,
    format_serve_matrix,
    format_vram_ladder,
    load_model_profile,
    plan_vram_tier,
    profile_from_hf_config,
)

_VLLM_CLI_MODULES = ("vllm.entrypoints.cli.main",)
CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION = 1

SERVE_PROFILES: Dict[str, Dict[str, Any]] = {
    "agent-parallel-longctx": {
        "kv_cache_dtype": "manifold_4b_s4d2b",
        "manifold_profile": "agent-parallel-longctx",
        "unispec_profile": "agent-parallel",
        "enable_prefix_caching": True,
        "description": "Long-context parallel coding/tool agents (Frank + ManifoldKV + UniSpec)",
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _looks_like_hf_repo_id(target: str | Path) -> bool:
    s = str(target).strip()
    if not s or Path(s).exists():
        return False
    if s.startswith(("/", "./", "../", "~")):
        return False
    parts = [p for p in s.split("/") if p]
    return len(parts) == 2 and "\\" not in s


def _resolve_frank_dir(dir_or_repo: str | Path, subfolder: Optional[str] = None) -> Path:
    """Resolve a local Frank directory or download a remote HF repo snapshot on demand."""
    p = Path(dir_or_repo)
    if p.exists():
        return p / subfolder if subfolder else p
    if not _looks_like_hf_repo_id(dir_or_repo):
        return p
    try:
        from huggingface_hub import snapshot_download

        allow = [f"{subfolder}/*"] if subfolder else ["nl/*", "model.frk1", "frank_manifest.json", "export_receipt.json", "config.json", "params.json"]
        snap = snapshot_download(repo_id=str(dir_or_repo), allow_patterns=allow)
        snap_p = Path(snap)
        if subfolder and (snap_p / subfolder).is_dir():
            return snap_p / subfolder
        if not (snap_p / "model.frk1").is_file() and (snap_p / "nl" / "model.frk1").is_file():
            return snap_p / "nl"
        return snap_p
    except Exception:
        return p


def _detect_local_gpu_vram_gb(fallback_gb: float = 24.0) -> Tuple[float, str]:
    """Detect local CUDA or Intel XPU GPU VRAM in GiB without failing on CPU-only machines."""
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(float(props.total_memory) / float(GIB), 2), f"cuda:{props.name}"
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            props = torch.xpu.get_device_properties(0)
            return round(float(props.total_memory) / float(GIB), 2), f"xpu:{getattr(props, 'name', 'xpu')}"
    except Exception:
        pass
    return float(fallback_gb), "cpu-fallback"


def _classify_arch_family(model_type: str, is_moe: bool, num_gdn_layers: int) -> str:
    mt = str(model_type).lower()
    if "inkling2" in mt or "loop" in mt:
        return "looped"
    if num_gdn_layers > 0 or any(k in mt for k in ("nemochonk", "qwen4", "gdn", "hybrid", "jamba", "mamba")):
        return "hybrid"
    if is_moe:
        return "moe"
    return "dense"


def resolve_auto_quantize_preset(
    model_or_path: Any,
    *,
    target_vram_gb: Optional[float] = None,
    target_ctx: Optional[int] = None,
) -> Dict[str, Any]:
    """Inspect local GPU VRAM (or `--target-vram`) and model architecture to choose `near-lossless` or `compact`."""
    if target_vram_gb is not None:
        vram_gb = float(target_vram_gb)
        vram_source = "target-vram"
    else:
        vram_gb, vram_source = _detect_local_gpu_vram_gb(fallback_gb=24.0)

    if isinstance(model_or_path, (str, Path)):
        profile = load_model_profile(model_or_path)
    else:
        cfg_obj = getattr(model_or_path, "config", None)
        cfg_dict = cfg_obj.to_dict() if (cfg_obj is not None and hasattr(cfg_obj, "to_dict")) else {}
        profile = profile_from_hf_config(cfg_dict, name=model_or_path.__class__.__name__)

    arch_family = _classify_arch_family(profile.model_type, profile.is_moe, profile.num_gdn_layers)
    rec = plan_vram_tier(
        profile,
        vram_gb=vram_gb,
        target_ctx=target_ctx,
        shippable_only=False,
    )
    resolved_preset = rec.preset if rec.preset in QUANTIZE_PRESETS else "near-lossless"
    return {
        "preset": resolved_preset,
        "artifact": rec.artifact_name,
        "arch_family": arch_family,
        "model_type": profile.model_type,
        "vram_gb": vram_gb,
        "vram_source": vram_source,
        "in_vram_pure": (rec.cpu_offload_layers == 0 and rec.cold_moe_cpu_offload_frac == 0.0),
        "recipe": rec.to_dict(),
    }


def _detect_model_kindex_slug(
    model_type: str,
    model_name: str = "",
) -> Optional[str]:
    from .kindex import resolve_model_slug

    for cand in (model_name, model_type):
        s = str(cand).strip().lower()
        if not s:
            continue
        if "muse" in s or "glimmer" in s:
            return "glimmer-1.5-30b"
        if "qwen4" in s:
            return "qwen4-35b-a3b"
        if "inkling" in s:
            return "inkling-2-mini"
        if "nemochonk" in s or "mistral-5" in s or "mistral_5" in s:
            return "mistral-5-nano"
        try:
            return resolve_model_slug(s)
        except KeyError:
            continue
    return None


def inspect_frank_dir(
    model_dir: str | Path,
    *,
    vram_gb_options: Sequence[float] = (24.0, 48.0, 80.0),
    batches: Sequence[int] = (16, 32, 64),
    contexts: Sequence[int] = (131072, 900000),
    subfolder: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify FRK1 SHA-256, all 6 laws, R141, Law-5 spine specs, and compute unified VRAM budgets."""
    mdir = _resolve_frank_dir(model_dir, subfolder=subfolder)
    frk1_path = mdir / "model.frk1"
    manifest_path = mdir / "frank_manifest.json"
    if not frk1_path.exists():
        raise FileNotFoundError(f"model.frk1 not found in {mdir}")

    # 1. Full streaming SHA-256 + alignment + Law 1 & Law 4 verification on model.frk1
    header_obj, _payload_start, byte_report = read_frk1_header(frk1_path, verify_sha256=True)
    metadata = dict(header_obj.get("metadata", {}))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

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

    # 2. Reconstruct and re-verify ALL 6 non-composition laws + R141 + Law-5 raw spine specs
    layer_specs: List[LayerQuantSpec] = []
    spine_specs: List[Law5SpineSpec] = []
    for tm in header_obj["tensors"]:
        name = str(tm["name"])
        extra_meta = tm.get("extra_meta") or {}
        if extra_meta.get("storage") == "raw":
            spine_role = classify_law5_spine_role(name)
            if spine_role is not None:
                spine_specs.append(
                    Law5SpineSpec(
                        name=name,
                        precision=str(extra_meta.get("dtype", "float32")),
                        mode=None,
                        error_feedback=domain_spec.gdn_state_error_feedback,
                        role=spine_role,
                    )
                )
            continue

        mode = FrankMode(int(tm["mode"]))
        rot_seed = int(tm["rot_seed"])
        rot_kind = "none"
        rot_blk = 1
        if mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) and rot_seed != 0:
            rot_kind = "block_local_h32"
            rot_blk = 32
        is_mode_c = mode == FrankMode.MODE_C_SLAB
        layer_specs.append(
            LayerQuantSpec(
                name=name,
                mode=mode,
                fusion_group=int(tm["fusion_group"]),
                s_global=float(tm["s_global"]),
                rotation_kind=rot_kind,
                rotation_block_size=rot_blk,
                rot_seed=rot_seed,
                is_local_b1_tier=(is_mode_c and extra_meta.get("role") == "dense_mlp_mode_c"),
                is_cold_moe_expert=(is_mode_c and extra_meta.get("role") != "dense_mlp_mode_c"),
                max_batch_m=16,
                codec_family="mode_c" if is_mode_c else "native",
                target_mma="register_unpack" if is_mode_c else "auto",
            )
        )

    cfg = FrankConfig(
        layers=tuple(layer_specs),
        verify_path=verify_spec,
        domain_precision=domain_spec,
        fused_group_members=fused_members,
        r141_prefill=r141_spec,
        spine_specs=tuple(spine_specs),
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
        unispec_drafter_bytes=48 * 1024 * 1024,
    )

    vram_matrix: List[Dict[str, Any]] = []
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
        "law5_spine_verified_count": len(spine_specs),
        "preset": metadata.get("preset", "custom"),
        "mode": metadata.get("mode", "UNKNOWN"),
        "calib_mode": metadata.get("calib_mode", "unknown"),
        "attn_precision": metadata.get("attn_precision", "same"),
        "act_quant": metadata.get("act_quant", "bf16"),
        "engram_ple_tables_count": len(metadata.get("engram_ple_tables", [])),
        "model_type": metadata.get("model_type", "unknown"),
        "num_tensors": len(header_obj["tensors"]),
        "quantized_layers_count": len(layer_specs),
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


# =============================================================================
# Canonical `export_receipt.json` Schema & Verification (`frank verify`)
# =============================================================================


def build_export_receipt(
    *,
    model_id: str,
    base_model: str,
    tiers: Sequence[Mapping[str, Any]],
    root_dir: str | Path,
    file_paths: Sequence[str | Path],
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a canonical schema_version=1 `export_receipt.json` payload with exact SHA-256 digests."""
    root = Path(root_dir).resolve()
    file_entries: List[Dict[str, Any]] = []
    for fp in file_paths:
        p = Path(fp)
        abs_p = (root / p).resolve() if not p.is_absolute() else p.resolve()
        rel = abs_p.relative_to(root).as_posix()
        if not abs_p.is_file():
            raise FileNotFoundError(f"Cannot hash missing export artifact: {abs_p}")
        file_entries.append(
            {
                "path": rel,
                "sha256": _sha256_file(abs_p),
                "bytes": int(abs_p.stat().st_size),
            }
        )
    ts = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION,
        "model_id": str(model_id),
        "base_model": str(base_model),
        "tiers": [dict(t) for t in tiers],
        "files": file_entries,
        "created_utc": ts,
    }


def validate_export_receipt(
    receipt_path: str | Path,
    *,
    base_dir: Optional[str | Path] = None,
    path_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate canonical `export_receipt.json` schema v1 and verify SHA-256/byte sizes of files."""
    rpath = Path(receipt_path)
    if not rpath.is_file():
        raise FileNotFoundError(f"export_receipt.json not found: {rpath}")
    try:
        data = json.loads(rpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FRK1IntegrityError(f"Invalid JSON in {rpath}: {exc}") from exc

    if not isinstance(data, dict):
        raise FRK1IntegrityError("export_receipt.json must be a JSON object")
    if data.get("schema_version") != CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION:
        raise FRK1IntegrityError(
            f"Unsupported export_receipt schema_version={data.get('schema_version')!r}; expected 1"
        )
    for req_str in ("model_id", "base_model", "created_utc"):
        val = data.get(req_str)
        if not isinstance(val, str) or not val.strip():
            raise FRK1IntegrityError(f"export_receipt.json missing non-empty string field {req_str!r}")

    tiers = data.get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise FRK1IntegrityError("export_receipt.json 'tiers' must be a non-empty list")
    for idx, tier in enumerate(tiers):
        if not isinstance(tier, dict):
            raise FRK1IntegrityError(f"export_receipt.json tiers[{idx}] must be an object")
        if tier.get("tier") not in ("nl", "compact", "q2", "q2-xs"):
            raise FRK1IntegrityError(
                f"export_receipt.json tiers[{idx}].tier={tier.get('tier')!r}; expected one of ('nl', 'compact', 'q2', 'q2-xs')"
            )
        if not isinstance(tier.get("preset"), str) or not tier["preset"]:
            raise FRK1IntegrityError(f"export_receipt.json tiers[{idx}] missing 'preset'")
        if not isinstance(tier.get("laws_verified"), bool) or not tier["laws_verified"]:
            raise FRK1IntegrityError(f"export_receipt.json tiers[{idx}].laws_verified must be true")
        if not isinstance(tier.get("byte_accounting"), dict):
            raise FRK1IntegrityError(f"export_receipt.json tiers[{idx}].byte_accounting must be an object")
        if not isinstance(tier.get("kindex_estimate"), dict):
            raise FRK1IntegrityError(f"export_receipt.json tiers[{idx}].kindex_estimate must be an object")

    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise FRK1IntegrityError("export_receipt.json 'files' must be a non-empty list")

    root = Path(base_dir).resolve() if base_dir is not None else rpath.parent.resolve()
    verified_files = 0
    for idx, fe in enumerate(files):
        if not isinstance(fe, dict):
            raise FRK1IntegrityError(f"export_receipt.json files[{idx}] must be an object")
        rel_s = fe.get("path")
        sha_expected = fe.get("sha256")
        size_expected = fe.get("bytes")
        if not isinstance(rel_s, str) or not rel_s:
            raise FRK1IntegrityError(f"export_receipt.json files[{idx}].path must be a non-empty string")
        if path_prefix is not None and not rel_s.startswith(path_prefix):
            continue
        if not isinstance(sha_expected, str) or len(sha_expected) != 64:
            raise FRK1IntegrityError(f"export_receipt.json files[{idx}].sha256 must be a 64-hex string")
        if isinstance(size_expected, bool) or not isinstance(size_expected, int) or size_expected < 0:
            raise FRK1IntegrityError(f"export_receipt.json files[{idx}].bytes must be a non-negative integer")

        target = (root / rel_s).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise FRK1IntegrityError(f"export_receipt.json path escapes root: {rel_s!r}") from exc
        if not target.is_file():
            raise FRK1IntegrityError(f"export_receipt.json references missing file: {rel_s}")
        actual_bytes = int(target.stat().st_size)
        if actual_bytes != size_expected:
            raise FRK1IntegrityError(
                f"export_receipt.json byte count mismatch for {rel_s}: expected {size_expected}, got {actual_bytes}"
            )
        actual_sha = _sha256_file(target)
        if actual_sha.lower() != sha_expected.lower():
            raise FRK1IntegrityError(
                f"export_receipt.json SHA-256 mismatch for {rel_s}: expected {sha_expected}, got {actual_sha}"
            )
        verified_files += 1

    return {
        "receipt_path": str(rpath),
        "schema_version": CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION,
        "model_id": data["model_id"],
        "base_model": data["base_model"],
        "tiers_count": len(tiers),
        "verified_files_count": verified_files,
        "sha256_verified": True,
    }


def _collect_runtime_diagnostics(
    mdir: Path,
    header_obj: Mapping[str, Any],
    inspect_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """Produce clear unsupported-op and backend compatibility diagnostics."""
    metadata = dict(header_obj.get("metadata", {}))
    model_type = str(metadata.get("model_type", inspect_info.get("model_type", "unknown"))).lower()
    if model_type in ("unknown", "") and (mdir / "config.json").is_file():
        try:
            cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type", "unknown")).lower()
        except Exception:
            pass

    modes_present = sorted({FrankMode(int(t["mode"])).name for t in header_obj.get("tensors", [])})
    has_mode_c = "MODE_C_SLAB" in modes_present
    has_mxfp6 = "MODE_M_MXFP6_H32" in modes_present
    has_params_json = (mdir / "params.json").is_file()

    warnings: List[str] = []
    if has_mode_c:
        warnings.append(
            "MODE_C_SLAB tensors present: Law-2 restricts execution to M < 32 decode/local capacity tiers "
            "(stock vLLM Triton Mode-C or xe-serve 0-spill Mode-C; never native FP4/FP8 MMA)."
        )
    if has_mxfp6:
        warnings.append(
            "MODE_M_MXFP6_H32 tensors present: executed via portable Triton in vLLM and FRK1 codec in xe-serve (not Marlin PTX)."
        )
    if model_type in ("nemochonk", "nemochonk_text", "mistral_5_nano") or has_params_json:
        warnings.append(
            "Mistral 5 Nano (`nemochonk` / `params.json`): prefer `xe-serve` with `--expert-vram-slots <N> "
            "--moe-cpu-cold auto --moe-host-gb <GiB>` (never `--moe-cache-slots`) or `frank.hf_loader.load_frank_model`; "
            "stock vLLM requires native `nemochonk` architecture support."
        )
    if model_type in ("inkling2_loop", "inkling2_loop_text"):
        warnings.append(
            "Inkling-2-Mini (`inkling2_loop`, 3x looped core): use `xe-serve` (`inkling2_dspark`) or "
            "`frank.hf_loader.load_frank_model` unless stock vLLM includes `Inkling2LoopForConditionalGeneration`."
        )

    vllm_ok = have_vllm()
    return {
        "model_type": model_type,
        "modes_present": modes_present,
        "vllm_installed": vllm_ok,
        "xe_serve_installed": bool(shutil.which("xe-serve")),
        "transformers_loader_supported": True,
        "warnings": warnings,
    }


def _verify_one_layer_forward_parity(frk1_path: Path) -> Dict[str, Any]:
    """Dequantize and run 1-layer forward parity + Law-6 M=1 vs M=4 check on the smallest quantized linear tensor."""
    from .hf_loader import FrankLinear

    header_obj, _, _ = read_frk1_header(frk1_path, verify_sha256=False)
    candidates: List[Tuple[int, str]] = []
    for tm in header_obj["tensors"]:
        em = tm.get("extra_meta") or {}
        if em.get("storage") == "raw":
            continue
        if em.get("role") == "engram_ple_4bit_mmap":
            continue
        mode = FrankMode(int(tm["mode"]))
        if mode == FrankMode.ZIPF_MCKP_VOCAB:
            continue
        tname = str(tm["name"])
        if not tname.endswith(".weight"):
            continue
        lshape = [int(d) for d in tm["logical_shape"]]
        if len(lshape) != 2:
            continue
        n, k = lshape
        if k % 32 != 0 or n <= 0:
            continue
        candidates.append((n * k, tname))

    if not candidates:
        return {
            "checked": False,
            "reason": "no 2D 32-aligned quantized linear weight found",
        }

    candidates.sort(key=lambda x: x[0])
    chosen_name = candidates[0][1]
    chosen_obj = None
    for tname, obj in iter_frk1_tensors(frk1_path, verify_sha256=False, reconstruct_typed=True):
        if tname == chosen_name:
            chosen_obj = obj
            break
    if chosen_obj is None:
        raise FRK1IntegrityError(f"Failed to stream {chosen_name!r} from {frk1_path}")

    fl = FrankLinear(chosen_obj).to("cpu").eval()
    w_deq = fl.dequantize_weight(dtype=torch.float32)
    assert_finite_weight(w_deq, f"verify.{chosen_name}")
    torch.manual_seed(0)
    x4 = torch.randn(4, fl.in_features, dtype=torch.float32)
    with torch.no_grad():
        y_m1 = fl(x4[:1])
        y_m4 = fl(x4)
        y_ref = torch.nn.functional.linear(x4, w_deq)

    law6_diff = float((y_m1[0] - y_m4[0]).abs().max().item())
    denom = float(y_ref.norm().clamp(min=1e-6).item())
    fwd_rel_l2 = float((y_m4 - y_ref).norm().item()) / denom
    if not math.isfinite(law6_diff) or law6_diff > 1e-4:
        raise NonCompositionLawError(
            6,
            "BIT_CONSISTENT_VERIFY_M1_TO_M16",
            f"1-layer forward M=1 vs M=4 parity failed on {chosen_name!r}: diff={law6_diff}",
        )
    if not math.isfinite(fwd_rel_l2) or fwd_rel_l2 > 1e-2:
        raise FRK1IntegrityError(
            f"1-layer dequant/forward parity failed on {chosen_name!r}: rel_l2={fwd_rel_l2}"
        )
    return {
        "checked": True,
        "tensor_name": chosen_name,
        "mode": fl.mode.name,
        "shape": [fl.out_features, fl.in_features],
        "law6_m1_m4_max_abs_diff": round(law6_diff, 8),
        "dequant_forward_rel_l2": round(fwd_rel_l2, 8),
    }


def verify_frank_dir(
    model_dir: str | Path,
    *,
    subfolder: Optional[str] = None,
) -> Dict[str, Any]:
    """Full offline verification of a Frank FRK1 directory (`inspect` + `export_receipt.json` + 1-layer parity)."""
    mdir = _resolve_frank_dir(model_dir, subfolder=subfolder)
    inspect_info = inspect_frank_dir(mdir)
    header_obj, _, _ = read_frk1_header(mdir / "model.frk1", verify_sha256=False)

    receipt_info: Optional[Dict[str, Any]] = None
    if (mdir / "export_receipt.json").is_file():
        receipt_info = validate_export_receipt(mdir / "export_receipt.json", base_dir=mdir)
    elif (mdir.parent / "export_receipt.json").is_file():
        receipt_info = validate_export_receipt(
            mdir.parent / "export_receipt.json",
            base_dir=mdir.parent,
            path_prefix=f"{mdir.name}/",
        )

    layer_parity = _verify_one_layer_forward_parity(mdir / "model.frk1")
    diagnostics = _collect_runtime_diagnostics(mdir, header_obj, inspect_info)

    return {
        "mode": "directory",
        "ok": True,
        "model_dir": str(mdir),
        "sha256_verified": True,
        "all_6_laws_verified": True,
        "r141_verified": True,
        "export_receipt": receipt_info,
        "one_layer_parity": layer_parity,
        "diagnostics": diagnostics,
        "byte_accounting": inspect_info["byte_accounting"],
    }


def run_verify_self_test() -> Dict[str, Any]:
    """Fast (<5s) offline synthetic FRK1 round-trip & 6-Law firewall self-test (zero model downloads)."""
    from .compensator import fit_linear_svd_compensator
    from .hf_loader import FrankLinear, ZipfMCKPLMHead
    from .mode_c import dequantize_mode_c, quantize_mode_c
    from .mode_m import dequantize_mx, quantize_mxfp4
    from .mode_n import dequantize_nvfp4, quantize_nvfp4
    from .zipf_mckp import quantize_zipf_mckp_vocab

    t0 = time.perf_counter()
    torch.manual_seed(42)

    # 1. Round-trip Mode-N, Mode-M, Mode-C, SVD compensator, Zipf-MCKP, and raw Law-5 spine in FRK1
    w_n = torch.randn(64, 128, dtype=torch.float32) * 0.05
    w_m = torch.randn(64, 128, dtype=torch.float32) * 0.05
    w_c = torch.randn(64, 128, dtype=torch.float32) * 0.05
    w_vocab = torch.randn(64, 128, dtype=torch.float32) * 0.05
    x_cal = torch.randn(32, 128, dtype=torch.float32)

    q_n = quantize_nvfp4(w_n)
    q_m = quantize_mxfp4(w_m, rot_seed=1337)
    q_c = quantize_mode_c(w_c, n16=48)
    comp_n, _ = fit_linear_svd_compensator(w_n, dequantize_nvfp4(q_n, dtype=torch.float32), x_cal=x_cal, rank=8)
    comp_rec = comp_n.to_frk1_record("model.layers.1.mlp.down_proj.frank_comp")
    q_c_rec = make_raw_frk1_record("model.layers.0.mlp.gate.weight", torch.randn(4, 128, dtype=torch.float32), role="fp32_router")
    q_c_slab_rec = q_c
    zipf_v = quantize_zipf_mckp_vocab(w_vocab, tier0_size=16, tier1_size=32, tier0_dtype="fp8", tier1_mode="nvfp4")

    with tempfile.TemporaryDirectory(prefix="frank_verify_selftest_") as td:
        out_dir = Path(td)
        tensors_in: Dict[str, Any] = {
            "model.layers.1.mlp.down_proj.weight": q_n,
            "model.layers.1.mlp.down_proj.frank_comp": comp_rec,
            "model.layers.1.self_attn.q_proj.weight": q_m,
            "model.layers.2.mlp.up_proj.weight": q_c_slab_rec,
            "model.layers.0.mlp.gate.weight": q_c_rec,
            "model.layers.0.mlp.shared_expert_gate.weight": make_raw_frk1_record(
                "model.layers.0.mlp.shared_expert_gate.weight",
                torch.randn(1, 128, dtype=torch.bfloat16),
                role="raw",
            ),
            "model.layers.0.linear_attn.in_proj_qkvz.weight": make_fp8_row_frk1_record(
                "model.layers.0.linear_attn.in_proj_qkvz.weight",
                torch.randn(64, 128, dtype=torch.bfloat16),
                role="gdn_fp8_ef",
            ),
            "lm_head.weight": zipf_v,
        }
        # Tag dense_mlp_mode_c role cleanly via FRK1TensorRecord
        from .container import to_frk1_record

        mc_rec = to_frk1_record("model.layers.2.mlp.up_proj.weight", q_c_slab_rec)
        mc_rec.extra_meta["role"] = "dense_mlp_mode_c"
        tensors_in["model.layers.2.mlp.up_proj.weight"] = mc_rec

        meta = {
            "preset": "compact",
            "mode": "MODE_N_NVFP4",
            "calib_mode": "online",
            "model_type": "llama",
            "architecture": {"vocab_size": 64, "hidden_size": 128, "num_layers": 4, "num_kv_heads": 2, "head_dim": 32},
            "laws": {
                "domain_precision": {"gdn_state_dtype": "bf16", "gdn_state_error_feedback": True, "router_dtype": "fp32", "k_proj_bias_dtype": "fp32"},
                "verify_path": {"m1_act_quant": "bf16", "m_verify_act_quant": "bf16", "m_verify_max": 16, "is_native_qat_checkpoint": False},
                "r141_prefill": {"k_dim": 128, "rotated_a8_prefill": False, "act_quant_group_size": 128, "in_scales_dtype": "fp16"},
            },
        }
        save_frk1(out_dir / "model.frk1", tensors_in, metadata=meta)
        insp = inspect_frank_dir(out_dir)
        assert insp["sha256_verified"] and insp["all_6_laws_verified"]

        loaded = dict(iter_frk1_tensors(out_dir / "model.frk1", verify_sha256=True, reconstruct_typed=True))
        assert torch.allclose(
            dequantize_nvfp4(loaded["model.layers.1.mlp.down_proj.weight"], dtype=torch.float32),
            dequantize_nvfp4(q_n, dtype=torch.float32),
        )
        assert torch.allclose(
            dequantize_mx(loaded["model.layers.1.self_attn.q_proj.weight"], dtype=torch.float32),
            dequantize_mx(q_m, dtype=torch.float32),
        )
        assert torch.allclose(
            dequantize_mode_c(loaded["model.layers.2.mlp.up_proj.weight"], dtype=torch.float32),
            dequantize_mode_c(q_c, dtype=torch.float32),
        )
        fl = FrankLinear(loaded["model.layers.1.mlp.down_proj.weight"], compensator=loaded["model.layers.1.mlp.down_proj.frank_comp"])
        x4 = torch.randn(4, 128, dtype=torch.float32)
        assert float((fl(x4[:1])[0] - fl(x4)[0]).abs().max().item()) <= 1e-5
        lm = ZipfMCKPLMHead(loaded["lm_head.weight"])
        assert lm(x4).shape == (4, 64)

    # 2. 6-Law negative rejection checks
    law_checks: List[Tuple[int, str, FrankConfig]] = [
        (
            1,
            "Law1_H32_into_NVFP4",
            FrankConfig(layers=(LayerQuantSpec("mlp.down", FrankMode.MODE_N_NVFP4, rotation_kind="block_local_h32", rotation_block_size=32, rot_seed=1337),)),
        ),
        (
            2,
            "Law2_ModeC_into_fp4_mma",
            FrankConfig(layers=(LayerQuantSpec("mlp.up", FrankMode.MODE_C_SLAB, is_cold_moe_expert=True, target_mma="fp4_mma"),)),
        ),
        (
            3,
            "Law3_Uncoupled_SQ_into_E2M1",
            FrankConfig(layers=(LayerQuantSpec("mlp.gate", FrankMode.MODE_N_NVFP4, smoothquant_mode="uncoupled"),)),
        ),
        (
            4,
            "Law4_Split_s_global",
            FrankConfig(
                layers=(
                    LayerQuantSpec("q", FrankMode.MODE_N_NVFP4, fusion_group=1, s_global=1.0),
                    LayerQuantSpec("k", FrankMode.MODE_N_NVFP4, fusion_group=1, s_global=2.0),
                )
            ),
        ),
        (
            5,
            "Law5_Downgraded_FP32_Router",
            FrankConfig(spine_specs=(Law5SpineSpec("model.layers.0.mlp.gate.weight", precision="bf16", mode=None),)),
        ),
        (
            6,
            "Law6_PTQ_W4A4_Rejected",
            FrankConfig(verify_path=VerifyPathSpec(m1_act_quant="nvfp4", m_verify_act_quant="nvfp4", is_native_qat_checkpoint=False)),
        ),
    ]
    rejected_laws: List[str] = []
    for expected_law, label, bad_cfg in law_checks:
        try:
            validate_frank_config(bad_cfg)
        except NonCompositionLawError as exc:
            if exc.law_id != expected_law:
                raise RuntimeError(f"Expected Law {expected_law} for {label}, got Law {exc.law_id}") from exc
            rejected_laws.append(label)
        else:
            raise RuntimeError(f"6-Law firewall failed to reject {label}")

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "mode": "self-test",
        "ok": True,
        "elapsed_sec": elapsed,
        "codecs_verified": ["MODE_N_NVFP4", "MODE_M_MXFP4_H32", "MODE_C_SLAB", "ZIPF_MCKP_VOCAB", "SVD_COMPENSATOR", "FP8_ROW"],
        "laws_rejected_cleanly": rejected_laws,
    }


def eval_frank_dir(
    frank_dir: str | Path,
    *,
    ref_model: Optional[str | Path] = None,
    suite: str = "kindex",
    out_json: Optional[str | Path] = None,
    calib_samples: int = 4,
    calib_seq_len: int = 64,
    num_turns: int = 16,
    device: str = "auto",
) -> Dict[str, Any]:
    """Evaluate a Frank FRK1 directory on KIndex/KaiBrix estimation, agentic drift, or quantsep."""
    mdir = _resolve_frank_dir(frank_dir)
    insp = inspect_frank_dir(mdir)
    ba = insp["byte_accounting"]
    header_obj, _, _ = read_frk1_header(mdir / "model.frk1", verify_sha256=False)
    metadata = dict(header_obj.get("metadata", {}))
    model_name = str(metadata.get("base_model") or metadata.get("model_name") or mdir.name)
    model_type = str(insp.get("model_type", "unknown"))

    preset_str = str(insp.get("preset", "custom")).lower()
    tier_map = {
        "near-lossless": "nl",
        "compact": "compact",
        "q2": "q2",
        "ultra-compact": "q2",
        "q2-xs": "q2-xs",
    }
    report: Dict[str, Any] = {
        "frank_dir": str(mdir),
        "suite": suite,
        "model_type": model_type,
        "preset": preset_str,
        "ladder_tier": tier_map.get(preset_str, preset_str),
        "byte_accounting": ba,
        "sha256_verified": True,
        "all_6_laws_verified": True,
    }

    # 1. KIndex / KaiBrix estimation (always populated when slug matches or requested)
    slug = _detect_model_kindex_slug(model_type, model_name)
    if slug is not None:
        from .kindex import estimate_kaibrix_score

        no_emb_gb = float(ba["total_counted_bytes"]) / float(1000 ** 3)
        est = estimate_kaibrix_score(
            slug,
            effective_bpw=float(ba["effective_bpw"]),
            no_emb_gb=no_emb_gb,
        )
        report["kindex_estimate"] = est.to_dict()
    elif suite == "kindex":
        report["kindex_estimate"] = {
            "model_slug": None,
            "effective_bpw": ba["effective_bpw"],
            "note": "Model does not map to one of the 4 calibrated KIndex Pareto anchors; raw byte_accounting reported.",
        }

    # 2. Live reference comparison (when --ref-model is provided) or offline 1-layer + Law-6 check
    if ref_model is not None and suite in ("agentic", "quantsep"):
        from .bench_real_model import benchmark_real_model

        dev = (
            "cuda" if (device == "auto" and torch.cuda.is_available())
            else ("cpu" if device == "auto" else device)
        )
        bench_method_map = {
            "near-lossless": "frank_near_lossless",
            "lossless-max": "frank_lossless_max",
            "compact": "frank_compact",
            "q2": "frank_q2",
            "ultra-compact": "frank_q2",
            "q2-xs": "frank_q2_xs",
        }
        bench_method = bench_method_map.get(preset_str, "frank_nvfp4")
        bench_rep = benchmark_real_model(
            str(ref_model),
            methods=(bench_method,),
            calib_mode="online",
            num_turns=int(num_turns),
            tokens_per_turn=min(16, int(calib_seq_len)),
            decode_steps=8,
            device=dev,
            measure_cuda_graph=(dev == "cuda"),
        )
        report["reference_eval"] = bench_rep
        if slug is not None and len(bench_rep.get("results", [])) > 1:
            from .kindex import estimate_kaibrix_score

            cand = bench_rep["results"][1]
            kl_mnat = float(cand["mean_kl"]) * 1000.0
            report["kindex_estimate"] = estimate_kaibrix_score(
                slug,
                effective_bpw=float(ba["effective_bpw"]),
                kl_mnat=kl_mnat,
            ).to_dict()
    else:
        report["offline_layer_check"] = _verify_one_layer_forward_parity(mdir / "model.frk1")

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _cmd_quantize(ns: argparse.Namespace) -> int:
    mode_str: Optional[str] = None
    if ns.mode_m is not None:
        mode_str = ns.mode_m
    elif ns.mode_n is not None:
        mode_str = ns.mode_n

    resolved_preset = ns.preset
    resolved_target_vram = ns.target_vram
    if resolved_preset == "auto":
        auto_info = resolve_auto_quantize_preset(
            ns.hf_model,
            target_vram_gb=ns.target_vram,
            target_ctx=ns.target_ctx,
        )
        resolved_preset = str(auto_info["preset"])
        if resolved_target_vram is None:
            resolved_target_vram = float(auto_info["vram_gb"])
        print(
            f"[frank quantize --preset auto] arch={auto_info['arch_family']} ({auto_info['model_type']}) | "
            f"vram={auto_info['vram_gb']:.1f} GiB ({auto_info['vram_source']}) -> preset={resolved_preset}",
            flush=True,
        )

    dtype = torch.bfloat16 if ns.dtype == "bfloat16" else torch.float16
    quantize_hf_model(
        ns.hf_model,
        ns.out,
        preset=resolved_preset,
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
        target_vram_gb=resolved_target_vram,
        target_ctx=ns.target_ctx,
        offload_vision=(True if ns.offload_vision else None),
        streaming=(True if ns.streaming else None),
        max_ram_gib=ns.max_ram_gib,
        verbose=True,
    )
    return 0


def _cmd_ladder(ns: argparse.Namespace) -> int:
    tiers = (
        None
        if ns.vram_tiers is None
        else [float(x.strip()) for x in str(ns.vram_tiers).split(",") if x.strip()]
    )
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
        info = inspect_frank_dir(ns.dir, vram_gb_options=vram_gbs, subfolder=ns.subfolder)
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


def _cmd_eval(ns: argparse.Namespace) -> int:
    try:
        rep = eval_frank_dir(
            ns.frank_dir,
            ref_model=ns.ref_model,
            suite=ns.suite,
            out_json=ns.out_json,
            calib_samples=int(ns.calib_samples),
            calib_seq_len=int(ns.calib_seq_len),
            num_turns=int(ns.turns),
            device=ns.device,
        )
    except (FileNotFoundError, FRK1IntegrityError, NonCompositionLawError, ValueError) as exc:
        print(f"EVAL FAILED: {exc}", file=sys.stderr)
        return 1

    if ns.json:
        print(json.dumps(rep, indent=2))
        return 0

    ba = rep["byte_accounting"]
    print(f"Frank Eval ({rep['suite']}): {rep['frank_dir']}")
    print(
        f"  Integrity: SHA-256 OK | All 6 Laws OK | preset={rep['preset']} | "
        f"effective={ba['effective_bpw']:.3f} bpw ({ba['compression_ratio_vs_bf16']:.2f}x vs BF16)"
    )
    ke = rep.get("kindex_estimate")
    if ke and ke.get("score") is not None:
        print(
            f"  KIndex/KaiBrix Est ({ke['model_slug']}): {ke['score']:.2f} "
            f"[{ke['est_lo']:.2f}, {ke['est_hi']:.2f}] | nearest={ke['nearest_pareto_label']} ({ke['nearest_pareto_score']:.1f})"
        )
    olc = rep.get("offline_layer_check")
    if olc and olc.get("checked"):
        print(
            f"  1-Layer Parity ({olc['tensor_name']}): mode={olc['mode']} | "
            f"Law6_diff={olc['law6_m1_m4_max_abs_diff']:.2e} | rel_L2={olc['dequant_forward_rel_l2']:.2e}"
        )
    if ns.out_json:
        print(f"  Saved JSON report -> {ns.out_json}")
    return 0


def _cmd_verify(ns: argparse.Namespace) -> int:
    try:
        if ns.self_test or ns.dir is None:
            rep = run_verify_self_test()
        else:
            rep = verify_frank_dir(ns.dir, subfolder=ns.subfolder)
    except (FileNotFoundError, FRK1IntegrityError, NonCompositionLawError, RuntimeError, ValueError) as exc:
        if ns.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"VERIFY FAILED: {exc}", file=sys.stderr)
        return 1

    if ns.json:
        print(json.dumps(rep, indent=2))
        return 0

    if rep["mode"] == "self-test":
        print(f"Frank Verify Self-Test PASSED ({rep['elapsed_sec']:.2f}s)")
        print(f"  Codecs verified: {', '.join(rep['codecs_verified'])}")
        print(f"  6-Law firewall rejections verified: {', '.join(rep['laws_rejected_cleanly'])}")
    else:
        ba = rep["byte_accounting"]
        print(f"Frank Verify PASSED: {rep['model_dir']}")
        print(
            f"  FRK1 SHA-256 OK | All 6 Laws OK | R141 OK | {ba['effective_bpw']:.3f} bpw "
            f"({ba['total_counted_bytes']:,} B)"
        )
        if rep.get("export_receipt"):
            rc = rep["export_receipt"]
            print(
                f"  export_receipt.json OK (schema v{rc['schema_version']}, "
                f"{rc['verified_files_count']} files SHA-256 verified)"
            )
        lp = rep.get("one_layer_parity", {})
        if lp.get("checked"):
            print(
                f"  1-Layer Forward Parity OK ({lp['tensor_name']}, {lp['mode']}): "
                f"Law6 diff={lp['law6_m1_m4_max_abs_diff']:.2e}, rel_L2={lp['dequant_forward_rel_l2']:.2e}"
            )
        for w in rep["diagnostics"].get("warnings", []):
            print(f"  Diagnostic: {w}")
    return 0


# =============================================================================
# `frank serve` & `frank-serve`: Unified vLLM + xe-serve Launcher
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
        "backend": "vllm",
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


def build_xe_serve_plan(
    model_dir: str,
    *,
    kv_cache_dtype: Optional[str] = None,
    target_vram_gb: Optional[float] = None,
    extra_args: Sequence[str] = (),
) -> Tuple[List[str], Dict[str, Any]]:
    """Construct exact `xe-serve` argv, respecting Mistral 5 Nano `--expert-vram-slots` constraints."""
    mdir = Path(model_dir)
    vram_gb = float(target_vram_gb) if target_vram_gb is not None else _detect_local_gpu_vram_gb(fallback_gb=32.0)[0]
    xe_argv: List[str] = ["--model", str(model_dir)]
    is_nemochonk = (mdir / "params.json").is_file()
    model_type = "unknown"
    if (mdir / "config.json").is_file():
        try:
            cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type", "unknown")).lower()
            if model_type in ("nemochonk", "nemochonk_text", "mistral_5_nano"):
                is_nemochonk = True
        except Exception:
            pass

    if is_nemochonk:
        prof = load_model_profile(mdir) if ((mdir / "params.json").is_file() or (mdir / "config.json").is_file()) else None
        if prof is not None:
            rec = plan_vram_tier(prof, vram_gb=vram_gb, shippable_only=False)
            if "--ctx-len" not in extra_args and "--max-seq" not in extra_args:
                xe_argv.extend(["--max-seq", str(rec.achieved_ctx)])
            if rec.moe_cache_slots > 0 and "--expert-vram-slots" not in extra_args:
                routed_gib = (prof.interior_mlp_params * 0.5628) / float(GIB)
                host_gb = max(4, min(48, int(math.ceil(routed_gib * rec.cold_moe_cpu_offload_frac + 2.0))))
                xe_argv.extend(["--expert-vram-slots", str(rec.moe_cache_slots), "--moe-cpu-cold", "auto", "--moe-host-gb", str(host_gb)])
    elif (mdir / "config.json").is_file():
        try:
            prof = load_model_profile(mdir)
            rec = plan_vram_tier(prof, vram_gb=vram_gb, shippable_only=False)
            if "--ctx-len" not in extra_args and "--max-seq" not in extra_args:
                xe_argv.extend(["--max-seq", str(rec.achieved_ctx)])
            if prof.is_moe and rec.moe_cache_slots > 0 and "--moe-cache-slots" not in extra_args:
                xe_argv.extend(["--moe-cache-slots", str(rec.moe_cache_slots)])
        except Exception:
            pass

    if kv_cache_dtype and "--kv-quant" not in extra_args and "--kv-cache-dtype" not in extra_args:
        kv_map = {"manifold_4b4b": "manifold_4b", "manifold_4b3b": "manifold_3b"}
        xe_kv = kv_map.get(str(kv_cache_dtype), str(kv_cache_dtype))
        is_muse = "muse" in model_type or "glimmer" in model_type or "muse" in str(model_dir).lower()
        if not (is_muse and xe_kv.lower() == "fp8"):
            xe_argv.extend(["--kv-quant", xe_kv])
    xe_argv.extend(extra_args)

    summary = {
        "backend": "xe-serve",
        "model": str(model_dir),
        "model_type": "nemochonk" if is_nemochonk else model_type,
        "vram_gb": vram_gb,
        "xe_serve_argv": xe_argv,
    }
    return xe_argv, summary


def _resolve_serve_backend(model_dir: str, requested_backend: str) -> str:
    if requested_backend != "auto":
        return requested_backend
    mdir = Path(model_dir)
    xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
    if xpu_ok or (mdir / "params.json").is_file():
        return "xe-serve"
    if not have_vllm() and shutil.which("xe-serve"):
        return "xe-serve"
    return "vllm"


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


def _run_serve_impl(ns: argparse.Namespace, passthrough: Sequence[str]) -> int:
    backend = _resolve_serve_backend(ns.model_dir, getattr(ns, "backend", "auto"))

    if backend == "xe-serve":
        xe_argv, summary = build_xe_serve_plan(
            ns.model_dir,
            kv_cache_dtype=ns.kv_cache_dtype,
            target_vram_gb=getattr(ns, "target_vram", None),
            extra_args=passthrough,
        )
        if ns.dry_run:
            if ns.json:
                print(json.dumps(summary, indent=2))
            else:
                cmd_str = " ".join(_shell_quote(a) for a in xe_argv)
                print(f"xe-serve {cmd_str}")
            return 0
        exe = shutil.which("xe-serve")
        if not exe:
            print("xe-serve binary not found in PATH; install or build xe-serve from https://github.com/riceharvest/xe-serve", file=sys.stderr)
            return 2
        os.execv(exe, [exe, *xe_argv])  # pragma: no cover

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


def _add_serve_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("model_dir", help="Frank serving directory (or HF model ID)")
    p.add_argument(
        "--backend",
        choices=("auto", "vllm", "xe-serve"),
        default="auto",
        help="Target serving runtime (default: auto-detect CUDA vLLM vs Intel XPU / Mistral params.json xe-serve)",
    )
    p.add_argument(
        "--profile",
        choices=tuple(SERVE_PROFILES.keys()),
        default="agent-parallel-longctx",
        help="Unified stack serving profile (default: agent-parallel-longctx)",
    )
    p.add_argument("--kv-cache-dtype", default=None, help="Override KV cache dtype")
    p.add_argument("--target-vram", type=float, default=None, help="Target VRAM in GiB for xe-serve slot sizing")
    p.add_argument("--no-manifold-kv", action="store_true", help="Disable ManifoldKV KV cache wiring")
    p.add_argument("--no-unispec", action="store_true", help="Disable UniSpec wiring")
    p.add_argument("--dry-run", action="store_true", help="Print resolved env + launch command and exit 0")
    p.add_argument("--json", action="store_true", help="With --dry-run, emit JSON launch plan")


def build_frank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frank",
        description="Frank (FRK1) production weight quantizer, evaluator, verifier, and server launcher.",
    )
    parser.add_argument("--version", action="version", version=f"frank {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("quantize", help="Quantize a HuggingFace CausalLM to a FRK1 serving directory")
    p_q.add_argument("hf_model", help="Local path or HuggingFace repo ID")
    p_q.add_argument("--out", required=True, help="Output Frank serving directory")
    p_q.add_argument(
        "--preset",
        choices=("auto",) + tuple(QUANTIZE_PRESETS.keys()),
        default=None,
        help="Quality/compression preset: auto (inspects GPU VRAM & arch), lossless-max, near-lossless, compact, q2, ultra-compact, q2-xs, balanced, max-compress",
    )
    p_q.add_argument("--mode-n", choices=("nvfp4", "int4"), default=None, help="Mode-N codec: nvfp4 or uint4b8 int4")
    p_q.add_argument("--mode-m", choices=("mxfp4", "mxfp6", "fp8"), default=None, help="Mode-M/FP8 codec: mxfp4, mxfp6, or fp8")
    p_q.add_argument("--calib-mode", choices=("online", "full"), default=None, help="Path A zero-calib ('online') or Path B ('full')")
    p_q.add_argument("--attn-precision", choices=("elevated", "mxfp6", "fp8", "bf16", "same"), default=None, help="Attention precision policy")
    p_q.add_argument("--act-quant", choices=("bf16", "fp16", "fp8", "int8", "nvfp4", "mxfp4"), default="bf16", help="Activation precision")
    p_q.add_argument("--native-qat", action="store_true", help="Confirm native FP4-QAT checkpoint")
    p_q.add_argument("--force-requant", action="store_true", help="Override native FP4-QAT skip guard")
    p_q.add_argument("--absorb-manifold-kv", action="store_true", help="Absorb RoPE-free ManifoldKV R_v into W_V/W_O")
    p_q.add_argument("--rv-seed", type=int, default=42, help="Deterministic Haar R_v seed")
    p_q.add_argument("--unispec-hot-vocab", default=None, help="Path to UniSpec HotVocabHead token ID list")
    p_q.add_argument("--allow-cold-mode-c", action="store_true", help="Allow Mode-C 0x3600 slabs for cold MoE experts (M<32)")
    p_q.add_argument("--max-batch-m", type=int, default=16, help="Max decode batch M for Law 2 validation")
    p_q.add_argument("--rot-seed", type=int, default=1337, help="Block-local H_32 seed for Mode-M")
    p_q.add_argument("--calib-data", default=None, help="Path to calibration traces (.jsonl or .txt)")
    p_q.add_argument("--calib-cache", default=None, help="Reusable cache directory for sensitivity scores & calibration stats")
    p_q.add_argument("--calib-samples", type=int, default=8, help="Max calibration samples for --calib-mode full")
    p_q.add_argument("--calib-seq-len", type=int, default=128, help="Calibration sequence length")
    p_q.add_argument("--polish-steps", type=int, default=40, help="+0 B Forward-KL polish steps")
    p_q.add_argument("--device", default="auto", help="Device for calibration (auto|cpu|cuda|xpu)")
    p_q.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p_q.add_argument("--no-zipf-mckp", action="store_true", help="Disable Zipf-MCKP lm_head tiering")
    p_q.add_argument("--compensator-rank", type=int, default=None, help="BF16 SVD linear compensator rank (0 disables)")
    p_q.add_argument("--target-vram", type=float, default=None, help="Target GPU VRAM tier in GB (e.g. 24, 32, 48)")
    p_q.add_argument("--target-ctx", type=int, default=None, help="Target context length to keep resident in VRAM")
    p_q.add_argument("--offload-vision", action="store_true", help="Exclude/offload vision encoder tensors")
    p_q.add_argument("--streaming", action="store_true", help="Force O(1 layer) safetensors shard streaming")
    p_q.add_argument("--max-ram-gib", type=float, default=None, help="RAM/VRAM threshold (GiB) above which streaming auto-activates")
    p_q.set_defaults(func=_cmd_quantize)

    p_l = sub.add_parser(
        "ladder",
        help="Compute downward-only VRAM-tier quantization ladder & 5-bracket serve matrix (48/32/24/16/12/8 GB)",
    )
    p_l.add_argument("model", help="HF repo ID, local model/config.json/params.json path, or built-in key")
    p_l.add_argument(
        "--vram-tiers",
        default=None,
        help="Comma-separated GPU VRAM tiers in GB (default: auto per-model brackets, e.g. 64,48,32,24,16,12 for Mistral 5 Nano)",
    )
    p_l.add_argument("--ctx", default="auto", help="Target context length (integer or 'auto')")
    p_l.add_argument("--min-ctx-ratio", type=float, default=0.75, help="Minimum fraction of target_ctx preferred")
    p_l.add_argument("--batch", type=int, default=1, help="Concurrent batch size")
    p_l.add_argument("--no-manifold-kv", action="store_true", help="Restrict KV cache to BF16/FP8 only")
    p_l.add_argument("--offload-vision", choices=("auto", "always", "never"), default="auto")
    p_l.add_argument("--offload-ple", choices=("auto", "always", "never"), default="auto")
    p_l.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="Usable GPU VRAM fraction (default: 0.90)")
    p_l.add_argument("--lm-head-mode", choices=VALID_LM_HEAD_MODES, default="zipf_native", help="lm_head VRAM accounting mode")
    p_l.add_argument(
        "--shippable-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict to `nl` only (default: False, stepping pure-VRAM downward nl -> compact -> q2 -> q2-xs)",
    )
    p_l.add_argument("--serve-matrix", action="store_true", help="Render the full serve matrix with ready-to-run one-liners")
    p_l.add_argument("--json", action="store_true", help="Emit full JSON recipes + VRAM ledgers")
    p_l.set_defaults(func=_cmd_ladder)

    p_lb = sub.add_parser(
        "ladder-build",
        help="Quantize distinct downward weight artifacts (nl/ + optional compact/), write HF README.md cards, and optionally upload",
    )
    p_lb.add_argument("model", help="Local path or HuggingFace repo ID")
    p_lb.add_argument("--out-root", required=True, help="Output root directory for deduplicated artifact folders")
    p_lb.add_argument("--vram-tiers", default=",".join(str(int(x)) for x in DEFAULT_SERVE_BRACKETS_GB))
    p_lb.add_argument("--ctx", default="auto")
    p_lb.add_argument("--calib-mode", choices=("online", "full"), default="online")
    p_lb.add_argument("--calib-data", default=None)
    p_lb.add_argument("--calib-cache", default=None)
    p_lb.add_argument("--push-hf-prefix", default=None)
    p_lb.add_argument("--push-hf-repo", default=None)
    p_lb.add_argument("--cleanup-after-upload", action="store_true")
    p_lb.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_lb.add_argument("--lm-head-mode", choices=VALID_LM_HEAD_MODES, default="zipf_native")
    p_lb.add_argument("--shippable-only", action=argparse.BooleanOptionalAction, default=False)
    p_lb.add_argument("--device", default="auto")
    p_lb.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p_lb.set_defaults(func=_cmd_ladder_build)

    p_i = sub.add_parser("inspect", help="Verify FRK1 SHA-256, all 6 laws, R141, and unified VRAM budgets")
    p_i.add_argument("dir", help="Frank serving directory or HuggingFace repo ID")
    p_i.add_argument("--subfolder", default=None, help="Optional subfolder inside HF repo (e.g. nl or compact)")
    p_i.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_i.add_argument("--vram-gb", default="24,48,80", help="Comma-separated GPU VRAM tiers in GB")
    p_i.set_defaults(func=_cmd_inspect)

    p_e = sub.add_parser("eval", help="Evaluate FRK1 quality, KIndex/KaiBrix score, and agentic drift")
    p_e.add_argument("frank_dir", help="Frank serving directory or HF repo ID")
    p_e.add_argument("--ref-model", default=None, help="Optional BF16/FP16 HuggingFace reference model for live KL/PPL eval")
    p_e.add_argument("--suite", choices=("quantsep", "agentic", "kindex"), default="kindex")
    p_e.add_argument("--out-json", default=None, help="Optional path to save JSON evaluation report")
    p_e.add_argument("--calib-samples", type=int, default=4)
    p_e.add_argument("--calib-seq-len", type=int, default=64)
    p_e.add_argument("--turns", type=int, default=16)
    p_e.add_argument("--device", default="auto")
    p_e.add_argument("--json", action="store_true", help="Print structured JSON output")
    p_e.set_defaults(func=_cmd_eval)

    p_s = sub.add_parser("serve", help="Serve a Frank FRK1 model with vLLM or xe-serve")
    _add_serve_args(p_s)

    p_v = sub.add_parser("verify", help="Verify FRK1 directory, export_receipt.json SHA-256, 6 laws, and 1-layer parity (or --self-test)")
    p_v.add_argument("dir", nargs="?", default=None, help="Frank serving directory (omit or use --self-test for offline round-trip check)")
    p_v.add_argument("--subfolder", default=None, help="Optional subfolder inside HF repo")
    p_v.add_argument("--self-test", action="store_true", help="Run fast offline synthetic FRK1 round-trip & 6-Law firewall self-test")
    p_v.add_argument("--json", action="store_true", help="Emit structured JSON verification output")
    p_v.set_defaults(func=_cmd_verify)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_frank_parser()
    if raw_args and raw_args[0] == "serve":
        if "--" in raw_args:
            raw_args.remove("--")
        ns, passthrough = parser.parse_known_args(raw_args)
        return _run_serve_impl(ns, passthrough)
    ns = parser.parse_args(raw_args)
    return int(ns.func(ns))


def build_serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frank-serve",
        description="Launch vLLM or xe-serve with Frank weights + ManifoldKV + UniSpec.",
    )
    parser.add_argument("--version", action="version", version=f"frank-serve {__version__}")
    _add_serve_args(parser)
    return parser


def serve_main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_args:
        raw_args.remove("--")

    parser = build_serve_parser()
    ns, passthrough = parser.parse_known_args(raw_args)
    return _run_serve_impl(ns, passthrough)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
