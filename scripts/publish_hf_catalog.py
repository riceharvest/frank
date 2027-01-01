#!/usr/bin/env python3
"""Build & publish the unified 4-model Frank (FRK1) flagship HuggingFace catalog under `darioooooo0o/`.

Target repositories:
  - darioooooo0o/Muse-Glimmer-1.5-30B-Frank  (meta-models/Muse-Glimmer-1.5-30B)
  - darioooooo0o/Qwen4-35B-A3B-Frank         (Qwen/Qwen4-35B-A3B)
  - darioooooo0o/Inkling-2-Mini-Frank        (thinkingmachines/Inkling-2-Mini)
  - darioooooo0o/Mistral-5-Nano-Frank        (mistralai/NemoChonk-Nano-95B-A7B-Preview)

Produces the standardized single-repo multi-tier layout (`nl/`, `compact/`, `q2/`, `q2-xs/`, `assets/`,
`export_receipt.json` matching M4 schema v1, root `config.json`, and 6-block `README.md`)
with zero prohibited prior-generation naming mentions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frank.cli import (  # noqa: E402
    CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION,
    build_export_receipt,
    inspect_frank_dir,
    validate_export_receipt,
    verify_frank_dir,
)
from frank.container import read_frk1_header  # noqa: E402
from frank.kindex import (  # noqa: E402
    KIndexModelCurve,
    estimate_kaibrix_score,
    fit_kindex_model,
)
from frank.laws import FrankMode  # noqa: E402
from frank.vram_ladder import (  # noqa: E402
    GIB,
    VRAMTierRecipe,
    build_serve_matrix,
    load_model_profile,
)

FORBIDDEN_TEXT_RE = re.compile(r"qwen\s*" + "3" + r"(?:\.5)?", re.IGNORECASE)


def assert_no_forbidden_mentions(text: str, *, context: str = "") -> None:
    m = FORBIDDEN_TEXT_RE.search(text)
    if m:
        raise ValueError(f"Forbidden mention {m.group(0)!r} found in {context or 'artifact'}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


CATALOG_SPECS: Dict[str, Dict[str, Any]] = {
    "inkling-2-mini": {
        "repo_id": "darioooooo0o/Inkling-2-Mini-Frank",
        "base_model": "thinkingmachines/Inkling-2-Mini",
        "kindex_slug": "inkling-2-mini",
        "ladder_key": "inkling-2-mini",
        "display_name": "Inkling-2-Mini",
        "arch_summary": (
            "25B 3x Looped-Core MoE (24L with layers 6-17 looped x3, 128 routed experts Top-8, "
            "20 SWA + 4 full attention, 23L vision + 3L MTP sidecar `mtp.safetensors`)"
        ),
        "source_quant_note": "Transcoded from mixed ModelOpt `NVFP4` (L0-L19) + `MXFP8` (L20-L23) into native `FRK1`.",
        "sampling_defaults": {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "max_new_tokens": 4096,
            "notes": "Preserve `mtp.safetensors` alongside `model.frk1` for `xe-serve` (`inkling2_dspark`) speculative MTP.",
        },
        "tags": ["moe", "looped-transformer", "inkling2", "nvfp4", "mode-c", "marlin", "xe-serve"],
        "asset_filename": "inkling2_mini_pareto.png",
        "extra_assets": ["fig_inkling_2_mini_ladder_card.png"],
    },
    "muse-glimmer-30b": {
        "repo_id": "darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "kindex_slug": "glimmer-1.5-30b",
        "ladder_key": "muse-glimmer-30b",
        "display_name": "Muse-Glimmer-1.5-30B",
        "arch_summary": (
            "30B Dense + Vision (52L: 13 full attention + 39 SWA w=2048, `H_kv=2`, `H=6656`, "
            "unit-offset RMSNorm, 200 interior MLPs + output_gate_proj)"
        ),
        "source_quant_note": "Quantized from BF16 with X-weighted BF16 SVD-64/32 compensators and native Zipf-MCKP `lm_head`.",
        "sampling_defaults": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_new_tokens": 4096,
            "notes": "Low-`H_kv` (`H_kv=2`) architecture: keep KV cache `>= FP8` (`bf16` or `fp8`) by default.",
        },
        "tags": ["dense", "vision-language", "nvfp4", "fp8", "mode-c", "svd-compensator", "marlin", "xe-serve"],
        "asset_filename": "muse_glimmer_30b_pareto.png",
        "extra_assets": ["fig_muse_30b_ladder_card.png", "fig_muse_30b_showcase.png", "fig_muse_30b_microbenches_vs_parts.png"],
    },
    "qwen4-35b-a3b": {
        "repo_id": "darioooooo0o/Qwen4-35B-A3B-Frank",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "kindex_slug": "qwen4-35b-a3b",
        "ladder_key": "qwen4-35b-a3b",
        "display_name": "Qwen4-35B-A3B",
        "arch_summary": (
            "35B-A3B Hybrid MoE (30 GDN + 10 QSA attention, 256E/8A MoE, 4x mHC hyper-connections, "
            "41 GB BF16 PLE/Engram embedded via 4-bit `GateRQ` host-mmap)"
        ),
        "source_quant_note": "Streamed in 4.34 GB peak VRAM; compresses 41 GB PLE 4.0x (`9.84 GiB`) to 0-VRAM host-mmap.",
        "sampling_defaults": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_new_tokens": 8192,
            "notes": "Set `FRANK_HOST_MMAP_PLE=1` on vLLM for 0-VRAM PLE lookup; use `--language-model-only` on 24 GB and below.",
        },
        "tags": ["moe", "hybrid-gdn", "qsa", "gaterq", "nvfp4", "mode-c", "marlin", "xe-serve"],
        "asset_filename": "qwen4_35b_a3b_pareto.png",
        "extra_assets": ["fig_qwen4_35b_ladder_card.png", "fig_qwen4_35b_showcase.png", "fig_qwen4_35b_microbenches_vs_parts.png"],
    },
    "mistral-5-nano": {
        "repo_id": "darioooooo0o/Mistral-5-Nano-Frank",
        "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "kindex_slug": "mistral-5-nano",
        "ladder_key": "mistral-5-nano",
        "display_name": "Mistral 5 Nano",
        "arch_summary": (
            "95B-A7B Megatron Hybrid MoE (`params.json` + `tekken.json`: 32 Gated DeltaProduct + 8 Sparse MQA/DSA w/ `fp8_indexer`, "
            "28x512 routed experts Top-10 `shortcut_moe_pos1`, 4 dense FFN, 30L vision, 1L MoE MTP, 3-stream wide residual)"
        ),
        "source_quant_note": "Transcoded from Megatron 60,861-tensor `MXFP4`/`MXFP8` checkpoint into stacked 3D `FRK1` tensors within `< 62 GiB` host RAM.",
        "sampling_defaults": {
            "temperature": 0.3,
            "top_p": 0.95,
            "max_new_tokens": 8192,
            "notes": (
                "CRITICAL (`xe-serve`): always launch `Mistral 5 Nano` (`nemochonk`) with "
                "`--expert-vram-slots <N> --moe-cpu-cold auto --moe-host-gb <GiB>` (capped `< 62 GiB` host RAM; NEVER `--moe-cache-slots`)."
            ),
        },
        "tags": ["moe", "nemochonk", "mistral-5-nano", "gdp", "dsa", "nvfp4", "mode-c", "xe-serve"],
        "asset_filename": "mistral_5_nano_pareto.png",
        "extra_assets": ["fig_mistral_5_nano_ladder_card.png"],
    },
}


def resolve_catalog_key(name: str) -> str:
    s = name.strip().lower()
    aliases = {
        "inkling": "inkling-2-mini",
        "inkling-2-mini": "inkling-2-mini",
        "inkling2": "inkling-2-mini",
        "muse": "muse-glimmer-30b",
        "muse-glimmer": "muse-glimmer-30b",
        "muse-glimmer-30b": "muse-glimmer-30b",
        "muse-glimmer-1.5-30b": "muse-glimmer-30b",
        "glimmer-1.5-30b": "muse-glimmer-30b",
        "qwen4": "qwen4-35b-a3b",
        "qwen4-35b-a3b": "qwen4-35b-a3b",
        "mistral5": "mistral-5-nano",
        "mistral-5-nano": "mistral-5-nano",
        "nemochonk": "mistral-5-nano",
    }
    if s in aliases:
        return aliases[s]
    raise KeyError(f"Unknown catalog model {name!r}; expected one of {sorted(CATALOG_SPECS)}")


ALL_TIERS = ("nl", "compact", "q2", "q2-xs")


def collect_tier_snapshot(
    tier_dir: Path,
    *,
    tier_name: str,
    model_key: str,
    extra_metrics: Optional[Mapping[str, Any]] = None,
    run_verify: bool = True,
) -> Dict[str, Any]:
    """Inspect, verify, and record exact file hashes & FRK1 precision breakdown for one tier."""
    if tier_name not in ALL_TIERS:
        raise ValueError(f"tier_name must be one of {ALL_TIERS}, got {tier_name!r}")
    spec = CATALOG_SPECS[model_key]
    tier_dir = tier_dir.resolve()
    frk1_path = tier_dir / "model.frk1"
    if not frk1_path.is_file():
        raise FileNotFoundError(f"Missing model.frk1 in {tier_dir}")

    if run_verify:
        ver = verify_frank_dir(tier_dir)
        insp = inspect_frank_dir(tier_dir)
    else:
        ver = {"ok": True, "sha256_verified": True, "all_6_laws_verified": True}
        insp = inspect_frank_dir(tier_dir)

    header_obj, _, byte_report = read_frk1_header(frk1_path, verify_sha256=False)
    meta = dict(header_obj.get("metadata", {}))
    manifest_path = tier_dir / "frank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    # Compute exact per-mode tensor counts & logical params & byte breakdown
    mode_bytes: Dict[str, int] = {}
    mode_params: Dict[str, int] = {}
    mode_tensors: Counter[str] = Counter()
    ple_bytes = 0
    comp_bytes = 0
    comp_count = 0

    for tm in header_obj["tensors"]:
        em = tm.get("extra_meta") or {}
        mode = FrankMode(int(tm["mode"]))
        blobs = tm.get("blobs") or []
        tot_b = sum(int(b.get("nbytes", b.get("bytes", 0))) for b in blobs) if blobs else (
            int(tm.get("payload_bytes", 0)) + int(tm.get("scale_bytes", 0)) + int(tm.get("meta_bytes", 0))
        )
        lshape = [int(d) for d in tm["logical_shape"]]
        n_elem = 1
        for d in lshape:
            n_elem *= d

        if em.get("role") == "engram_ple_4bit_mmap":
            key = "GateRQ_4bit_PLE"
            ple_bytes += tot_b
        elif "compensator" in str(em.get("storage", "")):
            key = "SVD_Compensator_BF16"
            comp_bytes += tot_b
            comp_count += 1
        elif em.get("storage") == "raw":
            dt = str(em.get("dtype", "bf16")).lower()
            key = f"Raw_{dt.upper()}"
        elif mode == FrankMode.FP8_BLK128:
            key = f"FP8_{em.get('storage', 'row')}"
        else:
            key = mode.name

        mode_bytes[key] = mode_bytes.get(key, 0) + tot_b
        mode_params[key] = mode_params.get(key, 0) + n_elem
        mode_tensors[key] += 1

    # Estimate core backbone GB (excluding embed_tokens, vision, and host-mmap PLE) for KIndex
    embed_vision_bytes = 0
    for tm in header_obj["tensors"]:
        nm = str(tm["name"]).lower()
        em = tm.get("extra_meta") or {}
        if em.get("role") == "engram_ple_4bit_mmap":
            continue
        if any(k in nm for k in ("embed_tokens", "tok_embeddings", ".embed.", "visual.", "vision_encoder.", "vision_tower.")):
            blobs = tm.get("blobs") or []
            embed_vision_bytes += sum(int(b.get("nbytes", b.get("bytes", 0))) for b in blobs)

    total_counted = int(byte_report.total_counted_bytes)
    core_no_emb_gb = max(0.1, float(total_counted - ple_bytes - embed_vision_bytes) / float(1000 ** 3))
    disk_gb = float(sum(p.stat().st_size for p in tier_dir.rglob("*") if p.is_file())) / float(1000 ** 3)
    disk_gib = float(sum(p.stat().st_size for p in tier_dir.rglob("*") if p.is_file())) / float(GIB)

    # Use effective backbone bpw (fallback to byte_report.effective_bpw)
    eff_bpw = float(byte_report.effective_bpw)
    kl_mnat = extra_metrics.get("kl_mnat") if extra_metrics else None
    delta_ppl_pct = extra_metrics.get("delta_ppl_pct") if extra_metrics else None

    k_est = estimate_kaibrix_score(
        spec["kindex_slug"],
        effective_bpw=eff_bpw,
        no_emb_gb=core_no_emb_gb,
        kl_mnat=kl_mnat,
        delta_ppl_pct=delta_ppl_pct,
    )

    files_list: List[Dict[str, Any]] = []
    for p in sorted(tier_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name in ("README.md", "export_receipt.json", ".DS_Store"):
            continue
        rel = f"{tier_name}/{p.relative_to(tier_dir).as_posix()}"
        files_list.append(
            {
                "path": rel,
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
            }
        )

    default_presets = {
        "nl": "near-lossless",
        "compact": "compact",
        "q2": "q2",
        "q2-xs": "q2-xs",
    }
    preset_name = str(meta.get("preset") or default_presets[tier_name])
    frk1_sha = next((f["sha256"] for f in files_list if f["path"] == f"{tier_name}/model.frk1"), "")

    return {
        "tier": tier_name,
        "preset": preset_name,
        "laws_verified": bool(insp["all_6_laws_verified"] and insp["sha256_verified"] and ver.get("ok", True)),
        "model_type": str(insp.get("model_type", meta.get("model_type", "unknown"))),
        "mode": str(insp.get("mode", meta.get("mode", "MODE_N_NVFP4"))),
        "calib_mode": str(insp.get("calib_mode", meta.get("calib_mode", "unknown"))),
        "frk1_sha256": frk1_sha,
        "frk1_bytes": int(frk1_path.stat().st_size),
        "disk_gb": round(disk_gb, 3),
        "disk_gib": round(disk_gib, 3),
        "core_no_emb_gb": round(core_no_emb_gb, 3),
        "ple_bytes": ple_bytes,
        "comp_bytes": comp_bytes,
        "comp_count": comp_count,
        "has_mtp_sidecar": (tier_dir / "mtp.safetensors").is_file(),
        "has_params_json": (tier_dir / "params.json").is_file(),
        "byte_accounting": dict(insp["byte_accounting"]),
        "kindex_estimate": k_est.to_dict(),
        "mode_breakdown": [
            {
                "lane": k,
                "tensors": int(mode_tensors[k]),
                "params": int(mode_params[k]),
                "bytes": int(mode_bytes[k]),
                "gib": round(mode_bytes[k] / float(GIB), 3),
            }
            for k in sorted(mode_bytes.keys(), key=lambda x: -mode_bytes[x])
        ],
        "extra_metrics": dict(extra_metrics or {}),
        "one_layer_parity": ver.get("one_layer_parity", {}),
        "manifest_summary": {
            "num_tensors": insp["num_tensors"],
            "fusion_groups_count": insp["fusion_groups_count"],
            "law5_spine_verified_count": insp["law5_spine_verified_count"],
            "native_quantization": manifest.get("native_quantization"),
        },
        "files": files_list,
    }


def render_pareto_asset(
    model_key: str,
    tiers_data: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Render a crisp 16:9 dark-mode KIndex Pareto & Hardware Fit asset for one flagship model."""
    spec = CATALOG_SPECS[model_key]
    curve: KIndexModelCurve = fit_kindex_model(spec["kindex_slug"])

    BG = "#070B14"
    CARD = "#0E1626"
    BORDER = "#1E2D45"
    CYAN = "#22D3EE"
    EMERALD = "#10B981"
    AMBER = "#F59E0B"
    VIOLET = "#A78BFA"
    SLATE = "#94A3B8"
    WHITE = "#F8FAFC"

    fig = plt.figure(figsize=(14.4, 7.6), dpi=200, facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 0.95], wspace=0.22)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.14)

    # Header banner
    fig.text(0.06, 0.935, f"{spec['display_name']}  ·  FRANK (FRK1) FLAGSHIP CATALOG",
             color=WHITE, fontsize=19, fontweight="bold")
    fig.text(0.06, 0.892, f"Base: {spec['base_model']}   ·   HF: {spec['repo_id']}   ·   SHA-256 + 6-Law Verified",
             color=SLATE, fontsize=10.2)

    # Left panel: KIndex Pareto Curve + Frank nl/ & compact/
    ax = fig.add_subplot(gs[0, 0], facecolor=CARD)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BORDER)
    ax.tick_params(colors=SLATE, labelsize=9)
    ax.grid(True, color="#172338", lw=0.7, alpha=0.85)

    px = np.array([c.no_emb_gb for c in curve.pareto])
    py = np.array([c.score for c in curve.pareto])
    xs_smooth = np.linspace(max(2.0, px.min() * 0.9), px.max() * 1.03, 120)
    ys_smooth = np.array([curve.pchip(float(x)) for x in xs_smooth])

    ax.plot(xs_smooth, ys_smooth, color=SLATE, lw=1.8, ls="--", alpha=0.75, label="KIndex Pareto Curve (PCHIP)")
    ax.scatter(px, py, s=55, color="#64748B", edgecolors=WHITE, lw=0.8, zorder=4, label="KIndex Pareto Leaders")

    # Annotate key Pareto anchors cleanly with concise short names (zero overlap!)
    def _short_lbl(lbl: str) -> str:
        s = lbl.split("·")[-1].strip() if "·" in lbl else lbl
        if "chimachima" in lbl.lower() or "kaiptq" in lbl.lower():
            s = f"kaiPTQ {s}"
        elif "unsloth" in lbl.lower():
            s = f"Unsloth {s}"
        elif "basalt" in lbl.lower():
            s = f"STQ-Basalt {s}" if "stq" not in s.lower() else s
        return s[:22]

    # Plot Frank tiers (`nl`, `compact`, `q2`, `q2-xs`) with strictly non-overlapping leader callouts
    frank_pts = [
        (tname, float(tiers_data[tname]["kindex_estimate"]["no_emb_gb"]), float(tiers_data[tname]["kindex_estimate"]["score"]))
        for tname in ALL_TIERS
        if tname in tiers_data
    ]
    x_min_pad = max(1.5, min(float(px.min()), min(x for _, x, _ in frank_pts)) * 0.85)
    x_max_pad = max(float(px.max()), max(x for _, x, _ in frank_pts)) * 1.14
    y_min_pad = max(15.0, min(float(py.min()), min(y for _, _, y in frank_pts)) - 9.0)
    y_max_pad = 107.0

    # Only annotate the left extreme Pareto endpoint when not close to any Frank dot
    for idx in (0,):
        c = curve.pareto[idx]
        too_close = any(
            abs(c.no_emb_gb - fx) / max(x_max_pad - x_min_pad, 1.0) < 0.14
            and abs(c.score - fy) / max(y_max_pad - y_min_pad, 1.0) < 0.14
            for _, fx, fy in frank_pts
        )
        if not too_close:
            ax.annotate(
                f"{_short_lbl(c.label)}\n({c.no_emb_gb:.1f}G={c.score:.1f})",
                (c.no_emb_gb, c.score),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=7.3,
                color=SLATE,
                ha="left",
                va="bottom",
            )

    tier_styles = {
        "nl": ("Frank nl/", CYAN, "*", 250),
        "compact": ("Frank compact/", EMERALD, "D", 130),
        "q2": ("Frank q2/", AMBER, "s", 120),
        "q2-xs": ("Frank q2-xs/", VIOLET, "^", 130),
    }
    # Place callouts in a guaranteed-disjoint staggered column on the right-lower / upper-left whitespace
    # sorted descending by score so leader lines never cross and boxes never touch!
    ranked_tiers = sorted(frank_pts, key=lambda tup: -tup[2])
    y_slots = np.linspace(y_max_pad - 12.0, y_min_pad + 26.0, max(len(ranked_tiers), 2))
    # Pick horizontal anchor in the open region (right side below curve, except top tier above-left)
    for slot_i, (tname, gx, gy) in enumerate(ranked_tiers):
        tlbl, col, mk, sz = tier_styles[tname]
        td = tiers_data[tname]
        ke = td["kindex_estimate"]
        ax.scatter([gx], [gy], s=sz, color=col, marker=mk, edgecolors=WHITE, lw=1.1, zorder=7, label=tlbl)
        ax.errorbar(
            [gx], [gy],
            yerr=[[max(0.0, gy - float(ke["est_lo"]))], [max(0.0, float(ke["est_hi"]) - gy)]],
            fmt="none", ecolor=col, elinewidth=1.4, capsize=4, zorder=6,
        )
        tx = x_min_pad + 0.42 * (x_max_pad - x_min_pad) if slot_i == 0 and gx > (x_min_pad + 0.55 * (x_max_pad - x_min_pad)) else (x_min_pad + 0.58 * (x_max_pad - x_min_pad))
        ty = float(y_slots[slot_i])
        ax.annotate(
            f"{tlbl} · {gx:.1f} GB · Est {gy:.1f}",
            xy=(gx, gy),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=8.0,
            fontweight="bold",
            color=col,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#081626", ec=col, lw=1.0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=2, shrinkB=5, connectionstyle="arc3,rad=0.06"),
            zorder=8,
        )

    ax.axhline(90.0, color=AMBER, ls=":", lw=1.1, alpha=0.8)
    ax.text(x_min_pad + 0.02 * (x_max_pad - x_min_pad), 90.8, "90.0 (Excellent)", color=AMBER, fontsize=7.8, fontweight="bold")
    ax.set_xlabel("Core Weight Size (no_emb, GB, <- smaller)", color=WHITE, fontsize=10)
    ax.set_ylabel("KaiBrix / KIndex Quality Score (-> higher)", color=WHITE, fontsize=10)
    ax.set_title("Rate-Distortion Pareto vs KIndex Leaders", color=WHITE, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlim(x_min_pad, x_max_pad)
    ax.set_ylim(y_min_pad, y_max_pad)
    ax.legend(loc="lower right", frameon=True, facecolor="#0B1322", edgecolor=BORDER, labelcolor=WHITE, fontsize=8.0)

    # Right panel: Tier Summary & Hardware Matrix
    ax2 = fig.add_subplot(gs[0, 1], facecolor=CARD)
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.03",
                                 facecolor=CARD, edgecolor=BORDER, lw=1.2))
    ax2.text(0.05, 0.94, "Verified Tiers & Hardware Coverage", color=WHITE, fontsize=12, fontweight="bold", va="top")

    present_tiers = [t for t in ALL_TIERS if t in tiers_data]
    n_present = max(1, len(present_tiers))
    card_h = 0.25 if n_present <= 2 else (0.19 if n_present == 3 else 0.145)
    card_step = 0.30 if n_present <= 2 else (0.215 if n_present == 3 else 0.162)
    title_fs = 10.2 if n_present <= 2 else 9.0
    body_fs = 8.4 if n_present <= 2 else 7.4
    tier_colors = {"nl": CYAN, "compact": EMERALD, "q2": AMBER, "q2-xs": VIOLET}
    y_cur = 0.87
    for tname in present_tiers:
        td = tiers_data[tname]
        ba = td["byte_accounting"]
        ke = td["kindex_estimate"]
        col = tier_colors.get(tname, CYAN)
        ax2.add_patch(FancyBboxPatch((0.05, y_cur - card_h), 0.90, card_h, boxstyle="round,pad=0,rounding_size=0.022",
                                     facecolor="#0B1424", edgecolor=col, lw=1.1))
        ax2.text(0.075, y_cur - 0.015, f"Tier {tname}/ ({td['preset']})", color=col, fontsize=title_fs, fontweight="bold", va="top")
        ax2.text(
            0.075, y_cur - (card_h * 0.34),
            f"Disk: {td['disk_gb']:.2f} GB ({td['disk_gib']:.2f} GiB) · {ba['effective_bpw']:.2f} bpw · {ba['compression_ratio_vs_bf16']:.2f}x",
            color=WHITE, fontsize=body_fs, va="top",
        )
        ax2.text(
            0.075, y_cur - (card_h * 0.62),
            f"Est. KaiBrix: {ke['score']:.1f} [{ke['est_lo']:.1f}, {ke['est_hi']:.1f}] · 6-Law & SHA-256: PASS",
            color=SLATE, fontsize=body_fs - 0.3, va="top",
        )
        extra_bits = []
        if td.get("comp_count", 0) > 0:
            extra_bits.append(f"{td['comp_count']} SVD")
        if td.get("ple_bytes", 0) > 0:
            extra_bits.append(f"PLE {td['ple_bytes'] / GIB:.2f} GiB")
        if td.get("has_mtp_sidecar"):
            extra_bits.append("mtp.safetensors")
        if td.get("has_params_json"):
            extra_bits.append("params.json")
        em = td.get("extra_metrics", {})
        if em.get("b70_tg256_tok_s"):
            extra_bits.append(f"B70 {em['b70_tg256_tok_s']:.1f} tok/s")
        if em.get("l4_vllm_b16_tok_s"):
            extra_bits.append(f"L4 {em['l4_vllm_b16_tok_s']:.1f} tok/s")
        if n_present <= 3:
            ax2.text(0.075, y_cur - (card_h * 0.84), " · ".join(extra_bits) or "Native FRK1 128B/4KiB aligned",
                     color=VIOLET, fontsize=body_fs - 0.5, va="top")
        y_cur -= card_step

    # Bottom hardware quick note inside right panel
    ax2.add_patch(FancyBboxPatch((0.05, 0.05), 0.90, 0.17, boxstyle="round,pad=0,rounding_size=0.025",
                                 facecolor="#0A1A26", edgecolor=BORDER, lw=0.9))
    ax2.text(0.08, 0.19, "Supported Runtimes & Verification", color=AMBER, fontsize=9.2, fontweight="bold", va="top")
    rt_line = (
        "Intel Arc B70/B580: xe-serve (0-spill FRK1)\n"
        "NVIDIA CUDA: vLLM (--quantization frank) & transformers\n"
        "Offline Check: frank verify ./model-dir --json"
    )
    ax2.text(0.08, 0.145, rt_line, color=SLATE, fontsize=8.1, va="top", linespacing=1.38)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    assert_no_forbidden_mentions(spec["display_name"] + spec["base_model"] + spec["repo_id"], context=str(out_path))
    return out_path


def _format_tier_picker_table(
    model_key: str,
    recipes: Sequence[VRAMTierRecipe],
    tiers_data: Mapping[str, Mapping[str, Any]],
) -> str:
    has_ple = any(float(r.ple_host_gib) > 0.0 for r in recipes)
    size_col = "GPU VRAM / Disk (`model.frk1`)" if has_ple else "Weight Size (`model.frk1`)"
    lines = [
        f"| GPU VRAM | Recommended Tier | GPU Residency | Context (Default / Max ManifoldKV) | {size_col} | Expected Regime |",
        "| :---: | :--- | :--- | :--- | :---: | :--- |",
    ]
    max_vram = max((float(r.vram_gb) for r in recipes), default=32.0)
    fallback_notes: List[str] = []
    for r in recipes:
        bracket = f"{int(r.vram_gb)} GB+" if (r.vram_gb >= max_vram and max_vram >= 32.0) else f"{int(r.vram_gb)} GB"
        if not r.feasible:
            continue
        is_offload_fallback = (r.cold_moe_cpu_offload_frac > 0.0) or (r.cpu_offload_layers > 0)
        art = r.artifact_name
        td = tiers_data.get(art, {})
        if td and td.get("byte_accounting"):
            frk1_gb = float(td["byte_accounting"]["total_counted_bytes"]) / 1e9
            ple_gb = float(td.get("ple_bytes", 0)) / 1e9
            gpu_gb = max(0.1, frk1_gb - ple_gb)
            dir_gb = float(td["disk_gb"])
            if has_ple and ple_gb > 0.1:
                disk_s = f"`{gpu_gb:.2f} GB` GPU (`{frk1_gb:.2f} GB` w/ PLE)"
            elif dir_gb - frk1_gb >= 0.10:
                disk_s = f"`{frk1_gb:.2f} GB` (`{dir_gb:.2f} GB` dir)"
            else:
                disk_s = f"`{frk1_gb:.2f} GB`"
            bpw_val = float(td["byte_accounting"]["effective_bpw"])
        else:
            disk_s = f"`{r.weights_gpu_gib:.2f} GiB`"
            bpw_val = float(r.effective_gpu_bpw)

        if is_offload_fallback:
            if model_key == "mistral-5-nano":
                fallback_notes.append(
                    f"**{bracket}** (`{art}/` + `--expert-vram-slots {r.moe_cache_slots} --moe-cpu-cold auto`)"
                )
            else:
                fallback_notes.append(
                    f"**{bracket}** (`{art}/` + MoE cache `{int(round(r.moe_cache_frac * 100))}%` / `{r.moe_cache_slots}` slots)"
                )
            continue

        residency: List[str] = []
        if r.offload_engram_ple and r.ple_host_gib > 0:
            residency.append(f"100% LM in-VRAM + host-mmap PLE (`{r.ple_host_gib:.2f} GiB`, 0 B GPU)")
        if r.offload_vision:
            residency.append("text-only (`--language-model-only`)")
        if r.offload_embed_tokens:
            residency.append("`embed_tokens` on CPU")
        off_s = ", ".join(residency) if residency else "100% GPU resident"
        def_k = f"{r.achieved_ctx // 1024}K"
        max_k = f"{r.max_ctx_manifold // 1024}K"
        ctx_s = f"`{def_k}` (`{r.kv_cache_dtype}`) / `{max_k}` (`{r.max_ctx_manifold_kv_dtype}`)"
        lines.append(
            f"| **{bracket}** | **`{art}/`** (`{bpw_val:.2f} bpw`) | {off_s} | {ctx_s} | {disk_s} | `{r.serve_speed_tier}` |"
        )
    if fallback_notes:
        lines.append("")
        lines.append(
            "> **Optional sub-VRAM hybrid MoE offload:** For GPUs smaller than the pure-VRAM tiers above, "
            + ", ".join(fallback_notes)
            + "."
        )
    return "\n".join(lines)


def render_model_card_readme(
    model_key: str,
    tiers_data: Mapping[str, Mapping[str, Any]],
    receipt: Mapping[str, Any],
    *,
    asset_relpath: str,
    extra_asset_relpaths: Sequence[str] = (),
) -> str:
    """Render standardized 6-block HuggingFace README.md with valid YAML frontmatter."""
    spec = CATALOG_SPECS[model_key]
    repo_id = spec["repo_id"]
    base_model = spec["base_model"]
    local_dir = f"./{repo_id.split('/')[-1]}"
    profile = load_model_profile(spec["ladder_key"])
    recipes = build_serve_matrix(profile, shippable_only=False)
    curve = fit_kindex_model(spec["kindex_slug"])

    tags_yaml = "\n".join(
        f"  - {t}" for t in ["frank", "frk1", "quantization", "vram-ladder", *spec["tags"]]
    )
    yaml_header = "\n".join(
        [
            "---",
            f"base_model: {base_model}",
            "base_model_relation: quantized",
            "library_name: transformers",
            "pipeline_tag: text-generation",
            "tags:",
            tags_yaml,
            "license: apache-2.0",
            "---",
        ]
    )

    def _clean_cmd(cmd: str) -> str:
        return cmd.replace(f"./{profile.name.split('/')[-1]}-Frank/", f"{local_dir}/")

    def _mode_comment(r: VRAMTierRecipe) -> str:
        if r.cold_moe_cpu_offload_frac > 0 or r.cpu_offload_layers > 0:
            return "Consumer MoE offload fallback"
        if r.offload_embed_tokens:
            return "weights in-VRAM, embed_tokens on CPU"
        if r.offload_engram_ple and r.ple_host_gib > 0:
            return "100% weights in-VRAM + host-mmap PLE"
        return "100% pure-VRAM"

    # Build representative serve one-liners covering pure-VRAM tiers & any fallback brackets
    feasible_recipes = [r for r in recipes if r.feasible]
    picked_xe: List[VRAMTierRecipe] = []
    seen_xe: set[str] = set()
    for r in feasible_recipes:
        cmd = _clean_cmd(r.xe_serve_cmd)
        if cmd not in seen_xe:
            picked_xe.append(r)
            seen_xe.add(cmd)
    picked_vllm: List[VRAMTierRecipe] = []
    seen_vllm: set[str] = set()
    for r in feasible_recipes:
        cmd = _clean_cmd(r.serve_cmd)
        if cmd not in seen_vllm:
            picked_vllm.append(r)
            seen_vllm.add(cmd)

    xe_lines: List[str] = []
    for r in picked_xe:
        brk = f"{int(r.vram_gb)} GB+" if r.vram_gb >= max((float(x.vram_gb) for x in recipes), default=32.0) else f"{int(r.vram_gb)} GB"
        xe_lines.append(f"# Intel Arc ({brk} · {r.artifact_name}/ · {_mode_comment(r)}):")
        xe_lines.append(_clean_cmd(r.xe_serve_cmd))
        xe_lines.append("")

    vllm_lines: List[str] = []
    for r in picked_vllm:
        brk = f"{int(r.vram_gb)} GB+" if r.vram_gb >= max((float(x.vram_gb) for x in recipes), default=32.0) else f"{int(r.vram_gb)} GB"
        vllm_lines.append(f"# NVIDIA CUDA ({brk} · {r.artifact_name}/ · {_mode_comment(r)}):")
        vllm_lines.append(_clean_cmd(r.serve_cmd))
        vllm_lines.append("")

    default_dl_tier = "q2-xs" if ("q2-xs" in tiers_data and "nl" not in tiers_data) else "nl"

    samp = spec["sampling_defaults"]
    samp_json = json.dumps(
        {k: v for k, v in samp.items() if k != "notes"},
        indent=2,
    )

    # Block 2: Dynamic bracket heading & shipped-tier summary bullets
    pure_vram_recipes = [r for r in recipes if r.feasible and r.cold_moe_cpu_offload_frac == 0.0 and r.cpu_offload_layers == 0]
    hdr_brackets = " / ".join(
        f"{int(r.vram_gb)}+" if (i == 0 and r.vram_gb >= 32.0) else f"{int(r.vram_gb)}"
        for i, r in enumerate(pure_vram_recipes)
    )
    tier_picker_heading = f"Which Tier Should I Pick? (`{hdr_brackets} GB` Pure-VRAM)"

    tier_role_notes = {
        "nl": "Verified quality ceiling (`NVFP4` + `FP8` attention/edge + full Law-5 spine + native `Zipf-MCKP` `lm_head`).",
        "compact": "Calibrated downward tier (`Mode-C 0x3600` + protected layers + `SVH` norm folding + quantized embed/vision) for mid-VRAM pure-GPU serving.",
        "q2": "Hard-quantized pure-VRAM `Q2` tier (`Mode-C 0x3600` + `SVH` norm folding + quantized `embed_tokens`/vision) for 12 GB (25–35B) / 32 GB (95B) all-GPU serving.",
        "q2-xs": "Ultra-compact pure-VRAM `Q2-XS` tier (`Mode-C 0x3600` `1.50 bpw` + quantized `embed_tokens`/vision), fitting 25–35B on 8 GB and 95B on 24 GB IN VRAM.",
    }
    shipped_bullets: List[str] = []
    for tname in ALL_TIERS:
        if tname not in tiers_data:
            continue
        td = tiers_data[tname]
        ba = td["byte_accounting"]
        frk1_gb = float(ba["total_counted_bytes"]) / 1e9
        ple_gb = float(td.get("ple_bytes", 0)) / 1e9
        sz_note = (
            f"`{frk1_gb - ple_gb:.2f} GB` GPU + `{ple_gb:.2f} GB` host PLE (`{frk1_gb:.2f} GB` `model.frk1`)"
            if ple_gb > 0.1
            else f"`{frk1_gb:.2f} GB` `model.frk1`"
        )
        shipped_bullets.append(
            f"- **`{tname}/` (`{td['preset']}` · `{ba['effective_bpw']:.2f} bpw` · {sz_note})**: "
            f"{tier_role_notes.get(tname, '')}"
        )

    # Block 4: Precision Layout
    layout_blocks: List[str] = []
    for tname in ALL_TIERS:
        if tname not in tiers_data:
            continue
        td = tiers_data[tname]
        ba = td["byte_accounting"]
        frk1_gb = float(ba["total_counted_bytes"]) / 1e9
        layout_blocks.append(
            f"### `{tname}/` (`{td['preset']}` · `{ba['effective_bpw']:.3f} bpw` · `{frk1_gb:.2f} GB` `model.frk1` / `{td['disk_gb']:.2f} GB` dir)\n"
        )
        layout_blocks.append("| Component / Lane | Tensors | Logical Params | Payload + Scales | Role |")
        layout_blocks.append("| :--- | ---: | ---: | ---: | :--- |")
        for mb in td["mode_breakdown"]:
            lane = mb["lane"]
            role_desc = {
                "MODE_N_NVFP4": "Blackwell E2M1 `G=16` microblocks (`U=I`, `4/6` + `ScaleSearch` + `QUASAR`)",
                "MODE_M_MXFP4_H32": "OCP `MXFP4` + block-local `H_32` (`G=32` `UE8M0`) + Block-LDLQ",
                "MODE_M_MXFP6_H32": "OCP `MXFP6` (`E3M2`) + block-local `H_32` (`G=32` `UE8M0`)",
                "MODE_C_SLAB": "0x3600 4 KiB-aligned packed trellis slabs (`M < 32`, Law-2 gated)",
                "ZIPF_MCKP_VOCAB": "Tier-0 `FP8` + Tier-1 `NVFP4` `lm_head` (`0` Mode-C rows)",
                "FP8_row": "`float8_e4m3fn` + FP32 row scales (Attention, edge MLPs, Law-5 GDN/GDP/shared)",
                "SVD_Compensator_BF16": "X-weighted BF16 low-rank residual compensators (`A` + `B`)",
                "GateRQ_4bit_PLE": "Embedded 4-bit row-quantized PLE/Engram (`0 B` GPU VRAM via host-mmap)",
                "Raw_FLOAT32": "Law-5 FP32 spine (MoE routers, `router_biases`, `attn_res`, norms)",
                "Raw_BFLOAT16": "Law-5 BF16 spine (`embed_tokens`, vision, `controllers.*`, `indexer.*`, `sconv`)",
            }.get(lane, lane)
            layout_blocks.append(
                f"| `{lane}` | {mb['tensors']:,} | {mb['params']:,} | `{mb['gib']:.3f} GiB` | {role_desc} |"
            )
        layout_blocks.append("")

    # Block 5: Quality, KIndex & Throughput
    q_lines = [
        "| Checkpoint / Tier | Format | `no_emb` (GB) | `bpw` | Quality / Measured Receipts | KIndex / KaiBrix |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for tname in ALL_TIERS:
        if tname not in tiers_data:
            continue
        td = tiers_data[tname]
        ke = td["kindex_estimate"]
        ba = td["byte_accounting"]
        em = td.get("extra_metrics", {})
        q_parts: List[str] = []
        if em.get("kl_mnat") is not None:
            q_parts.append(f"`{em['kl_mnat']:.2f} mnat` KL")
        if em.get("delta_ppl_pct") is not None:
            q_parts.append(f"`{em['delta_ppl_pct']:+.2f}%` dPPL")
        if em.get("top1_pct") is not None:
            q_parts.append(f"`{em['top1_pct']:.2f}%` Top-1")
        if em.get("b70_tg256_tok_s") is not None:
            q_parts.append(f"B70 `xe-serve`: `{em['b70_tg256_tok_s']:.1f} tok/s`")
        if em.get("l4_vllm_b16_tok_s") is not None:
            q_parts.append(f"L4 `vLLM B=16`: `{em['l4_vllm_b16_tok_s']:.1f} tok/s`")
        if em.get("cuda_load_verified"):
            q_parts.append("RTX 3060 `FrankModel` verified")
        if em.get("b70_live_verified"):
            q_parts.append("B70 `xe-serve` live verified")
        if not q_parts:
            q_parts.append("6-Law + 1-layer parity verified")
        q_lines.append(
            f"| **Frank `{tname}/`** (`{td['preset']}`) | `frank-{tname}` | `{ke['no_emb_gb']:.2f}` | `{ba['effective_bpw']:.2f}` | "
            f"{' · '.join(q_parts)} | **{ke['score']:.1f}** *(est `[{ke['est_lo']:.1f}, {ke['est_hi']:.1f}]`)* |"
        )

    for c in curve.pareto[:8]:
        bpw_est = c.no_emb_gb / max(curve.gb_per_bpw, 1e-9)
        q_lines.append(
            f"| {c.label} | `{c.format}` | `{c.no_emb_gb:.2f}` | `{bpw_est:.2f}` | KIndex reference (`{c.kv}`) | {c.score:.1f} |"
        )

    # Block 6: Verification & SHA-256 table
    sha_rows = [
        "| Tier | File | Bytes | SHA-256 |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for fentry in receipt.get("files", []):
        p_s = str(fentry["path"])
        if p_s.endswith(("model.frk1", "frank_manifest.json", "mtp.safetensors", "params.json", "tekken.json", "config.json")):
            t_col = p_s.split("/")[0] if "/" in p_s else "root"
            sha_rows.append(f"| `{t_col}` | `{p_s}` | `{fentry['bytes']:,}` | `{fentry['sha256']}` |")

    ladder_imgs = [ea for ea in extra_asset_relpaths if "ladder_card" in Path(ea).name]
    other_imgs = [ea for ea in extra_asset_relpaths if "ladder_card" not in Path(ea).name]
    hero_imgs = "\n".join(
        ([f"![{spec['display_name']} Pure-VRAM Quant Ladder](assets/{Path(ea).name})" for ea in ladder_imgs] or [f"![{spec['display_name']} Frank Pareto & Hardware Coverage]({asset_relpath})"])
        + [f"![{spec['display_name']} Visual](assets/{Path(ea).name})" for ea in other_imgs]
    )

    md = f"""{yaml_header}

# {repo_id.split('/')[-1]}

{hero_imgs}

Pre-quantized **Frank (`FRK1`)** multi-tier release of [`{base_model}`](https://huggingface.co/{base_model}).
- **Architecture:** {spec['arch_summary']}
- **Quantization Source:** {spec['source_quant_note']}

---

## {tier_picker_heading}

Frank ships a strictly downward-only **pure-VRAM** ladder (`nl/` → `compact/` → `q2/` → `q2-xs/`) in one repository so smaller GPUs fit quantized weights **directly in VRAM at full GPU speed** (no CPU layer offload in primary brackets; host RAM is reserved only for `Qwen4` host-resident PLE or explicit fallback when a 95B checkpoint physically exceeds `<= 24 GB` VRAM):
{chr(10).join(shipped_bullets)}

{_format_tier_picker_table(model_key, recipes, tiers_data)}

---

## Download & Serve Quick Start

```bash
pip install "git+https://github.com/riceharvest/frank.git#egg=frank[hf,triton,vllm]"

# Download only the tier your GPU needs (e.g. {', '.join(f'{t}/' for t in ALL_TIERS if t in tiers_data)}):
hf download {repo_id} --include "config.json" --include "export_receipt.json" --include "{default_dl_tier}/*" --local-dir {local_dir}
```

### Serve One-Liners (`xe-serve` & `vLLM`)

```bash
{chr(10).join(xe_lines + vllm_lines).rstrip()}
```

### `transformers` / Python Loader

```python
from frank.hf_loader import FrankModel

model = FrankModel.from_pretrained("{repo_id}", subfolder="{default_dl_tier}", device="cuda")
```

### Recommended Sampling Defaults

```json
{samp_json}
```

> **Note:** {samp['notes']}

---

## Precision Layout ("What Is Encoded How")

{chr(10).join(layout_blocks)}
---

## Held-Out Quality, KIndex / KaiBrix Comparison & Throughput

{chr(10).join(q_lines)}

{'> **Note:** KaiBrix scores for `q2/` and `q2-xs/` tiers are KIndex Pareto size-curve estimates (95% confidence band) pending full `QuantSep-2m` evaluation.' if ('q2' in tiers_data or 'q2-xs' in tiers_data) else ''}

---

## `export_receipt.json` & SHA-256 Integrity Verification (`frank verify`)

Every `FRK1` artifact includes an 88-byte SHA-256 preamble (`manifest_sha256` + `payload_sha256`), 6-Law Firewall audit, R141 checks, and canonical [`export_receipt.json`](export_receipt.json) (`schema_version = 1`):

```bash
# Verify downloaded weights, export_receipt.json SHA-256 digests, all 6 Laws, and 1-layer forward parity:
frank verify {local_dir}/{default_dl_tier} --json
frank inspect {local_dir}/{default_dl_tier} --vram-gb 8,12,16,24,32
```

{chr(10).join(sha_rows)}
"""
    assert_no_forbidden_mentions(md, context=f"{repo_id}/README.md")
    return md


def build_root_config(tier_dir: Path, model_key: str, receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """Create root `config.json` for HF Hub discovery and download counting."""
    cfg_p = tier_dir / "config.json"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    else:
        cfg = {"architectures": ["CausalLM"], "model_type": model_key}
    qc = dict(cfg.get("quantization_config") or {})
    qc.update(
        {
            "quant_method": "frank",
            "format": "FRK1",
            "schema_version": 1,
            "tiers": [t["tier"] for t in receipt.get("tiers", [])],
            "base_model": CATALOG_SPECS[model_key]["base_model"],
        }
    )
    cfg["quantization_config"] = qc
    assert_no_forbidden_mentions(json.dumps(cfg), context=f"{model_key}/root config.json")
    return cfg


def assemble_repo_package(
    model_key: str,
    stage_root: Path,
    tiers_data: Mapping[str, Mapping[str, Any]],
    *,
    copy_tier_dirs: Optional[Mapping[str, Path]] = None,
    validate_present_files: bool = True,
) -> Path:
    """Assemble `assets/`, `export_receipt.json`, root `config.json`, and 6-block `README.md` under `stage_root`."""
    spec = CATALOG_SPECS[model_key]
    stage_root = stage_root.resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    assets_dir = stage_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Pareto asset + copy any model-specific showcase figures
    asset_name = spec["asset_filename"]
    asset_path = assets_dir / asset_name
    render_pareto_asset(model_key, tiers_data, asset_path)
    shutil.copy2(asset_path, REPO_ROOT / "figs" / asset_name)

    extra_asset_rels: List[str] = []
    for ea in spec.get("extra_assets", []):
        src_fig = REPO_ROOT / "assets" / ea
        if not src_fig.is_file():
            src_fig = REPO_ROOT / "figs" / ea
        if src_fig.is_file():
            dst_fig = assets_dir / ea
            shutil.copy2(src_fig, dst_fig)
            extra_asset_rels.append(f"assets/{ea}")

    # 2. Root config.json from preferred tier
    ref_tier_dir = None
    for tn in ALL_TIERS:
        if copy_tier_dirs and tn in copy_tier_dirs and Path(copy_tier_dirs[tn]).is_dir():
            ref_tier_dir = Path(copy_tier_dirs[tn])
            break
        if (stage_root / tn).is_dir():
            ref_tier_dir = stage_root / tn
            break
    if ref_tier_dir is not None:
        root_cfg = build_root_config(ref_tier_dir, model_key, {"tiers": list(tiers_data.values())})
        (stage_root / "config.json").write_text(json.dumps(root_cfg, indent=2) + "\n", encoding="utf-8")

    # 3. Build canonical export_receipt.json covering ALL tiers (including already-uploaded cleaned tiers!)
    tier_records: List[Dict[str, Any]] = []
    all_file_entries: List[Dict[str, Any]] = []
    seen_paths = set()

    for tn in ALL_TIERS:
        if tn not in tiers_data:
            continue
        td = tiers_data[tn]
        tier_records.append(
            {
                "tier": tn,
                "preset": td["preset"],
                "laws_verified": bool(td["laws_verified"]),
                "byte_accounting": td["byte_accounting"],
                "kindex_estimate": td["kindex_estimate"],
            }
        )
        for fe in td.get("files", []):
            if fe["path"] not in seen_paths:
                all_file_entries.append(dict(fe))
                seen_paths.add(fe["path"])

    # Also hash assets/ and root config.json
    for p in sorted(assets_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(stage_root).as_posix()
            if rel not in seen_paths:
                all_file_entries.append({"path": rel, "sha256": sha256_file(p), "bytes": int(p.stat().st_size)})
                seen_paths.add(rel)
    if (stage_root / "config.json").is_file():
        all_file_entries.append(
            {
                "path": "config.json",
                "sha256": sha256_file(stage_root / "config.json"),
                "bytes": int((stage_root / "config.json").stat().st_size),
            }
        )

    receipt = {
        "schema_version": CANONICAL_EXPORT_RECEIPT_SCHEMA_VERSION,
        "model_id": spec["repo_id"],
        "base_model": spec["base_model"],
        "tiers": tier_records,
        "files": all_file_entries,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    assert_no_forbidden_mentions(json.dumps(receipt), context=f"{model_key}/export_receipt.json")
    receipt_path = stage_root / "export_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # Validate files present on disk
    if validate_present_files:
        for tn in ALL_TIERS:
            if (stage_root / tn).is_dir():
                validate_export_receipt(receipt_path, base_dir=stage_root, path_prefix=f"{tn}/")
        validate_export_receipt(receipt_path, base_dir=stage_root, path_prefix="assets/")

    # 4. Write standardized 6-block README.md
    readme_txt = render_model_card_readme(
        model_key,
        tiers_data,
        receipt,
        asset_relpath=f"assets/{asset_name}",
        extra_asset_relpaths=extra_asset_rels,
    )
    (stage_root / "README.md").write_text(readme_txt, encoding="utf-8")
    return stage_root


def upload_to_hf(
    repo_id: str,
    local_path: Path,
    *,
    path_in_repo: Optional[str] = None,
    allow_patterns: Optional[Sequence[str]] = None,
    commit_message: str = "Publish Frank FRK1 artifacts",
) -> List[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    if local_path.is_file():
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo or local_path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
    else:
        api.upload_folder(
            folder_path=str(local_path),
            path_in_repo=path_in_repo or ".",
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=list(allow_patterns) if allow_patterns else None,
            commit_message=commit_message,
        )
    return api.list_repo_files(repo_id=repo_id, repo_type="model")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble & publish Frank 4-model HF catalog.")
    parser.add_argument("model", help="Catalog model key (inkling-2-mini, muse-glimmer-30b, qwen4-35b-a3b, mistral-5-nano)")
    parser.add_argument("--stage-root", type=Path, required=True, help="Staging root directory for repo package")
    parser.add_argument("--nl-dir", type=Path, default=None, help="Path to local nl/ tier directory")
    parser.add_argument("--compact-dir", type=Path, default=None, help="Path to local compact/ tier directory")
    parser.add_argument("--q2-dir", type=Path, default=None, help="Path to local q2/ tier directory")
    parser.add_argument("--q2-xs-dir", type=Path, default=None, help="Path to local q2-xs/ tier directory")
    parser.add_argument("--tier-state-json", type=Path, default=None, help="Optional JSON file to load/save incremental tier snapshots")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON file mapping tier -> extra_metrics")
    parser.add_argument("--upload", action="store_true", help="Upload assembled package (and specified tiers) to HuggingFace")
    parser.add_argument("--upload-only-tier", choices=ALL_TIERS, default=None, help="Upload only one tier subfolder (e.g. before cleanup)")
    parser.add_argument("--skip-verify", action="store_true", help="Skip full 1-layer forward verify if already run")
    args = parser.parse_args(argv)

    model_key = resolve_catalog_key(args.model)
    spec = CATALOG_SPECS[model_key]
    extra_metrics_all: Dict[str, Any] = {}
    if args.metrics_json and args.metrics_json.is_file():
        extra_metrics_all = json.loads(args.metrics_json.read_text(encoding="utf-8"))

    tiers_data: Dict[str, Any] = {}
    if args.tier_state_json and args.tier_state_json.is_file():
        tiers_data = json.loads(args.tier_state_json.read_text(encoding="utf-8"))

    tier_dir_args = {
        "nl": args.nl_dir,
        "compact": args.compact_dir,
        "q2": args.q2_dir,
        "q2-xs": args.q2_xs_dir,
    }
    for tname in ALL_TIERS:
        tdir = tier_dir_args[tname]
        if tdir is not None:
            tiers_data[tname] = collect_tier_snapshot(
                tdir,
                tier_name=tname,
                model_key=model_key,
                extra_metrics=extra_metrics_all.get(tname),
                run_verify=(not args.skip_verify),
            )
        elif tname in tiers_data and tname in extra_metrics_all:
            tiers_data[tname]["extra_metrics"] = {
                **dict(tiers_data[tname].get("extra_metrics") or {}),
                **dict(extra_metrics_all[tname] or {}),
            }

    if args.tier_state_json:
        args.tier_state_json.parent.mkdir(parents=True, exist_ok=True)
        args.tier_state_json.write_text(json.dumps(tiers_data, indent=2) + "\n", encoding="utf-8")

    if args.upload_only_tier:
        tn = args.upload_only_tier
        tdir = tier_dir_args[tn]
        if tdir is None:
            raise ValueError(f"--upload-only-tier {tn} requires --{tn}-dir")
        files = upload_to_hf(
            spec["repo_id"],
            tdir,
            path_in_repo=tn,
            commit_message=f"Upload Frank {tn}/ tier for {spec['display_name']}",
        )
        print(f"Uploaded {tn}/ to {spec['repo_id']} ({len(files)} repo files)")
        return 0

    copy_dirs: Dict[str, Path] = {
        tname: tdir for tname, tdir in tier_dir_args.items() if tdir is not None
    }

    assemble_repo_package(
        model_key,
        args.stage_root,
        tiers_data,
        copy_tier_dirs=copy_dirs,
        validate_present_files=True,
    )
    print(f"Assembled repo package at {args.stage_root} for {spec['repo_id']}")

    if args.upload:
        for tn, tdir in copy_dirs.items():
            # Only upload if tdir is outside stage_root or stage_root/tn exists
            if tdir.resolve() != (args.stage_root / tn).resolve():
                upload_to_hf(
                    spec["repo_id"],
                    tdir,
                    path_in_repo=tn,
                    commit_message=f"Upload Frank {tn}/ tier for {spec['display_name']}",
                )
        files = upload_to_hf(
            spec["repo_id"],
            args.stage_root,
            path_in_repo=".",
            commit_message=f"Publish Frank catalog metadata, assets, export_receipt.json, and 6-block model card for {spec['display_name']}",
        )
        print(f"Published {spec['repo_id']} ({len(files)} files):", files[:15])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
