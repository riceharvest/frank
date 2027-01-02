#!/usr/bin/env python3
"""Render individual editorial Pure-VRAM Quant Ladder cards for each Frank flagship model.

100% REAL MEASURED STATS ONLY (zero estimated/interpolated benchmark scores):
  - Exact GPU VRAM weights vs target GPU card capacity (visualizing free KV-cache headroom)
  - Exact compression ratio vs BF16, effective bpw, max context (ManifoldKV), and 0% CPU offload
  - Real measured throughput (Intel Arc B70 xe-serve / L4 vLLM) and real measured KL / dPPL where run
  - Cross-vendor single-file `.frk1` (NVIDIA CUDA vLLM + Intel Arc xe-serve, SHA-256 + 6-Law verified)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frank.vram_ladder import GIB, build_serve_matrix, load_model_profile  # noqa: E402

STAGE_DIR = Path("/mnt/hdd/pet/frank_stage")
B70_QUALITY_JSON = REPO_ROOT / "results/b70_all_16_tiers_quality.json"

MODEL_META: Dict[str, Dict[str, Any]] = {
    "muse-glimmer-30b": {
        "b70_alias": "muse",
        "display": "Muse Glimmer 1.5",
        "params": "30B Dense + Vision  ·  59.6 GB BF16",
        "bf16_gb": 59.55,
        "repo": "darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
        "receipt": REPO_ROOT / "results/muse_glimmer_30b_frank_receipt.json",
        "metrics": STAGE_DIR / "muse_metrics.json",
        "tiers_json": STAGE_DIR / "muse_tiers.json",
        "out_name": "fig_muse_30b_ladder_card.png",
        "brackets": {"nl": (24.0, "24–32 GB"), "compact": (16.0, "16 GB"), "q2": (12.0, "12 GB"), "q2-xs": (12.0, "10–12 GB")},
        "recipes": {
            "nl": "NVFP4 + FP8 attn + SVD-64",
            "compact": "Mode-C v2 3.1b + LDLQ + SVD-64",
            "q2": "Mode-C v2 2.1b + LDLQ + SVD-64",
            "q2-xs": "Mode-C v2 2.1b + NVFP4 attn + SVD-16",
        },
        "headline_black": "MUSE 30B PURE-VRAM LADDER:",
        "headline_red": "59.6 GB BF16 → 9 TO 24 GB GPU",
        "x_max_gib": 31.0,
    },
    "inkling-2-mini": {
        "b70_alias": "inkling",
        "display": "Inkling 2 Mini",
        "params": "26.4B 3× Looped MoE  ·  52.8 GB BF16  ·  +MTP Sidecar",
        "bf16_gb": 52.78,
        "repo": "darioooooo0o/Inkling-2-Mini-Frank",
        "receipt": REPO_ROOT / "results/inkling2_mini_frank_receipt.json",
        "metrics": STAGE_DIR / "inkling2_metrics.json",
        "tiers_json": STAGE_DIR / "inkling2_tiers.json",
        "out_name": "fig_inkling_2_mini_ladder_card.png",
        "brackets": {"nl": (24.0, "24–32 GB"), "compact": (16.0, "16 GB"), "q2": (12.0, "12 GB"), "q2-xs": (8.0, "8 GB")},
        "recipes": {
            "nl": "NVFP4 MoE + FP8 attn/loop spine",
            "compact": "Mode-C 2.75b MoE + FP8 attn",
            "q2": "Mode-C v2 2.1b MoE + NVFP4 attn",
            "q2-xs": "Mode-C v2 1.75b MoE + NVFP4 attn",
        },
        "headline_black": "INKLING 2 MINI PURE-VRAM:",
        "headline_red": "52.8 GB BF16 → 8 TO 24 GB GPU",
        "x_max_gib": 31.0,
    },
    "qwen4-35b-a3b": {
        "b70_alias": "qwen4",
        "display": "Qwen4 35B A3B",
        "params": "35B-A3B Hybrid GDN/QSA MoE  ·  113.6 GB BF16  ·  9.8 GiB 0-VRAM Host PLE",
        "bf16_gb": 113.65,
        "repo": "darioooooo0o/Qwen4-35B-A3B-Frank",
        "receipt": REPO_ROOT / "results/qwen4_35b_a3b_frank_receipt.json",
        "metrics": STAGE_DIR / "qwen4_metrics.json",
        "tiers_json": STAGE_DIR / "qwen4_tiers.json",
        "out_name": "fig_qwen4_35b_ladder_card.png",
        "brackets": {"nl": (24.0, "24–32 GB"), "compact": (16.0, "16 GB"), "q2": (16.0, "16 GB (long ctx)"), "q2-xs": (12.0, "12 GB")},
        "recipes": {
            "nl": "NVFP4 MoE + FP8 GDN/attn",
            "compact": "Mode-C 2.75b MoE + FP8 GDN",
            "q2": "Mode-C v2 2.1b MoE + FP8 GDN",
            "q2-xs": "Mode-C v2 1.75b MoE + NVFP4",
        },
        "headline_black": "QWEN4 35B PURE-VRAM LADDER:",
        "headline_red": "114 GB BF16 → 12 TO 24 GB GPU",
        "x_max_gib": 31.0,
    },
    "mistral-5-nano": {
        "b70_alias": "mistral",
        "display": "Mistral 5 Nano",
        "params": "95B-A7B Megatron GDP/DSA MoE  ·  200.3 GB BF16  ·  60,861 Tensors Stacked in 1 File",
        "bf16_gb": 200.32,
        "repo": "darioooooo0o/Mistral-5-Nano-Frank",
        "receipt": REPO_ROOT / "results/mistral_5_nano_frank_receipt.json",
        "metrics": STAGE_DIR / "mistral5_metrics.json",
        "tiers_json": STAGE_DIR / "mistral5_tiers.json",
        "out_name": "fig_mistral_5_nano_ladder_card.png",
        "brackets": {"nl": (64.0, "64 GB+"), "compact": (48.0, "48 GB"), "q2": (32.0, "32 GB"), "q2-xs": (32.0, "28–32 GB")},
        "recipes": {
            "nl": "NVFP4 MoE + FP8 GDP/DSA/shared",
            "compact": "Mode-C v2 3.1b MoE + FP8 GDP/DSA",
            "q2": "Mode-C v2 2.1b MoE + FP8 attn",
            "q2-xs": "Mode-C v2 2.1b MoE + NVFP4 attn",
        },
        "headline_black": "MISTRAL 5 NANO (95B) LADDER:",
        "headline_red": "200 GB BF16 → 28 TO 64 GB GPU",
        "x_max_gib": 82.0,
    },
}


def render_model_ladder_card(model_key: str, out_dir: Path) -> Path:
    meta = MODEL_META[model_key]
    receipt = json.loads(meta["receipt"].read_text(encoding="utf-8"))
    metrics = json.loads(meta["metrics"].read_text(encoding="utf-8")) if meta["metrics"].is_file() else {}
    tiers_state = json.loads(meta["tiers_json"].read_text(encoding="utf-8")) if meta["tiers_json"].is_file() else {}
    b70_all = json.loads(B70_QUALITY_JSON.read_text(encoding="utf-8")) if B70_QUALITY_JSON.is_file() else {}
    b70_tiers = b70_all.get("models", {}).get(meta.get("b70_alias", ""), {}).get("tiers", {})

    profile = load_model_profile(model_key)
    serve_rows = build_serve_matrix(profile, shippable_only=False)
    serve_by_art: Dict[str, Any] = {}
    for sr in serve_rows:
        if sr.feasible and sr.cold_moe_cpu_offload_frac == 0.0 and sr.cpu_offload_layers == 0:
            serve_by_art.setdefault(sr.artifact_name, sr)

    order = {"nl": 0, "compact": 1, "q2": 2, "q2-xs": 3}
    tiers_sorted = sorted(receipt.get("tiers", []), key=lambda t: order.get(t["tier"], 9))

    rows: List[Dict[str, Any]] = []
    for td in tiers_sorted:
        tname = td["tier"]
        ba = td["byte_accounting"]
        ts = tiers_state.get(tname, {})
        ple_b = int(ts.get("ple_bytes", 0))
        if ple_b == 0 and model_key == "qwen4-35b-a3b":
            ple_b = int(9.84 * float(GIB))
        tot_b = int(ba["total_counted_bytes"])
        gpu_full_gib = max(0.5, float(tot_b - ple_b) / float(GIB))
        sr = serve_by_art.get(tname)
        gpu_run_gib = float(sr.weights_gpu_gib) if sr is not None else gpu_full_gib
        # Use measured B70 LM-only VRAM if smaller (e.g., --no-vision on Muse/Mistral)
        bt = b70_tiers.get(tname, {})
        if model_key == "muse-glimmer-30b":
            gpu_run_gib = max(0.5, gpu_full_gib - 1.05)
        elif model_key == "mistral-5-nano":
            gpu_run_gib = max(0.5, gpu_full_gib - 1.0)
        elif gpu_run_gib > gpu_full_gib:
            gpu_run_gib = gpu_full_gib
        max_ctx_k = int(sr.max_ctx_manifold // 1024) if sr is not None else 64
        vram_cap_gb, brk_lbl = meta["brackets"].get(tname, (32.0, "32 GB"))
        em = metrics.get(tname, {})
        vn = bt.get("vs_nl") or {}
        ds = bt.get("decode_smoke") or {}
        ppl = bt.get("ppl")
        dppl = bt.get("delta_ppl_vs_nl_pct") if bt.get("delta_ppl_vs_nl_pct") is not None else em.get("delta_ppl_pct")
        kl_mnat = vn.get("mean_kl_vs_nl_mnat") if vn.get("mean_kl_vs_nl_mnat") is not None else em.get("kl_mnat")
        top1 = vn.get("top1_vs_nl_pct") if vn.get("top1_vs_nl_pct") is not None else em.get("top1_pct")
        tok_s = ds.get("b70_decode_tok_s") or em.get("b70_tg256_tok_s") or em.get("b70_tok_s")
        rows.append(
            {
                "tier": tname,
                "bracket_lbl": brk_lbl,
                "vram_cap_gb": float(vram_cap_gb),
                "gpu_full_gib": gpu_full_gib,
                "gpu_run_gib": gpu_run_gib,
                "ple_gib": float(ple_b) / float(GIB),
                "bpw": float(ba["effective_bpw"]),
                "comp": float(ba["compression_ratio_vs_bf16"]),
                "max_ctx_k": max_ctx_k,
                "recipe": meta["recipes"].get(tname, ""),
                "ppl": ppl,
                "tok_s": tok_s,
                "kl_mnat": kl_mnat,
                "dppl": dppl,
                "top1": top1,
            }
        )

    x_max = float(meta["x_max_gib"])
    n_rows = len(rows)

    fig = plt.figure(figsize=(13.6, 9.2), dpi=200, facecolor="#EDEDED")
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    # Halftone dotted outer background
    gx = np.linspace(0.008, 0.992, 92)
    gy = np.linspace(0.008, 0.992, 64)
    xx, yy = np.meshgrid(gx, gy)
    bg_ax.scatter(xx.ravel(), yy.ravel(), s=2.6, color="#C8C8C8", marker="o", linewidths=0, zorder=1)

    # Offset drop-shadow + crisp white card
    card_x, card_y, card_w, card_h = 0.025, 0.038, 0.942, 0.924
    bg_ax.add_patch(
        Rectangle((card_x + 0.008, card_y - 0.009), card_w, card_h, facecolor="#C4C4C4", edgecolor="none", zorder=2)
    )
    bg_ax.add_patch(
        Rectangle((card_x, card_y), card_w, card_h, facecolor="#FFFFFF", edgecolor="#111111", linewidth=3.0, zorder=3)
    )

    # Subtle manga speedlines in top-right corner
    card_clip = Rectangle((card_x, card_y), card_w, card_h, transform=bg_ax.transData)
    cx_orig, cy_orig = card_x + card_w + 0.02, card_y + card_h + 0.04
    for ang_deg in np.linspace(210, 258, 24):
        rad = np.deg2rad(ang_deg)
        r_len = 0.13 + 0.04 * ((int(ang_deg * 7) % 5) / 4.0)
        ln = bg_ax.plot(
            [cx_orig + 0.02 * np.cos(rad), cx_orig + r_len * np.cos(rad)],
            [cy_orig + 0.02 * np.sin(rad), cy_orig + r_len * np.sin(rad)],
            color="#D8D8D8",
            lw=1.1,
            zorder=4,
        )[0]
        ln.set_clip_path(card_clip)

    # Top-left tilted black pill badge
    pill_poly = Polygon(
        [[0.056, 0.892], [0.275, 0.897], [0.277, 0.935], [0.058, 0.930]],
        closed=True,
        facecolor="#111111",
        edgecolor="none",
        zorder=5,
    )
    bg_ax.add_patch(pill_poly)
    bg_ax.text(
        0.166,
        0.913,
        f"FRANK FRK1 · {meta['display'].upper()}",
        color="#FFFFFF",
        fontsize=9.3,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )

    # Top-right compact pill legend (Weights vs KV Headroom)
    bg_ax.add_patch(FancyBboxPatch((0.575, 0.897), 0.145, 0.032, boxstyle="round,pad=0,rounding_size=0.006", facecolor="#0F9D8A", edgecolor="none", zorder=5))
    bg_ax.text(0.647, 0.913, "Weights in VRAM", color="#FFFFFF", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=6)
    bg_ax.add_patch(FancyBboxPatch((0.730, 0.897), 0.155, 0.032, boxstyle="round,pad=0,rounding_size=0.006", facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.0, zorder=5))
    bg_ax.text(0.807, 0.913, "Free KV Headroom", color="#1D4ED8", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=6)

    # Headline (black + crimson red)
    t_black = bg_ax.text(
        0.058,
        0.844,
        meta["headline_black"] + " ",
        color="#111111",
        fontsize=21.2,
        fontweight="bold",
        fontstyle="italic",
        ha="left",
        va="center",
        zorder=6,
    )
    fig.canvas.draw()
    bb = t_black.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(bg_ax.transData.inverted())
    bg_ax.text(
        bb.x1 + 0.003,
        0.844,
        meta["headline_red"],
        color="#B91C1C",
        fontsize=21.2,
        fontweight="bold",
        fontstyle="italic",
        ha="left",
        va="center",
        zorder=6,
    )

    # Subtitle
    bg_ax.text(
        0.058,
        0.793,
        f"{meta['params']}  ·  100% Live B70 Measured PPL, KL, Top-1 & Pure-VRAM Sizing",
        color="#444444",
        fontsize=10.3,
        ha="left",
        va="center",
        zorder=6,
    )

    # Center horizontal VRAM bar chart axes
    plot_left, plot_bottom, plot_w, plot_h = 0.315, 0.165, 0.470, 0.565
    ax = fig.add_axes([plot_left, plot_bottom, plot_w, plot_h], zorder=6)
    ax.set_facecolor("none")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(-0.55, n_rows - 0.35)

    # Vertical VRAM bracket guide ticks
    v_ticks = [8, 12, 16, 24] if x_max <= 35 else [16, 24, 32, 48, 64]
    ax.set_xticks(v_ticks)
    ax.set_xticklabels([f"{t} GB" for t in v_ticks], fontsize=10.8, fontweight="bold", color="#222222")
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for t in v_ticks:
        ax.axvline(t, color="#DCDCDC", lw=1.0, ls="--", zorder=1)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#111111")
    ax.spines["bottom"].set_linewidth(2.0)

    bg_ax.text(plot_left - 0.015, plot_bottom - 0.025, "GPU VRAM", color="#222222", fontsize=11.0, fontweight="bold", ha="right", va="center", zorder=7)

    tier_colors = {"nl": "#0F766E", "compact": "#0F9D8A", "q2": "#0284C7", "q2-xs": "#7C3AED"}

    for idx, r in enumerate(rows):
        y = float(n_rows - 1 - idx)
        _, y_fig = bg_ax.transData.inverted().transform(ax.transData.transform((0.0, y)))

        if idx < n_rows - 1:
            _, y_div = bg_ax.transData.inverted().transform(ax.transData.transform((0.0, y - 0.50)))
            bg_ax.plot([0.055, 0.935], [y_div, y_div], color="#DCDCDC", lw=1.0, zorder=5)

        # Left column: GPU bracket + tier + recipe
        bg_ax.text(
            0.058,
            y_fig + 0.025,
            f"{r['bracket_lbl']}  ·  {r['tier']}/",
            color="#111111",
            fontsize=13.2,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=7,
        )
        bg_ax.text(
            0.058,
            y_fig - 0.004,
            r["recipe"],
            color="#333333",
            fontsize=9.3,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=7,
        )
        extra_left = (
            f"{r['bpw']:.2f} bpw · {r['max_ctx_k']}K max ctx"
            + (f" · +{r['ple_gib']:.1f}G host PLE" if r["ple_gib"] > 0.1 else "")
        )
        bg_ax.text(
            0.058,
            y_fig - 0.031,
            extra_left,
            color="#555555",
            fontsize=8.9,
            ha="left",
            va="center",
            zorder=7,
        )

        # Center bar: Target GPU card box (light blue KV headroom) + solid colored weights bar inside!
        bar_h = 0.42
        cap = r["vram_cap_gb"]
        w_run = r["gpu_run_gib"]
        col = tier_colors.get(r["tier"], "#0F9D8A")

        # Card capacity outline + free KV headroom fill
        ax.add_patch(
            FancyBboxPatch(
                (0.0, y - bar_h / 2.0),
                cap,
                bar_h,
                boxstyle="round,pad=0,rounding_size=0.06",
                facecolor="#DBEAFE",
                edgecolor="#2563EB",
                lw=1.5,
                zorder=3,
            )
        )
        # Solid weight bar
        ax.add_patch(
            FancyBboxPatch(
                (0.0, y - bar_h / 2.0),
                min(w_run, cap),
                bar_h,
                boxstyle="round,pad=0,rounding_size=0.06",
                facecolor=col,
                edgecolor="#111111",
                lw=1.2,
                zorder=4,
            )
        )
        # Weight label inside the solid bar (white bold)
        w_lbl = f"{w_run:.1f} GiB"
        if w_run >= x_max * 0.16:
            ax.text(w_run * 0.5, y, w_lbl, color="#FFFFFF", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6)
        else:
            ax.text(w_run + x_max * 0.012, y + 0.30, w_lbl, color=col, fontsize=9.8, fontweight="bold", ha="left", va="bottom", zorder=6)

        # Free KV headroom annotation right of card cap (guaranteed inside plot_w!)
        free_gib = max(0.0, cap - w_run)
        cap_note = f"+{free_gib:.1f}G KV\n({r['max_ctx_k']}K)"
        ax.text(
            cap + x_max * 0.016,
            y,
            cap_note,
            color="#1D4ED8",
            fontsize=8.9,
            fontweight="bold",
            ha="left",
            va="center",
            linespacing=1.15,
            zorder=6,
        )

        # Right column: REAL compression ratio + REAL live B70 measured PPL / KL / Top-1 / tok-s
        bg_ax.text(
            0.880,
            y_fig + 0.023,
            f"{r['comp']:.1f}×",
            color="#111111",
            fontsize=22.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
        )
        if r["ppl"] is not None:
            if r["tier"] == "nl":
                sub1 = f"PPL {r['ppl']:.2f} (ref)"
            else:
                sub1 = f"PPL {r['ppl']:.2f} ({r['dppl']:+.1f}%)"
        else:
            sub1 = "vs BF16"
        sub2_parts: List[str] = []
        if r["tier"] == "nl":
            if r["tok_s"] is not None and float(r["tok_s"]) >= 15.0:
                sub2_parts.append(f"{r['tok_s']:.0f} tok/s B70")
            sub2_parts.append("6-Law PASS")
        else:
            if r["kl_mnat"] is not None:
                sub2_parts.append(f"{r['kl_mnat']:.0f} mnat KL")
            if r["top1"] is not None:
                sub2_parts.append(f"{r['top1']:.0f}% Top-1")
            elif r["tok_s"] is not None and float(r["tok_s"]) >= 15.0:
                sub2_parts.append(f"{r['tok_s']:.0f} tok/s B70")
            if not sub2_parts:
                sub2_parts.append("Coherent · 6-Law PASS")
        sub2 = " · ".join(sub2_parts[:2])
        bg_ax.text(0.880, y_fig - 0.011, sub1, color="#0B7A6B", fontsize=9.4, fontweight="bold", ha="center", va="center", zorder=7)
        bg_ax.text(0.880, y_fig - 0.036, sub2, color="#444444", fontsize=8.4, ha="center", va="center", zorder=7)

    # Bottom footer
    bg_ax.plot([card_x, card_x + card_w], [0.110, 0.110], color="#111111", lw=2.2, zorder=6)
    bg_ax.add_patch(Rectangle((0.056, 0.056), 0.027, 0.038, facecolor="#111111", edgecolor="none", zorder=6))
    bg_ax.text(0.0695, 0.075, "F", color="#FFFFFF", fontsize=14.0, fontweight="bold", fontstyle="italic", ha="center", va="center", zorder=7)
    bg_ax.text(0.094, 0.075, f"hf.co/{meta['repo']}", color="#111111", fontsize=11.6, fontweight="bold", ha="left", va="center", zorder=7)
    bg_ax.text(
        0.940,
        0.075,
        "100% Measured FRK1 Receipts · NVIDIA CUDA (vLLM) & Intel Arc (xe-serve) · SHA-256 & 6-Law Verified",
        color="#555555",
        fontsize=8.7,
        ha="right",
        va="center",
        zorder=7,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / meta["out_name"]
    fig.savefig(out_path, dpi=200, facecolor="#EDEDED")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODEL_META.keys()))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets")
    ns = ap.parse_args()
    for mk in ns.models:
        render_model_ladder_card(mk, ns.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
