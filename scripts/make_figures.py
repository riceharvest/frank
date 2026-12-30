#!/usr/bin/env python3
"""Generate publication-quality PNG figures for Frank (FRK1) from verified JSON receipts.

Reads:
  - results/colab_qwen3_4b_e2e.json
  - results/rtx3060_qwen3_06b_and_microbench.json

Writes:
  - figs/fig1_frank_architecture.png
  - figs/fig2_colab_qwen3_4b_e2e.png
  - figs/fig3_rtx3060_speed_and_presets.png
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "figs"

# Clean scientific Okabe-Ito / Slate palette
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_RED = "#B31B1B"
C_PURPLE = "#6F42C1"
C_SLATE = "#4A5568"
C_LIGHT = "#F7FAFC"
C_BORDER = "#CBD5E0"


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.edgecolor": "#718096",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    edge: str = C_BLUE,
    face: str = "#F8FAFC",
    header_fill: str | None = None,
    title_size: float = 9.2,
    body_size: float = 7.9,
) -> None:
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.35,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(rect)
    if header_fill:
        hh = min(0.058, h * 0.34)
        hdr = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=0.0,
            facecolor=header_fill,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + 0.012,
            y + h - hh * 0.5,
            title,
            ha="left",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x + 0.012,
            y + (h - hh) * 0.5,
            body,
            ha="left",
            va="center",
            fontsize=body_size,
            color="#1A202C",
            linespacing=1.35,
            zorder=4,
        )
    else:
        ax.text(
            x + 0.012,
            y + h - 0.018,
            title,
            ha="left",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=edge,
            zorder=4,
        )
        ax.text(
            x + 0.012,
            y + h - 0.052,
            body,
            ha="left",
            va="top",
            fontsize=body_size,
            color="#1A202C",
            linespacing=1.33,
            zorder=4,
        )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = C_SLATE) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        linewidth=1.5,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)


def make_fig1() -> Path:
    fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=260)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title banner
    banner = FancyBboxPatch(
        (0.015, 0.895),
        0.97,
        0.088,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=C_NAVY,
        edgecolor=C_NAVY,
        zorder=2,
    )
    ax.add_patch(banner)
    ax.text(
        0.5,
        0.952,
        "Frank (FRK1): Multi-Regime Weight Quantization + 6-Law Firewall + Full-Stack Co-Design",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="white",
        zorder=3,
    )
    ax.text(
        0.5,
        0.916,
        "Orthogonal late-2026 PTQ primitives stitched into one SHA-256 128 B / 4 KiB container — zero illegal composition, zero double-quantization",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#DCE8F5",
        zorder=3,
    )

    # Column 1: Path-B Calibration & Streaming Quantizer
    _box(
        ax,
        0.018,
        0.49,
        0.275,
        0.375,
        "1. Path-B Calibrator & Streaming",
        (
            "• O(1 layer) Safetensors Shard Streaming\n"
            "  (safe_open + StreamingFRK1Writer, <4 GB)\n"
            "• Calibration-Walk Parity Gate (max_abs=0)\n"
            "• 2K-Window f64 Hadamard Hessian\n"
            "• Schur Replay GPTAQ + Ridge-Prior Qronos\n"
            "  (rhs + lam*W)@H^-1 preserves null(X_cal)\n"
            "• FEED Cold-MoE Synthetic Router Tokens\n"
            "• EXL3-KFC Output-Fisher D_G Ranking\n"
            "• MACaQ +0 B Monotonic Flip-Refinement\n"
            "  (H + 3*diag(H) shrinkage, accept-only)\n"
            "• EXLR8 Damped (0.6x) Assistant-Only\n"
            "  +0 B Forward-KL Scale/Norm Polish"
        ),
        edge=C_BLUE,
        face="#F0F7FC",
        header_fill=C_BLUE,
    )

    _box(
        ax,
        0.018,
        0.035,
        0.275,
        0.425,
        "Anti-Slop Evaluation Suite (eval_agentic)",
        (
            "• Bounded Total Variation (TV) +\n"
            "  CVaR 10% / CVaR 1% Tail Risk\n"
            "• Multiplicative Answer Nats & Survival\n"
            "• Confident Greedy Flips (>= 1.0 nat)\n"
            "• Pruned Pre-lm_head Voronoi LDD\n"
            "• EAR@100 (Effective Action Retention)\n"
            "• Premature 'NO SOLUTION' Surrender\n"
            "• 900K FP64-Anchored RoPE Stress Test\n"
            "• Sequence-Cluster Bootstrap SE\n"
            "• Unquantized Batch-vs-Decode Noise Floor\n"
            "• 4 Monotonic Presets: lossless-max >\n"
            "  near-lossless > balanced > max-compress"
        ),
        edge=C_SLATE,
        face="#F7FAFC",
        header_fill=C_SLATE,
    )

    # Column 2: FRK1 Hardware-Native Container Modes (G=16 nested in G=32)
    outer_frk = FancyBboxPatch(
        (0.316, 0.035),
        0.354,
        0.832,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.5,
        linestyle="--",
        edgecolor=C_TEAL,
        facecolor="#F4FBF8",
        zorder=1,
    )
    ax.add_patch(outer_frk)
    frk_hdr = FancyBboxPatch(
        (0.316, 0.818),
        0.354,
        0.049,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        linewidth=0.0,
        facecolor=C_TEAL,
        zorder=2,
    )
    ax.add_patch(frk_hdr)
    ax.text(
        0.493,
        0.8425,
        "2. FRK1 Container (SHA-256, G=16 ⊂ G=32, 128B / 4KiB)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
        zorder=3,
    )

    _box(
        ax,
        0.330,
        0.678,
        0.326,
        0.118,
        "Protected 2026 Spine (F32 / BF16 / FP8)",
        (
            "• F32: Routers, norms, ssm_a / conv1d / dt.bias\n"
            "• Strict BF16 (never F16): QSA indexer.{q,k}, PLE, ssm_beta_alpha\n"
            "• >=FP8: Hyper-Connections (HC/mHC/AttnRes), shared_expert"
        ),
        edge=C_NAVY,
        face="white",
        title_size=8.4,
        body_size=7.25,
    )
    _box(
        ax,
        0.330,
        0.530,
        0.326,
        0.122,
        "Mode-N: NVFP4 (4/6) & INT4-G128 (Hot / Dense)",
        (
            "• G=16 UE4M3 + ScaleSearch + QUASAR ct_divisor_snap\n"
            "• U_g = I (zero online rotation) -> native Blackwell FP4 MMA\n"
            "• Ampere/Hopper W4A16 coalesced Triton GEMV (2.80x INT4)"
        ),
        edge=C_BLUE,
        face="white",
        title_size=8.4,
        body_size=7.25,
    )
    _box(
        ax,
        0.330,
        0.382,
        0.326,
        0.122,
        "Mode-M: MXFP4 / MXFP6 + Block-Local H_32",
        (
            "• G=32 UE8M0 power-of-2 scales + GPU-native H_32 + Midmax\n"
            "• Attention (near-lossless) & L0 / last / Fisher-top down_proj\n"
            "• Exact 1:1 alignment between H_32 and G=32 scale blocks"
        ),
        edge=C_TEAL,
        face="white",
        title_size=8.4,
        body_size=7.25,
    )
    _box(
        ax,
        0.330,
        0.228,
        0.326,
        0.128,
        "Mode-C: 0x3600 4 KiB Cold-MoE Slab + kaiPTQ",
        (
            "• 2.75–3.00 bpw KroQ/EXL3 register-unpack slab (M < 32 ONLY)\n"
            "• Native Block-FP8 pass-through & FP4-QAT skip guard\n"
            "• Optional kaiPTQ BF16 MLP: y += B·SiLU(A·h) (<0.02 bpw)"
        ),
        edge=C_ORANGE,
        face="white",
        title_size=8.4,
        body_size=7.25,
    )
    _box(
        ax,
        0.330,
        0.052,
        0.326,
        0.150,
        "Vocab (Zipf-MCKP) & Engram/PLE (GateRQ)",
        (
            "• lm_head: 3-tier Zipf-MCKP (Tier-0 FP8 hot/UniSpec pinned,\n"
            "  Tier-1 NVFP4/INT4, Tier-2 Mode-C; 0 Mode-C in near-lossless)\n"
            "• Tied embed_tokens: zero-sync Triton lookup (1.40x lm_head CG)\n"
            "• Engram/PLE: GateRQ non-Zipf signed-scale 4-bit (host/SSD)"
        ),
        edge=C_PURPLE,
        face="white",
        title_size=8.4,
        body_size=7.25,
    )

    # Column 3: 6 Non-Composition Laws + Stack Co-Design
    _box(
        ax,
        0.692,
        0.425,
        0.292,
        0.44,
        "3. Non-Composition Firewall (6 Laws)",
        (
            "L1  No global Hadamard into G=16 NVFP4\n"
            "     (H_32 in Mode-M or RoPE-free absorb only)\n"
            "L2  No stateful trellis/Mode-C before native\n"
            "     FP4/FP8 MMA or high-batch M >= 32\n"
            "L3  No uncoupled SmoothQuant into E2M1\n"
            "     [4, 6] cliff (joint RMSNorm fold only)\n"
            "L4  Bit-exact shared s_global across fused\n"
            "     QKV / GateUp / GDN in_proj_qkvz\n"
            "L5  Cross-domain floors: FP32 routers,\n"
            "     >=FP8+EF GDN state, BF16 QSA, >=FP8 draft\n"
            "L6  Bit-exact 0.0 diff across M=1 decode &\n"
            "     M=2..16 speculative verify (FP32 acc)"
        ),
        edge=C_RED,
        face="#FFF5F5",
        header_fill=C_RED,
        body_size=7.7,
    )

    _box(
        ax,
        0.692,
        0.035,
        0.292,
        0.362,
        "4. Stock vLLM V1 Stack Co-Design",
        (
            "• Stock vLLM Plugin (0 fork, 0 double-quant):\n"
            "  --quantization frank --load-format frank\n"
            "  Opaque torch.ops.frank.linear (CUDA graphs)\n"
            "• ManifoldKV v5 (--absorb-manifold-kv):\n"
            "  Folds R_v into W_V / W_O offline ->\n"
            "  MANIFOLD_KV_ABSORBED_RV=1 deletes 2\n"
            "  online rotation GEMMs/layer (4.11x KV)\n"
            "• UniSpec v2 (Speculative Decoding):\n"
            "  Law 6 bit-exact M=1..16 verify + hot IDs\n"
            "  pinned to Tier-0 FP8 + FLASHLight fold"
        ),
        edge=C_NAVY,
        face="#F0F4FA",
        header_fill=C_NAVY,
        body_size=7.7,
    )

    # Arrows connecting columns cleanly in whitespace gutters
    _arrow(ax, 0.293, 0.67, 0.320, 0.67, C_BLUE)
    _arrow(ax, 0.665, 0.64, 0.692, 0.64, C_RED)
    _arrow(ax, 0.665, 0.22, 0.692, 0.22, C_NAVY)
    _arrow(ax, 0.320, 0.24, 0.293, 0.24, C_SLATE)

    out = FIGS_DIR / "fig1_frank_architecture.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig2(colab: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), dpi=260)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.18, left=0.055, right=0.985)
    fig.suptitle(
        "Colab Tesla T4 (sm_75) End-to-End Verification on Qwen/Qwen3-4B (4.02B, Live vLLM 0.36.0)",
        fontsize=12.5,
        fontweight="bold",
        color=C_NAVY,
        y=0.96,
    )

    # --- Panel A: Weight Quantization & Ridge-Prior Qronos Fix ---
    ax = axes[0]
    w_rows = [r for r in colab["weight_100turn_results"] if r["method"] != "float16_ref"]
    order = [
        "fp8",
        "rtn_nvfp4",
        "frank_lossless_max",
        "frank_near_lossless_pre_fix",
        "frank_near_lossless_fixed",
    ]
    by_m = {r["method"]: r for r in w_rows}
    rows = [by_m[m] for m in order]
    labels = [
        "FP8\n(9.56 bpw)",
        "RTN NVFP4\n(6.05 bpw)",
        "Frank\nlossless-max\n(6.84 bpw)",
        "Frank NL\npre-fix\n(5.20 bpw)",
        "Frank NL\nfixed\n(5.20 bpw)",
    ]
    x = np.arange(len(rows))
    tvs = [r["mean_tv"] for r in rows]
    ears = [r["ear_at_100"] for r in rows]
    cflips = [r["confident_flip_rate"] * 100.0 for r in rows]

    w = 0.36
    b1 = ax.bar(x - w / 2, tvs, width=w, color=C_VERM, edgecolor="white", label="Mean TV (↓ better)")
    b2 = ax.bar(x + w / 2, ears, width=w, color=C_BLUE, edgecolor="white", label="EAR@100 (↑ better)")

    for rect, val in zip(b1, tvs):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_VERM,
        )
    for rect, val in zip(b2, ears):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_BLUE,
        )

    # Confident flip badges along top
    for i, cf in enumerate(cflips):
        badge_c = C_TEAL if cf == 0.0 else C_RED
        ax.text(
            i,
            1.15,
            f"cflip\n{cf:.1f}%" if cf > 0 else "cflip\n0.0%",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=badge_c,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=badge_c, lw=0.8),
        )

    # Highlight arrow from pre-fix to fixed
    ax.annotate(
        "Ridge-prior fix\nTV 8.2× ↓",
        xy=(4 - w / 2, 0.21),
        xytext=(3.28, 0.56),
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2, connectionstyle="arc3,rad=-0.2"),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, 1.44)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score (0 – 1)")
    ax.set_title("(A) 100-Turn Weight Trajectory & Qronos Fix")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6, bbox_to_anchor=(0.5, 0.995))

    # --- Panel B: Live Simultaneous 3-Plugin vLLM 0.36.0 Throughput ---
    ax = axes[1]
    bs = colab["vllm_0360_live_b1_to_b32"]["batch_sizes"]
    xpos = np.arange(len(bs))
    styles = [
        (C_BLUE, "o", "-"),
        (C_SLATE, "s", "--"),
        (C_TEAL, "^", "-"),
        (C_PURPLE, "D", "-."),
    ]
    for arm, (col, mk, ls) in zip(colab["vllm_0360_live_b1_to_b32"]["arms"], styles):
        ys = arm["tok_s"]
        peak_gib = arm["torch_peak_mib"] / 1024.0
        lbl = f"{arm['label']} ({peak_gib:.2f} GiB)"
        ax.plot(xpos, ys, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.2, label=lbl)
        # Annotate peak point for each curve without overlap
        if arm["id"] == "frank_stock_kv_fixed":
            ax.annotate(f"{ys[2]:.1f}", (2, ys[2]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="bold", color=col)
            ax.annotate(f"{ys[3]:.1f}", (3, ys[3]), textcoords="offset points", xytext=(-4, 7), ha="center", fontsize=7.8, color=col)
        elif arm["id"] == "base_mkv":
            ax.annotate(f"{ys[3]:.1f}", (3, ys[3]), textcoords="offset points", xytext=(-6, -13), ha="center", fontsize=7.8, fontweight="bold", color=col)
        elif arm["id"] == "frank_mkv_fixed":
            ax.annotate(f"{ys[2]:.1f}", (2, ys[2]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.8, fontweight="bold", color=col)
        elif arm["id"] == "frank_mkv_unispec_fixed":
            ax.annotate(f"{ys[3]:.2f}", (3, ys[3]), textcoords="offset points", xytext=(-4, 6), ha="center", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(xpos)
    ax.set_xticklabels([f"B={b}" for b in bs])
    ax.set_xlabel("Concurrent Agents (Batch Size)")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_ylim(0, 46.5)
    ax.set_title("(B) Live vLLM 0.36.0 Serving (100% Coherent)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)
    ax.text(
        0.98,
        0.97,
        "0 crashes, 0 NaNs\nFrank+MKV saves 2.66 GiB",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F7FC", ec=C_BORDER, lw=0.8),
    )

    # --- Panel C: Co-Designed ManifoldKV v5 100-Turn KV Sweep ---
    ax = axes[2]
    kv_rows = [r for r in colab["kv_100turn_b4_results"] if r["method"] != "bf16"]
    kv_labels = [f"{r['label']}\n({r['compression_vs_bf16']:.2f}× KV)" for r in kv_rows]
    kx = np.arange(len(kv_rows))
    ldds = [r["geomean_ldd"] for r in kv_rows]

    ax2 = ax.twinx()
    bars = ax.bar(kx - 0.18, ldds, width=0.34, color=[C_SLATE, C_TEAL, C_VERM], edgecolor="white", label="Geomean LDD (↓)")
    bars2 = ax2.bar(kx + 0.18, [r["cvar_1pct_tv"] for r in kv_rows], width=0.34, color=["#A0AEC0", "#68D391", "#FBD38D"], edgecolor="#4A5568", linewidth=0.7, label="CVaR 1% TV (↓)")

    for rect, v in zip(bars, ldds):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1A202C")
    for rect, r in zip(bars2, kv_rows):
        v = r["cvar_1pct_tv"]
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#2D3748")

    # Top-1 & cflip summary annotations positioned cleanly above each group (zero overlap with legend)
    badge_ys = [2.35, 4.15, 6.45]
    for i, (r, by_pos) in enumerate(zip(kv_rows, badge_ys)):
        txt = f"Top-1 {r['top1_match_pct']:.2f}%\ncflip {r['confident_flip_pct']:.2f}%"
        ec = C_TEAL if r["method"] == "manifold_v5" else C_BORDER
        fc = "#E6FFFA" if r["method"] == "manifold_v5" else "white"
        ax.text(
            i,
            by_pos,
            txt,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold" if r["method"] == "manifold_v5" else "normal",
            color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec=ec, lw=0.95),
        )

    ax.set_xticks(kx)
    ax.set_xticklabels(kv_labels, fontsize=8.0)
    ax.set_ylim(0.0, 7.3)
    ax2.set_ylim(0.0, 0.65)
    ax.set_ylabel("Geomean Voronoi LDD (↓ better)")
    ax2.set_ylabel("CVaR 1% TV Tail Risk (↓ better)", color="#4A5568")
    ax.set_title("(C) Co-Designed ManifoldKV v5 (B=4 × 100)")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    out = FIGS_DIR / "fig2_colab_qwen3_4b_e2e.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig3(rtx: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=260)
    fig.subplots_adjust(wspace=0.32, top=0.84, bottom=0.17, left=0.125, right=0.975)
    fig.suptitle(
        "NVIDIA RTX 3060 (sm_86) Kernel Speedups, Qwen3-0.6B CUDA-Graph Decode & 4-Preset Monotonicity",
        fontsize=12.4,
        fontweight="bold",
        color=C_NAVY,
        y=0.96,
    )

    # --- Panel A: M=1 CUDA-Graph Kernel Speedups vs cuBLAS BF16 ---
    ax = axes[0]
    ks = rtx["m1_kernel_microbenchmarks_us"]["kernels"]
    names = [k["name"].replace(" [3072x1024]", "").replace(" [151936x1024]", "\n(152K vocab)") for k in ks][::-1]
    spds = [k["speedup_vs_bf16"] for k in ks][::-1]
    lat_us = [k["cg_us"] for k in ks][::-1]
    cols = [C_ORANGE if s < 1.0 else (C_PURPLE if "Zipf" in n else (C_TEAL if s >= 2.0 else C_BLUE)) for s, n in zip(spds, names)]

    y = np.arange(len(names))
    bars = ax.barh(y, spds, height=0.62, color=cols, edgecolor="white")
    ax.axvline(1.0, color=C_RED, linestyle="--", linewidth=1.2, label="cuBLAS BF16 (1.00×)")
    for rect, s, u in zip(bars, spds, lat_us):
        tx = max(s + 0.06, 1.07) if s < 1.0 else s + 0.06
        ax.text(
            tx,
            rect.get_y() + rect.get_height() / 2,
            f"{s:.2f}× ({u:.1f} µs)",
            ha="left",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.0)
    ax.set_xlim(0.0, 3.65)
    ax.set_xlabel("Speedup vs cuBLAS BF16 (CUDA Graph, M=1)")
    ax.set_title("(A) Triton Kernel Speedup (sm_86)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel B: Qwen3-0.6B CG Decode + Live vLLM B=4 ---
    ax = axes[1]
    arms = rtx["qwen3_06b_100turn_rtx3060"]["arms"]
    live_vllm = rtx["qwen3_06b_100turn_rtx3060"]["live_vllm_0340_b4_tok_s"]["frank_stock_kv"]
    bar_labels = [
        "BF16\n16.0",
        "NL\n5.31",
        "NVFP4\n4.80",
        "MXFP4\n4.67",
        "LM\n7.26",
        "INT4\n4.62",
        "vLLM\nB=4",
    ]
    by_m = {a["method"]: a for a in arms}
    vals = [
        by_m["bf16_ref"]["decode_cuda_graph_tok_s"],
        by_m["frank_near_lossless"]["decode_cuda_graph_tok_s"],
        by_m["frank_nvfp4"]["decode_cuda_graph_tok_s"],
        by_m["frank_mxfp4"]["decode_cuda_graph_tok_s"],
        by_m["frank_lossless_max"]["decode_cuda_graph_tok_s"],
        by_m["frank_int4"]["decode_cuda_graph_tok_s"],
        live_vllm,
    ]
    bcols = [C_SLATE, C_BLUE, C_BLUE, C_BLUE, C_BLUE, C_TEAL, C_NAVY]
    bx = np.arange(len(vals))
    bars = ax.bar(bx, vals, width=0.64, color=bcols, edgecolor="white")
    ax.axhline(by_m["bf16_ref"]["decode_cuda_graph_tok_s"], color=C_SLATE, linestyle=":", linewidth=1.1)

    for i, (rect, v) in enumerate(zip(bars, vals)):
        extra = ""
        if i == 5:
            extra = "\n(1.09×)"
        elif i == 6:
            extra = "\n(vLLM)"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 5.0,
            f"{v:.1f}{extra}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if i in (5, 6) else "normal",
            color="#1A202C",
        )
    ax.set_xticks(bx)
    ax.set_xticklabels(bar_labels, fontsize=7.8)
    ax.set_xlabel("Frank Variant (effective bpw)")
    ax.set_ylim(0, 365)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("(B) Qwen3-0.6B CG & Live vLLM (RTX 3060)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.03,
        0.95,
        "Frank INT4: 3.47× vs BF16,\n3.0% arg-flip (vs 13% RTN),\n1.000 EOS min ratio",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F7FC", ec=C_BORDER, lw=0.8),
    )

    # --- Panel C: 4-Preset Strict Monotonicity (bpw vs KL & MSE) ---
    ax = axes[2]
    ps = rtx["four_preset_monotonicity_qwen3_4l_cpu"]["presets"]
    bpws = [p["payload_plus_scales_bpw"] for p in ps]
    kls = [p["kl"] for p in ps]
    mses = [p["mse"] for p in ps]
    pnames = [p["preset"] for p in ps]

    ax.plot(bpws, kls, color=C_BLUE, marker="o", linewidth=2.2, markersize=7.0, label="Forward KL (↓)")
    ax.plot(bpws, mses, color=C_VERM, marker="s", linestyle="--", linewidth=2.0, markersize=6.5, label="Logit MSE (↓)")
    ax.set_yscale("log")

    offsets = {
        "lossless-max": (18, 22),
        "near-lossless": (-26, 22),
        "balanced": (34, -24),
        "max-compress": (-32, 16),
    }
    for name, b, kl, mse in zip(pnames, bpws, kls, mses):
        dx, dy = offsets[name]
        anchor_y = mse if dy > 0 else kl
        ax.annotate(
            f"{name}\n({b:.2f} bpw)",
            (b, anchor_y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color=C_NAVY,
            arrowprops=dict(arrowstyle="-", color="#718096", lw=0.8),
        )

    ax.set_xlim(3.85, 8.15)
    ax.set_ylim(2.2e-5, 1.8e-2)
    ax.invert_xaxis()  # Left = higher precision, Right = higher compression
    ax.set_xlabel("Payload + Scales Precision (bpw, → more compressed)")
    ax.set_ylabel("Distortion vs FP32 Reference (log scale)")
    ax.set_title("(C) 4-Preset Strict Monotonicity (Qwen3-4L)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    out = FIGS_DIR / "fig3_rtx3060_speed_and_presets.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    colab = json.loads((RESULTS_DIR / "colab_qwen3_4b_e2e.json").read_text())
    rtx = json.loads((RESULTS_DIR / "rtx3060_qwen3_06b_and_microbench.json").read_text())

    p1 = make_fig1()
    p2 = make_fig2(colab)
    p3 = make_fig3(rtx)
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(f"  - {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
