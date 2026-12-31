#!/usr/bin/env python3
"""Generate publication-grade scientific figures for Frank (FRK1) from verified 30B/35B JSON receipts.

Reads:
  - results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json
  - results/colab_l4_muse_glimmer_30b_e2e.json
  - results/colab_l4_qwen4_35b_a3b_e2e.json

Writes:
  - figs/fig1_pareto_frontier.png
  - figs/fig2_tail_risk_and_svd.png
  - figs/fig3_systems_and_memory.png
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "figs"

# High-contrast scientific journal palette (clean white canvas, deep ink, Okabe-Ito-inspired)
C_FRANK = "#0052CC"     # Electric cobalt — Frank primary
C_TEAL = "#00875A"      # Deep emerald — Frank secondary / Marlin / ManifoldKV
C_VIOLET = "#6554C0"    # Indigo — Qwen4 / PLE / MXFP4
C_AMBER = "#D97706"     # Warm amber — AWQ / intermediate
C_RED = "#DE350B"       # Vermilion — Law violations / uniform RTN / OOM wall
C_INK = "#0F172A"       # Crisp dark ink
C_SLATE = "#475569"     # Secondary text
C_MUTED = "#94A3B8"     # Reference lines / minor labels
C_GRID = "#E2E8F0"      # Crisp hairline grid


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.labelweight": "medium",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.edgecolor": "#64748B",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.65,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })


def _clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748B")
    ax.spines["bottom"].set_color("#64748B")


def make_fig1(m30: dict, m30_v2: dict, q4: dict) -> Path:
    """Hero 2-panel Pareto Frontier: (a) Dual-Model Rate-Distortion (Log-KL vs bpw), (b) Live vLLM Speed-Quality Pareto."""
    fig = plt.figure(figsize=(15.4, 5.45), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.25)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.14)

    # =========================================================================
    # Panel (a): Dual-Model Rate-Distortion Pareto Frontier (Log-Y KL vs bpw)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    _clean(ax)

    arms30 = {a["id"]: a for a in m30["exact_o1_layer_bf16_teacher_eval_6domain_1536tok"]["arms"]}
    v2_ev = m30_v2["eval_6domain"]
    v2_q = m30_v2["quantization"]
    q4a = q4["arms"]

    # Muse-Glimmer-1.5-30B points (bpw, kl_mnat)
    muse_fp8 = (8.00, arms30["fp8_row"]["mean_kl_mnat"])
    muse_frk2 = (v2_q["bpw_no_emb"], v2_ev["mean_kl_mnat"])          # (5.16, 8.21)
    muse_frk1 = (5.00, arms30["frank_near_lossless"]["mean_kl_mnat"]) # (5.00, 11.34)
    muse_rtn = (4.50, arms30["rtn_nvfp4"]["mean_kl_mnat"])            # (4.50, 15.56)
    muse_l1 = (4.50, arms30["law1_violation_h32_nvfp4"]["mean_kl_mnat"])  # (4.50, 17.91)
    muse_awq = (4.21, arms30["awq_w4a16"]["mean_kl_mnat"])            # (4.21, 19.80)
    muse_mx4 = (4.25, 46.53)                                           # uncal MXFP4+H32 ablation

    # Qwen4-35B-A3B points (bpw, kl_mnat)
    q4_fp8 = (q4a["fp8_row"]["bpw_no_emb"], q4a["fp8_row"]["eval_6domain"]["mean_kl_mnat"])           # (7.71, 23.06)
    q4_frk = (q4a["frank_near_lossless"]["bpw_no_emb"], q4a["frank_near_lossless"]["eval_6domain"]["mean_kl_mnat"])  # (4.55, 35.58)
    q4_rtn = (q4a["rtn_nvfp4_uniform"]["bpw_no_emb"], q4a["rtn_nvfp4_uniform"]["eval_6domain"]["mean_kl_mnat"])      # (4.32, 112.04)

    # Shaded Pareto hull for Muse-30B (FP8 -> Frank NL+SVD -> RTN)
    hull_x = [muse_rtn[0], muse_frk2[0], muse_fp8[0]]
    hull_y = [muse_rtn[1], muse_frk2[1], muse_fp8[1]]
    ax.plot(hull_x, hull_y, color=C_FRANK, linewidth=1.8, alpha=0.55, zorder=2)
    ax.fill_between([4.15, muse_frk2[0], muse_fp8[0]], [muse_awq[1], muse_frk2[1], muse_fp8[1]], [220, 220, 220],
                    color="#F8FAFC", alpha=0.55, zorder=0)

    # Qwen4-35B frontier line (FP8 -> Frank NL)
    ax.plot([q4_frk[0], q4_fp8[0]], [q4_frk[1], q4_fp8[1]], color=C_VIOLET, linewidth=1.8, linestyle="--", alpha=0.65, zorder=2)

    # Ablation upgrade arrow on Muse-30B (MXFP4 uncal -> Frank v1 -> Frank NL+SVD)
    ax.annotate("", xy=(muse_frk2[0] - 0.06, muse_frk2[1] * 1.12), xytext=(muse_mx4[0] + 0.08, muse_mx4[1] * 0.90),
                arrowprops=dict(arrowstyle="-|>", color=C_FRANK, lw=1.35, connectionstyle="arc3,rad=0.16"), zorder=3)
    ax.text(4.32, 30.5, "5.67× KL drop", fontsize=7.3, fontweight="bold", color=C_FRANK, ha="right", va="center")

    # Law-5 rescue arrow on Qwen4-35B (RTN NVFP4 -> Frank NL)
    ax.annotate("", xy=(q4_frk[0] - 0.03, q4_frk[1] * 1.14), xytext=(q4_rtn[0] + 0.04, q4_rtn[1] * 0.88),
                arrowprops=dict(arrowstyle="-|>", color=C_VIOLET, lw=1.45, connectionstyle="arc3,rad=-0.15"), zorder=3)
    ax.text(4.65, 72.0, "3.15× KL · 5.29× cflip\n(Law-5 spine + GateRQ)", fontsize=7.4, fontweight="bold", color=C_VIOLET, ha="left", va="center")

    # Plot Muse-30B points (circles)
    ax.scatter([muse_fp8[0]], [muse_fp8[1]], s=65, color=C_SLATE, marker="o", edgecolors="white", lw=0.9, zorder=5)
    ax.scatter([muse_frk2[0]], [muse_frk2[1]], s=155, color=C_FRANK, marker="*", edgecolors="white", lw=0.9, zorder=7)
    ax.scatter([muse_frk1[0]], [muse_frk1[1]], s=52, color="#60A5FA", marker="o", edgecolors="white", lw=0.8, zorder=5)
    ax.scatter([muse_rtn[0]], [muse_rtn[1]], s=58, color="#64748B", marker="o", edgecolors="white", lw=0.8, zorder=5)
    ax.scatter([muse_l1[0]], [muse_l1[1]], s=68, color=C_RED, marker="X", edgecolors="white", lw=0.7, zorder=6)
    ax.scatter([muse_awq[0]], [muse_awq[1]], s=72, color=C_AMBER, marker="s", edgecolors="white", lw=0.8, zorder=6)
    ax.scatter([muse_mx4[0]], [muse_mx4[1]], s=52, color=C_MUTED, marker="o", edgecolors="white", lw=0.8, zorder=5)

    # Plot Qwen4-35B-A3B points (diamonds)
    ax.scatter([q4_fp8[0]], [q4_fp8[1]], s=65, color=C_SLATE, marker="D", edgecolors="white", lw=0.8, zorder=5)
    ax.scatter([q4_frk[0]], [q4_frk[1]], s=135, color=C_VIOLET, marker="D", edgecolors="white", lw=1.0, zorder=7)
    ax.scatter([q4_rtn[0]], [q4_rtn[1]], s=75, color=C_RED, marker="D", edgecolors="white", lw=0.8, zorder=6)

    # Crisp non-overlapping labels
    ax.annotate("Muse FP8\n1.35 mnat (25.2 GB)", muse_fp8, xytext=(-8, 6), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=C_SLATE)
    ax.annotate("Muse Frank NL + SVD\n8.21 mnat · 0% cflip\n(16.2 GB · 2.41× vs AWQ)", muse_frk2,
                xytext=(12, -16), textcoords="offset points", ha="left", va="top",
                fontsize=7.9, fontweight="bold", color=C_FRANK,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_FRANK, lw=0.9))
    ax.annotate("v1 (11.3)", muse_frk1, xytext=(8, 2), textcoords="offset points", ha="left", va="center", fontsize=7.1, color="#3B82F6")
    ax.annotate("RTN NVFP4 (15.6)", muse_rtn, xytext=(-8, -10), textcoords="offset points", ha="right", va="top", fontsize=7.1, color=C_SLATE)
    ax.annotate("Law-1 Viol. (17.9)", muse_l1, xytext=(8, -1), textcoords="offset points", ha="left", va="center", fontsize=7.2, fontweight="bold", color=C_RED)
    ax.annotate("AWQ-W4 (19.8\nKIndex 84.4)", muse_awq, xytext=(-7, 2), textcoords="offset points", ha="right", va="center", fontsize=7.2, fontweight="bold", color=C_AMBER)
    ax.annotate("Uncal MXFP4 (46.5)", muse_mx4, xytext=(-4, 8), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color=C_SLATE)

    ax.annotate("Qwen4 FP8\n23.1 mnat (34.2 GB)", q4_fp8, xytext=(-8, 7), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=C_SLATE)
    ax.annotate("Qwen4 Frank NL\n35.6 mnat (20.1 GB)\n1.82 mnat @ 100-turn", q4_frk,
                xytext=(5.45, 36.5), ha="left", va="center",
                fontsize=7.7, fontweight="bold", color=C_VIOLET,
                arrowprops=dict(arrowstyle="-", color=C_VIOLET, lw=0.85, alpha=0.7),
                bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec=C_VIOLET, lw=0.9))
    ax.annotate("Qwen4 RTN NVFP4\n112.0 mnat (Law-5 Viol.)", q4_rtn,
                xytext=(10, 4), textcoords="offset points", ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=C_RED)

    ax.set_yscale("log")
    ax.set_xlim(3.45, 8.45)
    ax.set_ylim(0.95, 195.0)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("Effective Bits per Weight — Transformer Backbone (bpw, no_emb, ↓ smaller)")
    ax.set_ylabel("6-Domain Mean KL vs Exact BF16 Teacher (mnat, log scale, ↓ better)")
    ax.set_title("(a) Rate–Distortion Pareto Frontier: Dense 30B & Hybrid 35B MoE", loc="left", pad=10)

    leg_a = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_FRANK, markersize=10, label="Muse-Glimmer-1.5-30B (Dense)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_VIOLET, markersize=6.5, label="Qwen4-35B-A3B (256E MoE + GDN + QSA)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=C_RED, markersize=7, label="Law-1 / Law-5 Violation"),
    ]
    ax.legend(handles=leg_a, loc="lower left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)

    # =========================================================================
    # Panel (b): Live Stock vLLM 0.36.0 Speed–Quality Pareto on 1× 24 GB L4
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean(ax)

    # Theoretical L4 HBM-bandwidth iso-curve anchored to AWQ Marlin (4.21 bpw -> 214.61 tok/s)
    # Show bandwidth envelope across the quality range
    awq_kl, awq_tps = arms30["awq_w4a16"]["mean_kl_mnat"], 214.61
    frk2_kl, frk2_tps = v2_ev["mean_kl_mnat"], m30_v2["vllm_marlin_l4"]["throughput"]["B=16"]["tok_s"]
    frk1_kl, frk1_tps = arms30["frank_balanced_pathb"]["mean_kl_mnat"], 112.71
    bw_ceil_frk2 = awq_tps * (4.21 / v2_q["bpw_no_emb"])  # 175.1 tok/s

    # Shaded top-left ideal region & bottom OOM strip
    ax.axhspan(-12, 16, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axhline(16, color=C_RED, linestyle=":", linewidth=1.0, zorder=1)
    ax.text(24.2, 2.0, "24 GB L4 OOM Zone (Stock BF16 55.7 GB · FP8 30.5 GB)",
            fontsize=7.3, fontweight="bold", color=C_RED, ha="right", va="center")

    # Theoretical BW ceiling line for 5.16 bpw
    ax.axhline(bw_ceil_frk2, color=C_TEAL, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
    ax.text(24.2, bw_ceil_frk2 + 3.5, f"5.16 bpw L4 HBM Roofline ({bw_ceil_frk2:.0f} tok/s)",
            fontsize=7.3, color=C_TEAL, ha="right", va="bottom", fontweight="bold")

    # Curved upgrade arrow: Frank v1 Triton -> Frank NL Marlin PTX + SVD
    ax.annotate("", xy=(frk2_kl + 0.55, frk2_tps - 4.0), xytext=(frk1_kl - 0.35, frk1_tps + 4.5),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0, connectionstyle="arc3,rad=-0.22"), zorder=4)
    ax.text(14.8, 150.0, "+50% live tok/s · 2.56× lower KL\n(Marlin PTX + SVD Comp)",
            fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=C_TEAL, lw=0.85), zorder=6)

    # Plot live L4 points
    ax.scatter([0.17, 1.35], [2.0, 2.0], s=65, color=C_RED, marker="x", lw=2.0, zorder=5)
    ax.annotate("BF16\n(OOM)", (0.17, 2.0), xytext=(4, 15), textcoords="offset points", fontsize=7.0, color=C_RED, ha="left")
    ax.annotate("FP8\n(OOM)", (1.35, 2.0), xytext=(14, 15), textcoords="offset points", fontsize=7.0, color=C_RED, ha="left")

    ax.scatter([frk1_kl], [frk1_tps], s=85, color=C_MUTED, marker="^", edgecolors="white", lw=0.9, zorder=5)
    ax.scatter([awq_kl], [awq_tps], s=110, color=C_AMBER, marker="s", edgecolors="white", lw=1.0, zorder=6)
    ax.scatter([frk2_kl], [frk2_tps], s=210, color=C_FRANK, marker="*", edgecolors="white", lw=1.0, zorder=7)

    # Labels (strictly non-overlapping!)
    ax.annotate("Frank NL (Marlin PTX + SVD)\n169.5 tok/s · 8.21 mnat · 0% cflip\n~97% BW parity · 143s boot",
                (frk2_kl, frk2_tps), xytext=(1.2, 204.0),
                ha="left", va="center", fontsize=7.7, fontweight="bold", color=C_FRANK,
                arrowprops=dict(arrowstyle="-", color=C_FRANK, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec=C_FRANK, lw=1.0), zorder=7)
    ax.annotate("AWQ-W4A16 (Marlin)\n214.6 tok/s · 19.80 mnat\n0.16% cflip · 304s boot",
                (awq_kl, awq_tps), xytext=(-12, 2), textcoords="offset points",
                ha="right", va="center", fontsize=7.4, fontweight="bold", color=C_AMBER)
    ax.annotate("Frank v1 (Triton)\n112.7 tok/s · 21.05 mnat",
                (frk1_kl, frk1_tps), xytext=(-6, -15), textcoords="offset points",
                ha="right", va="top", fontsize=7.3, color=C_SLATE)

    # Corner indicator for ideal direction (ASCII-safe)
    ax.text(0.03, 0.96, "Ideal: Faster + Lower KL (top-left)", transform=ax.transAxes,
            fontsize=7.9, fontweight="bold", color=C_INK, va="top", ha="left")

    ax.set_xlim(-0.8, 24.8)
    ax.set_ylim(-12, 250)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("6-Domain Mean KL vs Exact BF16 Teacher (mnat, ← better)")
    ax.set_ylabel("Live Stock vLLM 0.36.0 B=16 Decode (tok/s, ↑ faster)")
    ax.set_title("(b) Speed–Quality Pareto on Single 24 GB L4 (Muse-30B)", loc="left", pad=10)

    out = FIGS_DIR / "fig1_pareto_frontier.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig2(m30: dict, m30_v2: dict, q4: dict) -> Path:
    """3-panel Tail-Risk & Agentic Survival: (a) KL Quantile Curves (Median->Mean->P99), (b) 100-Turn Drift vs CVaR1%, (c) Per-Layer SVD Error Curve."""
    fig = plt.figure(figsize=(15.8, 4.95), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 1.05, 1.00], wspace=0.27)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.16)

    arms30 = {a["id"]: a for a in m30["exact_o1_layer_bf16_teacher_eval_6domain_1536tok"]["arms"]}
    v2_ev = m30_v2["eval_6domain"]
    q4a = q4["arms"]

    # =========================================================================
    # Panel (a): KL Quantile Profile (Median -> Mean -> P99, Log-Y)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    _clean(ax)
    px = np.array([0, 1, 2])
    plabels = ["Median\n(50th pct)", "Mean\n(all 1,536 tok)", "Tail P99\n(worst 1%)"]

    series = [
        ("Muse: Frank NL + SVD", [v2_ev["median_kl_mnat"], v2_ev["mean_kl_mnat"], v2_ev["p99_kl_mnat"]], C_FRANK, "o", "-", 2.4),
        ("Muse: Law-1 Viol. (H32→FP4)", [arms30["law1_violation_h32_nvfp4"]["median_kl_mnat"], arms30["law1_violation_h32_nvfp4"]["mean_kl_mnat"], arms30["law1_violation_h32_nvfp4"]["p99_kl_mnat"]], "#F87171", "X", "--", 1.7),
        ("Qwen4: FP8-row (7.7 bpw)", [q4a["fp8_row"]["eval_6domain"]["median_kl_mnat"], q4a["fp8_row"]["eval_6domain"]["mean_kl_mnat"], q4a["fp8_row"]["eval_6domain"]["p99_kl_mnat"]], C_SLATE, "s", ":", 1.6),
        ("Qwen4: Frank NL (4.55 bpw)", [q4a["frank_near_lossless"]["eval_6domain"]["median_kl_mnat"], q4a["frank_near_lossless"]["eval_6domain"]["mean_kl_mnat"], q4a["frank_near_lossless"]["eval_6domain"]["p99_kl_mnat"]], C_VIOLET, "D", "-", 2.3),
        ("Qwen4: RTN NVFP4 (Law-5 Viol.)", [q4a["rtn_nvfp4_uniform"]["eval_6domain"]["median_kl_mnat"], q4a["rtn_nvfp4_uniform"]["eval_6domain"]["mean_kl_mnat"], q4a["rtn_nvfp4_uniform"]["eval_6domain"]["p99_kl_mnat"]], C_RED, "^", "--", 2.0),
    ]
    for lbl, ys, col, mk, ls, lw in series:
        ax.plot(px, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.8, label=lbl, zorder=4)

    # Shaded tail-explosion gap on Qwen4 P99
    ax.annotate("", xy=(2.0, 445), xytext=(2.0, 1240),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.3))
    ax.text(1.88, 700, "3.01× lower\nP99 tail", fontsize=7.2, fontweight="bold", color=C_RED, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92), zorder=6)

    # End value annotations at P99
    ax.text(2.07, 96.4, "96", fontsize=7.6, fontweight="bold", color=C_FRANK, va="center")
    ax.text(2.07, 174.3, "174", fontsize=7.3, color="#EF4444", va="center")
    ax.text(2.07, 275.7, "276", fontsize=7.3, color=C_SLATE, va="center")
    ax.text(2.07, 429.5, "430", fontsize=7.6, fontweight="bold", color=C_VIOLET, va="center")
    ax.text(2.07, 1293.3, "1,293", fontsize=7.6, fontweight="bold", color=C_RED, va="center")

    ax.set_yscale("log")
    ax.set_xticks(px)
    ax.set_xticklabels(plabels, fontsize=8.3)
    ax.set_xlim(-0.15, 2.38)
    ax.set_ylim(0.16, 2600)
    ax.set_yticks([0.2, 1, 5, 20, 100, 500, 2000])
    ax.set_yticklabels(["0.2", "1", "5", "20", "100", "500", "2,000"])
    ax.set_ylabel("Token KL Divergence (mnat, log scale, ↓ better)")
    ax.set_title("(a) Why Perplexity Lies: Median → P99 Tail", loc="left", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.9)

    # =========================================================================
    # Panel (b): 2D Risk Plane — Tail CVaR 1% (6-Domain) vs 100-Turn Drift KL
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean(ax)

    # Plot (cvar_1pct_6dom, kl_100turn_mnat) for both models where both measured
    pts = [
        ("Muse Frank NL+SVD\n(0% cflip)", v2_ev["cvar_1pct"], m30_v2["eval_100turn"]["mean_kl_mnat"], C_FRANK, "*", 200, (6, 8), "left", "bottom"),
        ("Muse Frank v1\n(0% cflip)", arms30["frank_near_lossless"]["cvar_1pct"], 0.81, "#60A5FA", "o", 70, (9, -2), "left", "center"),
        ("Muse Balanced\n(0% 100t cflip)", arms30["frank_balanced_pathb"]["cvar_1pct"], 2.11, C_MUTED, "o", 65, (-7, 6), "right", "bottom"),
        ("Qwen4 Frank NL\n(beats FP8 on 100t!)", q4a["frank_near_lossless"]["eval_6domain"]["cvar_1pct"], q4a["frank_near_lossless"]["eval_100turn"]["mean_kl_mnat"], C_VIOLET, "D", 130, (8, -8), "left", "top"),
        ("Qwen4 FP8-row\n(7.71 bpw)", q4a["fp8_row"]["eval_6domain"]["cvar_1pct"], q4a["fp8_row"]["eval_100turn"]["mean_kl_mnat"], C_SLATE, "s", 75, (-8, 8), "right", "bottom"),
        ("Qwen4 RTN NVFP4\n(Law-5 Viol.)", q4a["rtn_nvfp4_uniform"]["eval_6domain"]["cvar_1pct"], q4a["rtn_nvfp4_uniform"]["eval_100turn"]["mean_kl_mnat"], C_RED, "^", 95, (-8, -8), "right", "top"),
    ]
    # Arrow showing Qwen4 Frank beats Qwen4 FP8 on 100-turn!
    ax.annotate("", xy=(0.475, 1.88), xytext=(0.415, 2.55),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.4, ls="--"), zorder=3)
    ax.text(0.50, 2.55, "1.43× lower 100t\ndrift than FP8", fontsize=7.1, fontweight="bold", color=C_TEAL, ha="left", va="bottom")

    for lbl, cx, ky, col, mk, sz, off, ha, va in pts:
        ax.scatter([cx], [ky], s=sz, color=col, marker=mk, edgecolors="white", lw=0.9, zorder=6)
        ax.annotate(lbl, (cx, ky), xytext=off, textcoords="offset points", ha=ha, va=va,
                    fontsize=7.1, fontweight="bold" if col in (C_FRANK, C_VIOLET, C_RED) else "normal",
                    color=col if col != C_MUTED else C_SLATE)

    ax.text(0.03, 0.96, "Ideal: Low CVaR + Low Drift (bottom-left)", transform=ax.transAxes,
            fontsize=7.5, fontweight="bold", color=C_INK, va="top", ha="left")
    ax.set_xlim(0.16, 0.80)
    ax.set_ylim(0.3, 6.9)
    ax.set_xlabel("Worst-1% Tail Total Variation — CVaR 1% (6-Domain, ↓)")
    ax.set_ylabel("100-Turn Agentic Trajectory KL (mnat, ↓)")
    ax.set_title("(b) Tail Risk vs 100-Turn Agentic Survival", loc="left", pad=10)

    # =========================================================================
    # Panel (c): Per-Layer SVD Compensator Hidden-State Error (1 - cos, Log-Y)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    _clean(ax)

    # Exact measured Muse-Glimmer-1.5-30B diagnostic from /tmp/diag_v2.log
    layers = np.array([0, 1, 2, 3, 5, 10])
    err_no = np.array([1 - 0.99991, 1 - 0.99924, 1 - 0.99475, 1 - 0.99513, 1 - 0.99585, 1 - 0.99788]) * 1e3
    err_wi = np.array([1 - 0.99991, 1 - 0.99945, 1 - 0.99858, 1 - 0.99838, 1 - 0.99858, 1 - 0.99874]) * 1e3

    ax.fill_between(layers, err_wi, err_no, color=C_TEAL, alpha=0.18, zorder=2, label="BF16 SVD Compensator Gain")
    ax.plot(layers, err_no, color=C_SLATE, marker="s", linestyle="--", linewidth=1.8, markersize=5.2, label="NVFP4 (no compensator)", zorder=3)
    ax.plot(layers, err_wi, color=C_TEAL, marker="o", linestyle="-", linewidth=2.4, markersize=6.0, label="NVFP4 + X-weighted SVD (+0.11 bpw)", zorder=4)

    for lx, yn, yw in [(2, err_no[2], err_wi[2]), (3, err_no[3], err_wi[3]), (5, err_no[4], err_wi[4])]:
        ratio = yn / yw
        ax.annotate(f"{ratio:.1f}×", xy=(lx, np.sqrt(yn * yw)), ha="center", va="center",
                    fontsize=7.7, fontweight="bold", color=C_TEAL,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=5)

    ax.text(0.60, 0.088, "L00: FP8-row\n(edge spine)", fontsize=7.0, color=C_SLATE, ha="left", va="bottom")

    ax.set_yscale("log")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{i:02d}" for i in layers], fontsize=8.0)
    ax.set_xlim(-0.5, 10.7)
    ax.set_ylim(0.06, 12.0)
    ax.set_yticks([0.1, 0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.1", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Muse-Glimmer-1.5-30B Transformer Layer")
    ax.set_ylabel("Hidden-State Cosine Error (1 − cos) × 10³ (↓)")
    ax.set_title("(c) Closed-Form SVD Compensator Gain", loc="left", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.1)

    out = FIGS_DIR / "fig2_tail_risk_and_svd.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig3(m30: dict, m30_v2: dict, q4: dict) -> Path:
    """3-panel Systems Roofline & Stack: (a) Live vLLM Scaling + Fill Band, (b) Triton->Marlin Latency Dumbbell, (c) 24 GB VRAM Wall & KV Stack."""
    fig = plt.figure(figsize=(15.8, 4.95), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.12], wspace=0.29)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.16)

    # =========================================================================
    # Panel (a): Live Stock vLLM 0.36.0 Batch Scaling + Shaded Marlin Gain Band
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    _clean(ax)

    vdata = m30["live_vllm_0360_l4_h2h"]
    bs = vdata["batch_sizes"]
    bx = np.arange(len(bs))
    varms = {a["id"]: a for a in vdata["arms"]}
    y_awq = np.array(varms["awq_w4a16_marlin"]["tok_s"])
    y_tri = np.array(varms["frank_balanced_pathb"]["tok_s"])
    tp_v2 = m30_v2["vllm_marlin_l4"]["throughput"]
    y_mar = np.array([tp_v2[f"B={b}"]["tok_s"] for b in bs])

    ax.fill_between(bx, y_tri, y_mar, color=C_TEAL, alpha=0.16, zorder=2)
    ax.plot(bx, y_awq, color=C_AMBER, marker="s", linestyle="--", lw=1.7, ms=5.2, label="AWQ-W4A16 (4.21 bpw, 304s boot)", zorder=3)
    ax.plot(bx, y_mar, color=C_FRANK, marker="o", linestyle="-", lw=2.5, ms=6.2, label="Frank NL Marlin PTX (5.16 bpw, 143s boot)", zorder=5)
    ax.plot(bx, y_tri, color=C_SLATE, marker="^", linestyle=":", lw=1.6, ms=4.8, label="Frank v1 Triton (old baseline)", zorder=4)

    for i in range(len(bs)):
        spd = y_mar[i] / y_tri[i]
        if i == 3:
            ax.annotate(f"{y_mar[i]:.1f}\n(+{(spd-1)*100:.0f}%)", (i, y_mar[i]), xytext=(7, -2), textcoords="offset points",
                        ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_FRANK)
            ax.annotate(f"{y_awq[i]:.1f}", (i, y_awq[i]), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7.6, color=C_AMBER, fontweight="bold")
            ax.annotate(f"{y_tri[i]:.1f}", (i, y_tri[i]), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7.2, color=C_SLATE)
        elif i >= 1:
            ax.annotate(f"{y_mar[i]:.1f}", (i, y_mar[i]), xytext=(-7, 4), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=C_FRANK)

    ax.text(3.58, 12, "+42–50% Marlin PTX\n260/260 layers · 4/4 CG\n2.13× faster boot",
            fontsize=7.2, fontweight="bold", color=C_TEAL, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=C_TEAL, lw=0.85))

    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in bs], fontsize=8.4)
    ax.set_xlim(-0.25, 3.65)
    ax.set_ylim(0, 248)
    ax.set_xlabel("Concurrent Batch Size (Muse-30B on 1× L4)")
    ax.set_ylabel("Live vLLM Decode Throughput (tok/s, ↑)")
    ax.set_title("(a) Live Stock vLLM 0.36.0 Batch Scaling", loc="left", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.9)

    # =========================================================================
    # Panel (b): Connected Latency-Drop Dumbbell (Triton -> vLLM Marlin PTX)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean(ax)
    ax.grid(axis="y", visible=False)

    # Exact [6656 x 6656] measured Triton -> Marlin PTX latencies (us)
    modes = [
        ("FP8-row (M=8)", 161.0, 147.0, C_SLATE),
        ("INT4-G128 (M=8)", 113.0, 76.0, C_TEAL),
        ("MXFP4 + H32 (M=16)", 192.0, 94.0, C_VIOLET),
        ("NVFP4 G=16 (M=1)", 212.0, 82.0, C_FRANK),
    ]
    my = np.arange(len(modes))
    for yi, (lbl, t_tri, t_mar, col) in enumerate(modes):
        # Directional arrow from Triton (right) to Marlin PTX (left)
        ax.annotate("", xy=(t_mar + 4.5, yi), xytext=(t_tri - 4.5, yi),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=col, lw=2.3), zorder=3)
        ax.scatter([t_tri], [yi], s=78, color="white", edgecolors=C_SLATE, lw=1.6, zorder=4)
        ax.scatter([t_mar], [yi], s=95, color=col, edgecolors="white", lw=1.0, zorder=5)
        pct = (1.0 - t_mar / t_tri) * 100.0
        spd = t_tri / t_mar
        ax.text(t_tri + 5, yi, f"{t_tri:.0f} µs", ha="left", va="center", fontsize=7.5, color=C_SLATE)
        ax.text(t_mar - 5, yi, f"{t_mar:.0f} µs", ha="right", va="center", fontsize=7.8, fontweight="bold", color=col)
        ax.text((t_tri + t_mar) / 2, yi + 0.22, f"−{pct:.0f}% ({spd:.2f}×)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax.set_yticks(my)
    ax.set_yticklabels([m[0] for m in modes], fontsize=8.2)
    ax.set_xlim(32, 252)
    ax.set_ylim(-0.6, len(modes) - 0.25)
    ax.set_xlabel("Kernel Latency on [6656×6656] MLP Shape (µs, ← faster)")
    ax.set_title("(b) Marlin PTX Kernel Drop (Law-6 Diff = 0.0)", loc="left", pad=10)
    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_SLATE, markeredgewidth=1.5, markersize=6.5, label="Portable Triton"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_FRANK, markersize=7.2, label="vLLM CUDA Marlin PTX"),
    ]
    ax.legend(handles=leg_b, loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.2)

    # =========================================================================
    # Panel (c): 24 GB Single-GPU Wall (Backbone + Host PLE) & ManifoldKV v5
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    _clean(ax)
    ax.grid(axis="y", visible=False)

    arch4 = q4["architecture"]
    q4a = q4["arms"]
    items = [
        ("Muse-30B\nFrank NL", m30_v2["quantization"]["no_emb_gb"], 0.0, C_FRANK, "16.2 GB · fits 24 GB L4"),
        ("Muse-30B\nStock BF16", 50.33, 0.0, C_MUTED, "50.3 GB (OOM)"),
        ("Qwen4-35B\nFrank NL", q4a["frank_near_lossless"]["no_emb_gb"], arch4["ple_engram_gaterq_4bit_gb"], C_VIOLET, "20.1 + 10.2G PLE (4×)"),
        ("Qwen4-35B\nFP8-row", q4a["fp8_row"]["no_emb_gb"], arch4["ple_engram_bf16_gb"] / 2.0, "#64748B", "34.2 + 20.5G PLE"),
        ("Qwen4-35B\nStock BF16", q4["bf16_no_emb_gb"], arch4["ple_engram_bf16_gb"], C_MUTED, "68.0 + 41.0G PLE"),
    ]
    sy = np.arange(len(items))
    for yi, (lbl, bb, ple, col, note) in enumerate(items):
        ax.barh(yi, bb, height=0.52, color=col, edgecolor="white", lw=0.8, zorder=3)
        if ple > 0:
            ax.barh(yi, ple, left=bb, height=0.52, color=col, alpha=0.35, edgecolor="white", lw=0.8, hatch="///", zorder=3)
        tot = bb + ple
        ax.text(tot + 1.8, yi, note, ha="left", va="center", fontsize=7.3,
                fontweight="bold" if col in (C_FRANK, C_VIOLET) else "normal",
                color=col if col in (C_FRANK, C_VIOLET) else C_SLATE)

    # 24 GB single-GPU VRAM wall
    ax.axvline(24.0, color=C_RED, linestyle="--", linewidth=1.35, zorder=4)
    ax.text(25.5, 0.52, "24 GB Single-GPU\nVRAM Wall", fontsize=7.2, fontweight="bold", color=C_RED, ha="left", va="center")

    # Compact ManifoldKV v5 stack callout box
    ax.text(0.98, 0.05,
            "Co-Designed ManifoldKV v5 (Muse-30B):\n0.0532 rel-L2 (0.9974 cos) · 4.66× vs KIVI-2b",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_TEAL, lw=0.85))

    ax.set_yticks(sy)
    ax.set_yticklabels([i[0] for i in items], fontsize=7.8)
    ax.set_xlim(0, 146)
    ax.set_xlabel("Model Weights (solid) + PLE/Engram Table (hatched), GB")
    ax.set_title("(c) Single-GPU Footprint & Full-Stack Budget", loc="left", pad=10)

    out = FIGS_DIR / "fig3_systems_and_memory.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_headline_card(m30: dict, m30_v2: dict, q4: dict) -> Path:
    """16:9 high-impact dark-mode social / GitHub headline showcase card (2400x1350)."""
    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor="#060A14")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Smooth radial/linear dark ambient gradient background (zero harsh rectangle seams!)
    gx = np.linspace(0, 1, 320)[None, :]
    gy = np.linspace(0, 1, 180)[:, None]
    r1 = np.exp(-((gx - 0.15) ** 2 / 0.18 + (gy - 0.88) ** 2 / 0.16))
    r2 = np.exp(-((gx - 0.85) ** 2 / 0.22 + (gy - 0.15) ** 2 / 0.18))
    r3 = np.exp(-((gx - 0.52) ** 2 / 0.20 + (gy - 0.72) ** 2 / 0.20))
    bg = np.zeros((180, 320, 3), dtype=np.float32)
    bg[..., 0] = np.clip(0.024 + 0.020 * r1 + 0.012 * r2 + 0.042 * r3, 0, 1)
    bg[..., 1] = np.clip(0.039 + 0.065 * r1 + 0.060 * r2 + 0.025 * r3, 0, 1)
    bg[..., 2] = np.clip(0.078 + 0.135 * r1 + 0.055 * r2 + 0.115 * r3, 0, 1)
    ax.imshow(bg, extent=[0, 1, 0, 1], origin="lower", aspect="auto", zorder=0)

    # Top accent hairline
    ax.plot([0.035, 0.965], [0.955, 0.955], color="#1E293B", lw=1.2, zorder=1)
    ax.plot([0.035, 0.30], [0.955, 0.955], color="#38BDF8", lw=2.8, zorder=2)

    # Header title + punchy subtitle + right-aligned compact badges (zero overlap!)
    ax.text(0.038, 0.922, "FRANK (FRK1)", fontsize=33, fontweight="bold", color="#F8FAFC", va="top", ha="left", zorder=4)
    ax.text(0.038, 0.844, "Multi-Regime Weight Quantization  ·  Real 30B Dense & 35B Hybrid MoE Results",
            fontsize=13.5, color="#94A3B8", va="top", ha="left", zorder=4)

    badges = [
        ("vLLM MARLIN PTX", "#38BDF8", "#0B243B"),
        ("0% CONFIDENT FLIPS", "#34D399", "#062E24"),
        ("6-LAW FIREWALL", "#F87171", "#351115"),
        ("APACHE 2.0", "#A78BFA", "#221642"),
    ]
    bx = 0.962
    for text, fg, bg_c in reversed(badges):
        bw = 0.0068 * len(text) + 0.022
        bx -= bw
        ax.add_patch(FancyBboxPatch((bx, 0.880), bw, 0.042, boxstyle="round,pad=0.003,rounding_size=0.011",
                                    facecolor=bg_c, edgecolor=fg, lw=1.15, zorder=3))
        ax.text(bx + bw / 2, 0.901, text, fontsize=8.9, fontweight="bold", color=fg, ha="center", va="center", zorder=4)
        bx -= 0.010

    # 4 GIANT HERO KPI CARDS
    cards = [
        (
            "2.41×",
            "LOWER KL vs AWQ-W4A16",
            "8.21 vs 19.80 mnat (Muse-30B)\n97.4% Top-1 · 100% Top-5\n0.000% confident flips · +0.32% ΔPPL",
            "#38BDF8",
            "#0C192E",
        ),
        (
            "BEATS FP8",
            "ON 100-TURN DRIFT (4.55 bpw)",
            "1.82 vs 2.61 mnat (Qwen4-35B MoE)\n3.15× lower KL · 5.29× fewer flips\nvs uniform NVFP4 · 0.000% 100t flips",
            "#A78BFA",
            "#181230",
        ),
        (
            "169.5",
            "LIVE vLLM tok/s (1× 24 GB GPU)",
            "260/260 CUDA Marlin PTX layers\n4/4 FULL CUDA Graphs · ~97% BW parity\n2.13× faster boot than AWQ (143s vs 304s)",
            "#34D399",
            "#07231E",
        ),
        (
            "4.34 GB",
            "PEAK VRAM TO QUANTIZE 35B",
            "O(1 layer) streaming · no cluster\n4.0× GateRQ PLE/Engram (41 → 10.2 GB)\n4.66× lower KV err w/ ManifoldKV v5",
            "#FBBF24",
            "#241908",
        ),
    ]

    card_w = 0.219
    card_h = 0.355
    gap = 0.016
    x0 = 0.038
    cy = 0.432
    for i, (big, title, body, accent, fill) in enumerate(cards):
        cx = x0 + i * (card_w + gap)
        ax.add_patch(FancyBboxPatch((cx, cy), card_w, card_h, boxstyle="round,pad=0.005,rounding_size=0.016",
                                    facecolor=fill, edgecolor=accent, lw=1.55, zorder=2))
        ax.plot([cx + 0.016, cx + card_w - 0.016], [cy + card_h - 0.012, cy + card_h - 0.012],
                color=accent, lw=3.0, solid_capstyle="round", zorder=3)
        ax.text(cx + 0.017, cy + card_h - 0.044, big, fontsize=38 if len(big) <= 6 else 30,
                fontweight="bold", color=accent, va="top", ha="left", zorder=4)
        ax.text(cx + 0.017, cy + card_h - 0.160, title, fontsize=10.3, fontweight="bold",
                color="#F8FAFC", va="top", ha="left", zorder=4)
        ax.text(cx + 0.017, cy + card_h - 0.212, body, fontsize=9.8, color="#CBD5E1",
                va="top", ha="left", linespacing=1.52, zorder=4)

    # Bottom dual proof strip
    panel_y, panel_h, panel_w = 0.092, 0.292, 0.453
    for px_left, heading, accent, rows, max_v in [
        (
            0.038,
            "Muse-Glimmer-1.5-30B (Dense)  ·  6-Domain KL vs Exact BF16 (↓ better)",
            "#38BDF8",
            [
                ("Frank NL + SVD (5.16 bpw)", 8.21, "#38BDF8", "8.21 mnat  (2.41× vs AWQ · 0% cflip)"),
                ("RTN NVFP4 (4.50 bpw)", 15.56, "#64748B", "15.56 mnat"),
                ("Law-1 Viol. H32→FP4", 17.91, "#F87171", "17.91 mnat  (blocked by firewall)"),
                ("AWQ-W4A16 (KIndex 84.4)", 19.80, "#FBBF24", "19.80 mnat  (0.16% cflip)"),
            ],
            34.0,
        ),
        (
            0.509,
            "Qwen4-35B-A3B (256E MoE + GDN + QSA + 41G PLE)  ·  6-Domain KL (↓ better)",
            "#A78BFA",
            [
                ("FP8-row (34.2G + 20G PLE)", 23.06, "#64748B", "23.06 mnat  (2.61 mnat @ 100t)"),
                ("Frank NL (20.1G + 10G PLE)", 35.58, "#A78BFA", "35.58 mnat  (1.82 @ 100t — beats FP8!)"),
                ("RTN NVFP4 (Law-5 Viol.)", 112.04, "#F87171", "112.04 mnat  (3.15× worse · +5.4% PPL)"),
            ],
            255.0,
        ),
    ]:
        ax.add_patch(FancyBboxPatch((px_left, panel_y), panel_w, panel_h, boxstyle="round,pad=0.005,rounding_size=0.015",
                                    facecolor="#0D1526", edgecolor="#1E293B", lw=1.25, zorder=2))
        ax.text(px_left + 0.016, panel_y + panel_h - 0.022, heading, fontsize=10.3, fontweight="bold",
                color="#F1F5F9", va="top", ha="left", zorder=4)
        n_r = len(rows)
        ys = np.linspace(panel_y + panel_h - 0.090, panel_y + 0.042, n_r)
        bar_x = px_left + 0.165
        bar_max_w = panel_w - 0.182
        for ry, (lbl, val, col, val_txt) in zip(ys, rows):
            is_hero = col in ("#38BDF8", "#A78BFA")
            ax.text(bar_x - 0.010, ry, lbl, fontsize=9.3, fontweight="bold" if is_hero else "normal",
                    color="#F8FAFC" if is_hero else "#94A3B8", ha="right", va="center", zorder=4)
            bw = max(0.014, (val / max_v) * bar_max_w)
            ax.add_patch(FancyBboxPatch((bar_x, ry - 0.015), bw, 0.030, boxstyle="round,pad=0.0,rounding_size=0.006",
                                        facecolor=col, edgecolor="none", alpha=0.95 if is_hero else 0.72, zorder=3))
            ax.text(bar_x + bw + 0.008, ry, val_txt, fontsize=8.9, fontweight="bold" if is_hero else "normal",
                    color=col if is_hero else "#CBD5E1", ha="left", va="center", zorder=4)

    # Clean footer bar
    ax.text(0.038, 0.038, "github.com/riceharvest/frank   ·   hf.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank   ·   Qwen4-35B-A3B-Frank",
            fontsize=10.2, fontweight="bold", color="#94A3B8", va="center", ha="left")
    ax.text(0.962, 0.038, "100% Real Verified Receipts  ·  Exact O(1 Layer) BF16 Teacher  ·  Zero Synthetic Claims",
            fontsize=9.8, color="#64748B", va="center", ha="right")

    out = FIGS_DIR / "fig0_headline_card.png"
    fig.savefig(out, dpi=150, facecolor="#060A14")
    plt.close(fig)
    return out


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    m30 = json.loads((RESULTS_DIR / "colab_l4_muse_glimmer_30b_e2e.json").read_text())
    m30_v2 = json.loads((RESULTS_DIR / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json").read_text())
    q4 = json.loads((RESULTS_DIR / "colab_l4_qwen4_35b_a3b_e2e.json").read_text())

    for fn in (make_headline_card, make_fig1, make_fig2, make_fig3):
        p = fn(m30, m30_v2, q4)
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
