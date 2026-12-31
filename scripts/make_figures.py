#!/usr/bin/env python3
"""Generate publication-grade PNG figures for Frank (FRK1) from verified 30B JSON receipts.

Reads:
  - results/colab_l4_muse_glimmer_30b_e2e.json

Writes:
  - figs/fig1_hero_overview.png
  - figs/fig2_kernels_and_stack.png
  - figs/fig3_non_composition_and_kindex.png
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "figs"

# Restrained publication palette (SealKV / ManifoldKV aesthetic)
C_NAVY = "#0B4F8A"       # Primary Frank accent
C_TEAL = "#0E8A72"       # Secondary Frank / ManifoldKV v5 accent
C_INDIGO = "#5A4FCF"     # Zipf / stack accent
C_AMBER = "#C97A00"      # Mode-C cold-MoE accent
C_CRIMSON = "#C53030"    # Broken baseline / Law violation / HW-FP4 cliff
C_SLATE = "#475569"      # Strong neutral text / BF16 reference
C_GRAY = "#8C96A4"       # Muted competitor gray
C_GRID = "#EDF2F7"       # Ultra-subtle grid
C_INK = "#0F172A"        # Near-black crisp typography


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.1,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.85,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")


def _pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    edge: str = C_NAVY,
    face: str = "#F0F7FC",
    title_color: str | None = None,
    title_size: float = 8.6,
    sub_size: float = 7.4,
    lw: float = 1.25,
    radius: float = 0.024,
    title_y_frac: float = 0.65,
    sub_y_frac: float = 0.28,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    tc = title_color if title_color is not None else edge
    if subtitle:
        ax.text(x + w / 2, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * sub_y_frac, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#334155", linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=4)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, *, color: str = "#64748B", lw: float = 1.25) -> None:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.0,head_width=3.0",
                                 linewidth=lw, color=color, zorder=4))


def make_fig1(m30: dict, m30_v2: dict) -> Path:
    """3-panel SealKV-style hero overview — 100% Muse-Glimmer-1.5-30B on Colab NVIDIA L4."""
    fig = plt.figure(figsize=(15.8, 4.95), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 1.12, 1.06], wspace=0.28)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.86, bottom=0.19)
    caption_y = -0.245

    # =========================================================================
    # Panel (a): Minimal FRK1 Precision-Routing Schematic
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.02, 0.98, "1  FRK1 Precision Lanes", fontsize=9.0, fontweight="bold", color=C_NAVY, va="top")
    ax.text(0.555, 0.98, "2  Gate", fontsize=9.0, fontweight="bold", color=C_CRIMSON, va="top", ha="center")
    ax.text(0.838, 0.98, "3  Serving", fontsize=9.0, fontweight="bold", color=C_INK, va="top", ha="center")

    lanes = [
        ("Mode-N + SVD", "NVFP4 / INT4 + BF16 Comp", C_NAVY, "#EFF6FF"),
        ("Mode-M", "MXFP6/4 + H32 · G=32", C_TEAL, "#ECFDF5"),
        ("Mode-C", "0x3600 Cold MoE · M<32", C_AMBER, "#FFFBEB"),
        ("Vocab & Spine", "Zipf-MCKP · GateRQ · ≥FP8", C_INDIGO, "#F5F3FF"),
    ]
    lane_h = 0.165
    lane_ys = [0.71, 0.495, 0.28, 0.065]
    for (t, sub, ec, fc), y0 in zip(lanes, lane_ys):
        _pill(ax, 0.02, y0, 0.405, lane_h, t, sub, edge=ec, face=fc, title_size=8.5, sub_size=7.3)
        _arrow(ax, 0.437, y0 + lane_h / 2, 0.492, y0 + lane_h / 2, color="#94A3B8", lw=1.15)

    gate = FancyBboxPatch((0.505, 0.065), 0.10, 0.81, boxstyle="round,pad=0.008,rounding_size=0.022",
                          facecolor="#FEF2F2", edgecolor=C_CRIMSON, linewidth=1.5, zorder=3)
    ax.add_patch(gate)
    ax.text(0.555, 0.47, "6-Law Firewall\n(L1–L6)", ha="center", va="center", rotation=90,
            fontsize=8.5, fontweight="bold", color=C_CRIMSON, linespacing=1.18, zorder=4)

    _arrow(ax, 0.618, 0.62, 0.678, 0.62, color=C_NAVY, lw=1.5)
    _arrow(ax, 0.618, 0.21, 0.678, 0.21, color=C_TEAL, lw=1.35)

    _pill(ax, 0.692, 0.42, 0.292, 0.455, "Stock vLLM V1",
          "Marlin PTX + FULL CG\nZero fork · 0.0 Law-6\n--quantization frank",
          edge=C_NAVY, face="#F0F7FC", title_size=8.9, sub_size=7.4, lw=1.4,
          title_y_frac=0.73, sub_y_frac=0.35)
    _pill(ax, 0.692, 0.065, 0.292, 0.28, "O(1 Layer) Stream",
          "30B–35B in 4–10 GB VRAM\nSHA-256 FRK1 + MKV v5",
          edge=C_TEAL, face="#ECFDF5", title_size=8.5, sub_size=7.2, lw=1.25,
          title_y_frac=0.69, sub_y_frac=0.30)

    ax.text(0.50, caption_y, "(a) FRK1 Precision-Lane Architecture", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (b): Muse-Glimmer-1.5-30B Exact BF16-Teacher 6-Domain Quality
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    arms = {a["id"]: a for a in m30["exact_o1_layer_bf16_teacher_eval_6domain_1536tok"]["arms"]}
    v2_ev = m30_v2["eval_6domain"]
    xlabels = [
        "FP8\n8.0 bpw\n25.2 GB",
        "Frank NL\n5.16 bpw\n16.2 GB",
        "RTN\nNVFP4\n14.2 GB",
        "Law-1 Viol.\nH32→FP4\n14.2 GB",
        "AWQ-W4\nKIdx 84.4\n15.8 GB",
    ]
    kls = [
        arms["fp8_row"]["mean_kl_mnat"],
        v2_ev["mean_kl_mnat"],
        arms["rtn_nvfp4"]["mean_kl_mnat"],
        arms["law1_violation_h32_nvfp4"]["mean_kl_mnat"],
        arms["awq_w4a16"]["mean_kl_mnat"],
    ]
    cflips = [
        arms["fp8_row"]["confident_flips_1nat_pct"],
        v2_ev["confident_flips_1nat_pct"],
        arms["rtn_nvfp4"]["confident_flips_1nat_pct"],
        arms["law1_violation_h32_nvfp4"]["confident_flips_1nat_pct"],
        arms["awq_w4a16"]["confident_flips_1nat_pct"],
    ]
    top1s = [
        arms["fp8_row"]["top1_pct"],
        v2_ev["top1_pct"],
        arms["rtn_nvfp4"]["top1_pct"],
        arms["law1_violation_h32_nvfp4"]["top1_pct"],
        arms["awq_w4a16"]["top1_pct"],
    ]

    x = np.arange(len(xlabels))
    cols = [C_GRAY, C_NAVY, "#64748B", C_CRIMSON, "#94A3B8"]
    bars = ax.bar(x, kls, width=0.56, color=cols, edgecolor="white", linewidth=0.9, zorder=3)

    bf16_floor = arms["bf16_noise_floor"]["mean_kl_mnat"]
    h_fl = ax.axhline(bf16_floor, color=C_SLATE, linestyle="--", linewidth=1.0, zorder=2, label=f"BF16 floor ({bf16_floor:.2f} mnat)")
    ax.legend(handles=[h_fl], loc="upper left", frameon=False, fontsize=7.3, bbox_to_anchor=(-0.02, 1.02), handlelength=1.6)

    for i, (rect, kl, cf, t1, col) in enumerate(zip(bars, kls, cflips, top1s, cols)):
        ax.text(rect.get_x() + rect.get_width() / 2, kl + 0.45, f"{kl:.2f}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                color=C_NAVY if i == 1 else (C_CRIMSON if i == 3 else C_INK))
        sub = f"{t1:.1f}% top-1\n{cf:.2f}% cflip" if cf > 0 else f"{t1:.1f}% top-1\n0.00% cflip"
        y_sub = kl + 2.15
        ax.text(rect.get_x() + rect.get_width() / 2, y_sub, sub,
                ha="center", va="bottom", fontsize=6.9,
                fontweight="bold" if i == 1 else "normal",
                color=C_TEAL if i == 1 else (C_CRIMSON if i == 3 else "#475569"),
                linespacing=1.15)

    ax.annotate(
        "2.41× lower KL vs AWQ\n1.90× lower vs RTN · 0% cflip",
        xy=(1.0, 13.5), xytext=(1.25, 22.0),
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.05, shrinkA=2, shrinkB=2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylim(0.0, 27.8)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylabel("Mean KL vs Exact BF16 Teacher (mnat, ↓ better)")
    ax.text(0.50, caption_y, "(b) Muse-Glimmer-1.5-30B 6-Domain Quality (L4)", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (c): Live Stock vLLM 0.36.0 Marlin PTX Serving on 1× 24 GB Colab L4
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    vdata = m30["live_vllm_0360_l4_h2h"]
    bs = vdata["batch_sizes"]
    bx = np.arange(len(bs))
    varms = {a["id"]: a for a in vdata["arms"]}

    y_triton = varms["frank_balanced_pathb"]["tok_s"]
    y_awq = varms["awq_w4a16_marlin"]["tok_s"]
    tp_v2 = m30_v2["vllm_marlin_l4"]["throughput"]
    y_marlin = [tp_v2[f"B={b}"]["tok_s"] for b in bs]

    ax.plot(bx, y_awq, color=C_GRAY, marker="s", linestyle="--", linewidth=1.7, markersize=5.2,
            label="AWQ-W4A16 (4.21 bpw, 19.8 mnat)", zorder=3)
    ax.plot(bx, y_marlin, color=C_NAVY, marker="o", linewidth=2.4, markersize=6.4,
            label="Frank NL Marlin PTX (5.16 bpw, 8.2 mnat)", zorder=5)
    ax.plot(bx, y_triton, color=C_TEAL, marker="^", linestyle=":", linewidth=1.5, markersize=4.8,
            label="Frank v1 Triton (old baseline)", zorder=4)

    ax.axhline(0.0, color=C_CRIMSON, linestyle=":", linewidth=1.1, zorder=2)
    ax.text(3.60, 5.0, "Stock BF16 (55.7 GB): OOM on 24 GB L4", fontsize=7.1, fontweight="bold",
            color=C_CRIMSON, ha="right", va="bottom")

    for i, (vm, va, vt) in enumerate(zip(y_marlin, y_awq, y_triton)):
        if i == 3:
            ax.annotate(f"{vm:.1f}\n(14.1×)", (i, vm), textcoords="offset points", xytext=(7, -2),
                        ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_NAVY)
            ax.annotate(f"{va:.1f}", (i, va), textcoords="offset points", xytext=(7, 0),
                        ha="left", va="center", fontsize=7.6, color=C_SLATE)
            ax.annotate(f"{vt:.1f}", (i, vt), textcoords="offset points", xytext=(7, -2),
                        ha="left", va="center", fontsize=7.1, color=C_TEAL)
        elif i == 2:
            ax.annotate(f"{vm:.1f}", (i, vm), textcoords="offset points", xytext=(6, -4),
                        ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY)
            ax.annotate(f"{va:.1f}", (i, va), textcoords="offset points", xytext=(-4, 7),
                        ha="center", va="bottom", fontsize=7.3, color=C_SLATE)
        elif i == 1:
            ax.annotate(f"{vm:.1f}", (i, vm), textcoords="offset points", xytext=(6, -3),
                        ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)
            ax.annotate(f"{va:.1f}", (i, va), textcoords="offset points", xytext=(-4, 7),
                        ha="center", va="bottom", fontsize=7.2, color=C_SLATE)
        else:
            ax.annotate(f"{vm:.1f}", (i, vm), textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)

    ax.text(0.02, 0.69, "260/260 Marlin PTX · 4/4 FULL CG (2s)\n2.13× faster boot (143s vs 304s)\n1.50× vs Triton · ~97% BW parity",
            transform=ax.transAxes, fontsize=7.1, color=C_NAVY, va="top", ha="left", linespacing=1.32)

    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in bs], fontsize=8.4)
    ax.set_xlim(-0.3, 3.72)
    ax.set_ylim(-5, 255)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("Concurrent Batch Size (Muse-Glimmer-1.5-30B)")
    ax.set_ylabel("Live vLLM Decode (tok/s)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0, bbox_to_anchor=(-0.02, 1.04), handlelength=1.5)
    ax.text(0.50, caption_y, "(c) Live Stock vLLM 0.36.0 on 1× 24 GB L4", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    out = FIGS_DIR / "fig1_hero_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig2(m30: dict, m30_v2: dict) -> Path:
    """2-panel Systems & 30B Tail/KV Stack — 100% Muse-Glimmer-1.5-30B on Colab L4."""
    fig = plt.figure(figsize=(14.8, 5.45), dpi=300)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.12], wspace=0.28)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.14)

    # =========================================================================
    # Panel (a): Colab L4 (sm_89) 30B-Layer Triton Kernel Speedups vs cuBLAS BF16
    # =========================================================================
    ax = fig.add_subplot(outer[0, 0])
    _clean_spines(ax)
    ax.grid(axis="y", visible=False)

    ks = m30["l4_30b_triton_kernels_us"]["shapes"]
    rows = [
        ("MLP Down [6656×19968]\nFrank NVFP4 (M=1)", ks["mlp_down_6656x19968"]["M1"]["bf16"] / ks["mlp_down_6656x19968"]["M1"]["nvfp4"], ks["mlp_down_6656x19968"]["M1"]["nvfp4"], ks["mlp_down_6656x19968"]["M1"]["bf16"], C_NAVY),
        ("MLP Up [19968×6656]\nFrank NVFP4 (M=1)", ks["mlp_up_19968x6656"]["M1"]["bf16"] / ks["mlp_up_19968x6656"]["M1"]["nvfp4"], ks["mlp_up_19968x6656"]["M1"]["nvfp4"], ks["mlp_up_19968x6656"]["M1"]["bf16"], C_NAVY),
        ("MLP Up [19968×6656]\nFrank NVFP4 (M=16)", ks["mlp_up_19968x6656"]["M16"]["bf16"] / ks["mlp_up_19968x6656"]["M16"]["nvfp4"], ks["mlp_up_19968x6656"]["M16"]["nvfp4"], ks["mlp_up_19968x6656"]["M16"]["bf16"], C_NAVY),
        ("MLP Down [6656×19968]\nFrank INT4 (M=16)", ks["mlp_down_6656x19968"]["M16"]["bf16"] / ks["mlp_down_6656x19968"]["M16"]["int4"], ks["mlp_down_6656x19968"]["M16"]["int4"], ks["mlp_down_6656x19968"]["M16"]["bf16"], C_TEAL),
        ("MLP Up [19968×6656]\nFrank INT4 (M=16)", ks["mlp_up_19968x6656"]["M16"]["bf16"] / ks["mlp_up_19968x6656"]["M16"]["int4"], ks["mlp_up_19968x6656"]["M16"]["int4"], ks["mlp_up_19968x6656"]["M16"]["bf16"], C_TEAL),
        ("Attn O [6656×4096]\nFrank MXFP6 H32 (M=16)", ks["attn_o_6656x4096"]["M16"]["bf16"] / ks["attn_o_6656x4096"]["M16"]["mxfp6"], ks["attn_o_6656x4096"]["M16"]["mxfp6"], ks["attn_o_6656x4096"]["M16"]["bf16"], C_INDIGO),
        ("Attn Q [4096×6656]\nFrank NVFP4 (M=1)", ks["attn_q_4096x6656"]["M1"]["bf16"] / ks["attn_q_4096x6656"]["M1"]["nvfp4"], ks["attn_q_4096x6656"]["M1"]["nvfp4"], ks["attn_q_4096x6656"]["M1"]["bf16"], "#3B82F6"),
        ("Attn Q [4096×6656]\nFrank FP8-row (M=1)", ks["attn_q_4096x6656"]["M1"]["bf16"] / ks["attn_q_4096x6656"]["M1"]["fp8"], ks["attn_q_4096x6656"]["M1"]["fp8"], ks["attn_q_4096x6656"]["M1"]["bf16"], C_SLATE),
    ]
    rows.sort(key=lambda r: r[1])
    y = np.arange(len(rows))
    bars = ax.barh(y, [r[1] for r in rows], height=0.60, color=[r[4] for r in rows], edgecolor="white", linewidth=0.8)
    ax.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(1.03, -0.58, "cuBLAS BF16 (1.00×)", fontsize=7.4, color=C_SLATE, ha="left", va="bottom")

    for rect, (lbl, spd, us, ref_us, _) in zip(bars, rows):
        ax.text(spd + 0.05, rect.get_y() + rect.get_height() / 2,
                f"{spd:.2f}×  ({us:.0f} vs {ref_us:.0f} µs)",
                ha="left", va="center", fontsize=7.8,
                fontweight="bold" if spd >= 2.6 else "normal", color=C_INK)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlim(0.0, 4.45)
    ax.set_ylim(-0.75, len(rows) - 0.35)
    ax.set_xlabel("Speedup vs cuBLAS BF16 on Colab L4 (sm_89, Law-6 M=1..16 diff = 0.0)")
    ax.set_title("(a) Verified 30B-Layer Triton Kernels (Muse-Glimmer-1.5-30B)", pad=10, loc="left")

    # =========================================================================
    # Panel (b): Top = 30B Tail Risk (CVaR 1% TV & LDD); Bottom = 30B KV Stack
    # =========================================================================
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.52)

    ax_top = fig.add_subplot(right_gs[0, 0])
    _clean_spines(ax_top)
    ax_top.grid(axis="y", visible=False)

    arms = {a["id"]: a for a in m30["exact_o1_layer_bf16_teacher_eval_6domain_1536tok"]["arms"]}
    v2_ev = m30_v2["eval_6domain"]
    t_order = ["law1_violation_h32_nvfp4", "awq_w4a16", "rtn_nvfp4", "frank_nl_v2", "fp8_row"]
    t_labels = ["Law-1 Viol. (H32→FP4)", "AWQ-W4A16 (KIdx 84.4)", "RTN NVFP4 (U=I)", "Frank NL + SVD Comp", "FP8-row (8.0 bpw)"]
    t_cvar = [
        arms["law1_violation_h32_nvfp4"]["cvar_1pct"],
        arms["awq_w4a16"]["cvar_1pct"],
        arms["rtn_nvfp4"]["cvar_1pct"],
        v2_ev["cvar_1pct"],
        arms["fp8_row"]["cvar_1pct"],
    ]
    t_ldd = [
        arms["law1_violation_h32_nvfp4"]["geomean_ldd"],
        arms["awq_w4a16"]["geomean_ldd"],
        arms["rtn_nvfp4"]["geomean_ldd"],
        v2_ev["geomean_ldd"],
        arms["fp8_row"]["geomean_ldd"],
    ]
    t_cols = [C_CRIMSON, C_GRAY, "#64748B", C_NAVY, "#CBD5E1"]
    ty = np.arange(len(t_order))

    tbars = ax_top.barh(ty, t_cvar, height=0.58, color=t_cols, edgecolor="white", linewidth=0.8)
    for rect, m, cv, ld, col in zip(tbars, t_order, t_cvar, t_ldd, t_cols):
        extra = f"  (LDD {ld:.1f} · 0% cflip)" if m == "frank_nl_v2" else f"  (LDD {ld:.1f})"
        ax_top.text(cv + 0.008, rect.get_y() + rect.get_height() / 2,
                    f"{cv:.3f}{extra}", ha="left", va="center", fontsize=7.6,
                    fontweight="bold" if m in ("frank_nl_v2", "law1_violation_h32_nvfp4") else "normal",
                    color=C_NAVY if m == "frank_nl_v2" else (C_CRIMSON if m == "law1_violation_h32_nvfp4" else C_SLATE))

    ax_top.set_yticks(ty)
    ax_top.set_yticklabels(t_labels, fontsize=7.9)
    ax_top.set_xlim(0.0, 0.56)
    ax_top.set_xlabel("Worst-1% Tail Total Variation CVaR 1% (↓ better; 1,536 tok, 6 domains)")
    ax_top.set_title("(b) 30B Tail-Risk Quality & Co-Designed ManifoldKV v5 Stack", pad=10, loc="left")

    ax_bot = fig.add_subplot(right_gs[1, 0])
    _clean_spines(ax_bot)
    ax_bot.grid(axis="y", visible=False)

    kv = m30["manifold_kv_30b_attention_eval"]["methods"]
    kv_order = ["kivi_2b", "manifold_kv_v5", "fp8_kv"]
    kv_labels = ["KIVI-2b (8.0×)", "ManifoldKV v5 (4.0×)", "FP8 KV (2.0×)"]
    kv_errs = [kv[m]["mean_attn_rel_l2"] for m in kv_order]
    kv_cos = [kv[m]["mean_cosine_sim"] for m in kv_order]
    kv_cols = [C_CRIMSON, C_TEAL, C_GRAY]
    ky = np.arange(len(kv_order))

    kbars = ax_bot.barh(ky, kv_errs, height=0.55, color=kv_cols, edgecolor="white", linewidth=0.8)
    for rect, m, err, cs, col in zip(kbars, kv_order, kv_errs, kv_cos, kv_cols):
        note = f"  (cos {cs:.4f} · 4.66× lower vs KIVI)" if m == "manifold_kv_v5" else f"  (cos {cs:.4f})"
        ax_bot.text(err + 0.006, rect.get_y() + rect.get_height() / 2,
                    f"{err:.4f}{note}", ha="left", va="center", fontsize=7.6,
                    fontweight="bold" if m == "manifold_kv_v5" else "normal",
                    color=C_TEAL if m == "manifold_kv_v5" else (C_CRIMSON if m == "kivi_2b" else C_SLATE))

    ax_bot.set_yticks(ky)
    ax_bot.set_yticklabels(kv_labels, fontsize=8.0)
    ax_bot.set_xlim(0.0, 0.41)
    ax_bot.set_xlabel("Muse-Glimmer-1.5-30B Real Attention Rel-L2 (↓ better; 6 layers, seq=1600, Hkv=2)")

    out = FIGS_DIR / "fig2_kernels_and_stack.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig3(m30: dict) -> Path:
    """2-panel visual matrix of the 6 Non-Composition Laws + Published KIndex 30B/35B Target Bar."""
    fig = plt.figure(figsize=(15.8, 5.65), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.04, 1.16], wspace=0.22)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.87, bottom=0.14)

    # =========================================================================
    # Panel (a): 6 Non-Composition Laws Visual Matrix + 30B Empirical Proof
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.01, 1.01, "(a) 6 Non-Composition Laws (frank/laws.py Firewall)", fontsize=10.1, fontweight="bold", color=C_INK, va="top")

    ax.text(0.045, 0.915, "Law", fontsize=8.2, fontweight="bold", color=C_SLATE, ha="center", va="center")
    ax.scatter([0.165], [0.915], color=C_CRIMSON, s=26, zorder=5)
    ax.text(0.185, 0.915, "Blocked at Compile / Inspect", fontsize=8.2, fontweight="bold", color=C_CRIMSON, ha="left", va="center")
    ax.scatter([0.675], [0.915], color=C_NAVY, s=26, zorder=5)
    ax.text(0.695, 0.915, "Legal in FRK1", fontsize=8.2, fontweight="bold", color=C_NAVY, ha="left", va="center")
    ax.plot([0.01, 0.99], [0.882, 0.882], color="#CBD5E1", linewidth=0.9)

    laws = [
        ("L1", "Global/H32 rotation → G=16 NVFP4", "U=I (Mode-N) or H32 in G=32 (Mode-M)"),
        ("L2", "Mode-C 0x3600 → M ≥ 32 / FP4 MMA", "Cold MoE experts at M < 32 only"),
        ("L3", "Uncoupled SmoothQuant → E2M1 cliff", "Joint CD folded into RMSNorm only"),
        ("L4", "Split s_global across QKV / GateUp", "Bit-exact shared s_global per fusion"),
        ("L5", "FP4/FP16 on routers, QSA, GDN, HC", "FP32 routers · BF16 QSA/PLE · ≥FP8 spine"),
        ("L6", "Divergent M=1 vs M=2..16 numeric path", "Unified FP32 acc (0.0 diff spec-verify)"),
    ]

    row_ys = np.linspace(0.76, 0.11, len(laws))
    row_h = 0.098
    for (code, bad, good), y0 in zip(laws, row_ys):
        _pill(ax, 0.012, y0, 0.068, row_h, code, edge=C_SLATE, face="#F1F5F9", title_color=C_INK, title_size=8.3, lw=1.0, radius=0.018)
        _pill(ax, 0.098, y0, 0.432, row_h, bad, edge="#E57373", face="#FEF2F2", title_color="#991B1B", title_size=7.7, lw=1.0, radius=0.018)
        _arrow(ax, 0.538, y0 + row_h / 2, 0.576, y0 + row_h / 2, color="#94A3B8", lw=1.15)
        _pill(ax, 0.584, y0, 0.404, row_h, good, edge="#60A5FA", face="#F0F7FC", title_color=C_NAVY, title_size=7.7, lw=1.0, radius=0.018)

    ax.text(
        0.50, 0.025,
        "Measured L1 Proof (Muse-Glimmer-1.5-30B): violating L1 degrades KL +15.1% (15.56→17.91 mnat), CVaR 1% +22.3%, cflip +49%, ΔPPL 3.03×.",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_CRIMSON,
    )

    # =========================================================================
    # Panel (b): Published KIndex 30B/35B Hardware-FP4 Cliffs & Target Bar
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    ax.grid(axis="y", visible=False)

    kidx = m30["kindex_published_30b_35b_targets"]
    muse_rows = [("Muse-30B", e, e["label"]) for e in kidx["muse_glimmer_1_5_30b"]["entries"]]
    qwen_rows = [("Qwen4-35B", e, e["label"]) for e in kidx["qwen4_35b_a3b"]["entries"]]

    y_qwen = np.arange(len(qwen_rows), dtype=float)
    y_muse = np.arange(len(muse_rows), dtype=float) + len(qwen_rows) + 1.35
    all_items = list(zip(y_qwen, qwen_rows)) + list(zip(y_muse, muse_rows))

    ax.axvspan(90.0, 114.0, color=C_TEAL, alpha=0.085, zorder=0)
    ax.axvline(90.0, color=C_TEAL, linestyle="--", linewidth=1.25, zorder=2)
    ax.axhline(len(qwen_rows) + 0.12, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=1)

    ax.text(21.5, y_muse[-1] + 0.65, "Muse-Glimmer-1.5-30B  (BF16 56.9 GB)", fontsize=8.4, fontweight="bold", color=C_NAVY, va="bottom")
    ax.text(21.5, y_qwen[-1] + 0.58, "Qwen4-35B-A3B MoE  (BF16 70.9 GB)", fontsize=8.4, fontweight="bold", color=C_NAVY, va="bottom")
    ax.text(91.2, y_muse[-1] + 0.65, "≥90 Excellent\n(Frank target)", fontsize=7.6, fontweight="bold", color=C_TEAL, va="bottom", ha="left")

    yticks, yticklabels = [], []
    for yp, (_, entry, lbl) in all_items:
        score, gb, fam = entry["kaibrix"], entry["no_emb_gb"], entry["family"]
        is_hw_fp4 = fam == "hw_fp4"
        col = C_CRIMSON if is_hw_fp4 else (C_NAVY if fam == "pareto" else C_GRAY)

        ax.plot([20.0, score], [yp, yp], color=col, alpha=0.30 if not is_hw_fp4 else 0.42, linewidth=2.0, zorder=2)
        ax.scatter([score], [yp], color=col, s=50 if is_hw_fp4 else 40, zorder=4, edgecolors="white", linewidth=0.7)

        if 75.0 <= score < 90.0:
            ax.text(score - 2.0, yp, f"{score:.1f} ({gb:.1f}G)", ha="right", va="center", fontsize=7.4,
                    fontweight="bold" if is_hw_fp4 else "normal",
                    color=C_CRIMSON if is_hw_fp4 else C_SLATE,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=5)
        else:
            ax.text(score + 1.6, yp, f"{score:.1f} ({gb:.1f}G)", ha="left", va="center", fontsize=7.4,
                    fontweight="bold" if (is_hw_fp4 or fam == "pareto") else "normal",
                    color=C_CRIMSON if is_hw_fp4 else (C_NAVY if fam == "pareto" else C_SLATE), zorder=5)
        yticks.append(yp)
        yticklabels.append(lbl)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=7.9)
    ax.set_xlim(20.0, 114.5)
    ax.set_xticks([20, 40, 60, 80, 90, 100])
    ax.set_ylim(-0.75, y_muse[-1] + 1.68)
    ax.set_xlabel("Published KIndex KaiBrix Score (0–100; 2026-12-30 snapshot)")
    ax.set_title("(b) Why Frank Exists: Native HW-FP4 Cliffs on 30B/35B", pad=22, loc="left")

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_CRIMSON, markersize=6.5, label="Native HW-FP4 (all <90 cliff)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markersize=6.2, label="EXL3 / FITQ2 Pareto"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GRAY, markersize=6.2, label="GGUF / AWQ / GPTQ / FP8"),
    ]
    ax.legend(handles=leg_handles, loc="upper left", frameon=False, ncol=3, fontsize=7.4,
              bbox_to_anchor=(-0.02, 1.07), handletextpad=0.35, columnspacing=0.9)

    ax.text(
        0.995, -0.15,
        "External KIndex KaiBrix scores; Frank beats KIndex AWQ-W4A16 (84.4) by 2.41× KL on Muse-30B (Fig. 1b) and uniform NVFP4 by 3.15× KL on Qwen4-35B-A3B (Fig. 4).",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2, style="italic", color=C_SLATE,
    )

    out = FIGS_DIR / "fig3_non_composition_and_kindex.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig4(q4: dict) -> Path:
    """3-panel Qwen4-35B-A3B Hybrid MoE + GDN + QSA + PLE/Engram E2E results on Colab L4."""
    fig = plt.figure(figsize=(15.6, 4.75), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.04, 1.05], wspace=0.28)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.86, bottom=0.19)
    caption_y = -0.245

    arms = q4["arms"]
    order = ["fp8_row", "frank_near_lossless", "rtn_nvfp4_uniform"]
    xlabels = [
        "FP8-row\n7.71 bpw\n34.2 GB",
        "Frank NL\n4.55 bpw\n20.1 GB",
        "RTN NVFP4\n(No L5 Guard)\n19.1 GB",
    ]
    cols = [C_GRAY, C_NAVY, C_CRIMSON]
    x = np.arange(len(order))

    # =========================================================================
    # Panel (a): 6-Domain Held-Out KL (1,536 tok vs Exact BF16 Teacher)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    kls = [arms[k]["eval_6domain"]["mean_kl_mnat"] for k in order]
    cflips = [arms[k]["eval_6domain"]["confident_flips_1nat_pct"] for k in order]
    dppls = [arms[k]["eval_6domain"]["delta_ppl_pct"] for k in order]
    bars = ax.bar(x, kls, width=0.52, color=cols, edgecolor="white", linewidth=0.9, zorder=3)

    for i, (rect, kl, cf, dp) in enumerate(zip(bars, kls, cflips, dppls)):
        ax.text(rect.get_x() + rect.get_width() / 2, kl + 2.2, f"{kl:.2f} mnat",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                color=C_NAVY if i == 1 else (C_CRIMSON if i == 2 else C_INK))
        dp_s = f"{dp:+.2f}% ΔPPL"
        ax.text(rect.get_x() + rect.get_width() / 2, kl + 10.5, f"{cf:.2f}% cflip\n{dp_s}",
                ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if i == 1 else "normal",
                color=C_TEAL if i == 1 else (C_CRIMSON if i == 2 else C_SLATE),
                linespacing=1.18)

    ax.annotate(
        "3.15× lower KL\n5.29× lower cflip\n(Law-5 spine + GateRQ)",
        xy=(1.0, 56.0), xytext=(0.95, 92.0),
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1, shrinkA=2, shrinkB=2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.9)
    ax.set_ylim(0.0, 142.0)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.set_ylabel("Mean KL vs Exact BF16 Teacher (mnat, ↓ better)")
    ax.text(0.50, caption_y, "(a) Qwen4-35B-A3B 6-Domain Quality (L4)", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (b): 100-Turn Agentic Trajectory Drift (1,600 tok)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    k100 = [arms[k]["eval_100turn"]["mean_kl_mnat"] for k in order]
    t100 = [arms[k]["eval_100turn"]["top1_pct"] for k in order]
    cf100 = [arms[k]["eval_100turn"]["confident_flips_1nat_pct"] for k in order]
    bars = ax.bar(x, k100, width=0.52, color=[C_GRAY, C_TEAL, C_CRIMSON], edgecolor="white", linewidth=0.9, zorder=3)

    for i, (rect, kl, t1, cf) in enumerate(zip(bars, k100, t100, cf100)):
        ax.text(rect.get_x() + rect.get_width() / 2, kl + 0.14, f"{kl:.2f} mnat",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                color=C_TEAL if i == 1 else (C_CRIMSON if i == 2 else C_INK))
        ax.text(rect.get_x() + rect.get_width() / 2, kl + 0.56, f"{t1:.2f}% top-1\n{cf:.2f}% cflip",
                ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if i == 1 else "normal",
                color=C_TEAL if i == 1 else (C_CRIMSON if i == 2 else C_SLATE),
                linespacing=1.18)

    ax.annotate(
        "Beats FP8-row (2.61 mnat)\n& 3.26× lower vs RTN · 0% cflip",
        xy=(1.0, 3.05), xytext=(0.95, 5.15),
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1, shrinkA=2, shrinkB=2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.9)
    ax.set_ylim(0.0, 7.6)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_ylabel("100-Turn Trajectory KL (mnat, ↓ better)")
    ax.text(0.50, caption_y, "(b) 100-Turn Agentic Drift (Zero Flips)", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (c): Hybrid Backbone + PLE/Engram Footprint (GB)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    _clean_spines(ax)
    ax.grid(axis="y", visible=False)

    arch = q4["architecture"]
    bf16_no = q4["bf16_no_emb_gb"]
    bf16_ple = arch["ple_engram_bf16_gb"]
    fp8_no = arms["fp8_row"]["no_emb_gb"]
    fp8_ple = bf16_ple / 2.0
    frk_no = arms["frank_near_lossless"]["no_emb_gb"]
    frk_ple = arch["ple_engram_gaterq_4bit_gb"]

    m_labels = ["Frank NL\n(4.55 bpw)", "FP8-row\n(7.71 bpw)", "Stock BF16\n(16.0 bpw)"]
    no_vals = [frk_no, fp8_no, bf16_no]
    ple_vals = [frk_ple, fp8_ple, bf16_ple]
    my = np.arange(len(m_labels))

    ax.barh(my, no_vals, height=0.52, color=[C_NAVY, "#64748B", "#94A3B8"], edgecolor="white", linewidth=0.8, label="Transformer / MoE Backbone")
    ax.barh(my, ple_vals, left=no_vals, height=0.52, color=[C_INDIGO, "#A5B4FC", "#CBD5E1"], edgecolor="white", linewidth=0.8, label="PLE / Engram Table (Host mmap)")

    for yi, (nv, pv) in enumerate(zip(no_vals, ple_vals)):
        tot = nv + pv
        note = f"  {tot:.1f} GB\n  ({bf16_no/nv:.2f}× backbone · 4.0× PLE)" if yi == 0 else f"  {tot:.1f} GB"
        ax.text(tot + 1.4, yi, note, ha="left", va="center", fontsize=7.5,
                fontweight="bold" if yi == 0 else "normal", color=C_NAVY if yi == 0 else C_SLATE,
                linespacing=1.22)

    ax.text(0.99, 0.30, "30 GDN + 10 QSA · 256E/8A MoE\n4× HC · 4.34 GB peak VRAM (L4)",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.2, color=C_SLATE, linespacing=1.35)

    ax.set_yticks(my)
    ax.set_yticklabels(m_labels, fontsize=8.0)
    ax.set_xlim(0.0, 142.0)
    ax.set_xlabel("Model + PLE/Engram Size (GB, ↓ better)")
    ax.legend(loc="upper center", frameon=False, fontsize=7.4, ncol=2, bbox_to_anchor=(0.48, 1.12), columnspacing=1.0)
    ax.text(0.50, caption_y, "(c) 35B MoE + GateRQ 4-bit PLE Savings", ha="center", va="top",
            fontsize=9.9, fontweight="bold", color=C_INK, transform=ax.transAxes)

    out = FIGS_DIR / "fig4_qwen4_35b_moe.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    m30 = json.loads((RESULTS_DIR / "colab_l4_muse_glimmer_30b_e2e.json").read_text())
    m30_v2 = json.loads((RESULTS_DIR / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json").read_text())
    q4 = json.loads((RESULTS_DIR / "colab_l4_qwen4_35b_a3b_e2e.json").read_text())

    for p in (make_fig1(m30, m30_v2), make_fig2(m30, m30_v2), make_fig3(m30), make_fig4(q4)):
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
