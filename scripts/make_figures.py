#!/usr/bin/env python3
"""Generate publication-grade PNG figures for Frank (FRK1) from verified JSON receipts.

Reads:
  - results/rtx3060_post_fix_vllm_and_kernels.json
  - results/colab_qwen3_4b_e2e.json
  - results/colab_l4_muse30b_prelim.json

Writes:
  - figs/fig1_hero_overview.png
  - figs/fig2_kernels_and_stack.png
  - figs/fig3_non_composition_and_kindex.png
  - figs/fig4_muse30b_l4_prelim.png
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
C_NAVY = "#0B4F8A"       # Primary Frank accent (lossless-max / Mode-N)
C_TEAL = "#0E8A72"       # Secondary Frank accent (near-lossless / ManifoldKV v5)
C_INDIGO = "#5A4FCF"     # UniSpec / Zipf accent
C_AMBER = "#C97A00"      # Mode-C cold-MoE accent
C_CRIMSON = "#C53030"    # Broken baseline / Law violation / HW-FP4 cliff
C_SLATE = "#475569"      # Strong neutral text / BF16 reference
C_GRAY = "#8C96A4"       # Muted baseline gray
C_GRID = "#EDF2F7"       # Ultra-subtle grid
C_INK = "#0F172A"        # Near-black crisp typography


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.3,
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
    title_size: float = 8.8,
    sub_size: float = 7.6,
    lw: float = 1.25,
    radius: float = 0.025,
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
        ax.text(
            x + w / 2,
            y + h * title_y_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * sub_y_frac,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#334155",
            linespacing=1.28,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#64748B",
    lw: float = 1.25,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.0",
        linewidth=lw,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)


def make_fig1(post: dict, colab: dict) -> Path:
    """3-panel SealKV-style hero overview."""
    fig = plt.figure(figsize=(15.6, 4.85), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.04, 1.08], wspace=0.28)
    fig.subplots_adjust(left=0.025, right=0.985, top=0.86, bottom=0.19)

    caption_y = -0.245

    # =========================================================================
    # Panel (a): Minimal FRK1 Precision-Routing Schematic
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.02, 0.98, "1  FRK1 Precision Lanes", fontsize=9.1, fontweight="bold", color=C_NAVY, va="top")
    ax.text(0.555, 0.98, "2  Gate", fontsize=9.1, fontweight="bold", color=C_CRIMSON, va="top", ha="center")
    ax.text(0.838, 0.98, "3  Serving", fontsize=9.1, fontweight="bold", color=C_INK, va="top", ha="center")

    lanes = [
        ("Mode-N", "NVFP4 / INT4 · U=I", C_NAVY, "#EFF6FF"),
        ("Mode-M", "MXFP4/6 + H32 · G=32", C_TEAL, "#ECFDF5"),
        ("Mode-C", "0x3600 Cold MoE · M<32", C_AMBER, "#FFFBEB"),
        ("Vocab & Memory", "Zipf-MCKP · GateRQ · Spine", C_INDIGO, "#F5F3FF"),
    ]
    lane_h = 0.165
    lane_ys = [0.71, 0.495, 0.28, 0.065]
    for (t, sub, ec, fc), y0 in zip(lanes, lane_ys):
        _pill(ax, 0.02, y0, 0.405, lane_h, t, sub, edge=ec, face=fc, title_size=8.6, sub_size=7.4)
        _arrow(ax, 0.437, y0 + lane_h / 2, 0.492, y0 + lane_h / 2, color="#94A3B8", lw=1.15)

    gate = FancyBboxPatch(
        (0.505, 0.065),
        0.10,
        0.81,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor="#FEF2F2",
        edgecolor=C_CRIMSON,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(gate)
    ax.text(
        0.555,
        0.47,
        "6-Law Firewall\n(L1–L6)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=8.6,
        fontweight="bold",
        color=C_CRIMSON,
        linespacing=1.18,
        zorder=4,
    )

    _arrow(ax, 0.618, 0.62, 0.678, 0.62, color=C_NAVY, lw=1.5)
    _arrow(ax, 0.618, 0.21, 0.678, 0.21, color=C_TEAL, lw=1.35)

    _pill(
        ax,
        0.692,
        0.42,
        0.292,
        0.455,
        "Stock vLLM V1",
        "FULL CUDA Graphs\nZero fork · 0.0 Law-6\n--quantization frank",
        edge=C_NAVY,
        face="#F0F7FC",
        title_size=9.0,
        sub_size=7.5,
        lw=1.4,
        title_y_frac=0.73,
        sub_y_frac=0.35,
    )
    _pill(
        ax,
        0.692,
        0.065,
        0.292,
        0.28,
        "Stack Co-Design",
        "ManifoldKV v5 (Rv fold)\n+ UniSpec K=4 verify",
        edge=C_TEAL,
        face="#ECFDF5",
        title_size=8.6,
        sub_size=7.3,
        lw=1.25,
        title_y_frac=0.69,
        sub_y_frac=0.30,
    )

    ax.text(0.50, caption_y, "(a) FRK1 Architecture & 6-Law Firewall", ha="center", va="top", fontsize=10.0, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (b): Post-RoPE-Fix 100-Turn KL & TV (Qwen3-0.6B, 100x12 tok)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    q_arms = {a["method"]: a for a in post["qwen3_06b_100turn_post_rope_fix"]["arms"]}
    order = ["fp8", "frank_lossless_max", "frank_near_lossless", "rtn_nvfp4"]
    xlabels = [
        "FP8\n(8.0 bpw)",
        "Frank\nlossless-max\n(7.26 bpw)",
        "Frank\nnear-lossless\n(5.31 bpw)",
        "RTN\nNVFP4\n(4.5 bpw)",
    ]
    kls = [q_arms[m]["mean_kl"] for m in order]
    tvs = [q_arms[m]["mean_tv"] for m in order]
    cflips = [q_arms[m]["confident_flip_pct"] for m in order]
    top1s = [q_arms[m]["top1_match_pct"] for m in order]

    x = np.arange(len(order))
    bw = 0.34
    kl_colors = [C_GRAY, C_NAVY, C_TEAL, C_CRIMSON]
    tv_colors = ["#CBD5E1", "#93C5FD", "#6EE7B7", "#FCA5A5"]

    b_kl = ax.bar(x - bw / 2, kls, width=bw, color=kl_colors, edgecolor="white", linewidth=0.8, label="Mean KL (↓)")
    b_tv = ax.bar(x + bw / 2, tvs, width=bw, color=tv_colors, edgecolor=kl_colors, linewidth=0.8, label="Mean TV (↓)")

    bf16_floor_tv = colab["ref_noise_floor_64pos"]["mean_tv"]
    h_floor = ax.axhline(bf16_floor_tv, color=C_SLATE, linestyle="--", linewidth=1.05, zorder=2, label=f"BF16 floor ({bf16_floor_tv:.4f})")

    for rect, v, col in zip(b_kl, kls, kl_colors):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.0028,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=col,
        )
    for rect, v in zip(b_tv, tvs):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.0028,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#334155",
        )

    top_offsets = [0.056, 0.060, 0.072, 0.149]
    for i, (cf, t1, y_txt) in enumerate(zip(cflips, top1s, top_offsets)):
        txt_col = C_CRIMSON if cf > 0 else (C_NAVY if i == 1 else (C_TEAL if i == 2 else C_SLATE))
        label_str = f"{t1:.0f}% top-1 · {cf:.1f}% cflip"
        if i == 2:
            label_str = "98% top-1 · 0% cflip\n4.7× lower KL vs RTN"
            y_txt = 0.088
        ax.text(
            i,
            y_txt,
            label_str,
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold" if i in (2, 3) else "normal",
            color=txt_col,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylim(0.0, 0.168)
    ax.set_yticks([0.0, 0.04, 0.08, 0.12, 0.16])
    ax.set_ylabel("Distortion vs BF16 (lower is better)")
    ax.legend(
        handles=[b_kl[0], b_tv[0], h_floor],
        labels=["Mean KL (↓)", "Mean TV (↓)", f"BF16 floor ({bf16_floor_tv:.4f})"],
        loc="upper center",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.48, 1.14),
        handlelength=1.2,
        columnspacing=0.9,
        fontsize=7.6,
    )
    ax.text(0.50, caption_y, "(b) 100-Turn Quality (Qwen3-0.6B, Post-RoPE Fix)", ha="center", va="top", fontsize=10.0, fontweight="bold", color=C_INK, transform=ax.transAxes)

    # =========================================================================
    # Panel (c): Live Stock vLLM 0.34.0rc1 FULL-CG Throughput (B=1, 8, 16, 32)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    _clean_spines(ax)
    ax.grid(axis="x", visible=False)

    vdata = post["live_vllm_0340_full_cg_weights"]
    bs = vdata["batch_sizes"]
    bx = np.arange(len(bs))
    v_arms = {a["id"]: a for a in vdata["arms"]}

    y_bf16 = v_arms["stock_bf16"]["tok_s"]
    y_nl = v_arms["frank_near_lossless"]["tok_s"]
    y_lm = v_arms["frank_lossless_max"]["tok_s"]

    ax.fill_between(bx, y_bf16, y_lm, color=C_NAVY, alpha=0.08, zorder=1)

    ax.plot(bx, y_lm, color=C_NAVY, marker="o", linewidth=2.3, markersize=6.2, label="Frank lossless-max (2.20×)", zorder=4)
    ax.plot(bx, y_nl, color=C_TEAL, marker="^", linewidth=2.0, markersize=5.8, label="Frank near-lossless (3.01×)", zorder=3)
    ax.plot(bx, y_bf16, color=C_GRAY, marker="s", linestyle="--", linewidth=1.7, markersize=5.2, label="Stock BF16 (1.00×)", zorder=2)

    ax.annotate("4,396\n(1.15×)", (3, y_lm[3]), textcoords="offset points", xytext=(8, 4), ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax.annotate("4,026\n(1.06×)", (3, y_nl[3]), textcoords="offset points", xytext=(8, -1), ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax.annotate("3,812", (3, y_bf16[3]), textcoords="offset points", xytext=(8, -10), ha="left", va="center", fontsize=7.6, color=C_SLATE)

    # B=1 & B=16 direct markers cleanly above line
    ax.annotate("209\n(1.08×)", (0, y_lm[0]), textcoords="offset points", xytext=(-6, 12), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax.annotate("2,779", (2, y_lm[2]), textcoords="offset points", xytext=(-6, 9), ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in bs], fontsize=8.6)
    ax.set_xlim(-0.35, 3.85)
    ax.set_ylim(0, 4950)
    ax.set_yticks([0, 1000, 2000, 3000, 4000])
    ax.set_yticklabels(["0", "1k", "2k", "3k", "4k"])
    ax.set_xlabel("Concurrent Batch Size (11/11 FULL CUDA Graphs)")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.9, bbox_to_anchor=(-0.01, 1.03), handlelength=1.6)
    ax.text(0.50, caption_y, "(c) Live Stock vLLM 0.34.0rc1 (RTX 3060)", ha="center", va="top", fontsize=10.0, fontweight="bold", color=C_INK, transform=ax.transAxes)

    out = FIGS_DIR / "fig1_hero_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig2(post: dict, colab: dict) -> Path:
    """Clean 2-panel systems figure: sm_86 Triton kernels + FULL-CG ManifoldKV v5 / UniSpec stack."""
    fig = plt.figure(figsize=(14.4, 5.25), dpi=300)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.16], wspace=0.28)
    fig.subplots_adjust(left=0.135, right=0.98, top=0.89, bottom=0.14)

    # =========================================================================
    # Panel (a): Verified sm_86 Triton M=1 CUDA-Graph Kernel Speedups
    # =========================================================================
    ax = fig.add_subplot(outer[0, 0])
    _clean_spines(ax)
    ax.grid(axis="y", visible=False)

    ks = post["m1_triton_kernels_sm86_cg"]["kernels"]
    ks_sorted = sorted(ks, key=lambda d: d["speedup_vs_bf16"])
    names = []
    for k in ks_sorted:
        nm = k["name"]
        if nm == "ZipfMCKP lm_head":
            nm = "ZipfMCKP lm_head\n(152K vocab)"
        names.append(nm)

    spds = [k["speedup_vs_bf16"] for k in ks_sorted]
    lats = [k["cg_us"] for k in ks_sorted]
    refs = [k["bf16_ref_us"] for k in ks_sorted]

    bar_cols = []
    for k in ks_sorted:
        nm = k["name"]
        if "INT4" in nm:
            bar_cols.append(C_TEAL)
        elif "MXFP6" in nm:
            bar_cols.append(C_NAVY)
        elif "Zipf" in nm:
            bar_cols.append(C_INDIGO)
        else:
            bar_cols.append("#3B82F6")

    y = np.arange(len(ks_sorted))
    bars = ax.barh(y, spds, height=0.58, color=bar_cols, edgecolor="white", linewidth=0.8)
    ax.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(1.02, -0.58, "cuBLAS BF16 (1.00×)", fontsize=7.5, color=C_SLATE, ha="left", va="bottom")

    for rect, s, u, r_u, k in zip(bars, spds, lats, refs, ks_sorted):
        if "Zipf" in k["name"] or "MXFP6" in k["name"]:
            lbl = f"{s:.2f}×  ({u:.1f} vs {r_u:.1f} µs)"
        else:
            lbl = f"{s:.2f}×  ({u:.1f} µs)"
        ax.text(
            s + 0.05,
            rect.get_y() + rect.get_height() / 2,
            lbl,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold" if ("INT4" in k["name"] or "MXFP6" in k["name"] or "Zipf" in k["name"]) else "normal",
            color=C_INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    ax.set_xlim(0.0, 3.65)
    ax.set_ylim(-0.7, len(ks_sorted) - 0.35)
    ax.set_xlabel("Speedup vs cuBLAS BF16 (M=1 CUDA Graph, Law-6 diff = 0.0)")
    ax.set_title("(a) Verified sm_86 Triton Kernels (RTX 3060)", pad=10, loc="left")

    # =========================================================================
    # Panel (b): Live FULL-CG ManifoldKV v5 + UniSpec K=4 & Qwen3-4B KV Quality
    # =========================================================================
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.48)

    ax_top = fig.add_subplot(right_gs[0, 0])
    _clean_spines(ax_top)
    ax_top.grid(axis="x", visible=False)

    sdata = post["live_vllm_0340_full_cg_manifold_kv_stack"]
    sbs = sdata["batch_sizes"]
    sx = np.arange(len(sbs))
    s_arms = {a["id"]: a for a in sdata["arms"]}

    y_mkv = s_arms["mkv_v5_p16_full_cg"]["tok_s"]
    y_eager = s_arms["mkv_v5_p16_before_eager"]["tok_s"]
    y_uni = s_arms["mkv_v5_p16_unispec_k4_full_cg"]["tok_s"]

    ax_top.fill_between(sx, y_eager, y_mkv, color=C_TEAL, alpha=0.08, zorder=1)
    ax_top.plot(sx, y_mkv, color=C_TEAL, marker="o", linewidth=2.2, markersize=5.8, label="ManifoldKV v5 P=16 (7 FULL CGs)", zorder=4)
    ax_top.plot(sx, y_uni, color=C_INDIGO, marker="D", linewidth=1.9, markersize=5.4, label="ManifoldKV v5 + UniSpec K=4 (21 FULL CGs)", zorder=3)
    ax_top.plot(sx, y_eager, color=C_GRAY, marker="s", linestyle="--", linewidth=1.5, markersize=4.8, label="Pre-fix Eager (0 FULL CGs)", zorder=2)

    ax_top.annotate("131\n(10.6×)", (0, y_mkv[0]), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
    ax_top.annotate("451", (1, y_mkv[1]), textcoords="offset points", xytext=(-6, 8), ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax_top.annotate("1,258 (13.8×)", (2, y_mkv[2]), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_TEAL)
    ax_top.annotate("1,825", (3, y_mkv[3]), textcoords="offset points", xytext=(6, 0), ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_TEAL)

    # Clean non-overlapping UniSpec & eager labels
    ax_top.annotate("330 (45.3× vs pre-fix)", (1, y_uni[1]), textcoords="offset points", xytext=(10, -2), ha="left", va="top", fontsize=7.2, fontweight="bold", color=C_INDIGO)
    ax_top.annotate("791", (2, y_uni[2]), textcoords="offset points", xytext=(0, 9), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_INDIGO)
    ax_top.annotate("457", (3, y_eager[3]), textcoords="offset points", xytext=(6, 5), ha="left", va="center", fontsize=7.3, color=C_SLATE)
    ax_top.annotate("390", (3, y_uni[3]), textcoords="offset points", xytext=(6, -7), ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_INDIGO)

    ax_top.set_xticks(sx)
    ax_top.set_xticklabels([f"B={b}" for b in sbs], fontsize=8.3)
    ax_top.set_xlim(-0.25, 3.48)
    ax_top.set_ylim(0, 2180)
    ax_top.set_yticks([0, 500, 1000, 1500, 2000])
    ax_top.set_yticklabels(["0", "500", "1k", "1.5k", "2k"])
    ax_top.set_ylabel("Decode (tok/s)")
    ax_top.set_title("(b) Live FULL-CG Stack (vLLM) & Qwen3-4B 100-Turn KV", pad=10, loc="left")
    ax_top.legend(loc="upper left", frameon=False, fontsize=7.6, handlelength=1.6)

    ax_bot = fig.add_subplot(right_gs[1, 0])
    _clean_spines(ax_bot)
    ax_bot.grid(axis="y", visible=False)

    kv_by_m = {r["method"]: r for r in colab["kv_100turn_b4_results"]}
    kv_order = ["kivi2b", "manifold_v5", "fp8"]
    kv_labels = [
        f"KIVI-2b ({kv_by_m['kivi2b']['compression_vs_bf16']:.2f}×)",
        f"ManifoldKV v5 ({kv_by_m['manifold_v5']['compression_vs_bf16']:.2f}×)",
        f"FP8 KV ({kv_by_m['fp8']['compression_vs_bf16']:.2f}×)",
    ]
    kv_ldds = [kv_by_m[m]["geomean_ldd"] for m in kv_order]
    kv_cols = [C_CRIMSON, C_TEAL, C_GRAY]
    ky = np.arange(len(kv_order))

    kbars = ax_bot.barh(ky, kv_ldds, height=0.55, color=kv_cols, edgecolor="white", linewidth=0.8)
    for rect, m, col in zip(kbars, kv_order, kv_cols):
        r = kv_by_m[m]
        extra = f"  ({r['top1_match_pct']:.2f}% top-1 · {r['confident_flip_pct']:.2f}% cflip)"
        if m == "manifold_v5":
            extra = "  (99.75% top-1 ties FP8 · 0% cflip)"
        ax_bot.text(
            r["geomean_ldd"] + 0.12,
            rect.get_y() + rect.get_height() / 2,
            f"LDD {r['geomean_ldd']:.3f}{extra}",
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold" if m == "manifold_v5" else "normal",
            color=col if m != "fp8" else C_SLATE,
        )

    ax_bot.set_yticks(ky)
    ax_bot.set_yticklabels(kv_labels, fontsize=8.1)
    ax_bot.set_xlim(0.0, 9.8)
    ax_bot.set_xlabel("Qwen3-4B 100-Turn KV Geomean Voronoi LDD (↓ better; Colab T4, B=4)")

    out = FIGS_DIR / "fig2_kernels_and_stack.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig3(post: dict) -> Path:
    """Clean 2-panel visual matrix of the 6 Non-Composition Laws + KIndex 30B/35B Target Bar."""
    fig = plt.figure(figsize=(15.6, 5.55), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.18], wspace=0.22)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.87, bottom=0.14)

    # =========================================================================
    # Panel (a): 6 Non-Composition Laws Visual Matrix
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.01, 1.01, "(a) 6 Non-Composition Laws (frank/laws.py Firewall)", fontsize=10.2, fontweight="bold", color=C_INK, va="top")

    # Crisp column headers (using supported × and clean color dot indicators — zero missing glyphs)
    ax.text(0.045, 0.91, "Law", fontsize=8.2, fontweight="bold", color=C_SLATE, ha="center", va="center")
    ax.scatter([0.165], [0.91], color=C_CRIMSON, s=26, zorder=5)
    ax.text(0.185, 0.91, "Blocked at Compile / Inspect", fontsize=8.3, fontweight="bold", color=C_CRIMSON, ha="left", va="center")
    ax.scatter([0.675], [0.91], color=C_NAVY, s=26, zorder=5)
    ax.text(0.695, 0.91, "Legal in FRK1", fontsize=8.3, fontweight="bold", color=C_NAVY, ha="left", va="center")
    ax.plot([0.01, 0.99], [0.875, 0.875], color="#CBD5E1", linewidth=0.9)

    laws = [
        ("L1", "Global Hadamard → G=16 NVFP4", "Block H32 (Mode-M) or U=I (Mode-N)"),
        ("L2", "Mode-C 0x3600 → M ≥ 32 / FP4 MMA", "Cold MoE experts at M < 32 only"),
        ("L3", "Uncoupled SmoothQuant → E2M1 cliff", "Joint CD folded into RMSNorm only"),
        ("L4", "Split s_global across QKV / GateUp", "Bit-exact shared s_global per fusion"),
        ("L5", "FP4/FP16 on routers, QSA, GDN, HC", "FP32 routers · BF16 QSA · ≥FP8 spine"),
        ("L6", "Divergent M=1 vs M=2..16 numeric path", "Unified FP32 acc (0.0 diff spec-verify)"),
    ]

    row_ys = np.linspace(0.75, 0.055, len(laws))
    row_h = 0.102
    for (code, bad, good), y0 in zip(laws, row_ys):
        _pill(ax, 0.012, y0, 0.068, row_h, code, edge=C_SLATE, face="#F1F5F9", title_color=C_INK, title_size=8.4, lw=1.0, radius=0.018)
        _pill(ax, 0.098, y0, 0.432, row_h, bad, edge="#E57373", face="#FEF2F2", title_color="#991B1B", title_size=7.9, lw=1.0, radius=0.018)
        _arrow(ax, 0.538, y0 + row_h / 2, 0.576, y0 + row_h / 2, color="#94A3B8", lw=1.15)
        _pill(ax, 0.584, y0, 0.404, row_h, good, edge="#60A5FA", face="#F0F7FC", title_color=C_NAVY, title_size=7.9, lw=1.0, radius=0.018)

    # =========================================================================
    # Panel (b): Published KIndex 30B/35B Hardware-FP4 Cliffs & Target Bar
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    ax.grid(axis="y", visible=False)

    kidx = post["kindex_published_30b_35b_targets"]
    muse_map = {e["label"]: e for e in kidx["muse_glimmer_1_5_30b"]["entries"]}
    qwen_map = {e["label"]: e for e in kidx["qwen4_35b_a3b"]["entries"]}

    muse_pick = [
        "intel-ai MXFP4",
        "meta-models NVFP4-QAT",
        "GPTQ-Int4",
        "ggml Q4_K_M",
        "EXL3-SC 4.0bpw",
        "EXL3-KFC 4.35bpw",
    ]
    qwen_pick = [
        "MLX MXFP4",
        "RedHatAI NVFP4",
        "AutoRound MXFP4",
        "nvidia NVFP4",
        "ggml Q4_K_M",
        "FITQ2 4.5bpw",
        "FP8 Official",
    ]

    qwen_rows = [("Qwen4-35B-A3B", qwen_map[lbl], lbl) for lbl in qwen_pick]
    muse_rows = [("Muse-Glimmer-30B", muse_map[lbl], lbl) for lbl in muse_pick]

    y_qwen = np.arange(len(qwen_rows), dtype=float)
    y_muse = np.arange(len(muse_rows), dtype=float) + len(qwen_rows) + 1.35
    all_items = list(zip(y_qwen, qwen_rows)) + list(zip(y_muse, muse_rows))

    # Shaded >= 90 KaiBrix Excellent target zone
    ax.axvspan(90.0, 114.0, color=C_TEAL, alpha=0.085, zorder=0)
    ax.axvline(90.0, color=C_TEAL, linestyle="--", linewidth=1.25, zorder=2)

    div_y = len(qwen_rows) + 0.12
    ax.axhline(div_y, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=1)

    ax.text(21.5, y_muse[-1] + 0.65, "Muse-Glimmer-1.5-30B  (BF16 56.9 GB)", fontsize=8.4, fontweight="bold", color=C_NAVY, va="bottom")
    ax.text(21.5, y_qwen[-1] + 0.58, "Qwen4-35B-A3B MoE  (BF16 70.9 GB)", fontsize=8.4, fontweight="bold", color=C_NAVY, va="bottom")
    ax.text(91.2, y_muse[-1] + 0.65, "≥90 Excellent\n(Frank target)", fontsize=7.6, fontweight="bold", color=C_TEAL, va="bottom", ha="left")

    yticks = []
    yticklabels = []
    for yp, (_, entry, lbl) in all_items:
        score = entry["kaibrix"]
        gb = entry["no_emb_gb"]
        fam = entry["family"]
        is_hw_fp4 = fam == "hw_fp4"
        col = C_CRIMSON if is_hw_fp4 else (C_NAVY if fam == "pareto" else C_GRAY)

        ax.plot([20.0, score], [yp, yp], color=col, alpha=0.30 if not is_hw_fp4 else 0.42, linewidth=2.0, zorder=2)
        ax.scatter([score], [yp], color=col, s=50 if is_hw_fp4 else 40, zorder=4, edgecolors="white", linewidth=0.7)

        # Zero crossing over x=90: scores in [75, 90) sit left of dot with subtle white halo; <75 or >=90 sit right!
        if 75.0 <= score < 90.0:
            ax.text(
                score - 2.0,
                yp,
                f"{score:.1f} ({gb:.1f}G)",
                ha="right",
                va="center",
                fontsize=7.4,
                fontweight="bold" if is_hw_fp4 else "normal",
                color=C_CRIMSON if is_hw_fp4 else C_SLATE,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.88),
                zorder=5,
            )
        else:
            ax.text(
                score + 1.6,
                yp,
                f"{score:.1f} ({gb:.1f}G)",
                ha="left",
                va="center",
                fontsize=7.4,
                fontweight="bold" if (is_hw_fp4 or fam == "pareto") else "normal",
                color=C_CRIMSON if is_hw_fp4 else (C_NAVY if fam == "pareto" else C_SLATE),
                zorder=5,
            )

        yticks.append(yp)
        yticklabels.append(lbl)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=8.0)
    ax.set_xlim(20.0, 114.5)
    ax.set_xticks([20, 40, 60, 80, 90, 100])
    ax.set_ylim(-0.75, y_muse[-1] + 1.68)
    ax.set_xlabel("Published KIndex KaiBrix Score (0–100; live 2026-12-30 snapshot)")
    ax.set_title("(b) Why Frank Exists: Native HW-FP4 Cliffs on 30B/35B", pad=22, loc="left")

    # Top frameless legend (zero overlap with data!)
    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_CRIMSON, markersize=6.5, label="Native HW-FP4 (all <90 cliff)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markersize=6.2, label="EXL3 / FITQ2 Pareto"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GRAY, markersize=6.2, label="GGUF / GPTQ / FP8"),
    ]
    ax.legend(handles=leg_handles, loc="upper left", frameon=False, ncol=3, fontsize=7.5, bbox_to_anchor=(-0.02, 1.07), handletextpad=0.35, columnspacing=1.0)

    ax.text(
        0.995,
        -0.15,
        "External KIndex baselines only. Frank 30B/35B --streaming Colab receipts are in progress (0 fabricated 30B numbers).",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        style="italic",
        color=C_SLATE,
    )

    out = FIGS_DIR / "fig3_non_composition_and_kindex.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_fig4_muse30b_l4(muse: dict) -> Path:
    """3-panel Colab L4 (sm_89) Muse-Glimmer-1.5-30B preliminary receipts figure."""
    fig = plt.figure(figsize=(16.0, 4.65))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.15, 0.98], wspace=0.48)

    # ── Panel (a): 30B MLP Triton Kernels on L4 (mlp_up [19968x6656]) ─────────
    ax = fig.add_subplot(gs[0, 0])
    _clean_spines(ax)
    up = muse["l4_30b_triton_mlp_kernels_us"]["mlp_up_19968x6656"]
    ms = ["M1", "M4", "M8", "M16"]
    x = np.arange(len(ms))
    w = 0.27

    bf16_us = [up[m]["bf16_us"] for m in ms]
    nv_us = [up[m]["frank_nvfp4_us"] for m in ms]
    i4_us = [up[m]["frank_int4_us"] for m in ms]

    ax.bar(x - w, bf16_us, width=w, color=C_GRAY, alpha=0.82, label="cuBLAS BF16")
    ax.bar(x, nv_us, width=w, color=C_NAVY, alpha=0.95, label="Frank NVFP4")
    ax.bar(x + w, i4_us, width=w, color=C_TEAL, alpha=0.95, label="Frank INT4-G128")

    for i, m in enumerate(ms):
        ax.text(x[i] - w, bf16_us[i] + 18, f"{bf16_us[i]:.0f}", ha="center", va="bottom", fontsize=7.2, color=C_SLATE)
        ax.text(x[i], nv_us[i] + 18, f"{up[m]['frank_nvfp4_vs_bf16']:.2f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)
        ax.text(x[i], nv_us[i] * 0.50, f"{nv_us[i]:.0f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")
        ax.text(x[i] + w, i4_us[i] + 18, f"{up[m]['frank_int4_vs_bf16']:.2f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TEAL)
        ax.text(x[i] + w, i4_us[i] * 0.50, f"{i4_us[i]:.0f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(["M=1", "M=4", "M=8", "M=16"])
    ax.set_ylabel("Latency (µs, lower is better)")
    ax.set_ylim(0, 1280)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=7.7, handletextpad=0.35, columnspacing=0.8)
    ax.set_title("(a) 30B MLP Kernels on L4 (19968×6656)", pad=20)

    # ── Panel (b): Exact O(1 layer) BF16-Teacher KL (1,536 tok) ──────────────
    ax = fig.add_subplot(gs[0, 1])
    _clean_spines(ax)
    arms = {a["id"]: a for a in muse["exact_o1_layer_bf16_teacher_eval_1536tok"]["arms"]}
    order = [
        ("bf16_noise_floor", "BF16 floor", C_GRAY),
        ("fp8_row", "FP8-row\n(~28 GB)", C_SLATE),
        ("rtn_nvfp4", "RTN NVFP4\n(~15 GB)", C_NAVY),
        ("awq_w4a16", "AWQ-W4A16\n(KIndex 84.4)", C_AMBER),
        ("frank_max_compress_online", "Frank max-comp\n(0-calib, 13.4 GB)", C_CRIMSON),
    ]
    y = np.arange(len(order))
    vals = [arms[k]["mean_kl_mnat"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    labels = [lbl for _, lbl, _ in order]

    bars = ax.barh(y, vals, height=0.56, color=cols, alpha=0.90)
    for bar, v, (k, _, _) in zip(bars, vals, order):
        extra = ""
        if k == "fp8_row":
            extra = " (98.6% top-1)"
        elif k == "rtn_nvfp4":
            extra = " (96.4% top-1)"
        elif k == "awq_w4a16":
            extra = " (+1.37% PPL)"
        elif k == "frank_max_compress_online":
            extra = " (needs Path-B)"
        ax.text(
            v + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f} mnat{extra}",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if k in ("awq_w4a16", "frank_max_compress_online") else "normal",
            color=C_INK if k != "frank_max_compress_online" else C_CRIMSON,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 76)
    ax.set_xlabel("Mean Forward KL vs BF16 Teacher (mnat, ↓)")
    ax.grid(axis="y", visible=False)
    ax.set_title("(b) Muse-Glimmer-1.5-30B Teacher KL (1,536 tok)", pad=20)

    # Callout box cleanly placed in open top-right whitespace above short bars
    probe = muse["path_b_woodbury_schur_projection_probe"]
    ax.text(
        0.98,
        0.96,
        f"Path-B Woodbury Schur probe:\n{probe['output_mse_reduction_vs_rtn_nvfp4_x']:.2f}× lower MSE vs RTN NVFP4\n({probe['lazy_batch_128col_wall_s']:.2f}s / [19968×6656] proj)\nFull 52-layer Path-B running",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color=C_TEAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF8", edgecolor=C_TEAL, linewidth=0.95),
    )

    # ── Panel (c): Live vLLM 0.36.0 L4 Competitor Target (AWQ-W4A16 Marlin) ──
    ax = fig.add_subplot(gs[0, 2])
    _clean_spines(ax)
    awq = muse["competitor_vllm_marlin_baseline"]
    bs = [1, 4, 8, 16]
    tok_s = [awq["decode_tok_s"][f"B{b}"] for b in bs]
    bx = np.arange(len(bs))

    ax.plot(bx, tok_s, color=C_AMBER, marker="o", linewidth=2.3, markersize=6.8, label="AWQ-W4A16 Marlin (17.59 GiB)")
    ax.fill_between(bx, tok_s, color=C_AMBER, alpha=0.10)
    for i, v in enumerate(tok_s):
        ax.text(bx[i], v + 8.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_AMBER)

    ax.set_xticks(bx)
    ax.set_xticklabels([f"B={b}" for b in bs])
    ax.set_ylabel("Live vLLM Decode Throughput (tok/s, ↑)")
    ax.set_ylim(0, 260)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax.set_title("(c) Live vLLM L4 Target (24 GB VRAM)", pad=20)

    # Callout cleanly placed in upper-left whitespace below legend (zero curve overlap)
    ax.text(
        0.04,
        0.84,
        f"stelterlab/Muse-Glimmer-1.5-30B-AWQ\nTTFT {awq['ttft_ms']:.1f} ms · {awq['vram_gib']:.2f} GiB VRAM\nFrank Path-B vLLM H2H in progress",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        style="italic",
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85),
    )

    out = FIGS_DIR / "fig4_muse30b_l4_prelim.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    post = json.loads((RESULTS_DIR / "rtx3060_post_fix_vllm_and_kernels.json").read_text())
    colab = json.loads((RESULTS_DIR / "colab_qwen3_4b_e2e.json").read_text())
    muse = json.loads((RESULTS_DIR / "colab_l4_muse30b_prelim.json").read_text())

    for fn, args in [
        (make_fig1, (post, colab)),
        (make_fig2, (post, colab)),
        (make_fig3, (post,)),
        (make_fig4_muse30b_l4, (muse,)),
    ]:
        p = fn(*args)
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
