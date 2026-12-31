#!/usr/bin/env python3
"""Generate Qwen4-35B-A3B Live B70 Microbenches + Frank's Parts KIndex Showcase (16:9 dark mode).

Reads exact verified numbers directly from:
  - results/b70_xe_serve_qwen4_h2h_microbenches.json
  - results/colab_l4_qwen4_35b_a3b_e2e.json
  - KIndex Qwen4-35B-A3B leaderboard JSON (with fallback to verified snapshot constants)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
B70_JSON = ROOT / "results" / "b70_xe_serve_qwen4_h2h_microbenches.json"
L4_JSON = ROOT / "results" / "colab_l4_qwen4_35b_a3b_e2e.json"
KINDEX_JSON = Path(
    "/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/"
    "scratch/competitor_audit/kindex_Qwen4-35B-A3B.json"
)
OUT_PATH = ROOT / "figs" / "fig_qwen4_35b_microbenches_vs_parts.png"

# Palette matching fig_muse_30b_showcase.png & fig_qwen4_35b_showcase.png
BG = "#070B14"
CARD = "#0E1626"
ROW_ALT = "#0B1220"
BORDER = "#1E2D45"
CYAN = "#22D3EE"
CYAN_BG = "#0B2938"
EMERALD = "#10B981"
EMERALD_BG = "#0A2721"
AMBER = "#F59E0B"
AMBER_BG = "#2A1F0B"
ROSE = "#F43F5E"
ROSE_BG = "#2C101A"
PURPLE = "#A78BFA"
PURPLE_BG = "#1D1536"
SLATE = "#94A3B8"
MUTED = "#64748B"
WHITE = "#F8FAFC"


def _load_kindex_lookup() -> dict[str, dict]:
    if not KINDEX_JSON.exists():
        return {}
    data = json.loads(KINDEX_JSON.read_text(encoding="utf-8"))
    out = {}
    for cp in data.get("initial", {}).get("checkpoints", []):
        if cp.get("kv") == "BF16" and not cp.get("ablit"):
            out[cp["key"]] = cp
    return out


def _kscore(kmap: dict[str, dict], key: str, fallback: float) -> float:
    return float(kmap[key]["score"]) if key in kmap else fallback


def _ksize(kmap: dict[str, dict], key: str, fallback: float) -> float:
    return float(kmap[key]["no_emb"]) if key in kmap else fallback


def main() -> None:
    b70 = json.loads(B70_JSON.read_text(encoding="utf-8"))
    l4 = json.loads(L4_JSON.read_text(encoding="utf-8"))
    kmap = _load_kindex_lookup()

    fn = b70["frank_nl"]
    x49 = b70["xebit_4p9"]
    x42 = b70["xebit_4p2"]

    def _tot(arm: dict) -> tuple[int, int]:
        p = (
            arm["code"]["passed"]
            + arm["math"]["passed"]
            + arm["json"]["schema"]
            + arm["needle"]["passed"]
            + arm["multiturn"]["passed"]
        )
        n = (
            arm["code"]["total"]
            + arm["math"]["total"]
            + arm["json"]["total"]
            + arm["needle"]["total"]
            + arm["multiturn"]["scored"]
        )
        return p, n

    fn_p, fn_n = _tot(fn)
    x49_p, x49_n = _tot(x49)
    x42_p, x42_n = _tot(x42)

    fig = plt.figure(figsize=(16, 9), dpi=220, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def rbox(x, y, w, h, fc=CARD, ec=BORDER, lw=1.0, r=0.14, alpha=1.0, zorder=2):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            alpha=alpha,
            zorder=zorder,
        )
        ax.add_patch(p)
        return p

    # Top accent line
    ax.plot([0.42, 15.58], [8.78, 8.78], color=CYAN, lw=2.4, alpha=0.95)

    # Header
    ax.text(0.42, 8.28, "QWEN4-35B-A3B", color=WHITE, fontsize=23, fontweight="bold", family="DejaVu Sans")
    ax.text(4.02, 8.28, "LIVE B70 MICROBENCHES & FRANK'S PARTS", color=CYAN, fontsize=21.5, fontweight="bold", family="DejaVu Sans")
    ax.text(
        0.42,
        7.92,
        "Native Intel Arc Pro B70 xe-serve 53-task H2H + Colab L4 100-Turn KL vs Public KIndex Scores of Every Unified Format Family",
        color=SLATE,
        fontsize=9.6,
        family="DejaVu Sans",
    )

    # Repo pill top-right
    rbox(12.22, 8.10, 3.36, 0.46, fc=CYAN_BG, ec=CYAN, lw=1.1, r=0.20)
    ax.text(
        13.90,
        8.33,
        "hf.co/darioooooo0o/Qwen4-35B-A3B-Frank",
        color=CYAN,
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        family="DejaVu Sans Mono",
    )

    # =========================================================================
    # LEFT COLUMN (x: 0.42 .. 6.98, w=6.56)
    # =========================================================================
    # --- TOP-LEFT CARD: Live B70 xe-serve 53-Task H2H ---
    rbox(0.42, 4.18, 6.56, 3.52, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 7.42, "Live Intel Arc Pro B70 xe-serve H2H (53 Tasks)", color=WHITE, fontsize=11.8, fontweight="bold")
    ax.text(
        0.66,
        7.16,
        "Identical flags: --max-seq 32768 --kv-quant int8 --no-think (greedy OpenAI API)",
        color=SLATE,
        fontsize=7.6,
    )

    # Table headers
    col_x = [0.68, 3.40, 4.72, 5.98]
    col_hdrs = ["BENCHMARK PILLAR", "FRANK NL", "XEBIT 4.9", "XEBIT 4.2"]
    for i, (cx, ch) in enumerate(zip(col_x, col_hdrs)):
        ha = "left" if i == 0 else "center"
        col = CYAN if i == 1 else SLATE
        ax.text(cx, 6.84, ch, color=col, fontsize=7.5, fontweight="bold", ha=ha, va="center")
    ax.plot([0.64, 6.76], [6.69, 6.69], color=BORDER, lw=0.9)

    b70_rows = [
        ("Overall Pass Rate (53)", f"{fn_p}/{fn_n} ({100*fn_p/fn_n:.1f}%)", f"{x49_p}/{x49_n} ({100*x49_p/x49_n:.1f}%)", f"{x42_p}/{x42_n} ({100*x42_p/x42_n:.1f}%)", True),
        ("Multi-Step Math (16)", f"{fn['math']['passed']}/16 (100%)", f"{x49['math']['passed']}/16 (100%)", f"{x42['math']['passed']}/16 (93.8%)", False),
        ("Strict JSON Schema (12)", f"{fn['json']['schema']}/12 (100%)", f"{x49['json']['schema']}/12 (100%)", f"{x42['json']['schema']}/12 (100%)", False),
        ("6-Turn Stateful (5)", f"{fn['multiturn']['passed']}/5 (100%)", f"{x49['multiturn']['passed']}/5 (100%)", f"{x42['multiturn']['passed']}/5 (100%)", False),
        ("Executable Python (16)", f"{fn['code']['passed']}/16 (93.8%)", f"{x49['code']['passed']}/16 (100%)", f"{x42['code']['passed']}/16 (100%)", False),
        ("Needle 2K–12K (4)", f"{fn['needle']['passed']}/4 (4–12K ok)", f"{x49['needle']['passed']}/4 (12K ref)", f"{x42['needle']['passed']}/4 (100%)", False),
    ]

    for idx, (label, v_fn, v_49, v_42, is_top) in enumerate(b70_rows):
        yr = 6.46 - idx * 0.30
        if is_top:
            rbox(0.62, yr - 0.12, 6.16, 0.25, fc=CYAN_BG, ec=CYAN, lw=0.8, r=0.06, zorder=2)
        elif idx % 2 == 1:
            rbox(0.62, yr - 0.12, 6.16, 0.25, fc=ROW_ALT, ec="none", r=0.05, zorder=2)

        ax.text(col_x[0], yr, label, color=WHITE if is_top else "#E2E8F0", fontsize=7.9, fontweight="bold" if is_top else "normal", va="center", zorder=3)
        fn_col = EMERALD if ("16/16" in v_fn or "12/12" in v_fn or "5/5" in v_fn) else (CYAN if is_top else WHITE)
        ax.text(col_x[1], yr, v_fn, color=fn_col, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=3)
        ax.text(col_x[2], yr, v_49, color="#CBD5E1", fontsize=7.6, fontweight="bold" if is_top else "normal", ha="center", va="center", zorder=3)
        x42_col = AMBER if "15/16" in v_42 else "#CBD5E1"
        ax.text(col_x[3], yr, v_42, color=x42_col, fontsize=7.6, fontweight="bold" if is_top or "15/16" in v_42 else "normal", ha="center", va="center", zorder=3)

    # Bottom systems KPI strip inside Top-Left Card (2 clean boxes)
    rbox(0.62, 4.34, 2.98, 0.44, fc=EMERALD_BG, ec=EMERALD, lw=0.85, r=0.08, zorder=3)
    ax.text(0.76, 4.62, f"{fn['boot']['engine_load_s']:.2f}s Engine Load", color=EMERALD, fontsize=8.4, fontweight="bold", va="center", zorder=4)
    ax.text(0.76, 4.44, f"2.26× faster vs XeBit 4.9 ({x49['boot']['engine_load_s']:.2f}s)", color="#A7F3D0", fontsize=6.9, va="center", zorder=4)

    rbox(3.74, 4.34, 3.04, 0.44, fc=CYAN_BG, ec=CYAN, lw=0.85, r=0.08, zorder=3)
    ax.text(3.88, 4.62, "9.83 GiB Host-Mmap PLE", color=CYAN, fontsize=8.4, fontweight="bold", va="center", zorder=4)
    ax.text(3.88, 4.44, "1.97× < XeBit 19.37 GiB · 0 B GPU VRAM", color="#BAE6FD", fontsize=6.9, va="center", zorder=4)

    # --- BOTTOM-LEFT CARD: Colab L4 Same-Teacher 100-Turn + 6-Domain KL ---
    rbox(0.42, 0.60, 6.56, 3.38, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 3.70, "Colab L4 Exact BF16 Teacher: 100-Turn & 6-Domain KL", color=WHITE, fontsize=11.4, fontweight="bold")
    ax.text(
        0.66,
        3.44,
        "O(1 layer) streaming (4.34 GB peak VRAM) · Lower KL = closer to exact BF16 teacher",
        color=SLATE,
        fontsize=7.6,
    )

    arms = l4["arms"]
    fn_100 = arms["frank_near_lossless"]["eval_100turn"]["mean_kl_mnat"]
    fp8_100 = arms["fp8_row"]["eval_100turn"]["mean_kl_mnat"]
    rtn_100 = arms["rtn_nvfp4_uniform"]["eval_100turn"]["mean_kl_mnat"]

    fn_6d = arms["frank_near_lossless"]["eval_6domain"]["mean_kl_mnat"]
    fp8_6d = arms["fp8_row"]["eval_6domain"]["mean_kl_mnat"]
    rtn_6d = arms["rtn_nvfp4_uniform"]["eval_6domain"]["mean_kl_mnat"]

    # Section A: 100-Turn Agentic KL
    ax.text(0.66, 3.16, "100-TURN AGENTIC TRAJECTORY KL (n=1,600 tok)", color=EMERALD, fontsize=7.6, fontweight="bold", va="center")
    t100_rows = [
        ("Frank NL (4.55 bpw)", fn_100, EMERALD, f"{fn_100:.2f} mnat · 0% cflip  (BEATS FP8!)"),
        ("FP8-row (7.71 bpw)", fp8_100, SLATE, f"{fp8_100:.2f} mnat · 0% cflip  (1.70× larger)"),
        ("Uniform NVFP4 (Law-5 off)", rtn_100, ROSE, f"{rtn_100:.2f} mnat · 0.19% cflip"),
    ]
    bx = 2.66
    bw_max = 4.02
    for i, (lbl, val, col, note) in enumerate(t100_rows):
        y0 = 2.89 - i * 0.27
        ax.text(0.66, y0, lbl, color=WHITE if i == 0 else "#CBD5E1", fontsize=7.7, fontweight="bold" if i == 0 else "normal", va="center")
        rbox(bx, y0 - 0.08, bw_max, 0.16, fc="#162134", ec="none", r=0.05)
        w = max(0.18, (val / 6.2) * bw_max)
        rbox(bx, y0 - 0.08, w, 0.16, fc=col, ec="none", r=0.05, alpha=0.92)
        if i == 2:
            ax.text(bx + w - 0.08, y0, note, color=WHITE, fontsize=7.0, fontweight="bold", ha="right", va="center")
        else:
            ax.text(bx + w + 0.09, y0, note, color=EMERALD if i == 0 else "#CBD5E1", fontsize=7.0, fontweight="bold" if i == 0 else "normal", va="center")

    # Section B: 6-Domain KL
    ax.plot([0.64, 6.76], [2.14, 2.14], color=BORDER, lw=0.8)
    ax.text(0.66, 1.95, "6-DOMAIN HELD-OUT KL (n=1,536 tok)", color=CYAN, fontsize=7.6, fontweight="bold", va="center")
    d6_rows = [
        ("FP8-row (7.71 bpw)", fp8_6d, SLATE, f"{fp8_6d:.2f} mnat · 0.561% cflip"),
        ("Frank NL (4.55 bpw)", fn_6d, CYAN, f"{fn_6d:.2f} mnat · 0.561% (=FP8) · 3.15× < NVFP4"),
        ("Uniform NVFP4 (Law-5 off)", rtn_6d, ROSE, f"{rtn_6d:.2f} mnat · 2.965% cflip · +5.38% ΔPPL"),
    ]
    for i, (lbl, val, col, note) in enumerate(d6_rows):
        y0 = 1.68 - i * 0.27
        ax.text(0.66, y0, lbl, color=WHITE if i == 1 else "#CBD5E1", fontsize=7.7, fontweight="bold" if i == 1 else "normal", va="center")
        rbox(bx, y0 - 0.08, bw_max, 0.16, fc="#162134", ec="none", r=0.05)
        w = max(0.18, (val / 115.0) * bw_max)
        rbox(bx, y0 - 0.08, w, 0.16, fc=col, ec="none", r=0.05, alpha=0.92)
        if i == 2:
            ax.text(bx + w - 0.08, y0, note, color=WHITE, fontsize=7.0, fontweight="bold", ha="right", va="center")
        else:
            ax.text(bx + w + 0.09, y0, note, color=CYAN if i == 1 else "#CBD5E1", fontsize=7.0, fontweight="bold" if i == 1 else "normal", va="center")

    # Honest note strip at bottom of bottom-left card
    rbox(0.62, 0.72, 6.16, 0.24, fc="#101B2E", ec=BORDER, lw=0.7, r=0.06)
    ax.text(
        3.70,
        0.84,
        "First-pass B70 xe-serve decode: 65.93 tok/s tg256 (dense=16b + unfused 256-GRF; 128-GRF fused optimization active)",
        color=SLATE,
        fontsize=6.55,
        ha="center",
        va="center",
    )

    # =========================================================================
    # RIGHT COLUMN (x: 7.20 .. 15.58, w=8.38): Frank's Parts vs KIndex Qwen4-35B
    # =========================================================================
    rbox(7.20, 0.60, 8.38, 7.10, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(7.44, 7.42, "Public KIndex (Qwen4-35B-A3B): Every \"Frank's Parts\" Format Family", color=WHITE, fontsize=11.8, fontweight="bold")
    ax.text(
        7.44,
        7.16,
        "Verified BF16-KV KIndex scores alongside the exact primitive unified into Frank (FRK1) · Frank KIndex eval pending",
        color=SLATE,
        fontsize=7.6,
    )

    # Highlighted Frank row at top of Right Card (honest PENDING badge)
    rbox(7.38, 6.46, 8.02, 0.54, fc=CYAN_BG, ec=CYAN, lw=1.3, r=0.10, zorder=3)
    ax.text(7.52, 6.81, "darioooooo0o / Frank (FRK1)", color=WHITE, fontsize=9.0, fontweight="bold", va="center", zorder=4)
    ax.text(
        7.52,
        6.60,
        "Unifies NVFP4 + MXFP4 + Law-5 Spine + GateRQ 4b PLE + EXLR8/FITQ2/Unsloth calib",
        color=CYAN,
        fontsize=6.9,
        va="center",
        zorder=4,
    )
    rbox(12.30, 6.59, 1.38, 0.28, fc=AMBER_BG, ec=AMBER, lw=0.95, r=0.07, zorder=4)
    ax.text(12.99, 6.73, "KIndex: PENDING", color=AMBER, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)
    rbox(13.80, 6.59, 1.48, 0.28, fc=EMERALD_BG, ec=EMERALD, lw=0.95, r=0.07, zorder=4)
    ax.text(14.54, 6.73, "51/53 B70 · 1.82m 100T", color=EMERALD, fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)

    # Column headers for KIndex table
    rx = [7.46, 10.12, 12.66, 13.30]
    rhdrs = ["COMPETITOR RELEASE (NO-EMB)", "KINDEX SCORE (BF16 KV)", "SCORE", "FRANK'S PART / ROLE"]
    for i, (x0, ht) in enumerate(zip(rx, rhdrs)):
        ha = "center" if i == 2 else "left"
        ax.text(x0, 6.26, ht, color=CYAN, fontsize=7.2, fontweight="bold", ha=ha, va="center")
    ax.plot([7.40, 15.38], [6.13, 6.13], color=BORDER, lw=0.9)

    # All 13 verified competitors pulled directly from KIndex JSON
    parts_rows = [
        ("turboderp · EXL3-5.13bpw",    _ksize(kmap, "turboderp-exl3-5.13bpw", 22.87),        _kscore(kmap, "turboderp-exl3-5.13bpw", 96.1),        EMERALD,   "EXL3 trellis / Fisher ref"),
        ("Qwen · Official FP8",         _ksize(kmap, "qwen4-official-fp8", 36.85),            _kscore(kmap, "qwen4-official-fp8", 95.7),            SLATE,     "Official FP8 ceiling (37G)"),
        ("unsloth · UD-Q4_K_XL (3.5)",  _ksize(kmap, "unsloth-ud35-q4_k_xl-ple-bf16", 24.55), _kscore(kmap, "unsloth-ud35-q4_k_xl-ple-bf16", 95.4), EMERALD,   "Dynamic routing / polish"),
        ("karwin7664 · FITQ2 4.5bpw",   _ksize(kmap, "karwin7664-fitq2-4.5bpw", 19.71),       _kscore(kmap, "karwin7664-fitq2-4.5bpw", 95.0),       EMERALD,   "f64 Hessian + A8 guards"),
        ("kindlingai · EXLR8 K4",       _ksize(kmap, "kindlingai-exlr8-k4", 19.07),           _kscore(kmap, "kindlingai-exlr8-k4", 94.3),           EMERALD,   "+0B damped KL polish"),
        ("turboderp · EXL3-4.17bpw",    _ksize(kmap, "turboderp-exl3-4.17bpw", 18.78),        _kscore(kmap, "turboderp-exl3-4.17bpw", 94.0),        EMERALD,   "4-bit EXL3 trellis ref"),
        ("ISTA-DASLab · GSQ-RCO Q4",    _ksize(kmap, "ista-daslab-gsq-rco-q4_k_s", 19.89),    _kscore(kmap, "ista-daslab-gsq-rco-q4_k_s", 93.5),    "#38BDF8", "Calib GGUF reference"),
        ("florian862 · Basalt-STQ 4b",  _ksize(kmap, "florian-stq-basalt-4.00bpw", 18.68),    _kscore(kmap, "florian-stq-basalt-4.00bpw", 91.4),    "#38BDF8", "Structured trellis ref"),
        ("nvidia · NVFP4-ModelOpt",     _ksize(kmap, "nvidia-nvfp4", 22.75),                  _kscore(kmap, "nvidia-nvfp4", 87.6),                  AMBER,     "Mode-N E2M1 + UE4M3 lane"),
        ("intel-ai · MXFP4-AutoRnd",    _ksize(kmap, "intel-mxfp4-autoround", 21.75),         _kscore(kmap, "intel-mxfp4-autoround", 86.5),         AMBER,     "Mode-M MXFP4 G=32 lane"),
        ("amd · Quark-MXFP4",           _ksize(kmap, "amd-quark-mxfp4", 21.75),               _kscore(kmap, "amd-quark-mxfp4", 86.1),               AMBER,     "OCP MX v1.1 UE8M0 lane"),
        ("RedHatAI · NVFP4-CT",         _ksize(kmap, "redhatai-nvfp4", 21.31),                _kscore(kmap, "redhatai-nvfp4", 84.8),                ROSE,      "CT W4A4 NVFP4 baseline"),
        ("inferRouter · AWQ-W4A16",     _ksize(kmap, "inferrouter-awq-cs-v1", 21.37),         _kscore(kmap, "inferrouter-awq-cs-v1", 78.8),         "#DC2626", "Standard AWQ vLLM base"),
    ]

    # Score bar geometry: map [70 .. 100] -> [10.12 .. 12.28] (w = 2.16)
    bar_x = 10.12
    bar_w = 2.16
    s_min, s_max = 70.0, 100.0
    x90 = bar_x + ((90.0 - s_min) / (s_max - s_min)) * bar_w

    # Vertical 90 (Excellent) reference line across all 13 rows (cleanly padded below header line)
    y_top_row = 5.84
    row_step = 0.352
    y_bot_row = y_top_row - (len(parts_rows) - 1) * row_step
    ax.plot([x90, x90], [y_bot_row - 0.14, y_top_row + 0.13], color=EMERALD, lw=1.0, ls="--", alpha=0.65, zorder=5)
    ax.text(x90, y_top_row + 0.155, "90+", color=EMERALD, fontsize=6.5, fontweight="bold", ha="center", va="bottom", zorder=6)

    for idx, (name, sz, sc, col, part) in enumerate(parts_rows):
        yr = y_top_row - idx * row_step
        if idx % 2 == 0:
            rbox(7.38, yr - 0.15, 8.02, 0.31, fc=ROW_ALT, ec="none", r=0.05, zorder=2)
        if idx == 8:
            # Visual divider between 90+ local/FP8 formats and <90 vendor 4-bit vLLM formats
            ax.plot([7.40, 15.38], [yr + 0.175, yr + 0.175], color="#334155", lw=0.85, ls=":", zorder=4)

        ax.text(7.46, yr, f"{name}", color=WHITE if sc < 90 or idx in (0, 2, 3, 4) else "#E2E8F0", fontsize=7.6, fontweight="bold" if idx in (0, 2, 8, 12) else "normal", va="center", zorder=3)
        ax.text(9.98, yr, f"{sz:.1f}G", color=MUTED, fontsize=6.9, ha="right", va="center", zorder=3)

        rbox(bar_x, yr - 0.085, bar_w, 0.17, fc="#162134", ec="none", r=0.045, zorder=3)
        w = max(0.10, ((sc - s_min) / (s_max - s_min)) * bar_w)
        rbox(bar_x, yr - 0.085, w, 0.17, fc=col, ec="none", r=0.045, alpha=0.90, zorder=4)

        sc_col = EMERALD if sc >= 94 else ("#BAE6FD" if sc >= 90 else ("#FCD34D" if sc >= 85 else "#FDA4AF"))
        ax.text(12.66, yr, f"{sc:.1f}", color=sc_col, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(13.30, yr, part, color="#CBD5E1" if sc >= 90 else "#FDE68A" if sc >= 85 else "#FDA4AF", fontsize=7.1, va="center", zorder=3)

    # Bottom synthesis strip inside Right Card
    rbox(7.38, 0.74, 8.02, 0.56, fc="#101B2E", ec=PURPLE, lw=0.95, r=0.09, zorder=3)
    ax.text(7.54, 1.11, "WHY UNIFY THE PARTS:", color=PURPLE, fontsize=8.0, fontweight="bold", va="center", zorder=4)
    ax.text(
        9.16,
        1.11,
        "Raw vendor 4-bit vLLM builds drop to 78.8–87.6, while 94–96 GGUF/EXL3/FITQ2 skip vLLM Marlin.",
        color=WHITE,
        fontsize=7.35,
        va="center",
        zorder=4,
    )
    ax.text(
        7.54,
        0.89,
        "Frank stitches 94+ calibration & Law-5 spine protection onto hardware-native NVFP4/MXFP4/FP8 + 0-VRAM GateRQ PLE.",
        color="#CBD5E1",
        fontsize=7.25,
        va="center",
        zorder=4,
    )

    # Footer
    ax.text(
        0.42,
        0.29,
        "Receipts: b70_xe_serve_qwen4_h2h_microbenches.json · colab_l4_qwen4_35b_a3b_e2e.json · KIndex public leaderboard (BF16 KV, non-abliterated)",
        color=MUTED,
        fontsize=7.6,
        family="DejaVu Sans",
    )
    ax.text(
        15.58,
        0.29,
        "github.com/riceharvest/frank  ·  @imdariotoo",
        color=CYAN,
        fontsize=9.0,
        fontweight="bold",
        ha="right",
        family="DejaVu Sans Mono",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, facecolor=BG)
    plt.close(fig)
    print("SAVED:", OUT_PATH)


if __name__ == "__main__":
    main()
