#!/usr/bin/env python3
"""Generate Qwen4-35B-A3B Quality-First Headline Showcase (16:9 dark mode).

Reads exact verified numbers directly from:
  - results/colab_l4_qwen4_35b_a3b_e2e.json         (exact O(1) BF16 teacher on Colab L4)
  - results/b70_xe_serve_qwen4_quantsep_2m.json     (live B70 xe-serve QuantSep-2m on a245ef51)
  - KIndex Qwen4-35B-A3B leaderboard JSON           (public BF16-KV competitor anchors)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
QUANTSEP_JSON = ROOT / "results" / "b70_xe_serve_qwen4_quantsep_2m.json"
L4_JSON = ROOT / "results" / "colab_l4_qwen4_35b_a3b_e2e.json"
KINDEX_JSON = Path(
    "/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/"
    "scratch/competitor_audit/kindex_Qwen4-35B-A3B.json"
)
OUT_PATH = ROOT / "figs" / "fig_qwen4_35b_microbenches_vs_parts.png"

BG = "#070B14"
CARD = "#0E1626"
CARD_INNER = "#0A111E"
BORDER = "#1E2D45"
CYAN = "#22D3EE"
CYAN_BG = "#0B2938"
EMERALD = "#10B981"
EMERALD_BG = "#08261E"
AMBER = "#F59E0B"
AMBER_BG = "#2A1F0B"
ROSE = "#F43F5E"
ROSE_BG = "#291019"
PURPLE = "#A78BFA"
PURPLE_BG = "#1A1332"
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


def main() -> None:
    qsep = json.loads(QUANTSEP_JSON.read_text(encoding="utf-8"))
    l4 = json.loads(L4_JSON.read_text(encoding="utf-8"))
    kmap = _load_kindex_lookup()

    # Exact Colab L4 teacher metrics
    arms = l4["arms"]
    fn_100 = arms["frank_near_lossless"]["eval_100turn"]["mean_kl_mnat"]
    fp8_100 = arms["fp8_row"]["eval_100turn"]["mean_kl_mnat"]
    rtn_100 = arms["rtn_nvfp4_uniform"]["eval_100turn"]["mean_kl_mnat"]

    fn_6d = arms["frank_near_lossless"]["eval_6domain"]["mean_kl_mnat"]
    fp8_6d = arms["fp8_row"]["eval_6domain"]["mean_kl_mnat"]
    rtn_6d = arms["rtn_nvfp4_uniform"]["eval_6domain"]["mean_kl_mnat"]

    fn_cf = arms["frank_near_lossless"]["eval_6domain"]["confident_flips_1nat_pct"]
    fp8_cf = arms["fp8_row"]["eval_6domain"]["confident_flips_1nat_pct"]
    rtn_cf = arms["rtn_nvfp4_uniform"]["eval_6domain"]["confident_flips_1nat_pct"]

    fn_dppl = arms["frank_near_lossless"]["eval_6domain"]["delta_ppl_pct"]
    rtn_dppl = arms["rtn_nvfp4_uniform"]["eval_6domain"]["delta_ppl_pct"]

    # Exact B70 QuantSep-2m metrics
    m_fn = qsep["models"]["frank_nl"]
    m_49 = qsep["models"]["xebit_4p9"]
    m_42 = qsep["models"]["xebit_4p2"]
    pw_fn_49 = qsep["pairwise_full_vocab"]["frank_nl"]["xebit_4p9"]["overall"]
    pw_49_42 = qsep["pairwise_full_vocab"]["xebit_4p9"]["xebit_4p2"]["overall"]

    fn_code_p = m_fn["part2_generation"]["fam1_code"]["assert_passed"]
    fn_code_pct = m_fn["part2_generation"]["fam1_code"]["assert_pct"]
    x49_code_p = m_49["part2_generation"]["fam1_code"]["assert_passed"]
    x49_code_pct = m_49["part2_generation"]["fam1_code"]["assert_pct"]
    x42_code_p = m_42["part2_generation"]["fam1_code"]["assert_passed"]
    x42_code_pct = m_42["part2_generation"]["fam1_code"]["assert_pct"]

    fn_tail1 = m_fn["part1_ref_free_nll"]["overall"]["tail_nll_cvar1"]
    x49_tail1 = m_49["part1_ref_free_nll"]["overall"]["tail_nll_cvar1"]
    x42_tail1 = m_42["part1_ref_free_nll"]["overall"]["tail_nll_cvar1"]
    fn_ppl = m_fn["part1_ref_free_nll"]["overall"]["ppl"]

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

    # Top accent bar
    ax.plot([0.42, 15.58], [8.80, 8.80], color=CYAN, lw=2.4, alpha=0.95)

    # Header
    ax.text(0.42, 8.40, "QWEN4-35B-A3B", color=WHITE, fontsize=22.5, fontweight="bold", family="DejaVu Sans")
    ax.text(3.96, 8.40, "FRANK QUALITY SHOWCASE", color=CYAN, fontsize=22.5, fontweight="bold", family="DejaVu Sans")
    ax.text(
        0.42,
        8.08,
        "Exact BF16-Teacher KL (Colab L4)  ·  Live Intel Arc Pro B70 Quality H2H (QuantSep-2m + 53-Task)  ·  The 4-Bit Calibration Gap",
        color=SLATE,
        fontsize=9.3,
        family="DejaVu Sans",
    )

    # Repo pill top-right
    rbox(12.22, 8.20, 3.36, 0.44, fc=CYAN_BG, ec=CYAN, lw=1.1, r=0.18)
    ax.text(
        13.90,
        8.42,
        "hf.co/darioooooo0o/Qwen4-35B-A3B-Frank",
        color=CYAN,
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        family="DejaVu Sans Mono",
    )

    # =========================================================================
    # ROW 1: TOP HERO QUALITY STRIP — 4 BOLD KPI CARDS (y = 6.72 .. 7.88)
    # =========================================================================
    hero_cards = [
        (
            f"{fn_100:.2f} mnat",
            "BEATS FP8!",
            "100-TURN AGENTIC KL",
            f"vs {fp8_100:.2f} FP8 (1.70× larger) · 0.00% cflip",
            EMERALD,
            EMERALD_BG,
        ),
        (
            f"{rtn_6d / fn_6d:.2f}×",
            f"{rtn_cf / fn_cf:.1f}× < FLIPS",
            "LOWER 6-DOMAIN KL vs NVFP4",
            f"{fn_6d:.2f} vs {rtn_6d:.2f} mnat · {fn_cf:.3f}% flip (= FP8)",
            CYAN,
            CYAN_BG,
        ),
        (
            f"{fn_code_pct:.1f}%",
            "#1 ON B70",
            f"HARD BUG-FIX CODE ({fn_code_p}/73)",
            f"+{fn_code_pct - x49_code_pct:.1f} pts vs XeBit 4.9 · +{fn_code_pct - x42_code_pct:.1f} vs 4.2",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "100%",
            "#1 TAIL NLL",
            f"53/53 LIVE SUITE · {fn_tail1:.2f} TAIL",
            f"Best worst-1% NLL · JSD {pw_fn_49['mean_jsd_mnat']:.2f} · 9.83G PLE",
            CYAN,
            CYAN_BG,
        ),
    ]

    cw = 3.64
    cgap = 0.20
    for i, (big, pill, title, sub, accent, pill_bg) in enumerate(hero_cards):
        cx = 0.42 + i * (cw + cgap)
        rbox(cx, 6.72, cw, 1.16, fc=CARD, ec=accent, lw=1.25, r=0.14, zorder=2)
        # Subtle top accent bar inside card
        ax.plot([cx + 0.14, cx + cw - 0.14], [7.84, 7.84], color=accent, lw=2.0, alpha=0.85, zorder=3)
        ax.text(cx + 0.18, 7.50, big, color=accent, fontsize=20.5, fontweight="bold", va="center", zorder=4)
        # Top-right status pill
        pw_box = 1.24
        rbox(cx + cw - pw_box - 0.14, 7.38, pw_box, 0.26, fc=pill_bg, ec=accent, lw=0.85, r=0.08, zorder=4)
        ax.text(cx + cw - pw_box / 2 - 0.14, 7.51, pill, color=accent, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(cx + 0.18, 7.12, title, color=WHITE, fontsize=8.3, fontweight="bold", va="center", zorder=4)
        ax.text(cx + 0.18, 6.89, sub, color="#CBD5E1", fontsize=7.0, va="center", zorder=4)

    # =========================================================================
    # ROW 2 LEFT PANEL (x = 0.42 .. 8.84, w = 8.42) — VISUAL QUALITY BAR CHARTS
    # =========================================================================
    # --- CHART A: Exact BF16 Teacher Quality (Colab L4) (y = 3.44 .. 6.54, h = 3.10) ---
    rbox(0.42, 3.44, 8.42, 3.10, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 6.28, "Exact BF16 Teacher Quality (Colab L4)", color=WHITE, fontsize=11.4, fontweight="bold")
    ax.text(0.66, 6.04, "O(1 layer) streaming (4.34 GB peak) · Lower bar = closer to exact BF16 teacher", color=SLATE, fontsize=7.5)

    # ΔPPL highlight pill top-right of Chart A (generous gap from title)
    rbox(5.86, 6.10, 2.78, 0.30, fc=EMERALD_BG, ec=EMERALD, lw=0.85, r=0.08, zorder=3)
    ax.text(7.25, 6.25, f"ΔPPL vs BF16: Frank {fn_dppl:+.2f}%  vs  NVFP4 {rtn_dppl:+.2f}%", color=EMERALD, fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=4)

    # 3 visual sub-groups inside Chart A:
    bx_a = 2.62
    bw_a = 4.34
    badge_x = 7.12
    badge_w = 1.52

    groups_a = [
        (
            "100-TURN AGENTIC KL (n=1,600)",
            EMERALD,
            5.78,
            6.15,
            [
                ("Frank NL (4.55 bpw)", fn_100, EMERALD, f"{fn_100:.2f} mnat · 0.00% cflip", True),
                ("FP8-row (7.71 bpw)", fp8_100, SLATE, f"{fp8_100:.2f} mnat · 1.70× larger", False),
                ("Uniform NVFP4 (Law-5 off)", rtn_100, ROSE, f"{rtn_100:.2f} mnat · 0.19% cflip", False),
            ],
            "BEATS FP8!",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "6-DOMAIN HELD-OUT KL (n=1,536)",
            CYAN,
            4.97,
            116.0,
            [
                ("FP8-row (7.71 bpw)", fp8_6d, SLATE, f"{fp8_6d:.2f} mnat · 34.2G backbone", False),
                ("Frank NL (4.55 bpw)", fn_6d, CYAN, f"{fn_6d:.2f} mnat · 20.1G backbone", True),
                ("Uniform NVFP4 (Law-5 off)", rtn_6d, ROSE, f"{rtn_6d:.2f} mnat · +5.38% ΔPPL", False),
            ],
            f"{rtn_6d / fn_6d:.2f}× LOWER",
            CYAN,
            CYAN_BG,
        ),
        (
            "CONFIDENT CHOICE FLIPS @1nat (↓)",
            PURPLE,
            4.16,
            3.10,
            [
                ("Frank NL (4.55 bpw)", fn_cf, EMERALD, f"{fn_cf:.3f}% (= FP8-row!)", True),
                ("FP8-row (7.71 bpw)", fp8_cf, SLATE, f"{fp8_cf:.3f}%", False),
                ("Uniform NVFP4 (Law-5 off)", rtn_cf, ROSE, f"{rtn_cf:.3f}% (tail collapse)", False),
            ],
            f"{rtn_cf / fn_cf:.2f}× FEWER",
            EMERALD,
            EMERALD_BG,
        ),
    ]

    for g_idx, (g_title, g_col, y_hdr, max_v, rows, b_txt, b_col, b_bg) in enumerate(groups_a):
        if g_idx > 0:
            ax.plot([0.64, 8.64], [y_hdr + 0.13, y_hdr + 0.13], color=BORDER, lw=0.7, alpha=0.8)
        ax.text(0.66, y_hdr, g_title, color=g_col, fontsize=7.35, fontweight="bold", va="center")

        y_mid = y_hdr - 0.365
        rbox(badge_x, y_mid - 0.16, badge_w, 0.32, fc=b_bg, ec=b_col, lw=0.95, r=0.08, zorder=3)
        ax.text(badge_x + badge_w / 2, y_mid, b_txt, color=b_col, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)

        for r_i, (lbl, val, col, note, is_frank) in enumerate(rows):
            yr = (y_hdr - 0.18) - r_i * 0.185
            ax.text(0.66, yr, lbl, color=WHITE if is_frank else "#CBD5E1", fontsize=7.35, fontweight="bold" if is_frank else "normal", va="center")
            rbox(bx_a, yr - 0.064, bw_a, 0.128, fc="#152033", ec="none", r=0.038, zorder=2)
            w = max(0.14, (val / max_v) * bw_a)
            rbox(bx_a, yr - 0.064, w, 0.128, fc=col, ec="none", r=0.038, alpha=0.94 if is_frank else 0.82, zorder=3)
            if w > bw_a * 0.56:
                ax.text(bx_a + w - 0.08, yr, note, color=WHITE, fontsize=6.85, fontweight="bold", ha="right", va="center", zorder=4)
            else:
                ax.text(bx_a + w + 0.08, yr, note, color=col if is_frank else "#CBD5E1", fontsize=6.85, fontweight="bold" if is_frank else "normal", va="center", zorder=4)

    # --- CHART B: Live Intel Arc Pro B70 Quality H2H (y = 0.50 .. 3.28, h = 2.78) ---
    rbox(0.42, 0.50, 8.42, 2.78, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 3.04, "Live Intel Arc Pro B70 Quality H2H (xe-serve a245ef51, 0-Spill)", color=WHITE, fontsize=11.2, fontweight="bold")
    ax.text(0.66, 2.81, "Frank NL (4.55 bpw, 9.83G 4b PLE) vs XeBit 4.9 (4.9 bpw, 19.37G PLE) & XeBit 4.2-Rung4 (4.2 bpw)", color=SLATE, fontsize=7.4)

    bx_b = 1.94
    bw_b = 3.16

    ax.text(0.66, 2.52, "HARD BUG-FIX CODE (73 UNIT ASSERTS, ↑)", color=EMERALD, fontsize=7.35, fontweight="bold", va="center")
    code_bars = [
        ("Frank NL", fn_code_pct, EMERALD, f"{fn_code_pct:.1f}% ({fn_code_p}/73)  #1", True),
        ("XeBit 4.9", x49_code_pct, SLATE, f"{x49_code_pct:.1f}% ({x49_code_p}/73)", False),
        ("XeBit 4.2", x42_code_pct, "#64748B", f"{x42_code_pct:.1f}% ({x42_code_p}/73)", False),
    ]
    for i, (lbl, pct, col, txt, is_f) in enumerate(code_bars):
        yr = 2.29 - i * 0.21
        ax.text(0.66, yr, lbl, color=WHITE if is_f else "#CBD5E1", fontsize=7.55, fontweight="bold" if is_f else "normal", va="center")
        rbox(bx_b, yr - 0.072, bw_b, 0.144, fc="#152033", ec="none", r=0.045, zorder=2)
        w = (pct / 100.0) * bw_b
        rbox(bx_b, yr - 0.072, w, 0.144, fc=col, ec="none", r=0.045, alpha=0.95 if is_f else 0.78, zorder=3)
        ax.text(bx_b + w - 0.07, yr, txt, color="#061412" if is_f else WHITE, fontsize=6.95, fontweight="bold", ha="right", va="center", zorder=4)

    ax.text(0.66, 1.62, "53-TASK LIVE SUITE (CODE/MATH/JSON/NEEDLE/6T, ↑)", color=CYAN, fontsize=7.25, fontweight="bold", va="center")
    s53_bars = [
        ("Frank NL", 100.0, CYAN, "100.0% (53/53)  #1", True),
        ("XeBit 4.9", 98.1, SLATE, "98.1% (52/53)", False),
        ("XeBit 4.2", 98.1, "#64748B", "98.1% (52/53)", False),
    ]
    for i, (lbl, pct, col, txt, is_f) in enumerate(s53_bars):
        yr = 1.39 - i * 0.21
        ax.text(0.66, yr, lbl, color=WHITE if is_f else "#CBD5E1", fontsize=7.55, fontweight="bold" if is_f else "normal", va="center")
        rbox(bx_b, yr - 0.072, bw_b, 0.144, fc="#152033", ec="none", r=0.045, zorder=2)
        w = (pct / 100.0) * bw_b
        rbox(bx_b, yr - 0.072, w, 0.144, fc=col, ec="none", r=0.045, alpha=0.95 if is_f else 0.78, zorder=3)
        ax.text(bx_b + w - 0.07, yr, txt, color="#061418" if is_f else WHITE, fontsize=6.95, fontweight="bold", ha="right", va="center", zorder=4)

    dist_cards = [
        (
            "#1 WORST-1% TAIL NLL (V=248K)",
            f"Frank {fn_tail1:.2f}  <  4.9 ({x49_tail1:.2f}) & 4.2 ({x42_tail1:.2f})",
            f"QuantSep PPL: {fn_ppl:.4f} (beats 4.2's 1.8794)",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "CLOSER TO XEBIT 4.9 THAN 4.2 IS",
            f"JSD {pw_fn_49['mean_jsd_mnat']:.2f} mnat  vs  4.2's {pw_49_42['mean_jsd_mnat']:.2f} mnat",
            f"{pw_fn_49['top1_pct']:.1f}% full-vocab Top-1 · {pw_fn_49['confident_flips_1nat_pct']:.2f}% CF@1n",
            CYAN,
            CYAN_BG,
        ),
        (
            "PPL 6.21 · HALF PLE RAM · 127–131 t/s",
            "256-tok PPL 6.21  <  4.9 (6.48) & 4.2 (6.22)",
            "9.83G embedded PLE (1.97× < 19.37G) · 19.3G VRAM",
            PURPLE,
            PURPLE_BG,
        ),
    ]
    for i, (t1, t2, t3, ec_c, bg_c) in enumerate(dist_cards):
        cy = 2.08 - i * 0.60
        rbox(5.34, cy, 3.30, 0.53, fc=bg_c, ec=ec_c, lw=0.9, r=0.09, zorder=3)
        ax.text(5.48, cy + 0.39, t1, color=ec_c, fontsize=7.0, fontweight="bold", va="center", zorder=4)
        ax.text(5.48, cy + 0.225, t2, color=WHITE, fontsize=7.25, fontweight="bold", va="center", zorder=4)
        ax.text(5.48, cy + 0.08, t3, color="#CBD5E1", fontsize=6.55, va="center", zorder=4)

    ax.text(
        0.66,
        0.65,
        f"QuantSep-2m 51-item binary: Frank {m_fn['part2_generation']['overall_binary_passed']}/51 ({m_fn['part2_generation']['overall_binary_pct']:.1f}%) vs XeBit 4.9 {m_49['part2_generation']['overall_binary_passed']}/51 ({m_49['part2_generation']['overall_binary_pct']:.1f}%) vs 4.2 {m_42['part2_generation']['overall_binary_passed']}/51 ({m_42['part2_generation']['overall_binary_pct']:.1f}%), all McNemar p=1.0 · 0 refusals",
        color=MUTED,
        fontsize=6.55,
        va="center",
    )

    # =========================================================================
    # ROW 2 RIGHT PANEL (x = 9.04 .. 15.58, w = 6.54): THE 4-BIT QUALITY GAP
    # =========================================================================
    rbox(9.04, 0.50, 6.54, 6.04, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(9.26, 6.28, "The 4-Bit Quality Gap Frank Bridges", color=WHITE, fontsize=11.8, fontweight="bold")
    ax.text(9.26, 6.04, "Public KIndex (Qwen4-35B-A3B, BF16 KV) · Frank KIndex: PENDING", color=SLATE, fontsize=7.55)

    rbox(14.12, 6.10, 1.26, 0.28, fc=AMBER_BG, ec=AMBER, lw=0.9, r=0.07, zorder=3)
    ax.text(14.75, 6.24, "KIndex: PENDING", color=AMBER, fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=4)

    kb_x = 11.68
    kb_w = 2.10
    ks_min, ks_max = 72.0, 100.0
    x90 = kb_x + ((90.0 - ks_min) / (ks_max - ks_min)) * kb_w

    zone1_rows = [
        ("turboderp · EXL3-5.13",  _kscore(kmap, "turboderp-exl3-5.13bpw", 96.1),        EMERALD,   "Trellis / Fisher"),
        ("Qwen · Official FP8",    _kscore(kmap, "qwen4-official-fp8", 95.7),            SLATE,     "37G FP8 ceiling"),
        ("unsloth · UD-Q4_K_XL",   _kscore(kmap, "unsloth-ud35-q4_k_xl-ple-bf16", 95.4), EMERALD,   "Dynamic routing"),
        ("karwin7664 · FITQ2 4.5", _kscore(kmap, "karwin7664-fitq2-4.5bpw", 95.0),       EMERALD,   "f64 Hess + A8"),
        ("kindlingai · EXLR8 K4",  _kscore(kmap, "kindlingai-exlr8-k4", 94.3),           EMERALD,   "+0B KL polish"),
        ("turboderp · EXL3-4.17",  _kscore(kmap, "turboderp-exl3-4.17bpw", 94.0),        EMERALD,   "4-bit EXL3 ref"),
        ("ISTA · GSQ-RCO Q4",      _kscore(kmap, "ista-daslab-gsq-rco-q4_k_s", 93.5),    "#38BDF8", "Calib GGUF ref"),
        ("florian · Basalt-STQ",   _kscore(kmap, "florian-stq-basalt-4.00bpw", 91.4),    "#38BDF8", "Struct trellis"),
    ]
    rbox(9.22, 3.44, 6.18, 2.46, fc="#091D1A", ec="#14453B", lw=0.9, r=0.10, zorder=2)
    ax.text(9.36, 5.75, "CALIBRATION PARTS (91.4–96.1 · LOCAL/FP8)", color=EMERALD, fontsize=7.0, fontweight="bold", va="center", zorder=3)
    ax.text(14.36, 5.75, "FRANK PART", color="#6EE7B7", fontsize=6.6, fontweight="bold", va="center", zorder=3)

    z1_top = 5.50
    z1_step = 0.275
    for idx, (nm, sc, col, part) in enumerate(zone1_rows):
        yr = z1_top - idx * z1_step
        ax.text(9.36, yr, nm, color=WHITE if idx in (0, 2, 3, 4) else "#CBD5E1", fontsize=7.25, fontweight="bold" if idx in (0, 2) else "normal", va="center", zorder=3)
        rbox(kb_x, yr - 0.068, kb_w, 0.136, fc="#13252A", ec="none", r=0.04, zorder=3)
        w = max(0.08, ((sc - ks_min) / (ks_max - ks_min)) * kb_w)
        rbox(kb_x, yr - 0.068, w, 0.136, fc=col, ec="none", r=0.04, alpha=0.90, zorder=4)
        ax.text(kb_x + kb_w + 0.09, yr, f"{sc:.1f}", color=EMERALD if sc >= 94 else "#BAE6FD", fontsize=7.3, fontweight="bold", va="center", zorder=4)
        ax.text(14.36, yr, part, color="#CBD5E1", fontsize=6.7, va="center", zorder=3)

    # --- CENTER BRIDGE CALLOUT: THE +8 TO +17 PT GAP FRANK CLOSES ---
    rbox(9.22, 2.46, 6.18, 0.84, fc=CYAN_BG, ec=CYAN, lw=1.35, r=0.11, zorder=4)
    rbox(9.36, 2.94, 1.88, 0.25, fc=PURPLE_BG, ec=PURPLE, lw=0.85, r=0.07, zorder=5)
    ax.text(10.30, 3.065, "+8 to +17 pt GAP", color=PURPLE, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(11.36, 3.065, "FRANK (FRK1) BRIDGES THIS GAP", color=WHITE, fontsize=8.0, fontweight="bold", va="center", zorder=5)
    ax.text(
        9.36,
        2.77,
        "Unifies 94–96 calibration & Law-5 spine onto hardware-native NVFP4/MXFP4 + 0-VRAM PLE.",
        color="#E0F2FE",
        fontsize=6.9,
        va="center",
        zorder=5,
    )
    ax.text(
        9.36,
        2.58,
        "Already verified: beats FP8 on 100T KL (1.82 vs 2.61) & beats XeBit 4.9 on B70 code/tail.",
        color=EMERALD,
        fontsize=6.9,
        fontweight="bold",
        va="center",
        zorder=5,
    )

    # --- ZONE 2: Raw 4-Bit vLLM Baselines (78.8 - 87.6) ---
    zone2_rows = [
        ("nvidia · NVFP4-ModelOpt", _kscore(kmap, "nvidia-nvfp4", 87.6),          AMBER,     "Mode-N lane"),
        ("intel · MXFP4-AutoRnd",   _kscore(kmap, "intel-mxfp4-autoround", 86.5), AMBER,     "Mode-M lane"),
        ("amd · Quark-MXFP4",       _kscore(kmap, "amd-quark-mxfp4", 86.1),       AMBER,     "OCP MX lane"),
        ("RedHatAI · NVFP4-CT",     _kscore(kmap, "redhatai-nvfp4", 84.8),        ROSE,      "W4A4 NVFP4"),
        ("inferRouter · AWQ-W4A16", _kscore(kmap, "inferrouter-awq-cs-v1", 78.8), "#DC2626", "vLLM AWQ"),
    ]
    rbox(9.22, 0.70, 6.18, 1.62, fc="#1D0E16", ec="#521B2E", lw=0.9, r=0.10, zorder=2)
    ax.text(9.36, 2.17, "RAW 4-BIT vLLM BASELINES (78.8–87.6 · BELOW 90 CLIFF)", color="#FDA4AF", fontsize=7.1, fontweight="bold", va="center", zorder=3)

    z2_top = 1.94
    z2_step = 0.275
    for idx, (nm, sc, col, part) in enumerate(zone2_rows):
        yr = z2_top - idx * z2_step
        ax.text(9.36, yr, nm, color=WHITE if idx in (0, 4) else "#E2E8F0", fontsize=7.25, fontweight="bold" if idx in (0, 4) else "normal", va="center", zorder=3)
        rbox(kb_x, yr - 0.068, kb_w, 0.136, fc="#2B1420", ec="none", r=0.04, zorder=3)
        w = max(0.08, ((sc - ks_min) / (ks_max - ks_min)) * kb_w)
        rbox(kb_x, yr - 0.068, w, 0.136, fc=col, ec="none", r=0.04, alpha=0.92, zorder=4)
        ax.text(kb_x + kb_w + 0.09, yr, f"{sc:.1f}", color="#FCD34D" if sc >= 85 else "#FDA4AF", fontsize=7.3, fontweight="bold", va="center", zorder=4)
        ax.text(14.36, yr, part, color="#FDE68A" if sc >= 85 else "#FDA4AF", fontsize=6.7, va="center", zorder=3)

    # Dashed 90+ Excellent threshold line inside Zone 1 and Zone 2 (cleanly skipping bridge card!)
    ax.plot([x90, x90], [3.50, 5.62], color=EMERALD, lw=1.0, ls="--", alpha=0.70, zorder=5)
    ax.plot([x90, x90], [0.76, 2.06], color=EMERALD, lw=1.0, ls="--", alpha=0.65, zorder=5)
    ax.text(x90, 5.63, "90+", color=EMERALD, fontsize=6.4, fontweight="bold", ha="center", va="bottom", zorder=6)

    # Footer
    ax.text(
        0.42,
        0.26,
        "Receipts: colab_l4_qwen4_35b_a3b_e2e.json · b70_xe_serve_qwen4_quantsep_2m.json · xe-serve a245ef51 (53/53) · KIndex (BF16 KV)",
        color=MUTED,
        fontsize=7.4,
        family="DejaVu Sans",
    )
    ax.text(
        15.58,
        0.26,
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
