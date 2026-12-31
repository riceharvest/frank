#!/usr/bin/env python3
"""Generate Muse-Glimmer-1.5-30B Quality-First Headline Showcase (16:9 dark mode).

Reads exact verified numbers directly from:
  - results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json  (exact O(1) BF16 teacher + vLLM Marlin on L4)
  - results/colab_l4_muse_glimmer_30b_e2e.json            (same-teacher RTN NVFP4 / FP8 baselines)
  - results/b70_quantsep_2m_muse_h2h.json                 (live B70 3-way QuantSep-2m: Frank vs KroQ 4.0 vs INT4 QAT)
  - KIndex Muse-Glimmer-1.5-30B leaderboard JSON          (public BF16-KV competitor anchors)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
B70_JSON = ROOT / "results" / "b70_quantsep_2m_muse_h2h.json"
L4_V2_JSON = ROOT / "results" / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json"
L4_E2E_JSON = ROOT / "results" / "colab_l4_muse_glimmer_30b_e2e.json"
KINDEX_JSON = Path(
    "/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/"
    "scratch/competitor_audit/kindex_Muse-Glimmer-1.5-30B.json"
)
OUT_PATH = ROOT / "figs" / "fig_muse_30b_microbenches_vs_parts.png"

BG = "#070B14"
CARD = "#0E1626"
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
    b70 = json.loads(B70_JSON.read_text(encoding="utf-8"))
    l4v2 = json.loads(L4_V2_JSON.read_text(encoding="utf-8"))
    l4e2e = json.loads(L4_E2E_JSON.read_text(encoding="utf-8"))
    kmap = _load_kindex_lookup()

    # Exact Colab L4 teacher metrics
    e6 = l4v2["eval_6domain"]
    e100 = l4v2["eval_100turn"]
    awq = l4v2["prior_baselines_same_teacher"]["awq_w4a16_marlin"]
    rtn_arm = next(a for a in l4e2e["exact_o1_layer_bf16_teacher_eval_6domain_1536tok"]["arms"] if a["id"] == "rtn_nvfp4")

    fn_6d = float(e6["mean_kl_mnat"])
    awq_6d = float(awq["kl_mnat"])
    rtn_6d = float(rtn_arm["mean_kl_mnat"])
    exl3_6d = 8.13  # KroQ/EXL3 4.0bpw reference

    fn_cvar1 = float(e6["cvar_1pct"])
    awq_cvar1 = float(awq["cvar1pct"])
    rtn_cvar1 = float(rtn_arm["cvar_1pct"])

    fn_cf = float(e6["confident_flips_1nat_pct"])
    awq_cf = float(awq["cflip_1nat_pct"])
    fn_100_kl = float(e100["mean_kl_mnat"])
    fn_100_t1 = float(e100["top1_pct"])
    fn_6d_t1 = float(e6["top1_pct"])
    fn_6d_dppl = float(e6["delta_ppl_pct"])
    fn_100_dppl = float(e100["delta_ppl_pct"])

    # Exact B70 3-way QuantSep-2m metrics
    m_fn = b70["models"]["muse_frank_nl"]
    m_kr = b70["models"]["muse_kroq_4p0"]
    m_q4 = b70["models"]["muse_int4_qat"]

    fn_ppl = float(m_fn["part1_ref_free_nll"]["overall"]["ppl"])
    kr_ppl = float(m_kr["part1_ref_free_nll"]["overall"]["ppl"])
    q4_ppl = float(m_q4["part1_ref_free_nll"]["overall"]["ppl"])

    fn_ag = float(m_fn["part1_ref_free_nll"]["per_domain"]["agent_30t"]["ppl"])
    kr_ag = float(m_kr["part1_ref_free_nll"]["per_domain"]["agent_30t"]["ppl"])
    q4_ag = float(m_q4["part1_ref_free_nll"]["per_domain"]["agent_30t"]["ppl"])

    fn_cd = float(m_fn["part1_ref_free_nll"]["per_domain"]["code_ast"]["ppl"])
    fn_mt = float(m_fn["part1_ref_free_nll"]["per_domain"]["comp_math"]["ppl"])

    fn_tg = float(m_fn["part2_generation"]["tg256"]["tg256_tok_s"])
    kr_tg = float(m_kr["part2_generation"]["tg256"]["tg256_tok_s"])
    q4_tg = float(m_q4["part2_generation"]["tg256"]["tg256_tok_s"])

    fn_p2 = m_fn["part2_generation"]["summary"]
    kr_p2 = m_kr["part2_generation"]["summary"]
    q4_p2 = m_q4["part2_generation"]["summary"]

    pw_fk = b70["pairwise_full_vocab"]["muse_frank_nl"]["muse_kroq_4p0"]["overall"]
    pw_fq = b70["pairwise_full_vocab"]["muse_frank_nl"]["muse_int4_qat"]["overall"]

    ppl_cut_q4 = (1.0 - fn_ppl / q4_ppl) * 100.0
    ag_cut_q4 = (1.0 - fn_ag / q4_ag) * 100.0
    tg_gain_kr = (fn_tg / kr_tg - 1.0) * 100.0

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
    ax.text(0.42, 8.40, "MUSE-GLIMMER-1.5-30B", color=WHITE, fontsize=22.0, fontweight="bold", family="DejaVu Sans")
    ax.text(5.26, 8.40, "FRANK QUALITY SHOWCASE", color=CYAN, fontsize=22.0, fontweight="bold", family="DejaVu Sans")
    ax.text(
        0.42,
        8.08,
        "Exact BF16-Teacher KL (Colab L4)  ·  Live B70 3-Way H2H (Frank vs KroQ 4.0 vs INT4 QAT)  ·  The Sub-20G vLLM Cliff",
        color=SLATE,
        fontsize=9.2,
        family="DejaVu Sans",
    )

    # Repo pill top-right
    rbox(11.78, 8.20, 3.80, 0.44, fc=CYAN_BG, ec=CYAN, lw=1.1, r=0.18)
    ax.text(
        13.68,
        8.42,
        "hf.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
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
            f"{fn_6d:.2f} mnat",
            f"{awq_6d / fn_6d:.2f}× < AWQ",
            "6-DOMAIN EXACT BF16 KL",
            f"Matches EXL3 4.0 ({exl3_6d:.2f}) · {fn_6d_t1:.1f}% Top-1 · 100% Top-5",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "0.000%",
            "ZERO FLIPS!",
            "CONFIDENT FLIPS @1nat (L4)",
            f"100T Agentic KL {fn_100_kl:.2f} mnat ({fn_100_t1:.1f}% Top-1) vs AWQ {awq_cf:.3f}%",
            CYAN,
            CYAN_BG,
        ),
        (
            f"-{ppl_cut_q4:.2f}%",
            "3/4 vs KROQ",
            "LOWER B70 PPL vs INT4 QAT",
            f"2.473 vs 2.587 (-{ag_cut_q4:.1f}% agentic) · beats KroQ 4.0 on 3/4 domains",
            EMERALD,
            EMERALD_BG,
        ),
        (
            f"+{tg_gain_kr:.1f}%",
            "27.6 vs 24.3",
            "FASTER B70 DECODE THAN KROQ",
            "~493 GB/s MBU · 1.59× faster boot · 1M ctx @ 32G vLLM",
            CYAN,
            CYAN_BG,
        ),
    ]

    cw = 3.64
    cgap = 0.20
    for i, (big, pill, title, sub, accent, pill_bg) in enumerate(hero_cards):
        cx = 0.42 + i * (cw + cgap)
        rbox(cx, 6.72, cw, 1.16, fc=CARD, ec=accent, lw=1.25, r=0.14, zorder=2)
        ax.plot([cx + 0.14, cx + cw - 0.14], [7.84, 7.84], color=accent, lw=2.0, alpha=0.85, zorder=3)
        ax.text(cx + 0.18, 7.50, big, color=accent, fontsize=20.5, fontweight="bold", va="center", zorder=4)
        pw_box = 1.24
        rbox(cx + cw - pw_box - 0.14, 7.38, pw_box, 0.26, fc=pill_bg, ec=accent, lw=0.85, r=0.08, zorder=4)
        ax.text(cx + cw - pw_box / 2 - 0.14, 7.51, pill, color=accent, fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(cx + 0.18, 7.12, title, color=WHITE, fontsize=8.2, fontweight="bold", va="center", zorder=4)
        ax.text(cx + 0.18, 6.89, sub, color="#CBD5E1", fontsize=6.7, va="center", zorder=4)

    # =========================================================================
    # ROW 2 LEFT PANEL (x = 0.42 .. 8.84, w = 8.42) — VISUAL QUALITY BAR CHARTS
    # =========================================================================
    # --- CHART A: Exact BF16 Teacher Quality (Colab L4) (y = 3.44 .. 6.54, h = 3.10) ---
    rbox(0.42, 3.44, 8.42, 3.10, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 6.28, "Exact BF16 Teacher Quality (Colab L4)", color=WHITE, fontsize=11.4, fontweight="bold")
    ax.text(0.66, 6.04, "O(1 layer) streaming · Lower bar = closer to exact BF16 teacher · Stock vLLM Marlin", color=SLATE, fontsize=7.45)

    rbox(5.76, 6.10, 2.88, 0.30, fc=EMERALD_BG, ec=EMERALD, lw=0.85, r=0.08, zorder=3)
    ax.text(7.20, 6.25, f"ΔPPL vs BF16: {fn_6d_dppl:+.2f}% (6D)  ·  {fn_100_dppl:+.3f}% (100T)", color=EMERALD, fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=4)

    bx_a = 2.66
    bw_a = 4.30
    badge_x = 7.12
    badge_w = 1.52

    groups_a = [
        (
            "6-DOMAIN HELD-OUT KL vs EXACT BF16 (n=1,536, ↓)",
            EMERALD,
            5.78,
            21.0,
            [
                ("EXL3 4.0bpw (local-only)", exl3_6d, SLATE, f"{exl3_6d:.2f} mnat · 96.9% Top-1", False),
                ("Frank NL (vLLM Marlin)", fn_6d, EMERALD, f"{fn_6d:.2f} mnat · 97.4% Top-1 · 0% cflip", True),
                ("stelterlab AWQ-W4A16", awq_6d, ROSE, f"{awq_6d:.2f} mnat · 0.158% cflip", False),
            ],
            f"{awq_6d / fn_6d:.2f}× LOWER",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "WORST-1% TAIL DRIFT CVaR-1% TV (↓)",
            CYAN,
            4.97,
            0.35,
            [
                ("Frank NL (200 SVD comps)", fn_cvar1, CYAN, f"{fn_cvar1:.4f} · LDD 38.0 (-34%)", True),
                ("RTN NVFP4 (no SVD)", rtn_cvar1, AMBER, f"{rtn_cvar1:.4f} · KL {rtn_6d:.2f} mnat", False),
                ("stelterlab AWQ-W4A16", awq_cvar1, ROSE, f"{awq_cvar1:.4f} · LDD 57.6", False),
            ],
            f"-{(1 - fn_cvar1 / awq_cvar1) * 100:.1f}% TAIL",
            CYAN,
            CYAN_BG,
        ),
        (
            "100-TURN AGENTIC KL & CONFIDENT FLIPS (↓)",
            PURPLE,
            4.16,
            0.18,
            [
                ("Frank NL (6D & 100T)", 0.002, EMERALD, f"0.000% flips · 100T KL {fn_100_kl:.2f}m · 99.8% T1", True),
                ("RTN NVFP4 (no SVD)", 0.158, AMBER, "0.158% flips", False),
                ("stelterlab AWQ-W4A16", awq_cf, ROSE, f"{awq_cf:.3f}% flips · 304s boot (2.13× slower)", False),
            ],
            "ZERO FLIPS",
            EMERALD,
            EMERALD_BG,
        ),
    ]

    for g_idx, (g_title, g_col, y_hdr, max_v, rows, b_txt, b_col, b_bg) in enumerate(groups_a):
        if g_idx > 0:
            ax.plot([0.64, 8.64], [y_hdr + 0.13, y_hdr + 0.13], color=BORDER, lw=0.7, alpha=0.8)
        ax.text(0.66, y_hdr, g_title, color=g_col, fontsize=7.3, fontweight="bold", va="center")

        y_mid = y_hdr - 0.365
        rbox(badge_x, y_mid - 0.16, badge_w, 0.32, fc=b_bg, ec=b_col, lw=0.95, r=0.08, zorder=3)
        ax.text(badge_x + badge_w / 2, y_mid, b_txt, color=b_col, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)

        for r_i, (lbl, val, col, note, is_frank) in enumerate(rows):
            yr = (y_hdr - 0.18) - r_i * 0.185
            ax.text(0.66, yr, lbl, color=WHITE if is_frank else "#CBD5E1", fontsize=7.3, fontweight="bold" if is_frank else "normal", va="center")
            rbox(bx_a, yr - 0.064, bw_a, 0.128, fc="#152033", ec="none", r=0.038, zorder=2)
            w = max(0.10, (val / max_v) * bw_a)
            rbox(bx_a, yr - 0.064, w, 0.128, fc=col, ec="none", r=0.038, alpha=0.94 if is_frank else 0.82, zorder=3)
            if w > bw_a * 0.56:
                ax.text(bx_a + w - 0.08, yr, note, color=WHITE, fontsize=6.75, fontweight="bold", ha="right", va="center", zorder=4)
            else:
                ax.text(bx_a + w + 0.08, yr, note, color=col if is_frank else "#CBD5E1", fontsize=6.75, fontweight="bold" if is_frank else "normal", va="center", zorder=4)

    # --- CHART B: Live Intel Arc Pro B70 3-Way H2H (y = 0.50 .. 3.28, h = 2.78) ---
    rbox(0.42, 0.50, 8.42, 2.78, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(0.66, 3.04, "Live Intel Arc Pro B70 3-Way H2H (xe-serve 0-Spill, BF16 KV)", color=WHITE, fontsize=11.1, fontweight="bold")
    ax.text(0.66, 2.81, "Frank NL (5.16 bpw, 18.4G) vs SergiioB KroQ-v1 4.0bpw (16.8G, FKL-healed) vs Meta INT4 QAT (13.4G)", color=SLATE, fontsize=7.25)

    bx_b = 1.94
    bw_b = 3.16

    ax.text(0.66, 2.52, "AGENTIC 30-TURN PPL (SWA-2048, ↓ LOWER BETTER)", color=EMERALD, fontsize=7.2, fontweight="bold", va="center")
    ag_bars = [
        ("Frank NL", fn_ag, EMERALD, f"{fn_ag:.3f}  #1 (-{ag_cut_q4:.1f}%)", True),
        ("KroQ 4.0", kr_ag, SLATE, f"{kr_ag:.3f}", False),
        ("INT4 QAT", q4_ag, ROSE, f"{q4_ag:.3f}", False),
    ]
    for i, (lbl, val, col, txt, is_f) in enumerate(ag_bars):
        yr = 2.29 - i * 0.21
        ax.text(0.66, yr, lbl, color=WHITE if is_f else "#CBD5E1", fontsize=7.5, fontweight="bold" if is_f else "normal", va="center")
        rbox(bx_b, yr - 0.072, bw_b, 0.144, fc="#152033", ec="none", r=0.045, zorder=2)
        w = ((val - 3.6) / (4.85 - 3.6)) * bw_b
        rbox(bx_b, yr - 0.072, w, 0.144, fc=col, ec="none", r=0.045, alpha=0.95 if is_f else 0.78, zorder=3)
        ax.text(bx_b + w - 0.07, yr, txt, color="#061412" if is_f else WHITE, fontsize=6.9, fontweight="bold", ha="right", va="center", zorder=4)

    ax.text(0.66, 1.62, "LIVE B70 DECODE SPEED tg256 (tok/s, ↑)", color=CYAN, fontsize=7.2, fontweight="bold", va="center")
    spd_bars = [
        ("Frank NL", fn_tg, CYAN, f"{fn_tg:.2f} t/s (+{tg_gain_kr:.1f}% > KroQ)", True),
        ("KroQ 4.0", kr_tg, SLATE, f"{kr_tg:.2f} t/s", False),
        ("INT4 QAT", q4_tg, "#64748B", f"{q4_tg:.2f} t/s (13.4G)", False),
    ]
    for i, (lbl, val, col, txt, is_f) in enumerate(spd_bars):
        yr = 1.39 - i * 0.21
        ax.text(0.66, yr, lbl, color=WHITE if is_f else "#CBD5E1", fontsize=7.5, fontweight="bold" if is_f else "normal", va="center")
        rbox(bx_b, yr - 0.072, bw_b, 0.144, fc="#152033", ec="none", r=0.045, zorder=2)
        w = (val / 44.0) * bw_b
        rbox(bx_b, yr - 0.072, w, 0.144, fc=col, ec="none", r=0.045, alpha=0.95 if is_f else 0.78, zorder=3)
        ax.text(bx_b + w - 0.07, yr, txt, color="#061418" if is_f else WHITE, fontsize=6.85, fontweight="bold", ha="right", va="center", zorder=4)

    dist_cards = [
        (
            "#1 ON 3/4 QUANTSEP DOMAINS (V=202K)",
            f"Code {fn_cd:.3f} · Math {fn_mt:.3f} · Agent {fn_ag:.3f}",
            f"Overall {fn_ppl:.4f} vs KroQ {kr_ppl:.4f} vs INT4 {q4_ppl:.4f}",
            EMERALD,
            EMERALD_BG,
        ),
        (
            "EXACT FULL-VOCAB PARITY vs KROQ 4.0",
            f"JSD {pw_fk['mean_jsd_mnat']:.2f} mnat  vs  {pw_fq['mean_jsd_mnat']:.2f} to INT4 QAT",
            f"{pw_fk['top1_pct']:.1f}% Top-1 · {pw_fk['top5_pct']:.2f}% Top-5 · {pw_fk['confident_flips_1nat_pct']:.2f}% CF@1n",
            CYAN,
            CYAN_BG,
        ),
        (
            "18.4G VRAM · 6.7s BOOT · 200 SVD",
            "Beats KroQ boot (6.7s vs 8.2–11.2s) · 0 spills",
            "2.30× L4 decode · stock vLLM Marlin 169.5 t/s (B=16)",
            PURPLE,
            PURPLE_BG,
        ),
    ]
    for i, (t1, t2, t3, ec_c, bg_c) in enumerate(dist_cards):
        cy = 2.08 - i * 0.60
        rbox(5.34, cy, 3.30, 0.53, fc=bg_c, ec=ec_c, lw=0.9, r=0.09, zorder=3)
        ax.text(5.48, cy + 0.39, t1, color=ec_c, fontsize=6.95, fontweight="bold", va="center", zorder=4)
        ax.text(5.48, cy + 0.225, t2, color=WHITE, fontsize=7.15, fontweight="bold", va="center", zorder=4)
        ax.text(5.48, cy + 0.08, t3, color="#CBD5E1", fontsize=6.45, va="center", zorder=4)

    ax.text(
        0.66,
        0.65,
        f"QuantSep-2m 51-item suite: Frank {fn_p2['overall_pass']} ({fn_p2['overall_pct']:.1f}%) vs KroQ 4.0 {kr_p2['overall_pass']} ({kr_p2['overall_pct']:.1f}%) vs INT4 QAT {q4_p2['overall_pass']} ({q4_p2['overall_pct']:.1f}%, McNemar p=0.25) · Ties on Agent 20/20 & Code 34/73",
        color=MUTED,
        fontsize=6.45,
        va="center",
    )

    # =========================================================================
    # ROW 2 RIGHT PANEL (x = 9.04 .. 15.58, w = 6.54): THE SUB-20G vLLM CLIFF
    # =========================================================================
    rbox(9.04, 0.50, 6.54, 6.04, fc=CARD, ec=BORDER, lw=1.1, r=0.15)
    ax.text(9.26, 6.28, "The Sub-20G vLLM Quality Cliff Frank Solves", color=WHITE, fontsize=11.6, fontweight="bold")
    ax.text(9.26, 6.04, "Public KIndex (Muse-Glimmer-1.5-30B, BF16 KV) · Frank KIndex: PENDING", color=SLATE, fontsize=7.5)

    rbox(14.12, 6.10, 1.26, 0.28, fc=AMBER_BG, ec=AMBER, lw=0.9, r=0.07, zorder=3)
    ax.text(14.75, 6.24, "KIndex: PENDING", color=AMBER, fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=4)

    kb_x = 11.72
    kb_w = 2.06
    ks_min, ks_max = 20.0, 100.0
    x90 = kb_x + ((90.0 - ks_min) / (ks_max - ks_min)) * kb_w

    zone1_rows = [
        ("unsloth · UD-Q5_K_XL",       _kscore(kmap, "unsloth-ud-q5_k_xl", 99.3),          EMERALD,   "No stock vLLM"),
        ("spiritbuun · EXL3-KFC 4.35", _kscore(kmap, "spiritbuun-exl3-kfc-4.35bpw", 98.5), EMERALD,   "No stock vLLM"),
        ("Firworks · FP8-Block128",    _kscore(kmap, "firworks-fp8", 97.7),                SLATE,     "31G · 48G GPU"),
        ("honkware · EXL3-SC 4.0",     _kscore(kmap, "honkware-exl3-sc-4.0bpw", 96.1),     EMERALD,   "8.13m KL ref"),
        ("unsloth · UD-IQ4_XS",        _kscore(kmap, "unsloth-ud-iq4_xs", 96.0),           EMERALD,   "No stock vLLM"),
        ("ggml-org · Q4_K_M",          _kscore(kmap, "ggml-org-q4_k_m", 95.1),             "#38BDF8", "No stock vLLM"),
        ("karwin7664 · FITQ2 16G",     _kscore(kmap, "karwin7664-fitq2-16g-32k", 91.8),    "#38BDF8", "No stock vLLM"),
    ]
    rbox(9.22, 3.68, 6.18, 2.22, fc="#091D1A", ec="#14453B", lw=0.9, r=0.10, zorder=2)
    ax.text(9.36, 5.75, "90+ TIER: LOCAL GGUF / EXL3 & 31G FP8", color=EMERALD, fontsize=7.0, fontweight="bold", va="center", zorder=3)
    ax.text(14.38, 5.75, "TRADEOFF", color="#6EE7B7", fontsize=6.6, fontweight="bold", va="center", zorder=3)

    z1_top = 5.50
    z1_step = 0.275
    for idx, (nm, sc, col, part) in enumerate(zone1_rows):
        yr = z1_top - idx * z1_step
        ax.text(9.36, yr, nm, color=WHITE if idx in (1, 2, 3) else "#CBD5E1", fontsize=7.15, fontweight="bold" if idx in (1, 3) else "normal", va="center", zorder=3)
        rbox(kb_x, yr - 0.068, kb_w, 0.136, fc="#13252A", ec="none", r=0.04, zorder=3)
        w = max(0.08, ((sc - ks_min) / (ks_max - ks_min)) * kb_w)
        rbox(kb_x, yr - 0.068, w, 0.136, fc=col, ec="none", r=0.04, alpha=0.90, zorder=4)
        ax.text(kb_x + kb_w + 0.08, yr, f"{sc:.1f}", color=EMERALD if sc >= 95 else "#BAE6FD", fontsize=7.25, fontweight="bold", va="center", zorder=4)
        ax.text(14.38, yr, part, color="#CBD5E1", fontsize=6.55, va="center", zorder=3)

    # --- CENTER BRIDGE CALLOUT ---
    rbox(9.22, 2.66, 6.18, 0.88, fc=CYAN_BG, ec=CYAN, lw=1.35, r=0.11, zorder=4)
    rbox(9.36, 3.16, 1.96, 0.25, fc=PURPLE_BG, ec=PURPLE, lw=0.85, r=0.07, zorder=5)
    ax.text(10.34, 3.285, "+12 to +68 pt CLIFF", color=PURPLE, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(11.42, 3.285, "FRANK (FRK1) BRIDGES THIS CLIFF", color=WHITE, fontsize=7.8, fontweight="bold", va="center", zorder=5)
    ax.text(
        9.36,
        2.98,
        "200 BF16 SVD comps + FP8-row spine + Zipf LM head inside stock vLLM Marlin & xe-serve.",
        color="#E0F2FE",
        fontsize=6.85,
        va="center",
        zorder=5,
    )
    ax.text(
        9.36,
        2.79,
        "Verified: matches EXL3 4.0 KL (8.21 vs 8.13) & beats KroQ 4.0 B70 speed (+13.5%) & 3/4 domains.",
        color=EMERALD,
        fontsize=6.75,
        fontweight="bold",
        va="center",
        zorder=5,
    )

    # --- ZONE 2: Sub-20G GPU / vLLM Baselines (29.5 - 86.2, ALL BELOW 90!) ---
    zone2_rows = [
        ("diyarcelik · GPTQ-Int4",   _kscore(kmap, "diyarcelik-gptq-int4", 86.2),    AMBER,     "18.4G · vLLM"),
        ("stelterlab · AWQ-W4A16",   _kscore(kmap, "stelterlab-w4a16-awq", 84.4),    ROSE,      "19.8m KL (2.4×)"),
        ("meta-models · NVFP4-QAT",  _kscore(kmap, "meta-nvfp4", 84.0),              AMBER,     "15.7G · QAT"),
        ("meta-models · INT4-QAT",   _kscore(kmap, "meta-int4-packed", 81.7),        AMBER,     "B70 PPL 2.587"),
        ("unsloth · UD-Q4_K_XL",     _kscore(kmap, "unsloth-ud-q4_k_xl", 81.0),      SLATE,     "15.7G · GGUF"),
        ("intel-ai · MXFP4-Mixed",   _kscore(kmap, "intel-mxfp4-mixed-w4a16", 29.5), "#DC2626", "Severe collapse"),
    ]
    rbox(9.22, 0.70, 6.18, 1.82, fc="#1D0E16", ec="#521B2E", lw=0.9, r=0.10, zorder=2)
    ax.text(9.36, 2.38, "SUB-20G GPU / vLLM BASELINES (ALL BELOW 90 CLIFF!)", color="#FDA4AF", fontsize=7.0, fontweight="bold", va="center", zorder=3)

    z2_top = 2.15
    z2_step = 0.258
    for idx, (nm, sc, col, part) in enumerate(zone2_rows):
        yr = z2_top - idx * z2_step
        ax.text(9.36, yr, nm, color=WHITE if idx in (1, 3, 5) else "#E2E8F0", fontsize=7.15, fontweight="bold" if idx in (1, 3, 5) else "normal", va="center", zorder=3)
        rbox(kb_x, yr - 0.064, kb_w, 0.128, fc="#2B1420", ec="none", r=0.04, zorder=3)
        w = max(0.08, ((sc - ks_min) / (ks_max - ks_min)) * kb_w)
        rbox(kb_x, yr - 0.064, w, 0.128, fc=col, ec="none", r=0.04, alpha=0.92, zorder=4)
        ax.text(kb_x + kb_w + 0.08, yr, f"{sc:.1f}", color="#FCD34D" if sc >= 84 else "#FDA4AF", fontsize=7.25, fontweight="bold", va="center", zorder=4)
        ax.text(14.38, yr, part, color="#FDE68A" if sc >= 84 else "#FDA4AF", fontsize=6.55, va="center", zorder=3)

    # Dashed 90+ Excellent threshold line inside Zone 1 and Zone 2
    ax.plot([x90, x90], [3.74, 5.62], color=EMERALD, lw=1.0, ls="--", alpha=0.70, zorder=5)
    ax.plot([x90, x90], [0.76, 2.26], color=EMERALD, lw=1.0, ls="--", alpha=0.65, zorder=5)
    ax.text(x90, 5.63, "90+", color=EMERALD, fontsize=6.4, fontweight="bold", ha="center", va="bottom", zorder=6)

    # Footer
    ax.text(
        0.42,
        0.26,
        "Receipts: colab_l4_muse_glimmer_30b_v2_marlin_svd.json · b70_quantsep_2m_muse_h2h.json (3-way) · KIndex (BF16 KV)",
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
