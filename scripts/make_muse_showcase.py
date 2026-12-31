#!/usr/bin/env python3
"""Generate Muse-Glimmer-1.5-30B Frank vs Public Competitor Quants showcase card (16:9 dark mode)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG = "#070B14"
CARD = "#0E1626"
CARD2 = "#111C30"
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
SLATE = "#94A3B8"
MUTED = "#64748B"
WHITE = "#F8FAFC"

fig = plt.figure(figsize=(16, 9), dpi=220, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")


def rbox(x, y, w, h, fc=CARD, ec=BORDER, lw=1.0, r=0.14, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=zorder
    )
    ax.add_patch(p)
    return p


# Top accent bar
ax.plot([0.45, 15.55], [8.76, 8.76], color=CYAN, lw=2.4, alpha=0.95)

# Header
ax.text(0.45, 8.26, "MUSE-GLIMMER-1.5-30B", color=WHITE, fontsize=24, fontweight="bold", family="DejaVu Sans")
ax.text(5.40, 8.26, "FRANK vs PUBLIC QUANTS", color=CYAN, fontsize=24, fontweight="bold", family="DejaVu Sans")
ax.text(
    0.45, 7.90,
    "Comparing real HuggingFace releases across Quality (KIndex + same-teacher H2H), Stock vLLM Marlin Serving, Boot Speed & VRAM Fit",
    color=SLATE, fontsize=10.2, family="DejaVu Sans"
)

# HF repo pill (top right)
rbox(11.65, 8.08, 3.90, 0.50, fc=CYAN_BG, ec=CYAN, lw=1.1, r=0.22)
ax.text(
    13.60, 8.33, "hf.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
    color=CYAN, fontsize=8.4, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono"
)

# =========================================================================
# LEFT COLUMN (x: 0.45 .. 6.95, w=6.50)
# =========================================================================
# --- TOP-LEFT CARD: Direct Same-Teacher H2H (Frank vs stelterlab AWQ) ---
rbox(0.45, 4.30, 6.50, 3.38, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(0.72, 7.36, "Direct Head-to-Head vs stelterlab AWQ-W4A16", color=WHITE, fontsize=12.4, fontweight="bold")
ax.text(0.72, 7.08, "Exact same BF16 teacher (n=1,536 6-domain) + live stock vLLM 0.36.0 on NVIDIA L4", color=SLATE, fontsize=8.2)

# Legend pills
rbox(0.72, 6.68, 1.38, 0.26, fc=CYAN_BG, ec=CYAN, lw=0.8, r=0.07)
ax.text(1.41, 6.81, "Frank NL (5.16 bpw)", color=CYAN, fontsize=7.6, fontweight="bold", ha="center", va="center")
rbox(2.22, 6.68, 1.65, 0.26, fc=ROSE_BG, ec=ROSE, lw=0.8, r=0.07)
ax.text(3.045, 6.81, "stelterlab AWQ (4.21 bpw)", color="#FDA4AF", fontsize=7.6, fontweight="bold", ha="center", va="center")
ax.text(4.02, 6.81, "Lower bar = better (scaled to AWQ = 100%)", color=MUTED, fontsize=7.5, va="center")

h2h_rows = [
    ("6-Domain KL",       8.21,   19.80,  "8.21 mnat",  "19.80 mnat", "2.41× lower"),
    ("Confident Flips",   0.0001, 0.158,  "0.000%",     "0.158%",     "ZERO flips"),
    ("Tail CVaR 1%",      0.2289, 0.3256, "0.2289",     "0.3256",     "-29.7%"),
    ("Geomean LDD",       38.03,  57.60,  "38.03",      "57.60",      "-34.0%"),
    ("vLLM Cold Boot",    143.0,  304.4,  "143 s",      "304 s",      "2.13× faster"),
]

bar_x = 2.08
bar_max_w = 3.25
for i, (metric, fv, av, fstr, astr, badge) in enumerate(h2h_rows):
    y0 = 6.38 - i * 0.365
    ax.text(0.72, y0 + 0.03, metric, color=WHITE, fontsize=8.6, fontweight="bold", va="center")

    # Frank bar (top thin bar)
    fw = max(0.06, (fv / av) * bar_max_w)
    rbox(bar_x, y0 + 0.055, bar_max_w, 0.105, fc="#162134", ec="none", r=0.04)
    rbox(bar_x, y0 + 0.055, fw, 0.105, fc=CYAN if fv > 0.001 else EMERALD, ec="none", r=0.04)
    ax.text(bar_x + fw + 0.08, y0 + 0.108, fstr, color=CYAN if fv > 0.001 else EMERALD,
            fontsize=7.5, fontweight="bold", va="center")

    # AWQ bar (bottom thin bar)
    rbox(bar_x, y0 - 0.085, bar_max_w, 0.105, fc="#162134", ec="none", r=0.04)
    rbox(bar_x, y0 - 0.085, bar_max_w, 0.105, fc=ROSE, ec="none", r=0.04, alpha=0.88)
    ax.text(bar_x + bar_max_w - 0.06, y0 - 0.032, astr, color=WHITE,
            fontsize=7.2, fontweight="bold", ha="right", va="center")

    # Win pill on right
    rbox(5.52, y0 - 0.072, 1.22, 0.22, fc=EMERALD_BG, ec=EMERALD, lw=0.8, r=0.07)
    ax.text(6.13, y0 + 0.038, badge, color=EMERALD, fontsize=7.5, fontweight="bold", ha="center", va="center")

# Crisp Live Intel Arc Pro B70 xe-serve H2H banner inside Top-Left Card
rbox(0.72, 4.39, 6.02, 0.34, fc=EMERALD_BG, ec=EMERALD, lw=0.85, r=0.08, zorder=3)
ax.text(
    0.84, 4.625,
    "LIVE B70 xe-serve vs Meta INT4 QAT:", color=EMERALD, fontsize=7.0, fontweight="bold", va="center", zorder=4
)
ax.text(
    3.08, 4.625,
    "-4.41% overall PPL (2.47 vs 2.59 · 4/4 domains · -9.9% agentic)", color=WHITE, fontsize=6.85, fontweight="bold", va="center", zorder=4
)
ax.text(
    0.84, 4.475,
    "27.6 tok/s (~493 GB/s MBU, 2.30× L4) · 18.4G VRAM · 6.7s boot · 51-item suite: 37/51 vs 40/51 (McNemar p=0.25)",
    color="#A7F3D0", fontsize=6.3, va="center", zorder=4
)


# --- BOTTOM-LEFT CARD: Public vLLM / GPU 4-Bit Competitors on KIndex ---
rbox(0.45, 0.62, 6.50, 3.48, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(0.72, 3.78, "Why Existing 4-Bit GPU Quants Struggle (KIndex)", color=WHITE, fontsize=12.2, fontweight="bold")
ax.text(0.72, 3.51, "Public KIndex scores (BF16 KV, 90+ = Excellent) — every sub-20 GB vLLM quant falls below 90", color=SLATE, fontsize=8.0)

k_rows = [
    ("Firworks FP8-Block128",  "30.6G · 48G GPU", 97.7, "#64748B"),
    ("diyarcelik GPTQ-Int4",   "18.4G · vLLM",    86.2, AMBER),
    ("stelterlab AWQ-W4A16",   "18.5G · vLLM",    84.4, ROSE),
    ("meta-models NVFP4-QAT",  "15.7G · QAT",     84.0, AMBER),
    ("meta-models INT4-QAT",   "14.4G · QAT",     81.7, AMBER),
    ("unsloth UD-Q4_K_XL",     "15.7G · GGUF",    81.0, "#94A3B8"),
    ("intel-ai MXFP4-Mixed",   "14.8G · vLLM",    29.5, "#B91C1C"),
]

kx = 2.98
kw_max = 3.25
# 90-point Excellent threshold dashed line
x90 = kx + (90.0 / 100.0) * kw_max
ax.plot([x90, x90], [1.26, 3.35], color=EMERALD, lw=1.1, ls="--", alpha=0.8, zorder=4)
ax.text(x90, 3.38, "90 (Excellent)", color=EMERALD, fontsize=7.0, fontweight="bold", ha="center", va="bottom")

for i, (name, sub, sc, col) in enumerate(k_rows):
    yk = 3.16 - i * 0.30
    ax.text(0.72, yk + 0.03, name, color=WHITE if "AWQ" in name or "MXFP4" in name else "#E2E8F0",
            fontsize=8.1, fontweight="bold" if "AWQ" in name else "normal", va="center")
    ax.text(0.72, yk - 0.10, sub, color=MUTED, fontsize=6.9, va="center")

    rbox(kx, yk - 0.07, kw_max, 0.17, fc="#162134", ec="none", r=0.05)
    bw = (sc / 100.0) * kw_max
    rbox(kx, yk - 0.07, bw, 0.17, fc=col, ec="none", r=0.05, alpha=0.92)
    ax.text(kx + kw_max + 0.08, yk + 0.015, f"{sc:.1f}", color=WHITE if sc >= 80 else "#FCA5A5",
            fontsize=8.1, fontweight="bold", va="center")

# Bottom bridge strip connecting EXL3 & Frank
rbox(0.72, 0.80, 5.98, 0.36, fc=CYAN_BG, ec=CYAN, lw=0.9, r=0.08)
ax.text(
    3.71, 0.98,
    "EXL3 4.0bpw KL: 8.13 mnat (96.9% Top-1) · Frank NL: 8.21 mnat (97.4% Top-1, 0% cflip) in stock vLLM",
    color=CYAN, fontsize=6.65, fontweight="bold", ha="center", va="center"
)

# =========================================================================
# RIGHT COLUMN (x: 7.18 .. 15.55, w=8.37): Full Public Competitor Matrix
# =========================================================================
rbox(7.18, 0.62, 8.37, 7.06, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(7.45, 7.36, "Public Competitor Matrix — Real Muse-Glimmer-1.5-30B Releases", color=WHITE, fontsize=12.6, fontweight="bold")
ax.text(7.45, 7.08, "Stock vLLM serving quants vs local-only GGUF / EXL3 releases (sizes include embeddings)", color=SLATE, fontsize=8.2)

# Table header
hx = [7.45, 10.12, 11.18, 12.40, 14.08]
headers = ["RELEASE / FORMAT", "SIZE", "RUNTIME", "QUALITY / KL", "KEY TRADEOFF"]
for xh, htxt in zip(hx, headers):
    ax.text(xh, 6.72, htxt, color=CYAN, fontsize=7.7, fontweight="bold", va="center")
ax.plot([7.40, 15.32], [6.56, 6.56], color=BORDER, lw=1.0)

# Highlighted FRANK row (double-height hero row!)
rbox(7.36, 5.92, 7.98, 0.56, fc=CYAN_BG, ec=CYAN, lw=1.35, r=0.10)
ax.text(7.48, 6.29, "darioooooo0o / Frank (FRK1)", color=WHITE, fontsize=9.1, fontweight="bold", va="center")
ax.text(7.48, 6.07, "nl/ · 48gb/ · 32gb/ · 24gb/ (1 repo)", color=CYAN, fontsize=7.3, va="center")
ax.text(10.12, 6.20, "18.2–30.0G", color=WHITE, fontsize=8.2, fontweight="bold", va="center")
rbox(11.14, 6.06, 1.10, 0.27, fc=EMERALD_BG, ec=EMERALD, lw=0.9, r=0.07)
ax.text(11.69, 6.195, "vLLM Marlin", color=EMERALD, fontsize=7.5, fontweight="bold", ha="center", va="center")
ax.text(12.40, 6.29, "8.21 mnat · 0% cflip", color=CYAN, fontsize=8.1, fontweight="bold", va="center")
ax.text(12.40, 6.07, "97.4% Top-1 · KIndex TBD", color="#BAE6FD", fontsize=7.0, va="center")
rbox(14.04, 6.05, 1.20, 0.29, fc=EMERALD_BG, ec=EMERALD, lw=0.9, r=0.07)
ax.text(14.64, 6.195, "1M ctx @ 32G", color=EMERALD, fontsize=7.5, fontweight="bold", ha="center", va="center")

# Competitor rows
# (repo_short, sub, size, runtime, rt_style, quality, verdict, v_col)
comp_rows = [
    ("stelterlab · W4A16-AWQ",     "AWQ Marlin (H2H baseline)",  "18.5 GB", "vLLM Marlin", "green",  "KIndex 84.4 · 19.8m",  "2.41× worse KL",   ROSE),
    ("diyarcelik · GPTQ-Int4",     "Uniform INT4 W4A16",         "18.4 GB", "vLLM Marlin", "green",  "KIndex 86.2",          "No FP8 / SVD",     AMBER),
    ("meta-models · NVFP4-QAT",    "Official Meta NVFP4 QAT",    "15.7 GB", "vLLM NVFP4",  "green",  "KIndex 84.0",          "NVFP4-MLP loss",   AMBER),
    ("meta-models · INT4-QAT",     "Official Meta INT4 QAT",     "14.4 GB", "Custom/GGUF", "amber",  "KIndex 81.7",          "Below 85 score",   AMBER),
    ("intel-ai · MXFP4-Mixed",     "MXFP4-MLP W4A16",            "14.8 GB", "vLLM MXFP4",  "amber",  "KIndex 29.5",          "Severe collapse",  ROSE),
    ("Firworks · FP8-Block128",    "Blockwise FP8 E4M3",         "30.6 GB", "vLLM FP8",    "green",  "KIndex 97.7",          "Needs 48 GB GPU",  SLATE),
    ("unsloth · UD-Q4_K_XL",       "Dynamic GGUF 4-bit",         "15.7 GB", "llama.cpp",   "muted",  "KIndex 81.0",          "No stock vLLM",    SLATE),
    ("unsloth · UD-IQ4_XS",        "Dynamic GGUF IQ4",           "15.7 GB", "llama.cpp",   "muted",  "KIndex 96.0",          "No stock vLLM",    SLATE),
    ("ggml-org · Q4_K_M",          "Standard GGUF Q4_K_M",       "19.2 GB", "llama.cpp",   "muted",  "KIndex 95.1",          "No stock vLLM",    SLATE),
    ("spiritbuun · EXL3-KFC",      "4.35 bpw Output-Fisher",     "17.4 GB", "ExLlamaV3",   "muted",  "KIndex 98.5",          "No stock vLLM",    SLATE),
    ("unsloth · UD-Q5_K_XL",       "Dynamic GGUF 5-bit",         "21.8 GB", "llama.cpp",   "muted",  "KIndex 99.3",          "No stock vLLM",    SLATE),
]

rt_styles = {
    "green": (EMERALD_BG, EMERALD, EMERALD),
    "amber": (AMBER_BG, AMBER, AMBER),
    "muted": ("#151E2E", "#334155", SLATE),
}

for idx, (rname, rsub, rsz, rrt, rsty, rqual, rverd, rvcol) in enumerate(comp_rows):
    yr = 5.62 - idx * 0.405
    # Subtle alternating row band
    if idx % 2 == 0:
        rbox(7.36, yr - 0.165, 7.98, 0.37, fc="#0B1220", ec="none", r=0.06, zorder=2)

    # Separator line between vLLM/GPU serving (0..5) and local-only GGUF/EXL3 (6..10)
    if idx == 6:
        ax.plot([7.40, 15.32], [yr + 0.215, yr + 0.215], color="#334155", lw=0.9, ls=":", zorder=3)

    ax.text(7.48, yr + 0.055, rname, color=WHITE if idx in (0, 4, 9) else "#E2E8F0",
            fontsize=8.2, fontweight="bold" if idx in (0, 4) else "normal", va="center", zorder=3)
    ax.text(7.48, yr - 0.095, rsub, color=MUTED, fontsize=6.8, va="center", zorder=3)
    ax.text(10.12, yr - 0.01, rsz, color="#CBD5E1", fontsize=8.0, va="center", zorder=3)

    fc_rt, ec_rt, tc_rt = rt_styles[rsty]
    rbox(11.14, yr - 0.115, 1.10, 0.23, fc=fc_rt, ec=ec_rt, lw=0.7, r=0.06, zorder=3)
    ax.text(11.69, yr, rrt, color=tc_rt, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4)

    qcol = "#FDA4AF" if "29.5" in rqual or "19.8" in rqual else (EMERALD if ("98.5" in rqual or "99.3" in rqual or "97.7" in rqual) else "#E2E8F0")
    ax.text(12.40, yr - 0.01, rqual, color=qcol, fontsize=7.9, fontweight="bold" if idx in (0, 4, 9, 10) else "normal", va="center", zorder=3)
    ax.text(14.08, yr - 0.01, rverd, color=rvcol, fontsize=7.8, fontweight="bold" if rvcol in (ROSE, AMBER) else "normal", va="center", zorder=3)

# Bottom summary takeaway strip inside Right Panel
rbox(7.36, 0.80, 7.98, 0.56, fc="#101B2E", ec=PURPLE, lw=0.95, r=0.09)
ax.text(
    7.54, 1.17,
    "THE GAP FRANK CLOSES:", color=PURPLE, fontsize=8.2, fontweight="bold", va="center"
)
ax.text(
    9.24, 1.17,
    "Every sub-20 GB vLLM quant on KIndex scores 29.5–86.2, while GGUF/EXL3 cannot run on stock vLLM Marlin.",
    color=WHITE, fontsize=7.8, va="center"
)
ax.text(
    7.54, 0.94,
    "Frank delivers EXL3-class accuracy (8.21 mnat, 0% cflip) inside stock vLLM Marlin (169.5 tok/s, 143s boot) + 1M ctx on 32 GB.",
    color="#CBD5E1", fontsize=7.7, va="center"
)

# Footer
ax.text(
    0.45, 0.30,
    "Sources: KIndex (BF16 KV, non-abliterated) · L4 H2H vs stelterlab AWQ (n=1,536) · B70 QuantSep-2m vs Meta INT4 QAT · Frank KIndex pending",
    color=MUTED, fontsize=7.7, family="DejaVu Sans"
)
ax.text(
    15.55, 0.30, "github.com/riceharvest/frank  ·  @imdariotoo",
    color=CYAN, fontsize=9.2, fontweight="bold", ha="right", family="DejaVu Sans Mono"
)

out_path = "/mnt/hdd/pet/frank/figs/fig_muse_30b_showcase.png"
fig.savefig(out_path, dpi=220, facecolor=BG)
plt.close(fig)
print("SAVED_COMPETITOR_V3:", out_path)
