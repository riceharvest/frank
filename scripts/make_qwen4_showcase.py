#!/usr/bin/env python3
"""Generate Qwen4-35B-A3B Frank vs Public Competitor Quants showcase card (16:9 dark mode)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG = "#070B14"
CARD = "#0E1626"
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
ax.text(0.45, 8.26, "QWEN4-35B-A3B", color=WHITE, fontsize=24, fontweight="bold", family="DejaVu Sans")
ax.text(4.25, 8.26, "FRANK vs PUBLIC QUANTS", color=CYAN, fontsize=24, fontweight="bold", family="DejaVu Sans")
ax.text(
    0.45, 7.90,
    "Hybrid 30 GDN + 10 QSA + 256E/8A MoE + 41 GB PLE — Comparing Official Vendor vLLM Quants, GGUF/EXL3 & Frank Marlin Tiers",
    color=SLATE, fontsize=9.9, family="DejaVu Sans"
)

# HF repo pill (top right)
rbox(11.80, 8.08, 3.75, 0.50, fc=CYAN_BG, ec=CYAN, lw=1.1, r=0.22)
ax.text(
    13.675, 8.33, "hf.co/darioooooo0o/Qwen4-35B-A3B-Frank",
    color=CYAN, fontsize=8.4, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono"
)

# =========================================================================
# LEFT COLUMN (x: 0.45 .. 6.95, w=6.50)
# =========================================================================
# --- TOP-LEFT CARD: Direct Same-Teacher H2H (Frank vs FP8-row vs Uniform NVFP4) ---
rbox(0.45, 4.30, 6.50, 3.38, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(0.72, 7.36, "Same-Teacher H2H: Law-5 Spine + GateRQ 4-Bit PLE", color=WHITE, fontsize=12.1, fontweight="bold")
ax.text(0.72, 7.08, "Exact O(1) BF16 teacher on Colab L4 (4.34 GB peak quant VRAM) · 100-turn + 6-domain eval", color=SLATE, fontsize=8.0)

# Legend pills
rbox(0.72, 6.68, 1.48, 0.26, fc=CYAN_BG, ec=CYAN, lw=0.8, r=0.07)
ax.text(1.46, 6.81, "Frank NL (4.55 bpw)", color=CYAN, fontsize=7.5, fontweight="bold", ha="center", va="center")
rbox(2.30, 6.68, 1.42, 0.26, fc="#162134", ec=SLATE, lw=0.8, r=0.07)
ax.text(3.01, 6.81, "FP8-row (7.71 bpw)", color="#E2E8F0", fontsize=7.5, fontweight="bold", ha="center", va="center")
rbox(3.82, 6.68, 1.72, 0.26, fc=ROSE_BG, ec=ROSE, lw=0.8, r=0.07)
ax.text(4.68, 6.81, "Uniform NVFP4 (Law-5 off)", color="#FDA4AF", fontsize=7.3, fontweight="bold", ha="center", va="center")

# 5 H2H metrics comparing Frank vs Uniform NVFP4 (with FP8-row anchor)
h2h_rows = [
    ("100-Turn KL",      1.82,   5.94,   "1.82 mnat (FP8: 2.61)", "5.94 mnat",  "BEATS FP8!"),
    ("6-Domain KL",      35.58,  112.04, "35.58 mnat",            "112.04 mnat","3.15× lower"),
    ("Confident Flips",  0.561,  2.965,  "0.561% (=FP8)",         "2.965%",     "5.29× fewer"),
    ("PLE / Engram",     10.24,  40.96,  "10.2 GB (host-mmap)",   "41.0 GB",    "4.0× smaller"),
    ("Backbone Size",    20.14,  34.17,  "20.1 GB (no-emb)",      "34.2G FP8",  "1.70× < FP8"),
]

bar_x = 2.08
bar_max_w = 3.25
for i, (metric, fv, av, fstr, astr, badge) in enumerate(h2h_rows):
    y0 = 6.26 - i * 0.44
    ax.text(0.72, y0 + 0.04, metric, color=WHITE, fontsize=8.7, fontweight="bold", va="center")

    fw = max(0.18, (fv / av) * bar_max_w)
    rbox(bar_x, y0 + 0.07, bar_max_w, 0.12, fc="#162134", ec="none", r=0.04)
    rbox(bar_x, y0 + 0.07, fw, 0.12, fc=EMERALD if i == 0 else CYAN, ec="none", r=0.04)
    # Place label inside or right of bar cleanly
    if fw < 1.85:
        ax.text(bar_x + fw + 0.08, y0 + 0.13, fstr, color=EMERALD if i == 0 else CYAN,
                fontsize=7.3, fontweight="bold", va="center")
    else:
        ax.text(bar_x + 0.08, y0 + 0.13, fstr, color="#07101C",
                fontsize=7.3, fontweight="bold", va="center")

    rbox(bar_x, y0 - 0.10, bar_max_w, 0.12, fc="#162134", ec="none", r=0.04)
    rbox(bar_x, y0 - 0.10, bar_max_w, 0.12, fc=SLATE if i == 4 else ROSE, ec="none", r=0.04, alpha=0.86)
    ax.text(bar_x + bar_max_w - 0.06, y0 - 0.04, astr, color=WHITE,
            fontsize=7.2, fontweight="bold", ha="right", va="center")

    rbox(5.52, y0 - 0.08, 1.22, 0.25, fc=EMERALD_BG, ec=EMERALD, lw=0.8, r=0.07)
    ax.text(6.13, y0 + 0.045, badge, color=EMERALD, fontsize=7.4, fontweight="bold", ha="center", va="center")


# --- BOTTOM-LEFT CARD: Official Vendor 4-Bit vLLM Quants on KIndex ---
rbox(0.45, 0.62, 6.50, 3.48, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(0.72, 3.78, "Vendor 4-Bit vLLM Quants Fall Below 90 (KIndex)", color=WHITE, fontsize=12.0, fontweight="bold")
ax.text(0.72, 3.51, "Official NVIDIA / AMD / Intel / RedHat 4-bit vLLM builds drop out of Excellent (90+)", color=SLATE, fontsize=8.0)

k_rows = [
    ("Qwen Official FP8",      "37.9G · 48G+ GPU", 95.7, "#64748B"),
    ("intel-ai W4A16-AutoRnd", "22.3G · BF16 PLE", 89.3, AMBER),
    ("nvidia NVFP4-ModelOpt",  "23.8G · W4A4 act", 87.6, ROSE),
    ("intel-ai MXFP4-AutoRnd", "22.8G · W4A4 act", 86.5, AMBER),
    ("amd Quark-MXFP4",        "22.8G · W4A4 act", 86.1, AMBER),
    ("RedHatAI NVFP4-CT",      "22.3G · W4A4 act", 84.8, ROSE),
    ("inferRouter AWQ-W4A16",  "22.4G · vLLM AWQ", 78.8, "#B91C1C"),
]

kx = 3.05
kw_max = 3.18
x90 = kx + (90.0 / 100.0) * kw_max
ax.plot([x90, x90], [1.26, 3.35], color=EMERALD, lw=1.1, ls="--", alpha=0.8, zorder=4)
ax.text(x90, 3.38, "90 (Excellent)", color=EMERALD, fontsize=7.0, fontweight="bold", ha="center", va="bottom")

for i, (name, sub, sc, col) in enumerate(k_rows):
    yk = 3.16 - i * 0.30
    ax.text(0.72, yk + 0.03, name, color=WHITE if "nvidia" in name or "AWQ" in name or "amd" in name else "#E2E8F0",
            fontsize=8.0, fontweight="bold" if "nvidia" in name or "AWQ" in name else "normal", va="center")
    ax.text(0.72, yk - 0.10, sub, color=MUTED, fontsize=6.8, va="center")

    rbox(kx, yk - 0.07, kw_max, 0.17, fc="#162134", ec="none", r=0.05)
    bw = (sc / 100.0) * kw_max
    rbox(kx, yk - 0.07, bw, 0.17, fc=col, ec="none", r=0.05, alpha=0.92)
    ax.text(kx + kw_max + 0.08, yk + 0.015, f"{sc:.1f}", color=WHITE if sc >= 85 else "#FCA5A5",
            fontsize=8.0, fontweight="bold", va="center")

# Bottom bridge strip inside Bottom-Left Card (generous padding)
rbox(0.72, 0.80, 5.98, 0.36, fc=CYAN_BG, ec=CYAN, lw=0.9, r=0.08)
ax.text(
    3.71, 0.98,
    "Frank keeps W4A16/W8A16 Marlin PTX (no W4A4 cliff) + 0-VRAM host-mmap GateRQ PLE -> 1M ctx on 32 GB",
    color=CYAN, fontsize=6.6, fontweight="bold", ha="center", va="center"
)

# =========================================================================
# RIGHT COLUMN (x: 7.18 .. 15.55, w=8.37): Full Public Competitor Matrix
# =========================================================================
rbox(7.18, 0.62, 8.37, 7.06, fc=CARD, ec=BORDER, lw=1.1, r=0.16)
ax.text(7.45, 7.36, "Public Competitor Matrix — Real Qwen4-35B-A3B Releases", color=WHITE, fontsize=12.6, fontweight="bold")
ax.text(7.45, 7.08, "Stock vLLM Marlin / vendor GPU quants vs local-only GGUF / EXL3 / FITQ2 (no-PLE GPU sizes)", color=SLATE, fontsize=8.1)

hx = [7.45, 10.10, 11.16, 12.38, 14.04]
headers = ["RELEASE / FORMAT", "GPU SIZE", "RUNTIME", "QUALITY / KL", "KEY TRADEOFF"]
for xh, htxt in zip(hx, headers):
    ax.text(xh, 6.72, htxt, color=CYAN, fontsize=7.7, fontweight="bold", va="center")
ax.plot([7.40, 15.32], [6.56, 6.56], color=BORDER, lw=1.0)

# Highlighted FRANK row
rbox(7.36, 5.92, 7.98, 0.56, fc=CYAN_BG, ec=CYAN, lw=1.35, r=0.10)
ax.text(7.48, 6.29, "darioooooo0o / Frank (FRK1)", color=WHITE, fontsize=9.1, fontweight="bold", va="center")
ax.text(7.48, 6.07, "nl/ · 48gb/ · 32gb/ · 24gb/ (0-VRAM PLE)", color=CYAN, fontsize=7.2, va="center")
ax.text(10.10, 6.20, "18.0–32.8G", color=WHITE, fontsize=8.0, fontweight="bold", va="center")
rbox(11.12, 6.06, 1.10, 0.27, fc=EMERALD_BG, ec=EMERALD, lw=0.9, r=0.07)
ax.text(11.67, 6.195, "vLLM Marlin", color=EMERALD, fontsize=7.5, fontweight="bold", ha="center", va="center")
ax.text(12.38, 6.29, "1.82m 100T · 0% cflip", color=CYAN, fontsize=7.9, fontweight="bold", va="center")
ax.text(12.38, 6.07, "Beats FP8 · KIndex TBD", color="#BAE6FD", fontsize=7.0, va="center")
rbox(14.00, 6.05, 1.24, 0.29, fc=EMERALD_BG, ec=EMERALD, lw=0.9, r=0.07)
ax.text(14.62, 6.195, "983k–1M ctx", color=EMERALD, fontsize=7.4, fontweight="bold", ha="center", va="center")

comp_rows = [
    ("Qwen · Official FP8",         "FP8 backbone + 20G PLE",     "37.9 GB", "vLLM FP8",    "green", "KIndex 95.7",  "Needs 48 GB+ GPU",  SLATE),
    ("palmfuture · GPTQ-Int4",      "Uniform INT4 W4A16",         "24.5 GB", "vLLM Marlin", "green", "KIndex 91.2",  "Overflows 24 GB",   AMBER),
    ("nvidia · NVFP4-ModelOpt",     "Official NVIDIA W4A4",       "23.8 GB", "vLLM NVFP4",  "green", "KIndex 87.6",  "W4A4 cliff (<90)",  ROSE),
    ("amd · Quark-MXFP4",           "Official AMD W4A4",          "22.8 GB", "vLLM MXFP4",  "amber", "KIndex 86.1",  "W4A4 cliff (<90)",  ROSE),
    ("RedHatAI · NVFP4-CT",         "Compressed-Tensors W4A4",    "22.3 GB", "vLLM NVFP4",  "green", "KIndex 84.8",  "W4A4 cliff (<90)",  ROSE),
    ("inferRouter · AWQ-W4A16",     "Standard AWQ 4-bit",         "22.4 GB", "vLLM Marlin", "green", "KIndex 78.8",  "Severe AWQ drop",   ROSE),
    ("unsloth · UD-Q4_K_XL",        "Dynamic GGUF 3.5",           "25.1 GB", "llama.cpp",   "muted", "KIndex 95.4",  "No stock vLLM",     SLATE),
    ("turboderp · EXL3-5.13bpw",    "ExLlamaV3 5.13 bpw",         "23.3 GB", "ExLlamaV3",   "muted", "KIndex 96.1",  "No stock vLLM",     SLATE),
    ("turboderp · EXL3-4.17bpw",    "ExLlamaV3 4.17 bpw",         "19.2 GB", "ExLlamaV3",   "muted", "KIndex 94.0",  "No stock vLLM",     SLATE),
    ("karwin7664 · FITQ2 4.5bpw",   "A8 trellis 4.5 bpw",         "20.2 GB", "FITQ2",       "muted", "KIndex 95.0",  "No stock vLLM",     SLATE),
    ("ggml-org · Q4_K_M",           "Standard GGUF Q4_K_M",       "21.4 GB", "llama.cpp",   "muted", "KIndex 93.0",  "No stock vLLM",     SLATE),
]

rt_styles = {
    "green": (EMERALD_BG, EMERALD, EMERALD),
    "amber": (AMBER_BG, AMBER, AMBER),
    "muted": ("#151E2E", "#334155", SLATE),
}

for idx, (rname, rsub, rsz, rrt, rsty, rqual, rverd, rvcol) in enumerate(comp_rows):
    yr = 5.62 - idx * 0.405
    if idx % 2 == 0:
        rbox(7.36, yr - 0.165, 7.98, 0.37, fc="#0B1220", ec="none", r=0.06, zorder=2)
    if idx == 6:
        ax.plot([7.40, 15.32], [yr + 0.215, yr + 0.215], color="#334155", lw=0.9, ls=":", zorder=3)

    ax.text(7.48, yr + 0.055, rname, color=WHITE if idx in (2, 3, 5, 7) else "#E2E8F0",
            fontsize=8.2, fontweight="bold" if idx in (2, 3, 5) else "normal", va="center", zorder=3)
    ax.text(7.48, yr - 0.095, rsub, color=MUTED, fontsize=6.8, va="center", zorder=3)
    ax.text(10.10, yr - 0.01, rsz, color="#CBD5E1", fontsize=8.0, va="center", zorder=3)

    fc_rt, ec_rt, tc_rt = rt_styles[rsty]
    rbox(11.12, yr - 0.115, 1.10, 0.23, fc=fc_rt, ec=ec_rt, lw=0.7, r=0.06, zorder=3)
    ax.text(11.67, yr, rrt, color=tc_rt, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4)

    qcol = "#FDA4AF" if any(x in rqual for x in ("78.8", "84.8", "86.1", "87.6")) else (EMERALD if any(x in rqual for x in ("95.7", "96.1", "95.4", "95.0")) else "#E2E8F0")
    ax.text(12.38, yr - 0.01, rqual, color=qcol, fontsize=7.9, fontweight="bold" if idx in (0, 2, 5, 7) else "normal", va="center", zorder=3)
    ax.text(14.04, yr - 0.01, rverd, color=rvcol, fontsize=7.7, fontweight="bold" if rvcol in (ROSE, AMBER) else "normal", va="center", zorder=3)

# Bottom summary takeaway strip inside Right Panel (exact x spacing verified from Muse!)
rbox(7.36, 0.80, 7.98, 0.56, fc="#101B2E", ec=PURPLE, lw=0.95, r=0.09)
ax.text(7.54, 1.17, "THE GAP FRANK CLOSES:", color=PURPLE, fontsize=8.2, fontweight="bold", va="center")
ax.text(
    9.26, 1.17,
    "Official NVIDIA/AMD/RedHat 4-bit vLLM builds drop to 78.8–87.6, while GGUF/EXL3 skip stock vLLM.",
    color=WHITE, fontsize=7.7, va="center"
)
ax.text(
    7.54, 0.94,
    "Frank protects GDN/QSA/routers, compresses 41 GB PLE 4× to 0-VRAM mmap, and serves 983k–1M ctx on 24–48 GB Marlin.",
    color="#CBD5E1", fontsize=7.55, va="center"
)

# Footer
ax.text(
    0.45, 0.30,
    "Sources: KIndex public leaderboard (BF16 KV, non-abliterated) · Same-teacher L4 H2H (Qwen4-35B-A3B, n=1,536/1,600) · Frank KIndex eval pending",
    color=MUTED, fontsize=8.0, family="DejaVu Sans"
)
ax.text(
    15.55, 0.30, "github.com/riceharvest/frank  ·  @imdariotoo",
    color=CYAN, fontsize=9.2, fontweight="bold", ha="right", family="DejaVu Sans Mono"
)

out_path = "/mnt/hdd/pet/frank/figs/fig_qwen4_35b_showcase.png"
fig.savefig(out_path, dpi=220, facecolor=BG)
plt.close(fig)
print("SAVED_QWEN4_COMPETITOR:", out_path)
