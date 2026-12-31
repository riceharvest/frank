import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig = plt.figure(figsize=(16, 9), dpi=150, facecolor="#090D16")
ax = fig.add_axes([0, 0, 1, 1], facecolor="#090D16")
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

BG = "#090D16"
CARD = "#111827"
BORDER = "#1F2937"
CYAN = "#22D3EE"
EMERALD = "#10B981"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
SLATE = "#94A3B8"
MUTED = "#64748B"
WHITE = "#F8FAFC"

def rbox(x, y, w, h, fc=CARD, ec=BORDER, lw=1.2, r=0.14, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha)
    ax.add_patch(p)

# Top accent bar
ax.add_patch(FancyBboxPatch((0.55, 8.68), 14.9, 0.045, boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor=CYAN, edgecolor="none", alpha=0.9))

# Header (tighter title gap)
ax.text(0.55, 8.20, "MUSE-GLIMMER-1.5-30B", color=WHITE, fontsize=26.5, fontweight="bold", family="DejaVu Sans")
ax.text(6.05, 8.20, "× FRANK (FRK1)", color=CYAN, fontsize=26.5, fontweight="bold", family="DejaVu Sans")
ax.text(0.55, 7.80, "Exact BF16 Teacher · 6-Domain + 100-Turn Agentic Eval · Live Stock vLLM Marlin PTX · Zero Confident Flips",
        color=SLATE, fontsize=11.3, family="DejaVu Sans")

# HF repo pill (top right)
rbox(10.55, 7.90, 4.90, 0.56, fc="#132238", ec=CYAN, lw=1.1, r=0.22)
ax.text(13.00, 8.18, "hf.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank", color=CYAN,
        fontsize=10.3, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono")

# 4 Hero KPI Cards (y = 6.18 .. 7.50)
kpis = [
    ("2.41× LOWER KL", "8.21 vs 19.80 mnat", "vs KIndex AWQ-W4A16 (same teacher)", CYAN, "#0F2233"),
    ("0.000% CFLIP", "97.40% Top-1 · 100% Top-5", "1.30 mnat / 99.75% Top-1 on 100-turn", EMERALD, "#0D2422"),
    ("169.5 tok/s", "260/260 Marlin PTX", "~97% HBM-BW parity · 2.13× faster boot", AMBER, "#241D12"),
    ("1M CTX ON 32GB", "48GB · 32GB · 24GB · NL", "VRAM-optimized ladder on one HF repo", "#A78BFA", "#1C1630"),
]
cw = 3.54
gap = 0.246
for i, (big, mid, sub, col, tint) in enumerate(kpis):
    x0 = 0.55 + i * (cw + gap)
    rbox(x0, 6.18, cw, 1.32, fc=tint, ec=col, lw=1.3, r=0.14)
    ax.text(x0 + 0.20, 7.05, big, color=col, fontsize=20, fontweight="bold", family="DejaVu Sans")
    ax.text(x0 + 0.20, 6.66, mid, color=WHITE, fontsize=11.0, fontweight="bold", family="DejaVu Sans")
    ax.text(x0 + 0.20, 6.35, sub, color=SLATE, fontsize=9.1, family="DejaVu Sans")

# -------------------------------------------------------------------------
# PANEL 1 (Bottom Left): 6-Domain KL Divergence vs Competitors (x=0.55..6.35)
# -------------------------------------------------------------------------
rbox(0.55, 0.86, 5.80, 5.04, fc=CARD, ec=BORDER, lw=1.2, r=0.16)
ax.text(0.82, 5.52, "6-Domain KL Divergence vs Competitors", color=WHITE, fontsize=14.2, fontweight="bold")
ax.text(0.82, 5.23, "Lower is better (mnat vs exact BF16 teacher, n=1,536 tok)", color=SLATE, fontsize=9.4)

methods = [
    ("Frank near-lossless\n5.16 bpw · Marlin + SVD", 8.21, CYAN, "8.21 mnat  (BEST)", True),
    ("Frank v1 Triton\n5.00 bpw · MXFP6/NVFP4", 11.34, "#38BDF8", "11.34 mnat  (1.38×)", False),
    ("RTN NVFP4\n4.50 bpw · baseline", 15.56, "#64748B", "15.56 mnat  (1.90×)", False),
    ("AWQ-W4A16 (KIndex)\n4.21 bpw · Marlin", 19.80, CORAL, "19.80 mnat  (2.41×)", False),
    ("MXFP4 + H32\n4.25 bpw · zero-calib", 46.53, "#991B1B", "46.53 mnat  (5.67×)", False),
]

bar_x0 = 2.86
bar_max_w = 3.22
max_v = 48.0
for idx, (lbl, val, col, vtxt, is_best) in enumerate(methods):
    yc = 4.64 - idx * 0.68
    ax.text(0.82, yc, lbl, color=(WHITE if is_best else "#CBD5E1"),
            fontsize=8.9, fontweight=("bold" if is_best else "normal"), va="center")
    rbox(bar_x0, yc - 0.16, bar_max_w, 0.32, fc="#1E293B", ec="none", r=0.07)
    bw = max(0.22, (val / max_v) * bar_max_w)
    rbox(bar_x0, yc - 0.16, bw, 0.32, fc=col, ec="none", r=0.07)
    if val < 28:
        ax.text(bar_x0 + bw + 0.10, yc, vtxt, color=(CYAN if is_best else "#E2E8F0"),
                fontsize=9.1, fontweight=("bold" if is_best else "normal"), va="center")
    else:
        ax.text(bar_x0 + bw - 0.10, yc, vtxt, color=WHITE, fontsize=9.0, fontweight="bold", va="center", ha="right")

# Bottom highlight strip inside Panel 1 (clean clearance below row 5 at y=1.92)
rbox(0.82, 1.04, 5.26, 0.44, fc="#0D2422", ec=EMERALD, lw=0.95, r=0.08)
ax.text(3.45, 1.26, "100-Turn Agentic Drift: 1.30 mnat · 99.75% Top-1 · +0.07% ΔPPL · 0.000% cflip",
        color=EMERALD, fontsize=7.8, fontweight="bold", ha="center", va="center")

# -------------------------------------------------------------------------
# PANEL 2 (Bottom Center): Tail Risk + Live Stock vLLM Speed (x=6.60..11.20)
# -------------------------------------------------------------------------
rbox(6.60, 0.86, 4.60, 5.04, fc=CARD, ec=BORDER, lw=1.2, r=0.16)
ax.text(6.86, 5.52, "Tail Risk & Live Stock vLLM Speed", color=WHITE, fontsize=14.2, fontweight="bold")
ax.text(6.86, 5.23, "Stock vLLM 0.36.0 · 4/4 FULL CUDA Graphs", color=SLATE, fontsize=9.4)

# Sub-block A: Tail Risk metrics (clean column spacing, zero overlap!)
ax.text(6.86, 4.86, "TAIL STABILITY", color=CYAN, fontsize=8.8, fontweight="bold")
ax.text(9.18, 4.86, "Frank", color=CYAN, fontsize=8.8, fontweight="bold", ha="right")
ax.text(10.02, 4.86, "AWQ", color=CORAL, fontsize=8.8, fontweight="bold", ha="right")
ax.text(10.96, 4.86, "Gain", color=EMERALD, fontsize=8.8, fontweight="bold", ha="right")

tail_rows = [
    ("CVaR 1% (lower better)", "0.2289", "0.3256", "-29.7%"),
    ("Geomean LDD", "38.03", "57.60", "-34.0%"),
    ("Confident Flips (>=1 nat)", "0.000%", "0.158%", "ZERO"),
    ("Mean Total Variation", "0.0248", "0.0393", "-36.9%"),
]
for i, (m_lbl, f_v, a_v, d_v) in enumerate(tail_rows):
    y_r = 4.48 - i * 0.37
    if i % 2 == 0:
        rbox(6.82, y_r - 0.14, 4.20, 0.30, fc="#162032", ec="none", r=0.05)
    ax.text(6.88, y_r, m_lbl, color="#CBD5E1", fontsize=8.6, va="center")
    ax.text(9.18, y_r, f_v, color=WHITE, fontsize=8.9, fontweight="bold", ha="right", va="center")
    ax.text(10.02, y_r, a_v, color="#FCA5A5", fontsize=8.7, ha="right", va="center")
    ax.text(10.96, y_r, d_v, color=EMERALD, fontsize=8.8, fontweight="bold", ha="right", va="center")

# Divider
ax.plot([6.86, 10.96], [3.10, 3.10], color=BORDER, lw=1.0)

# Sub-block B: Throughput & Boot Time (clean vertical clearance above bottom pill)
ax.text(6.86, 2.86, "LIVE vLLM DECODE (B=16, tok/s) & BOOT", color=AMBER, fontsize=8.8, fontweight="bold")
spd_rows = [
    ("Frank Marlin + SVD (5.16 bpw)", 169.5, CYAN, "169.5 tok/s · 143s boot"),
    ("Frank v1 Triton (5.00 bpw)", 112.7, "#64748B", "112.7 tok/s  (1.50× slower)"),
    ("AWQ Marlin (4.21 bpw)", 214.6, CORAL, "214.6 tok/s · 304s boot"),
]
for i, (slbl, sval, scol, stxt) in enumerate(spd_rows):
    ys = 2.48 - i * 0.44
    ax.text(6.86, ys + 0.10, slbl, color=(WHITE if i == 0 else "#CBD5E1"),
            fontsize=8.5, fontweight=("bold" if i == 0 else "normal"))
    ax.text(10.96, ys + 0.10, stxt, color=(CYAN if i == 0 else "#CBD5E1"),
            fontsize=8.3, fontweight=("bold" if i == 0 else "normal"), ha="right")
    rbox(6.86, ys - 0.09, 4.10, 0.13, fc="#1E293B", ec="none", r=0.05)
    rbox(6.86, ys - 0.09, (sval / 225.0) * 4.10, 0.13, fc=scol, ec="none", r=0.05)

rbox(6.86, 1.04, 4.10, 0.36, fc="#1E293B", ec="#334155", lw=0.8, r=0.07)
ax.text(8.91, 1.22, "1.225× weight bytes vs AWQ -> 97% HBM-BW parity · 2.13× faster boot",
        color="#E2E8F0", fontsize=7.3, ha="center", va="center")

# -------------------------------------------------------------------------
# PANEL 3 (Bottom Right): Single-Repo VRAM Ladder (x=11.45..15.45)
# -------------------------------------------------------------------------
rbox(11.45, 0.86, 4.00, 5.04, fc=CARD, ec=BORDER, lw=1.2, r=0.16)
ax.text(11.70, 5.52, "VRAM-Tier Quant Ladder", color=WHITE, fontsize=14.2, fontweight="bold")
ax.text(11.70, 5.23, "All 4 builds on main/ · 100% Marlin PTX", color=SLATE, fontsize=9.4)

tiers = [
    ("nl/", "VERIFIED NL", "21.95 GiB", "NVFP4+SVD-64+FP8+Vis · 8.21 mnat · 0% cflip", CYAN, "#0F2233"),
    ("48gb/", "48 GB GPU", "30.02 GiB", "fp8-full · 1M ctx · manifold_4b4b KV (13.8G)", "#A78BFA", "#1C1630"),
    ("32gb/", "32 GB GPU", "18.19 GiB", "near-lossless + SVD-32 · 1M ctx · 4b3b KV", EMERALD, "#0D2422"),
    ("24gb/", "24 GB GPU", "18.70 GiB", "near-lossless Marlin · 467k ctx · 4b3b KV", AMBER, "#241D12"),
]
for i, (folder, badge, size_s, desc_s, col, tint) in enumerate(tiers):
    yt = 4.26 - i * 0.88
    rbox(11.68, yt, 3.54, 0.76, fc=tint, ec=col, lw=1.1, r=0.10)
    rbox(11.80, yt + 0.43, 0.82, 0.23, fc=col, ec="none", r=0.06)
    ax.text(12.21, yt + 0.545, folder, color="#090D16", fontsize=8.8, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono")
    ax.text(12.74, yt + 0.545, badge, color=col, fontsize=8.8, fontweight="bold", va="center")
    ax.text(15.10, yt + 0.545, size_s, color=WHITE, fontsize=8.9, fontweight="bold", ha="right", va="center")
    ax.text(11.80, yt + 0.20, desc_s, color="#CBD5E1", fontsize=7.6, va="center")

rbox(11.68, 1.04, 3.54, 0.36, fc="#132238", ec=CYAN, lw=0.85, r=0.07)
ax.text(13.45, 1.22, "vllm serve ... --quantization frank --load-format frank",
        color=CYAN, fontsize=7.4, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono")

# Footer
ax.text(0.55, 0.42, "github.com/riceharvest/frank   ·   github.com/riceharvest/manifold-kv   ·   github.com/riceharvest/unispec",
        color=MUTED, fontsize=9.8, family="DejaVu Sans Mono")
ax.text(15.45, 0.42, "@imdariotoo", color=CYAN, fontsize=10.5, fontweight="bold", ha="right", family="DejaVu Sans Mono")

out_path = "/mnt/hdd/pet/frank/figs/fig_muse_30b_showcase.png"
fig.savefig(out_path, dpi=150, facecolor=BG)
plt.close(fig)
print("SAVED_V2:", out_path)
