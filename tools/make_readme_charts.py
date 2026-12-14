#!/usr/bin/env python3
"""Generate publication-grade dark-mode benchmark charts for qwen4_fast README."""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter

OUT_DIR = "/home/ubuntu/qwen4_fast/assets"
os.makedirs(OUT_DIR, exist_ok=True)

# Clean GitHub-dark palette
BG       = "#0d1117"
PANEL    = "#161b22"
GRID     = "#30363d"
TEXT     = "#e6edf3"
MUTED    = "#8b949e"
CYAN     = "#39d0d8"
BLUE     = "#58a6ff"
GREEN    = "#3fb950"
PURPLE   = "#bc8cff"
AMBER    = "#d29922"
CORAL    = "#f78166"
RED      = "#f85149"
SLATE    = "#484f58"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(True, axis=grid_axis, color=GRID, linestyle="--", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


# =============================================================================
# CHART 1: Short-Context Speed & Latency Head-to-Head (1x RTX 5090)
# =============================================================================
def make_chart_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: HumanEval-164 Coding Throughput
    labels = [
        "qwen4_fast --fp4\n(peak problem)",
        "qwen4_fast --fp6\n(peak, exact BF16 LM)",
        "qwen4_fast --fp4\n(164-problem avg)",
        "qwengine*\n(reported peak)",
        "qwen4_fast --fp6\n(164-prob avg · 94.5%)",
        "BF16 Ref (unquant)\n(164-prob avg · 92.7%)",
        "Perence V24*\n(closed, internal)",
    ]
    vals = [1679.3, 1567.6, 1480.9, 1400.0, 1354.9, 1197.0, 1083.0]
    colors = [CYAN, PURPLE, BLUE, SLATE, "#8957e5", "#3b5978", SLATE]
    hatches = ["", "", "", "//", "", "", "//"]

    y = np.arange(len(labels))[::-1]
    bars = ax1.barh(y, vals, height=0.62, color=colors, edgecolor="#0d1117", linewidth=0.8)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)
            bar.set_edgecolor("#6e7681")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)
    ax1.set_xlim(0, 1980)
    ax1.set_xlabel("Tokens / second (higher is better)", fontsize=10, labelpad=8)
    ax1.set_title("HumanEval-164 Coding Speed (1× RTX 5090)", pad=12, color=TEXT)
    style_ax(ax1, grid_axis="x")

    for yi, v, c in zip(y, vals, colors):
        suffix = "+" if v == 1400.0 else ""
        fw = "bold" if c != SLATE else "normal"
        col = TEXT if c != SLATE else MUTED
        ax1.text(v + 24, yi, f"{v:,.0f}{suffix} tok/s", va="center", ha="left", fontsize=9.5, fontweight=fw, color=col)

    ax1.text(0.0, -0.21, "*External engine figures from published reports; qwen4_fast runs inside default 256K-allocated binary.",
             transform=ax1.transAxes, fontsize=8.1, color=MUTED)

    # Right: Latency Breakdown (ms, lower is better)
    metrics = ["T=1 Raw\n(no-spec)", "T=8 Verify\n(target)", "Full Spec Step\n(draft+ver+rb)", "DFlash2 Draft\n(K=8, ms)"]
    fp4_ms = [2.617, 4.176, 4.164, 0.326]
    fp6_ms = [2.925, 4.330, 4.623, 0.326]
    qwe_ms = [3.080, 4.150, 4.543, 0.370]
    per_ms = [np.nan, 4.960, 5.410, 0.397]

    x = np.arange(len(metrics))
    w = 0.20
    b1 = ax2.bar(x - 1.5*w, fp4_ms, w, label="qwen4_fast --fp4", color=CYAN)
    b2 = ax2.bar(x - 0.5*w, fp6_ms, w, label="qwen4_fast --fp6 (exact BF16 LM)", color=PURPLE)
    b3 = ax2.bar(x + 0.5*w, qwe_ms, w, label="qwengine (open)", color="#6e7681", hatch="//", edgecolor=PANEL)
    b4 = ax2.bar(x + 1.5*w, [0 if np.isnan(v) else v for v in per_ms], w, label="Perence V24 (closed)", color="#484f58", hatch="..", edgecolor=PANEL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=9.3)
    ax2.set_ylim(0, 7.15)
    ax2.set_ylabel("Latency in milliseconds (lower is better)", fontsize=10, labelpad=8)
    ax2.set_title("Per-Step Kernel Latency Comparison (ms)", pad=12, color=TEXT)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, columnspacing=1.0, handletextpad=0.5)

    for bars_grp, vals_grp, col in [(b1, fp4_ms, CYAN), (b2, fp6_ms, PURPLE), (b3, qwe_ms, MUTED), (b4, per_ms, MUTED)]:
        for bar, v in zip(bars_grp, vals_grp):
            if np.isnan(v):
                continue
            txt = f"{v:.2f}" if v >= 1.0 else f"{v:.2f}"
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.11, txt,
                     ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold" if col in (CYAN, PURPLE) else "normal")

    fig.suptitle("qwen4_fast (Waves 20–22) — Short-Context Speed & Latency on 1× RTX 5090", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_engine_comparison.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# CHART 2: Long-Context Scaling (2K -> 1,000,000 Tokens on 1x RTX 5090)
#          Highest-Precision KV per Window: BF16 (<=8K), FP8 (<=512K), INT4 (1M)
# =============================================================================
def make_chart_longctx():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=220)
    fig.patch.set_facecolor(BG)

    ctx_all  = np.array([2048, 8192, 32768, 131072, 260000, 524288, 1000000])
    ctx_lbls = ["2K\n(BF16)", "8K\n(BF16)", "32K\n(FP8)", "128K\n(FP8)", "256K\n(FP8)", "512K\n(FP8!)", "1M\n(INT4)"]
    xpos     = np.arange(len(ctx_all))

    # Left: Decode Speed (tok/s) — Wave 22b Native QSA Top-2048 vs Wave 21 Dense!
    # Highest precision KV that fits at each window on 1x RTX 5090 (32 GiB):
    #   2K-8K: BF16 KV (26.48 GiB) | 32K-512K: 8-bit FP8 KV (27.88-30.45 GiB) | 1M: INT4 KV (31.03 GiB)
    w22_nospec = [375.1, 362.2, 315.2, 308.5, 302.0, 283.3, 199.9]
    w21_nospec = [373.8, 361.5, 324.4, 238.3, 177.9, 103.3,  70.0]
    # DFlash2 coding decode (512-tok coding at 36K/127K; 128-256 tok NIAH elsewhere)
    w22_df2    = [761.0, 693.4, 844.2, 814.5, 594.9, 561.4, 430.8]
    w21_df2    = [881.3, 838.9, 763.7, 521.7, 401.2, 283.2, 181.9]

    # Shade KV precision zones cleanly
    ax1.axvspan(-0.45, 1.5, color="#3fb950", alpha=0.07)
    ax1.axvspan(1.5, 5.5, color="#1f6feb", alpha=0.07)
    ax1.axvspan(5.5, 6.45, color="#bc8cff", alpha=0.09)
    ax1.text(0.5, 985, "BF16 KV\n(26.5 GiB)", ha="center", va="top", fontsize=8.3, color=GREEN, fontweight="bold")
    ax1.text(3.5, 985, "8-bit FP8 KV + QSA-Top2048 (27.9–30.5 GiB)", ha="center", va="top", fontsize=8.5, color=BLUE, fontweight="bold")
    ax1.text(6.0, 985, "INT4 KV\n(31.0 GiB)", ha="center", va="top", fontsize=8.2, color=PURPLE, fontweight="bold")

    ax1.plot(xpos, w22_df2, color=CYAN, marker="o", markersize=7.5, linewidth=2.6, label="Wave 22b DFlash2 (QSA-Top2048, 0-diff)", zorder=6)
    ax1.plot(xpos, w21_df2, color=SLATE, marker="o", markersize=5.2, linewidth=1.7, linestyle="--", label="Wave 21 DFlash2 (Dense)", zorder=4)
    ax1.plot(xpos, w22_nospec, color=AMBER, marker="^", markersize=6.8, linewidth=2.3, label="Wave 22b NoSpec Raw (QSA-Top2048)", zorder=5)
    ax1.plot(xpos[:6], w21_nospec[:6], color="#6e5a30", marker="^", markersize=4.8, linewidth=1.4, linestyle=":", label="Wave 21 NoSpec Raw (Dense)", zorder=3)

    # Point annotations on Wave 22b curves (staggered cleanly so ZERO overlap!)
    df_offsets = [(0, 11), (0, -18), (0, 11), (0, 11), (0, 12), (0, 12), (0, 12)]
    for xi, v, (dx, dy) in zip(xpos, w22_df2, df_offsets):
        ax1.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(dx, dy),
                     ha="center", fontsize=8.7, fontweight="bold", color=CYAN)
    ns_offsets = [(0, -16), (0, -16), (0, -16), (0, -16), (0, 10), (0, 10), (0, 10)]
    for xi, v, (dx, dy) in zip(xpos, w22_nospec, ns_offsets):
        ax1.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(dx, dy),
                     ha="center", fontsize=8.3, fontweight="bold", color=AMBER)

    ax1.set_xticks(xpos)
    ax1.set_xticklabels(ctx_lbls, fontsize=9.0, fontweight="bold")
    ax1.set_xlim(-0.45, 6.45)
    ax1.set_ylim(0, 1030)
    ax1.set_xlabel("Filled Context Length & Highest-Precision KV on 32 GiB RTX 5090", fontsize=9.6, labelpad=8)
    ax1.set_ylabel("Decode Speed (tok/s)", fontsize=10, labelpad=8)
    ax1.set_title("Decode Scaling: Near-Flat to 512K FP8 & 1M (100% Needle PASS)", pad=12)
    style_ax(ax1, grid_axis="y")
    ax1.legend(loc="lower left", fontsize=7.9, frameon=True)

    # Right: Prefill Speed (Wave 19 vs Wave 21 Dense vs Wave 22b QSA-Top2048!)
    pf_w22 = [18702, 16097, 15400, 14331, 13577, 11939,  9027]
    pf_w21 = [19241, 17596, 15224,  9015,  5712,  2955,  1656]
    pf_w19 = [ 9475,  8730,  6622,  3313,  1988,  1098, np.nan]

    ax2.plot(xpos, [v/1000 for v in pf_w22], color=GREEN, marker="o", markersize=7.8, linewidth=2.8, label="Wave 22b (Native QSA-Top2048 · FP8 to 512K)", zorder=6)
    ax2.plot(xpos, [v/1000 for v in pf_w21], color=BLUE, marker="s", markersize=5.8, linewidth=2.0, linestyle="--", label="Wave 21 (Dense FP8/INT4 TC, C=2688)", zorder=5)
    ax2.plot(xpos[:6], [v/1000 for v in pf_w19[:6]], color=SLATE, marker="o", markersize=4.8, linewidth=1.5, linestyle=":", label="Wave 19 Baseline (C=512)", zorder=4)
    ax2.fill_between(xpos[2:], [v/1000 for v in pf_w21[2:]], [v/1000 for v in pf_w22[2:]], color=GREEN, alpha=0.13)

    # Labels & speedup badges vs Wave 21 Dense (and 1M 5.45x!)
    for xi, v22, v21 in zip(xpos, [v/1000 for v in pf_w22], [v/1000 for v in pf_w21]):
        dy = 10 if xi != 1 else -18
        ax2.annotate(f"{v22:.1f}k", (xi, v22), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8.8, fontweight="bold", color=GREEN)
        if xi >= 3:
            ratio = v22 / v21
            mid = (v22 + v21) / 2
            ax2.text(xi, mid, f"{ratio:.1f}×", ha="center", va="center", fontsize=8.3, fontweight="bold",
                     color=TEXT, bbox=dict(boxstyle="round,pad=0.18", facecolor="#238636", edgecolor="none", alpha=0.9))

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(ctx_lbls, fontsize=9.0, fontweight="bold")
    ax2.set_xlim(-0.45, 6.45)
    ax2.set_ylim(0, 23.0)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}k"))
    ax2.set_xlabel("Filled Context Length & Highest-Precision KV on 32 GiB RTX 5090", fontsize=9.6, labelpad=8)
    ax2.set_ylabel("Prompt Prefill Throughput (tok/s)", fontsize=10, labelpad=8)
    ax2.set_title("Prefill: Up to 5.5× Faster at 1M & 4.0× at 512K FP8 (Wave 22b)", pad=12)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True)

    fig.suptitle("qwen4_fast (Wave 22b) — Native QSA Top-2048 Sparse Scaling on 1× RTX 5090 (32 GiB)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_longctx_scaling.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# CHART 3: 32 GiB VRAM Budget (BF16 / FP8 to 512K / INT4 1M) + Accuracy Pareto
# =============================================================================
def make_chart_vram_accuracy():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Stacked VRAM Budget on 1x RTX 5090 (31.36 GiB usable)
    cfgs = [
        "64K Lossless\n--fp4 (BF16 KV)",
        "256K Default\n--fp4 (FP8 KV)",
        "512K 8-Bit!\n--fp4 (FP8 KV)",
        "1M Stretch\n--fp4 (INT4 KV)",
        "1M 8-Bit FP8\n(Exceeds 32 GiB)",
    ]
    model_g   = np.array([23.04, 23.04, 23.04, 23.04, 23.04])
    df_rt_g   = np.array([ 2.19,  2.30,  2.33,  2.40,  2.55])
    kv_g      = np.array([ 1.25,  2.54,  5.08,  5.62, 10.16])
    totals    = model_g + df_rt_g + kv_g

    y = np.arange(len(cfgs))[::-1]
    ax1.barh(y, model_g, height=0.56, color="#305078")
    ax1.barh(y, df_rt_g, left=model_g, height=0.56, color="#5a4585")
    kv_cols = [GREEN, CYAN, BLUE, PURPLE, RED]
    for yi, m, d, k, kc in zip(y, model_g, df_rt_g, kv_g, kv_cols):
        ax1.barh(yi, k, left=m+d, height=0.56, color=kc, edgecolor="#0d1117", linewidth=0.6)

    ax1.axvline(31.36, color=RED, linestyle="--", linewidth=2.0, zorder=6)
    ax1.text(31.9, 4.78, "RTX 5090 Limit (31.36 GiB usable)", color=RED, fontsize=8.6, fontweight="bold", va="center")

    for yi, tot, kc in zip(y, totals, kv_cols):
        if tot <= 31.36:
            free = 31.36 - tot
            ax1.text(max(tot + 0.55, 32.0), yi, f"{tot:.2f} GiB  (✓ {free:.2f} GiB free)", va="center", fontsize=8.6, fontweight="bold", color=kc)
        else:
            ax1.text(tot + 0.55, yi, f"{tot:.1f} GiB  (✗ OOM on 32 GiB)", va="center", fontsize=8.6, fontweight="bold", color=RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(cfgs, fontsize=9.1)
    ax1.set_xlim(0, 56.5)
    ax1.set_ylim(-0.6, 5.15)
    ax1.set_xlabel("GPU VRAM Usage (GiB)", fontsize=10, labelpad=6)
    ax1.set_title("Highest-Precision KV That Fits on 1× RTX 5090 (32 GiB)", pad=12)
    style_ax(ax1, grid_axis="x")
    handles = [
        mpatches.Patch(color="#305078", label="Target Weights (23.0 GiB)"),
        mpatches.Patch(color="#5a4585", label="DFlash2 + QSA Indexer + Runtime"),
        mpatches.Patch(color=GREEN, label="BF16 KV (≤64K)"),
        mpatches.Patch(color=CYAN, label="FP8 KV (256K–512K)"),
        mpatches.Patch(color=PURPLE, label="INT4 KV (1M stretch)"),
        mpatches.Patch(color=RED, label="Overflow / OOM"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.7, frameon=True, columnspacing=0.9)

    # Right: Accuracy vs Speed Pareto (HumanEval-164, all 164 problems)
    pts = [
        ("BF16 REF\n(unquantized)",               1197.0, 92.68, MUTED,     "o",  95, (-6, -30)),
        ("Wave 18 --fp6",                         1275.9, 93.90, "#7c5cbf", "o",  95, (-72, 10)),
        ("Wave 18 --fp4",                         1374.4, 91.46, "#2c7da0", "o",  95, (-55, -30)),
        ("Wave 21 --fp6 ★\n(Zero-Loss Flagship)", 1354.9, 94.51, PURPLE,    "*", 280, (12, -10)),
        ("Wave 21 --fp4 ★\n(Max Speed)",          1480.9, 91.46, CYAN,      "*", 280, (-72, 16)),
    ]

    # Evolution arrows (Wave 18 -> Wave 21)
    ax2.annotate("", xy=(1349, 94.47), xytext=(1281, 93.94),
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2.0, alpha=0.9))
    ax2.annotate("", xy=(1473, 91.46), xytext=(1382, 91.46),
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.0, alpha=0.9))
    ax2.text(1428, 91.32, "+107 tok/s (0% loss)", ha="center", va="top", fontsize=8.2, color=CYAN, fontweight="bold")
    ax2.text(1328, 93.86, "+79 tok/s\n+0.6% acc", ha="center", va="top", fontsize=8.2, color=PURPLE, fontweight="bold")

    ax2.axhline(92.68, color=MUTED, linestyle=":", linewidth=1.1, alpha=0.75)
    ax2.text(1545, 92.76, "Unquantized BF16 Ref (92.68%)", ha="right", va="bottom", fontsize=8.0, color=MUTED)

    for lbl, x_v, y_v, col, mk, sz, (dx, dy) in pts:
        ax2.scatter([x_v], [y_v], s=sz, color=col, marker=mk, zorder=6, edgecolors=BG, linewidths=0.8)
        ax2.annotate(f"{lbl}\n{x_v:,.0f} tok/s · {y_v:.2f}%", (x_v, y_v),
                     textcoords="offset points", xytext=(dx, dy),
                     fontsize=8.3, fontweight="bold" if "★" in lbl else "normal", color=col if "★" in lbl else TEXT)

    ax2.set_xlim(1155, 1555)
    ax2.set_ylim(90.45, 95.35)
    ax2.set_xlabel("HumanEval-164 Average Speed across all 164 problems (tok/s)", fontsize=9.8, labelpad=8)
    ax2.set_ylabel("HumanEval-164 pass@1 Accuracy (%)", fontsize=10, labelpad=8)
    ax2.set_title("Accuracy vs Speed Pareto (HumanEval-164, Greedy)", pad=12)
    style_ax(ax2, grid_axis="both")

    fig.suptitle("qwen4_fast — Memory Efficiency (512K FP8 / 1M INT4) & Zero-Loss Accuracy Frontier", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    out = os.path.join(OUT_DIR, "chart_vram_accuracy.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# CHART 4: Multi-Arch qwen4_fast_iq (Wave 4.7 RTX 3090 + sm_89 Ada 12-16 GB)
# =============================================================================
def make_chart_3090_sm89_multiarch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Multi-Arch Decode Throughput (0-diff verified)
    labels = [
        "RTX 3090 (24 GB) · Sustained Edit (Hybrid T≤128)",
        "RTX 3090 (24 GB) · Short Edit (Hybrid)",
        "RTX 3090 (24 GB) · HumanEval-164 avg (peak 640)",
        "RTX 3090 (24 GB) · GSM8K-200 avg (98.0%)",
        "RTX 3090 (24 GB) · Structured JSON (DF2)",
        "RTX 3090 (24 GB) · Code Quicksort (Think ON)",
        "RTX 3090 (24 GB) · Prose (Think ON)",
        "RTX 3090 (24 GB) · Raw T=1 NoSpec",
        "RTX 2000 Ada (16 GB, 70 W) · Hybrid Edit",
        "RTX 2000 Ada (12 GB cap, 70 W) · DF2 Edit",
        "RTX 2000 Ada (16 GB, 70 W) · DF2 Code",
    ]
    vals = [1042.1, 654.2, 563.7, 463.7, 410.5, 337.5, 290.7, 163.2, 220.9, 188.9, 136.6]
    colors = [CYAN, "#2bb7bf", GREEN, GREEN, BLUE, BLUE, BLUE, SLATE, PURPLE, AMBER, PURPLE]

    y = np.arange(len(labels))[::-1]
    ax1.barh(y, vals, height=0.64, color=colors, edgecolor="#0d1117", linewidth=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.9)
    ax1.set_xlim(0, 1280)
    ax1.set_xlabel("Tokens / second (higher is better · 100% 0-diff parity verified)", fontsize=9.8, labelpad=8)
    ax1.set_title("qwen4_fast_iq Wave 4.7 Speed (GSQ-RCO-IQ3_XXS)", pad=12, color=TEXT)
    style_ax(ax1, grid_axis="x")

    for yi, v, c in zip(y, vals, colors):
        ax1.text(v + 16, yi, f"{v:,.1f} tok/s", va="center", ha="left", fontsize=9.0,
                 fontweight="bold", color=CYAN if v > 1000 else TEXT)

    # Right: VRAM Footprint + 4x Wave 4.7 Prefill + 50%-Depth Needle PASS (64K -> 1M)
    xlabels = [
        "12 GB Cap\n64K INT8\n(77% exp)",
        "12 GB Cap\n256K INT4\n(70% exp)",
        "RTX 3090\n64K BF16\n(100% exp)",
        "RTX 3090\n256K INT8\n(100% exp)",
        "RTX 3090\n512K INT8\n(100% exp)",
        "RTX 3090\n1,000,000\nINT4 (100%)",
    ]
    vrams = [11.63, 11.63, 17.46, 18.93, 21.13, 21.41]
    notes = [
        "11.63 GiB\nPASS\n60 tok/s*",
        "11.63 GiB\n0-diff\n166 tok/s*",
        "17.46 GiB\nPASS\n4.9k PF",
        "18.93 GiB\nPASS\n4.3k PF",
        "21.13 GiB\nPASS\n4.4k PF",
        "21.41 GiB\nPASS\n3.8k PF",
    ]
    bcols = [AMBER, AMBER, BLUE, CYAN, GREEN, CORAL]

    x = np.arange(len(xlabels))
    ax2.bar(x, vrams, width=0.58, color=bcols, edgecolor="#0d1117", linewidth=0.7)
    ax2.axhline(12.0, color=AMBER, linestyle=":", linewidth=1.5, zorder=2, label="12 GB GPU VRAM (RTX 4070 / 4070 Ti)")
    ax2.axhline(23.56, color=CYAN, linestyle="--", linewidth=1.5, zorder=2, label="24 GB Usable VRAM (RTX 3090 = 23.56 GiB)")

    for xi, v, nt in zip(x, vrams, notes):
        ax2.text(xi, v + 0.35, nt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEXT, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor=PANEL, edgecolor="none", alpha=0.82))

    ax2.text(0.02, 0.76, "RTX 3090 Cold Prefill (Wave 4.7):\npp2048 = 5,337 tok/s  ·  pp8192 = 5,197 tok/s",
             transform=ax2.transAxes, fontsize=8.1, fontweight="bold", color=CYAN, zorder=6,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor=CYAN, alpha=0.95))

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.3)
    ax2.set_ylim(0, 32.5)
    ax2.set_ylabel("Measured VRAM Used (GiB)", fontsize=9.8, labelpad=6)
    ax2.set_title("VRAM, Prefill & Needle PASS (64K → 1M)", pad=12, color=TEXT)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.text(0.5, 0.015,
             "*12 GB Cap rows measured natively on sm_89 NVIDIA RTX 2000 Ada (70 W, 224 GB/s) with --force-vram-mb 12288 & 19.1M-hit Q4EP profile.",
             ha="center", fontsize=8.2, color=MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 0.99])
    out = os.path.join(OUT_DIR, "chart_3090_sm89_multiarch.png")
    plt.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    import sys
    if "--multiarch-only" in sys.argv:
        make_chart_3090_sm89_multiarch()
    else:
        make_chart_comparison()
        make_chart_longctx()
        make_chart_vram_accuracy()
        make_chart_3090_sm89_multiarch()
