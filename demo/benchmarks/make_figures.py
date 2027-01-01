# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Generate vector PDF summary figures from benchmark JSON outputs.

Usage:
  python -X utf8 demo/benchmarks/make_figures.py \
    --core-json benchmark_results/core_benchmarks.json \
    --ml-json benchmark_results/ml_benchmarks.json \
    --out-dir benchmark_results/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cripser

# Colorblind-safe Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#D55E00"
OI_GREEN = "#009E73"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#666666"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.2,
    "figure.dpi": 300,
})


def make_fig1(out_dir: Path) -> None:
    i, j = np.ogrid[-5:6, -5:6]
    r = np.hypot(i, j)
    inside = np.maximum(1.0, 9.0 - np.ceil(2.0 * r))
    img = np.where(r < 5, inside, 10.0).astype(np.float64)
    img[5, 9] = 2.0

    pairs_t, cycles_t = cripser.compute_ph(img, filtration="T", maxdim=1, representatives=True)
    h1_idx = [k for k, row in enumerate(pairs_t) if int(row[0]) == 1 and np.isfinite(row[2])]
    h1_row = pairs_t[h1_idx[0]]
    b_val, d_val = float(h1_row[1]), float(h1_row[2])
    bx, by = int(h1_row[3]), int(h1_row[4])
    dx, dy = int(h1_row[6]), int(h1_row[7])
    h1_cycle = cycles_t[h1_idx[0]]

    fig = plt.figure(figsize=(6.0, 1.72))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.05, 1.05, 0.90, 0.90, 0.90], wspace=0.45,
                          left=0.035, right=0.968, top=0.79, bottom=0.22)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img, cmap="Greys_r", vmin=0, vmax=10, interpolation="nearest")
    for cell in h1_cycle:
        cx, cy, _cz, ctype = int(cell[0]), int(cell[1]), int(cell[2]), int(cell[3])
        if ctype == 0:
            ax0.plot([cy - 0.5, cy - 0.5], [cx - 0.5, cx + 0.5], color=OI_SKY, lw=1.25, zorder=3)
        elif ctype == 1:
            ax0.plot([cy - 0.5, cy + 0.5], [cx - 0.5, cx - 0.5], color=OI_SKY, lw=1.25, zorder=3)
    ax0.scatter([by], [bx], s=36, color=OI_ORANGE, edgecolor="white", lw=0.6, zorder=5)
    ax0.scatter([dy], [dx], s=36, color=OI_BLUE, marker="s", edgecolor="white", lw=0.6, zorder=5)
    ax0.annotate(f"b={b_val:.0f}", (by, bx), xytext=(by - 3.6, bx + 2.6),
                 fontsize=6.2, color=OI_ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=0.7))
    ax0.annotate(f"d={d_val:.0f}", (dy, dx), xytext=(dy - 1.8, dx - 3.0),
                 fontsize=6.2, color=OI_SKY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI_SKY, lw=0.7))
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_title("(a) Loop & cycle", pad=5, fontsize=7.8)

    ax1 = fig.add_subplot(gs[0, 1])
    diag_max = 10.5
    ax1.plot([0, diag_max], [0, diag_max], color=OI_GRAY, lw=0.8, ls="--", zorder=1)
    ax1.fill_between([0, diag_max], [0, diag_max], [0, 0], color="#F2F2F2", zorder=0)
    h0 = pairs_t[(pairs_t[:, 0] == 0) & np.isfinite(pairs_t[:, 2])]
    if len(h0):
        ax1.scatter(h0[:, 1], h0[:, 2], s=14, color=OI_GREEN, alpha=0.8, zorder=3)
    ax1.scatter([b_val], [d_val], s=36, color=OI_ORANGE, edgecolor="white", lw=0.5, zorder=4)
    ax1.annotate("", xy=(b_val - 1.15, d_val + 0.95), xytext=(b_val, d_val),
                 arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.25))
    ax1.text(3.25, 9.0, r"$H_1\;(2,9)$", fontsize=6.0, color=OI_ORANGE, fontweight="bold")
    ax1.text(3.25, 7.6, r"$-\nabla_{b,d}\mathcal{L}$", fontsize=6.0, color=OI_BLUE)
    ax1.text(0.4, 6.2, r"$\partial \mathcal{L}/\partial I(x^+)$", fontsize=5.6, color=OI_ORANGE)
    ax1.text(0.4, 4.8, r"$\partial \mathcal{L}/\partial I(x^-)$", fontsize=5.6, color=OI_BLUE)
    ax1.set_xlim(0, diag_max)
    ax1.set_ylim(0, diag_max)
    ax1.set_xlabel("Birth", labelpad=2, fontsize=7.6)
    ax1.set_ylabel("Death", labelpad=1, fontsize=7.6)
    ax1.set_xticks([0, 5, 10])
    ax1.set_yticks([0, 5, 10])
    ax1.tick_params(labelsize=6.8)
    ax1.set_title("(b) Endpoint gradients", pad=5, fontsize=7.8)

    target = np.zeros((7, 7), dtype=bool)
    target[1:6, 1:6] = True
    cases = [
        (gs[0, 2], (1, 3), 0.05, "(c) Edge gap\nDice=0.980, no $H_1$"),
        (gs[0, 3], (3, 3), 0.49, "(d) Weak center\nDice=0.980, life 0.46"),
        (gs[0, 4], (3, 3), 0.05, "(e) Deep hole\nDice=0.980, life 0.90"),
    ]
    for slot, (py, px), pval, title in cases:
        p = np.where(target, 0.95, 0.05)
        p[py, px] = pval
        ax = fig.add_subplot(slot)
        ax.imshow(p, cmap="Greys_r", vmin=0.0, vmax=1.0, interpolation="nearest")
        ph = cripser.compute_ph((1.0 - p).round(2), filtration="T", maxdim=1)
        h1 = ph[(ph[:, 0] == 1) & np.isfinite(ph[:, 2])]
        if len(h1):
            di, dj = int(h1[0, 6]), int(h1[0, 7])
            ax.scatter([dj], [di], s=32, color=OI_ORANGE, marker="s",
                       edgecolor="white", lw=0.6, zorder=4)
        else:
            ax.scatter([px], [py], s=28, color=OI_SKY, marker="x", lw=1.2, zorder=4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=6.1, pad=3)

    out_path = out_dir / "fig1_pipeline.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_path}")


def make_fig2(core_data: dict, ml_data: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(6.0, 2.18))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.35,
                          left=0.088, right=0.985, top=0.83, bottom=0.22)

    ax0 = fig.add_subplot(gs[0, 0])
    series = [
        ("bonsai_256_3d_V", "Bonsai $256^3$ (V)", OI_BLUE, "o"),
        ("bonsai_256_3d_T", "Bonsai $256^3$ (T)", OI_SKY, "^"),
        ("noise_128_3d", "Noise $128^3$ (V)", OI_ORANGE, "s"),
        ("noise_36_4d", "Noise $36^4$ (V)", OI_GREEN, "D"),
        ("noise_4096_2d", "Noise $4096^2$ (V)", OI_PURPLE, "v"),
    ]
    scaling = core_data["thread_scaling"]
    sample_key = next(iter(scaling))
    ts = sorted(int(k) for k in scaling[sample_key]["median_ms"].keys())
    max_speedup = 1.0
    for key, label, color, marker in series:
        if key not in scaling:
            continue
        meds = scaling[key]["median_ms"]
        t1 = float(meds["1"])
        speedups = [t1 / float(meds[str(t)]) for t in ts]
        max_speedup = max(max_speedup, max(speedups))
        ax0.plot(ts, speedups, color=color, marker=marker, label=label, lw=1.4, ms=4.2)

    ax0.set_ylim(0.5, max(13.5, max_speedup * 1.55))
    ax0.set_xticks(ts)
    ax0.tick_params(labelsize=7.8)
    ax0.set_xlabel("Worker threads ($n_{\\mathrm{threads}}$)", fontsize=8.6)
    ax0.set_ylabel("Speedup vs. 1 thread", fontsize=8.6)
    ax0.grid(True, axis="y", lw=0.4, color="#CCCCCC")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.2,
               handletextpad=0.3, columnspacing=0.5, labelspacing=0.22,
               bbox_to_anchor=(-0.02, 1.03))
    ax0.set_title("(a) Multi-core scaling", pad=7, fontsize=9.0)

    ax1 = fig.add_subplot(gs[0, 1])
    rows = ml_data["step_throughput"]
    labels_x = ["2D\n8$\\times$128$^2$", "2D\n8$\\times$256$^2$", "3D\n4$\\times$48$^3$", "3D\n2$\\times$64$^3$"]
    x = np.arange(len(rows))
    bar_specs = [
        ("pixel_only", "Pixel-only", "#999999"),
        ("cripser_topo_pool", "cripser Topo", OI_BLUE),
        ("cripser_land_pool", "cripser Land.", OI_GREEN),
        ("gudhi_topo_pool", "GUDHI Topo", OI_ORANGE),
    ]
    width = 0.19
    for bi, (mkey, mlabel, color) in enumerate(bar_specs):
        vals = [r["timings_ms"].get(mkey, np.nan) for r in rows]
        pos = x + (bi - 1.5) * width
        bars = ax1.bar(pos, vals, width=width, color=color, label=mlabel, edgecolor="white", lw=0.35)
        for rect, v in zip(bars, vals):
            if np.isfinite(v) and mkey in {"cripser_topo_pool", "gudhi_topo_pool"}:
                txt = f"{v:.0f}" if v < 1000 else f"{v/1000:.1f}s"
                ax1.text(rect.get_x() + rect.get_width() / 2.0, v * 1.15, txt,
                         ha="center", va="bottom", fontsize=7.1, color=color)

    ax1.set_yscale("log")
    ax1.set_ylim(2.0, 1.3e5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_x, fontsize=7.8)
    ax1.tick_params(axis="y", labelsize=7.8)
    ax1.set_ylabel("Step time (ms, log)", fontsize=8.6)
    ax1.grid(True, axis="y", lw=0.4, color="#CCCCCC")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.2,
               handletextpad=0.3, columnspacing=0.6, labelspacing=0.22,
               bbox_to_anchor=(-0.02, 1.03))
    ax1.set_title("(b) GPU U-Net step latency (batch)", pad=7, fontsize=9.0)

    out_path = out_dir / "fig2_performance.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary figures from benchmark JSON.")
    parser.add_argument("--core-json", type=Path, required=True)
    parser.add_argument("--ml-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    core_data = json.loads(args.core_json.read_text(encoding="utf-8"))
    ml_data = json.loads(args.ml_json.read_text(encoding="utf-8"))
    make_fig1(args.out_dir)
    make_fig2(core_data, ml_data, args.out_dir)


if __name__ == "__main__":
    main()
