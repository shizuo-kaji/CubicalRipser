# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Generate the two figures and the LaTeX tables from six benchmark files.

See README.md for commands and optional dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

import cripser

# Colorblind-safe Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#D55E00"
OI_GREEN = "#009E73"
OI_SKY = "#56B4E9"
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
    np.testing.assert_allclose([b_val, d_val], [2, 9])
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
    ax1.text(0.4, 5.8, r"$d-b=7$", fontsize=7, color=OI_GRAY)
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
        np.testing.assert_allclose(h1[:, 2] - h1[:, 1], [] if py == 1 else [.95 - pval])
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
    fig.savefig(out_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")


def make_fig2(steps, ct, out_dir):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.45, 2.02),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=.108, right=.985, bottom=.17, top=.74, wspace=.26)
    rows = steps["step_throughput"]
    positions = np.arange(len(rows))
    for key, label, color, marker, shift in [
        ("pixel_only", "Pixel only", OI_GRAY, "s", -.17),
        ("cripser_topo_pool_cached", "+ CR", OI_BLUE, "o", 0),
        ("gudhi_topo_pool_cached", "+ GUDHI", OI_ORANGE, "^", .17),
    ]:
        samples = np.array([row["samples_ms"][key] for row in rows])
        lo, mid, hi = np.percentile(samples, [25, 50, 75], axis=1)
        ax.errorbar(positions + shift, mid, [mid-lo, hi-mid], label=label, color=color,
                    fmt=marker, ms=4.5, capsize=2, lw=1)
    ax.set_xticks(positions, [_batch(r["shape"]) for r in rows])
    ax.set_xlim(-.48, len(rows)-.52)
    ax.set_title("(a) Training step with cached counts", fontsize=9.3, pad=18)
    ax.set_ylabel("Time (ms, log scale)", fontsize=8.4)
    for i, stage in enumerate(("initial", "midpoint", "validation_best")):
        cases = ct["checkpoints"][stage]["cases"]
        for key, label, color, marker, shift in [
            ("cripser", "CR", OI_BLUE, "o", -.13),
            ("gudhi", "GUDHI", OI_ORANGE, "^", .13),
        ]:
            y = [r["median_ms"][key] for r in cases]
            x = i + shift + np.linspace(-.078, .078, len(y))
            bx.scatter(x, y, s=14, marker=marker, color=color, lw=0,
                       label=label if i == 0 else None)
            bx.hlines(np.median(y), i+shift-.11, i+shift+.11, color="black", lw=.7)
    bx.set_title("(b) Fixed CT prediction", fontsize=9.3, pad=18)
    bx.set_xticks(range(3), ["Initial", "Epoch 15", "Val. best"])
    bx.set_xlim(-.43, 2.43)
    for axis, columns in [(ax, 3), (bx, 2)]:
        axis.legend(ncol=columns, loc="lower center", bbox_to_anchor=(.5, .99),
                    frameon=False, columnspacing=.65, handletextpad=.2, borderpad=.1)
        axis.set_yscale("log")
        subs = (1, 2, 5) if axis is bx else (1,)
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_axisbelow(True)
        axis.grid(axis="y", lw=.4, color="#CCCCCC")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.margins(y=.14)
    fig.savefig(out_dir / "fig2_performance.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _batch(shape):
    return r"$%d\times %d^{%d}$" % (shape[0], shape[2], len(shape)-2)


def _time(value):
    return str(round(value)) if value >= 100 else f"{value:.1f}"


def write_tables(core, large, steps, ct, seg, layer, out_dir):
    """Typeset the same numerical estimates used by the figures."""
    def rows(data):
        return "\n" + "\n".join(" & ".join(row) + r" \\" for row in data) + "\n"

    def cell(r):
        return _time(r["median_ms"]) + " (" + _time(r["iqr_ms"]) + ")"

    def pm(r, scale=1, digits=1):
        return "$" + rf'{scale*r["mean"]:.{digits}f}\pm{scale*r["std"]:.{digits}f}$'

    def diff(x):
        if not x:
            return "0"
        mantissa, exponent = f"{x:.1e}".split("e")
        return r"$%s\times10^{%d}$" % (mantissa, int(exponent))

    core_rows, full_rows = [], []
    labels = {"noise_1d": r"Noise $10^6$", "noise_2d": r"Noise $1024^2$",
              "bonsai128": r"Bonsai $128^3$", "noise_4d": r"Noise $20^4$"}
    for r in core["head_to_head"]:
        c, d = r["construction"], r["dataset"]
        m = r["methods"]
        label = labels[d] + " $" + c + "$"
        best = min((m["gudhi_cc"], m["gudhi_sk"]), key=lambda v: v["median_ms"])
        if (d, c) not in (("noise_1d", "T"), ("noise_2d", "V")):
            core_rows.append([label, f'{r["rows"]:,}', cell(m["0"]), cell(m["1"]),
                              cell(best), cell(m["flash"]) if "flash" in m else "--"])
        full_rows.append([label] + [cell(m[k]) if k in m else "--"
                                    for k in ("0", "1", "full", "gudhi_cc", "gudhi_sk")])
    vol = {r["construction"]: r for r in large["head_to_head"]}

    def memory(c, k):
        return f'{vol[c]["methods"][k]["peak_rss_mib"]:,.0f}'

    ct_rows = []
    for name, key in [("Initial", "initial"), ("Midpoint", "midpoint"), ("Selected", "validation_best")]:
        r = ct["checkpoints"][key]
        ct_rows.append([name, str(r["epoch"]), f'{r["mean_dice"]:.3f}', f'{r["mean_betti_l1"]:.2f}',
                        f'{100*r["mean_duplicate_fraction"]:.2f}',
                        *[_time(r["median_case_ms"][k]) for k in ("cripser", "cripser_one", "gudhi")],
                        diff(r["max_gradient_abs_diff"])])
    selected = ct["checkpoints"]["validation_best"]["median_case_ms"]
    max_loss = max(r["max_loss_abs_diff"] for r in ct["checkpoints"].values())
    max_grad = max(r["max_gradient_abs_diff"] for r in ct["checkpoints"].values())
    different = sum(case["gradient_max_abs_diff"] > 1e-6 for r in ct["checkpoints"].values()
                    for case in r["cases"])

    step_rows = []
    for r in steps["step_throughput"]:
        keys = ("pixel_only", "cripser_topo_pool", "gudhi_topo_pool",
                "cripser_topo_pool_cached", "cripser_topo_pool_one", "gudhi_topo_pool_cached")
        step_rows.append([_batch(r["shape"])] + [_time(r["timings_ms"][k]) + " (" +
                                                _time(r["iqr_ms"][k]) + ")" for k in keys])
    last = steps["step_throughput"][-1]["timings_ms"]
    seg_rows = []
    methods = {"bce_dice": "Pixel only", "cripser_topo": "+ Counts", "cripser_landscape": "+ Landscape",
               "cripser_wasserstein": "+ Wasserstein"}
    for d in (2, 3):
        result = seg[f"segmentation_{d}d"]
        for name, r in result["summary"].items():
            per_seed = result["per_seed"][name]
            if [case["seed"] for case in per_seed] != list(range(5)):
                raise ValueError("Expected the five seeds in order")
            seg_rows.append([f"{d}D {methods[name]}", pm(r["dice"], digits=3),
                             pm(r["exact_betti_match"], 100), pm(r["betti_l1_error"], digits=2)]
                            + [f'{100*case["exact_betti_match"]:.1f}' for case in per_seed])
    layer_rows = [[r"$%d^%d$" % (r["shape"][0], len(r["shape"])), f'{sum(r["finite_counts"]):,}',
                   *[_time(r["median_ms"][k]) for k in ("cripser", "torch_topological")],
                   diff(r["loss_abs_diff"]), diff(r["gradient_max_abs_diff"])] for r in layer["cases"]]

    macros = {
        "CoreRows": rows(core_rows), "FullRows": rows(full_rows), "StepRows": rows(step_rows),
        "CTrows": rows(ct_rows), "SegRows": rows(seg_rows), "LayerRows": rows(layer_rows),
        "LargeV": f'{vol["V"]["rows"]:,}', "LargeT": f'{vol["T"]["rows"]:,}',
        "MemCR": memory("V", "0"), "MemFlash": memory("V", "flash"), "MemGH": memory("V", "gudhi_cc"),
        "MemCRT": memory("T", "0"), "MemGHT": memory("T", "gudhi_cc"),
        "StepCR": _time(last["cripser_topo_pool_cached"]), "StepGH": _time(last["gudhi_topo_pool_cached"]),
        "OnlineCR": _time(last["cripser_topo_pool"]), "OnlineGH": _time(last["gudhi_topo_pool"]),
        "StepOne": _time(last["cripser_topo_pool_one"]),
        "StepPixel": _time(last["pixel_only"]),
        "CTone": _time(selected["cripser_one"]), "CTCR": _time(selected["cripser"]), "CTGH": _time(selected["gudhi"]),
        "CTloss": diff(max_loss), "CTgrad": diff(max_grad), "CTdifferent": str(different),
    }
    text = "".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in macros.items())
    (out_dir / "measurements.tex").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    inputs = ["core", "large", "ml", "spleen", "segmentation", "layer"]
    for name in inputs:
        parser.add_argument(f"--{name}-json", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = [json.loads(getattr(args, name + "_json").read_text(encoding="utf-8")) for name in inputs]
    if len({obj["system"]["source_digest"] for obj in data}) != 1:
        parser.error("Use results from a single native build")
    core, large, steps, ct, seg, layer = data
    if len(core["head_to_head"]) != 8 or len(large["head_to_head"]) != 2 or any(
            obj.get("quick") or obj.get("settings", {}).get("quick") for obj in data):
        parser.error("Use complete results without --quick")
    make_fig1(args.out_dir)
    make_fig2(steps, ct, args.out_dir)
    write_tables(core, large, steps, ct, seg, layer, args.out_dir)


if __name__ == "__main__":
    main()
