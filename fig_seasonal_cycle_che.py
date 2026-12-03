#!/usr/bin/env python3
r"""Seasonal cycle of weather-type family frequency in the CHE house style.

Four panels (LF, Directional, Anticyclonic, Cyclonic), months J to D:
  Adaptation A   median across cells (navy, circles), with the interquartile
                 range across cells as a gray band
  Adaptation B   mapped onto the same cells (orange, squares)
  Baseline       thick gray reference line

The numbers come from load() in fig_seasonal_cycle.py, so they are identical
to Figure 6 of the manuscript (default --mask richness, as in the
manuscript; --mask none uses all 240 cells). The plotted values are written
to figures\che_data\ and can be replotted without recomputing (--from-csv).

Style (CHE, data-center paper Figure 2): Times serif, full black frame, ticks
inward on all four sides, navy #1F4E79 / orange #C8692A, gray band #D5DADF,
light grid #ECECEC, one key under the panels, 180 mm wide. Exports PDF, SVG,
300 dpi preview PNG and 1200 dpi PNG, then opens the preview.

Usage (Anaconda Prompt, from the codes folder):
    python fig_seasonal_cycle_che.py
    python fig_seasonal_cycle_che.py --mask none
    python fig_seasonal_cycle_che.py --from-csv --no-show
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "fig_seasonal_cycle_che"
MM = 1 / 25.4

FAM = ["LF", "Directional", "Anticyclonic", "Cyclonic"]
MON = list("JFMAMJJASOND")
X = np.arange(1, 13)
COLS = ["adaptA_median", "adaptA_q25", "adaptA_q75", "adaptB_median",
        "baseline"]
YMAJ = {"LF": 10, "Directional": 5, "Anticyclonic": 10, "Cyclonic": 5}
YLAB = "Frequency (% of days at a cell)"

NAVY, ORANGE, INK = "#1F4E79", "#C8692A", "#000000"
GRID, BAND, BASE = "#ECECEC", "#D5DADF", "#9A9A9A"


# ------------------------------------------------------------------ data

def compute(results, mask):
    """{family: {column: 12 monthly values}} from fig_seasonal_cycle.load()."""
    sys.path.insert(0, str(HERE))
    import fig_seasonal_cycle as sc
    sc.RESULTS = Path(results)
    a_month, _, bb_month, b_month, _, _, label = sc.load(mask)
    out = {}
    for k, f in enumerate(FAM):
        out[f] = {
            "adaptA_median": np.nanmedian(a_month[:, :, k], axis=1),
            "adaptA_q25": np.nanpercentile(a_month[:, :, k], 25, axis=1),
            "adaptA_q75": np.nanpercentile(a_month[:, :, k], 75, axis=1),
            "adaptB_median": np.nanmedian(bb_month[:, :, k], axis=1),
            "baseline": b_month[:, k],
        }
    return out, label


def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "month"] + COLS)
        for f in FAM:
            for m in range(12):
                w.writerow([f, m + 1] + ["%.3f" % data[f][c][m] for c in COLS])
    print("wrote %s" % path)


def read_csv(path):
    data = dict((f, dict((c, np.full(12, np.nan)) for c in COLS)) for f in FAM)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            m = int(row["month"]) - 1
            for c in COLS:
                data[row["family"]][c][m] = float(row[c])
    return data


# ------------------------------------------------------------------ style

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif",
                       "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif",
        "mathtext.it": "Liberation Serif:italic",
        "mathtext.bf": "Liberation Serif:bold",
        "font.size": 8, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "axes.linewidth": 1.0,
        "axes.edgecolor": "black", "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.7, "ytick.minor.size": 1.7,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    return plt


def open_file(path):
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


def plot(data, figdir, name, show):
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 122 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.94,
                        wspace=0.22, hspace=0.36)
    for ax, f, s in zip(axes.ravel(), FAM, "abcd"):
        d = data[f]
        ax.fill_between(X, d["adaptA_q25"], d["adaptA_q75"], color=BAND,
                        alpha=0.7, lw=0, zorder=1)
        ax.plot(X, d["baseline"], color=BASE, lw=3.2, solid_capstyle="round",
                zorder=2)
        ax.plot(X, d["adaptB_median"], color=ORANGE, lw=1.7, zorder=4)
        ax.plot(X, d["adaptB_median"], ls="none", marker="s", ms=3.8,
                color=ORANGE, mec="white", mew=0.6, zorder=5)
        ax.plot(X, d["adaptA_median"], color=NAVY, lw=1.9, zorder=6)
        ax.plot(X, d["adaptA_median"], ls="none", marker="o", ms=4.2,
                color=NAVY, mec="white", mew=0.6, zorder=7)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks(X)
        ax.set_xticklabels(MON)
        ax.yaxis.set_major_locator(MultipleLocator(YMAJ[f]))
        ax.yaxis.set_minor_locator(MultipleLocator(YMAJ[f] / 2.0))
        if f == "LF":
            ax.set_ylim(bottom=0)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.text(0.0, 1.03, "(%s) %s" % (s, f), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=10, fontweight="bold")
        if s in "ac":
            ax.set_ylabel(YLAB)
    handles = [
        Line2D([], [], color=NAVY, marker="o", mec="white", lw=1.9,
               label="Adaptation A, median"),
        Patch(facecolor=BAND, alpha=0.7,
              label="Adaptation A, interquartile range"),
        Line2D([], [], color=ORANGE, marker="s", mec="white", lw=1.7,
               label="Adaptation B, same cells"),
        Line2D([], [], color=BASE, lw=3.2, label="Baseline")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.03),
               ncol=4, fontsize=8, handlelength=2.4, handleheight=0.9,
               handletextpad=0.5, columnspacing=1.6)
    figdir.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(figdir / ("%s.pdf" % name), **kw)
    fig.savefig(figdir / ("%s.svg" % name), **kw)
    fig.savefig(figdir / ("%s_preview.png" % name), dpi=300, **kw)
    fig.savefig(figdir / ("%s.png" % name), dpi=1200, **kw)
    plt.close(fig)
    print("wrote %s.pdf / .svg / .png / _preview.png in %s" % (name, figdir))
    if show:
        open_file(figdir / ("%s_preview.png" % name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="richness",
                    choices=["none", "richness", "lat"],
                    help="applicability flag (as fig_seasonal_cycle.py); "
                         "the manuscript uses richness")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--from-csv", action="store_true",
                    help="replot from figures\\che_data without recomputing")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    figdir = Path(args.figdir)
    tag = "" if args.mask == "none" else "_%s" % args.mask
    path = figdir / "che_data" / ("seasonal_cycle%s.csv" % tag)
    if args.from_csv:
        data = read_csv(path)
    else:
        data, label = compute(args.results, args.mask)
        write_csv(path, data)
        print("cells: %s" % label)
    print("July: A %.1f, B %.1f, Baseline %.1f (LF)"
          % (data["LF"]["adaptA_median"][6], data["LF"]["adaptB_median"][6],
             data["LF"]["baseline"][6]))
    plot(data, figdir, NAME + tag, not args.no_show)


if __name__ == "__main__":
    main()
