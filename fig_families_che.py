#!/usr/bin/env python3
r"""Weather-type catalogue figure (manuscript Figure 5) in the CHE house style.

(a) Family frequencies of the three configurations on the common 240-cell
    basis (Adaptation A per cell; the Baseline's daily type given to every
    cell; each cell taking its NOAA RCC region's type under Adaptation B).
(b) Adaptation B family frequencies by NOAA RCC region (100 % stacked).
(c, d) Agreement of Adaptation A with the Baseline against distance from the
    Baseline cross, at family level and across all 27 types. Drawn by
    draw_decay() of fig_catalogue_descriptive_v2.py, unchanged except for
    the shared typography and frame.

All numbers come from build_common_basis() in fig_catalogue_descriptive_v2.py,
so they are identical to the manuscript. The plotted values are written to
figures\che_data\ and can be replotted without recomputing (--from-csv).

Style (CHE, data-center paper Figure 2): Times serif, full black frame, ticks
inward on all four sides, configuration colours as in the seasonal-cycle
figure (Baseline gray #9A9A9A, Adaptation A navy #1F4E79, Adaptation B
orange #C8692A),
pastel family fills with black edges and black numbers, light grid #ECECEC,
keys under the panels, 180 mm wide. Exports PDF, SVG, 300 dpi preview PNG and
1200 dpi PNG, then opens the preview.

Usage (Anaconda Prompt, from the codes folder):
    python fig_families_che.py
    python fig_families_che.py --mask richness
    python fig_families_che.py --from-csv --no-show
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "fig_catalogue_families_che"
MM = 1 / 25.4

FAM = ["LF", "Directional", "Anticyclonic", "Cyclonic"]
CFG = ["Baseline", "Adaptation A", "Adaptation B"]
AGREE = ["dist", "fam", "t27", "fam_chance", "t27_chance"]

NAVY, ORANGE, TAUPE, INK = "#1F4E79", "#C8692A", "#6E625B", "#000000"
GRID = "#ECECEC"
BASE_GRAY = "#9A9A9A"     # Baseline gray of the seasonal-cycle figure
CFG_COLOR = {"Baseline": BASE_GRAY, "Adaptation A": NAVY,
             "Adaptation B": ORANGE}
FAM_FILL = {"LF": "#E4E7EA", "Directional": "#9DB3C9",
            "Anticyclonic": "#E9B899", "Cyclonic": "#B7AFA9"}


# ------------------------------------------------------------------ data

def compute(results, mask):
    import fig_catalogue_descriptive_v2 as cat
    cat.RESULTS = Path(results)
    (fb, fA, fB), per_region, zones, agree = cat.build_common_basis(mask)
    freq = dict(zip(CFG, (fb, fA, fB)))
    regions = sorted(zones)
    reg = dict((z, per_region[z]) for z in regions)
    agree = dict((k, np.asarray(agree[k], float)) for k in AGREE)
    return freq, regions, reg, agree


def write_csv(datadir, tag, freq, regions, reg, agree):
    datadir.mkdir(parents=True, exist_ok=True)
    with open(datadir / ("family_frequency%s.csv" % tag), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family"] + CFG)
        for k, f in enumerate(FAM):
            w.writerow([f] + ["%.2f" % freq[c][k] for c in CFG])
    with open(datadir / ("region_family_frequency%s.csv" % tag), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region"] + FAM)
        for z in regions:
            w.writerow([z] + ["%.2f" % v for v in reg[z]])
    with open(datadir / ("agreement_vs_distance%s.csv" % tag), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dist_km", "family_pct", "type27_pct",
                    "family_chance_pct", "type27_chance_pct"])
        for row in zip(*[agree[k] for k in AGREE]):
            w.writerow(["%.3f" % v for v in row])
    print("wrote the plotted values to %s" % datadir)


def read_csv(datadir, tag):
    freq = dict((c, np.zeros(4)) for c in CFG)
    with open(datadir / ("family_frequency%s.csv" % tag)) as fh:
        for row in csv.DictReader(fh):
            k = FAM.index(row["family"])
            for c in CFG:
                freq[c][k] = float(row[c])
    regions, reg = [], {}
    with open(datadir / ("region_family_frequency%s.csv" % tag)) as fh:
        for row in csv.DictReader(fh):
            regions.append(row["region"])
            reg[row["region"]] = np.array([float(row[f]) for f in FAM])
    cols = ["dist_km", "family_pct", "type27_pct", "family_chance_pct",
            "type27_chance_pct"]
    vals = dict((c, []) for c in cols)
    with open(datadir / ("agreement_vs_distance%s.csv" % tag)) as fh:
        for row in csv.DictReader(fh):
            for c in cols:
                vals[c].append(float(row[c]))
    agree = dict((k, np.array(vals[c])) for k, c in zip(AGREE, cols))
    return freq, regions, reg, agree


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


def letter(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, ha="left",
            va="bottom", fontsize=10, fontweight="bold")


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


# ------------------------------------------------------------------ panels

def panel_a(ax, freq):
    from matplotlib.ticker import MultipleLocator
    ys = np.arange(len(FAM))
    h = 0.26
    for k, c in enumerate(CFG):
        v = freq[c]
        off = (k - 1) * (h + 0.02)
        ax.barh(ys + off, v, h, color=CFG_COLOR[c], edgecolor=CFG_COLOR[c],
                lw=0.6, zorder=3)
        for y, x in zip(ys + off, v):
            ax.text(x + 0.6, y, "%.1f" % x, ha="left", va="center",
                    fontsize=6.3, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(FAM)
    ax.set_ylim(len(FAM) - 0.5, -0.5)
    ax.tick_params(axis="y", which="both", length=0, pad=4)
    ax.set_xlim(0, 46)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.set_xlabel("Frequency (% of cell-days)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_b(ax, regions, reg):
    from matplotlib.ticker import MultipleLocator
    ys = np.arange(len(regions))
    left = np.zeros(len(regions))
    for k, f in enumerate(FAM):
        v = np.array([reg[z][k] for z in regions])
        ax.barh(ys, v, 0.66, left=left, color=FAM_FILL[f], edgecolor="black",
                lw=0.6, zorder=3)
        for y, l, x in zip(ys, left, v):
            if x >= 3.5:
                ax.text(l + x / 2, y, "%.0f" % x, ha="center", va="center",
                        fontsize=6.3, fontweight="bold", color=INK, zorder=5)
        left += v
    ax.set_yticks(ys)
    ax.set_yticklabels(regions)
    ax.set_ylim(len(regions) - 0.5, -0.5)
    ax.tick_params(axis="y", which="both", length=0, pad=4)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Frequency (%)")


def panel_agreement(ax, cat, agree, key, title):
    """draw_decay() of the manuscript figure, then the shared typography
    and the full frame of the other panels."""
    cat.draw_decay(ax, agree["dist"], agree[key], "",
                   chance=agree[key + "_chance"])
    ax.set_title("")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.set_xlabel("Distance from Baseline cross (1000 km)")
    ax.set_ylabel("Days matching Baseline (%)")
    letter(ax, title)


def keys_under(fig, items, gap_pt=3.0):
    """One key centred under each axes, all on the same line just below the
    lowest tick and axis labels of the row. items: [(ax, handles, ncol)]."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y = min(inv.transform_bbox(ax.get_tightbbox(r)).y0 for ax, _, _ in items)
    y -= gap_pt / 72.0 / fig.get_figheight()
    for ax, handles, ncol in items:
        pos = ax.get_position()
        fig.legend(handles=handles, loc="upper center",
                   bbox_to_anchor=((pos.x0 + pos.x1) / 2, y), ncol=ncol,
                   fontsize=7.5, handlelength=1.6, handleheight=0.9,
                   handletextpad=0.4, columnspacing=1.0, borderaxespad=0,
                   borderpad=0)


def plot(freq, regions, reg, agree, figdir, name, show):
    import fig_catalogue_descriptive_v2 as cat     # before style(): it sets
    plt = style()                                   # its own fonts on import
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(180 * MM, 150 * MM))
    top = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], left=0.105,
                           right=0.985, top=0.955, bottom=0.625, wspace=0.30)
    bot = fig.add_gridspec(1, 2, left=0.105, right=0.985, top=0.475,
                           bottom=0.075, wspace=0.24)
    a = fig.add_subplot(top[0])
    b = fig.add_subplot(top[1])
    c = fig.add_subplot(bot[0])
    d = fig.add_subplot(bot[1])
    panel_a(a, freq)
    panel_b(b, regions, reg)
    panel_agreement(c, cat, agree, "fam", "(c) Family-level agreement")
    panel_agreement(d, cat, agree, "t27", "(d) 27-type agreement")
    letter(a, "(a)")
    letter(b, "(b)")
    keys_under(fig, [
        (a, [Patch(facecolor=CFG_COLOR[x], edgecolor=CFG_COLOR[x], label=x)
             for x in CFG], 3),
        (b, [Patch(facecolor=FAM_FILL[f], edgecolor="black", lw=0.6,
                   label=f) for f in FAM], 4)])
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
    ap.add_argument("--mask", default="none",
                    choices=["none", "richness", "lat"],
                    help="applicability flag (as fig_catalogue_descriptive_v2.py)")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--from-csv", action="store_true",
                    help="replot from figures\\che_data without recomputing")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    figdir = Path(args.figdir)
    datadir = figdir / "che_data"
    tag = "" if args.mask == "none" else "_%s" % args.mask
    if args.from_csv:
        freq, regions, reg, agree = read_csv(datadir, tag)
    else:
        freq, regions, reg, agree = compute(args.results, args.mask)
        write_csv(datadir, tag, freq, regions, reg, agree)
    print("%-14s %9s %9s %9s" % ("family", "Baseline", "A", "B"))
    for k, f in enumerate(FAM):
        print("%-14s %9.1f %9.1f %9.1f" % (f, freq["Baseline"][k],
                                           freq["Adaptation A"][k],
                                           freq["Adaptation B"][k]))
    print("agreement: %d cells, median family %.1f%%, 27-type %.1f%%"
          % (agree["dist"].size, np.median(agree["fam"]),
             np.median(agree["t27"])))
    plot(freq, regions, reg, agree, figdir, NAME + tag, not args.no_show)


if __name__ == "__main__":
    main()
