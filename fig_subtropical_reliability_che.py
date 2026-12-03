#!/usr/bin/env python3
r"""fig_subtropical_reliability_che.py

Reliability of the geostrophic classification in the subtropical band
versus mid-latitudes (Adaptation A cells containing CONUS land, 1979-2025),
drawn from Table 6 in the CHE house style.

  (a) low-flow (LF) fraction (%) by season
  (b) effective number of types (Shannon) by season

Dots are medians across cells, bars the interquartile range; band = 35
cells centred at 25.0-32.5N (teal squares), mid-latitude = 127 cells at
35.0-47.5N (black circles). Richness is 27 in almost every cell, so it is
not plotted; the five band cells that collapse below 16 types in JJA are
noted on panel (b). Navy, orange and gray are left unused because they
mark Baseline, Adaptation A and Adaptation B in the other figures.

Values are typed in from results\subtropical_reliability\summary.txt
(Table 6).

Needs che_maps.py in the same folder.

Usage (Anaconda Prompt, from the codes folder):
    python fig_subtropical_reliability_che.py
    python fig_subtropical_reliability_che.py --no-show
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "fig_subtropical_reliability_che"

SEASONS = ["DJF", "MAM", "JJA", "SON"]
# median, q25, q75 per season (Table 6)
LF = {"band": [(7.3, 5.3, 9.2), (10.7, 8.5, 13.4), (33.5, 28.7, 39.4),
               (15.1, 12.4, 19.7)],
      "mid": [(2.0, 1.5, 2.9), (3.7, 2.7, 5.2), (10.2, 6.0, 16.6),
              (4.4, 2.8, 6.9)]}
NEFF = {"band": [(15.4, 14.8, 15.8), (13.3, 11.3, 14.9), (7.4, 6.3, 8.9),
                 (12.5, 11.1, 12.9)],
        "mid": [(16.7, 15.7, 17.6), (17.4, 15.7, 17.9), (14.4, 11.0, 15.9),
                (16.0, 15.4, 17.0)]}
COLLAPSED = {"JJA": 5}                       # band cells with richness < 16
N_BAND, N_MID = 35, 127

STYLE = {"band": dict(color="#2A9D8F", marker="s", ms=4.6,
                      label="Subtropical band, 25.0%s32.5°N (%d cells)"),
         "mid": dict(color=cm.INK, marker="o", ms=4.6,
                     label="Mid-latitudes, 35.0%s47.5°N (%d cells)")}


def panel(ax, data, ylabel):
    x = np.arange(len(SEASONS))
    for key, off in (("mid", -0.13), ("band", 0.13)):
        st = STYLE[key]
        med = np.array([v[0] for v in data[key]])
        lo = med - np.array([v[1] for v in data[key]])
        hi = np.array([v[2] for v in data[key]]) - med
        n = N_BAND if key == "band" else N_MID
        ax.errorbar(x + off, med, yerr=[lo, hi], fmt=st["marker"],
                    ms=st["ms"], color=st["color"], mfc=st["color"],
                    mec=st["color"], elinewidth=1.0, capsize=2.2,
                    capthick=0.9, zorder=3,
                    label=st["label"] % (cm.MINUS, n))
    for k in range(1, len(SEASONS)):
        ax.axvline(k - 0.5, color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_xlim(-0.55, len(SEASONS) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(SEASONS, fontsize=7.5)
    ax.tick_params(axis="x", length=0, top=False, pad=3)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylabel(ylabel, fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    plt = cm.style(7.5)
    from matplotlib.ticker import MultipleLocator
    W, H, MM = 180.0, 64.0, cm.MM
    fig = plt.figure(figsize=(W * MM, H * MM))
    left, gap, top, ph = 13.0, 17.0, 6.0, 46.0
    pw = (W - left - 2.0 - gap) / 2.0
    axes = [fig.add_axes([(left + j * (pw + gap)) / W, (H - top - ph) / H,
                          pw / W, ph / H]) for j in range(2)]

    panel(axes[0], LF, "Low-flow (LF) days (%)")
    axes[0].set_ylim(0, 42)
    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    axes[0].yaxis.set_minor_locator(MultipleLocator(5))
    cm.letter(axes[0], "a", "Unclassifiable low-flow days", size=9.0,
              title_size=8.0)

    panel(axes[1], NEFF, "Effective number of types")
    axes[1].set_ylim(0, 20)
    axes[1].yaxis.set_major_locator(MultipleLocator(5))
    axes[1].yaxis.set_minor_locator(MultipleLocator(1))
    cm.letter(axes[1], "b", "Weather-type diversity", size=9.0,
              title_size=8.0)
    j = SEASONS.index("JJA")
    axes[1].annotate("%d of %d band cells\nbelow 16 types" %
                     (COLLAPSED["JJA"], N_BAND),
                     xy=(j + 0.13, NEFF["band"][j][1]),
                     xytext=(j + 0.13, 2.2), ha="center", va="center",
                     fontsize=6.8, color=STYLE["band"]["color"],
                     arrowprops=dict(arrowstyle="-", lw=0.6,
                                     color=STYLE["band"]["color"]))

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center", ncol=2, fontsize=7.5, handlelength=1.4,
               columnspacing=2.4, borderaxespad=0,
               bbox_to_anchor=(0.52, 3.2 / H))
    cm.save(fig, args.figdir, NAME, show=not args.no_show,
            png_dpi=args.png_dpi)


if __name__ == "__main__":
    main()
