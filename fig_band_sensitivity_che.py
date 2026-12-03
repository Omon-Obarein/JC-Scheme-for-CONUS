#!/usr/bin/env python3
r"""fig_band_sensitivity_che.py

Is Adaptation A's advantage over Adaptation B an artefact of the
subtropical band? Table 7 (without precipitation) as a two-panel figure
in the CHE house style.

  (a) A - B inside the subtropical band (parent cells with at least 16
      types; teal squares) and in mid-latitude cells (black circles)
  (b) A - B over full CONUS (filled diamonds) and excluding the band (open
      diamonds), with 95% intervals; the ranking of the three
      configurations is given at the right of each row

Rows: wet-day occurrence (ANN, JJA), Tmax (ANN, SON), Tmin (ANN, JJA,
SON). A - B is in percentage points of skill; positive means Adaptation A
explains more. Values are typed in from results\subtropical_reliability*\
summary.txt (Table 7).

Needs che_maps.py in the same folder.

Usage (Anaconda Prompt, from the codes folder):
    python fig_band_sensitivity_che.py
    python fig_band_sensitivity_che.py --no-show
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "fig_band_sensitivity_che"

BAND_C, MID_C = "#2A9D8F", cm.INK          # as in the reliability figure

# (target, season, band, mid, full, full_lo, full_hi, excl, excl_lo,
#  excl_hi, ranking)  -- Table 7
ROWS = [
    ("Wet days", "ANN", 1.2, 2.9, 2.58, 2.36, 2.75, 2.94, 2.66, 3.12,
     "A > B > Base"),
    ("Wet days", "JJA", 1.0, 1.7, 1.57, 0.42, 2.28, 1.72, 0.43, 2.51,
     "A > B > Base"),
    ("Tmax", "ANN", 0.9, 0.9, 0.92, 0.62, 1.25, 0.92, 0.54, 1.28,
     "A > B > Base"),
    ("Tmax", "SON", 1.1, -0.8, -0.39, -1.17, 0.31, -0.77, -1.64, 0.04,
     "B > A > Base"),
    ("Tmin", "ANN", 0.9, 0.7, 0.73, 0.43, 1.06, 0.69, 0.35, 1.05,
     "A > B > Base"),
    ("Tmin", "JJA", -0.7, 3.0, 2.28, 1.53, 2.99, 2.97, 2.18, 3.74,
     "A > B > Base"),
    ("Tmin", "SON", 0.8, -1.3, -0.91, -1.71, -0.20, -1.34, -2.23, -0.68,
     "B > A > Base"),
]


def row_positions():
    """y positions top to bottom, with a gap between targets."""
    y, pos, prev = 0.0, [], None
    for r in ROWS:
        if prev is not None and r[0] != prev:
            y -= 0.6
        pos.append(y)
        y -= 1.0
        prev = r[0]
    return np.array(pos)


def frame(ax, y):
    ax.axvline(0, color=cm.INK, lw=0.7, zorder=1)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_yticks(y)
    ax.tick_params(axis="y", length=0, right=False)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.grid(axis="x", color="#ECECEC", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("A %s B (percentage points)" % cm.MINUS, fontsize=8)
    import matplotlib.pyplot as plt
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: cm.minus("%+g" % v) if v else "0"))
    for k in range(1, len(y)):
        if ROWS[k][0] != ROWS[k - 1][0]:
            ax.axhline((y[k] + y[k - 1]) / 2.0, color="#D9D9D9", lw=0.6,
                       zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    plt = cm.style(7.5)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    y = row_positions()
    W, H, MM = 180.0, 78.0, cm.MM
    left, gap, top, ph, rlab = 23.0, 4.0, 6.0, 56.0, 19.0
    pw = (W - left - gap - rlab - 1.0) / 2.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax1 = fig.add_axes([left / W, (H - top - ph) / H, pw / W, ph / H])
    ax2 = fig.add_axes([(left + pw + gap) / W, (H - top - ph) / H, pw / W,
                        ph / H], sharey=ax1)

    # (a) band versus mid-latitude
    frame(ax1, y)
    for yy, r in zip(y, ROWS):
        ax1.plot([r[2], r[3]], [yy, yy], color="#BDBDBD", lw=1.0, zorder=2)
        ax1.plot(r[2], yy, "s", ms=5.6, color=BAND_C, zorder=3)
        ax1.plot(r[3], yy, "o", ms=4.4, color=MID_C, zorder=4)
    ax1.set_yticklabels(["%s, %s" % (r[0], r[1]) for r in ROWS],
                        fontsize=7.5)
    ax1.set_xlim(-2.0, 3.6)
    ax1.xaxis.set_major_locator(MultipleLocator(1))
    cm.letter(ax1, "a", "Inside versus outside the band", size=9.0,
              title_size=8.0)

    # (b) full CONUS versus excluding the band, with 95% intervals
    frame(ax2, y)
    off = 0.17
    for yy, r in zip(y, ROWS):
        for val, lo, hi, dy, filled in ((r[4], r[5], r[6], off, True),
                                        (r[7], r[8], r[9], -off, False)):
            ax2.errorbar(val, yy + dy, xerr=[[val - lo], [hi - val]],
                         fmt="D", ms=4.0, color=cm.INK,
                         mfc=cm.INK if filled else "white", mec=cm.INK,
                         mew=0.9, elinewidth=0.9, capsize=1.8,
                         capthick=0.8, zorder=3)
        ax2.text(1.02, yy, r[10], transform=ax2.get_yaxis_transform(),
                 ha="left", va="center", fontsize=7.0,
                 color=cm.INK, style="normal" if r[10].startswith("A")
                 else "italic", fontweight="normal" if r[10].startswith("A")
                 else "bold")
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(-2.6, 4.0)
    ax2.xaxis.set_major_locator(MultipleLocator(1))
    cm.letter(ax2, "b", "Full CONUS versus excluding the band", size=9.0,
              title_size=8.0)
    ax2.text(1.02, 1.03, "Ranking", transform=ax2.transAxes, ha="left",
             va="bottom", fontsize=7.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.text(0.0, -0.11, "%s B better" % "\u2190",
                transform=ax.transAxes, ha="left", va="center",
                fontsize=7.0, color=cm.MIDGRAY)
        ax.text(1.0, -0.11, "A better %s" % "\u2192",
                transform=ax.transAxes, ha="right", va="center",
                fontsize=7.0, color=cm.MIDGRAY)

    h = [Line2D([], [], ls="none", marker="s", ms=4.8, color=BAND_C,
                label="Subtropical band"),
         Line2D([], [], ls="none", marker="o", ms=4.8, color=MID_C,
                label="Mid-latitudes"),
         Line2D([], [], ls="none", marker="D", ms=4.0, color=cm.INK,
                label="Full CONUS (95% interval)"),
         Line2D([], [], ls="none", marker="D", ms=4.0, mfc="white",
                mec=cm.INK, mew=0.9, label="Excluding band (95% interval)")]
    fig.legend(handles=h, loc="center", ncol=4, fontsize=7.3,
               handlelength=1.0, columnspacing=1.8, borderaxespad=0,
               bbox_to_anchor=(0.5, 3.2 / H))
    cm.save(fig, args.figdir, NAME, show=not args.no_show,
            png_dpi=args.png_dpi)


if __name__ == "__main__":
    main()
