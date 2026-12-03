#!/usr/bin/env python3
r"""map_rcc_regions_che.py

The six NOAA Regional Climate Center (RCC) regions over CONUS in the CHE
house style, with the state membership of DeGaetano et al. (2010, BAMS 91,
1633-1644, Fig. 1), the same membership as rcc_centroids.json (the
Adaptation B zones). Alaska, Hawaii (Western) and Puerto Rico (Southeast)
are outside the study domain and not drawn.

Each state is filled with a light tint of its region's colour (the colours
of panel c of map_stencils_che.py), state lines are thin gray, region
boundaries black (rcc_regions.geojson), and a plus sign marks each
region's area-weighted centroid, the centre of its Adaptation B cross
(rcc_centroids.json; leave out with --no-centroids). Albers equal-area
(EPSG:5070), full black frame, Times serif. Exports PDF, SVG, 300 dpi
preview and 1200 dpi PNG and opens the preview.

Needs che_maps.py, us_states.json, rcc_regions.geojson, rcc_centroids.json
and na_countries.geojson in the codes folder. pyproj is optional.

Usage (Anaconda Prompt, from the codes folder):
    python map_rcc_regions_che.py
    python map_rcc_regions_che.py --width 85        (single column)
    python map_rcc_regions_che.py --no-centroids --no-show
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "map_rcc_regions_che"

# region: (colour, states), membership as in DeGaetano et al. (2010) Fig. 1
REGIONS = [
    ("Western", "#B8892B",
     ["Washington", "Oregon", "California", "Nevada", "Idaho", "Montana",
      "Utah", "Arizona", "New Mexico"]),
    ("High Plains", "#5B8DB8",
     ["North Dakota", "South Dakota", "Nebraska", "Kansas", "Wyoming",
      "Colorado"]),
    ("Midwest", "#6E625B",
     ["Minnesota", "Iowa", "Missouri", "Wisconsin", "Illinois", "Michigan",
      "Indiana", "Ohio", "Kentucky"]),
    ("Southern", "#A23B2A",
     ["Texas", "Oklahoma", "Arkansas", "Louisiana", "Mississippi",
      "Tennessee"]),
    ("Southeast", "#7B4F8A",
     ["Virginia", "North Carolina", "South Carolina", "Georgia", "Alabama",
      "Florida"]),
    ("Northeast", "#4F7F5A",
     ["Maine", "New Hampshire", "Vermont", "Massachusetts", "Rhode Island",
      "Connecticut", "New York", "New Jersey", "Pennsylvania", "Delaware",
      "Maryland", "West Virginia"]),
]
# label offsets from the centroid in degrees (dlat, dlon)
LABEL_OFFSET = {"Western": (-1.5, 0.0), "High Plains": (-1.5, 0.0),
                "Midwest": (-1.5, 0.0), "Southern": (-1.5, 0.0),
                "Southeast": (-1.5, 0.0), "Northeast": (-1.5, 0.0)}

XLIM = (-2420000.0, 2330000.0)         # EPSG:5070 frame of the CONUS maps
YLIM = (240000.0, 3230000.0)


def tint(hex_colour, f):
    """Mix a colour with white: f = 0 white, f = 1 the colour itself."""
    h = hex_colour.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return tuple(1.0 - f * (1.0 - rgb))


def main():
    ap = argparse.ArgumentParser(description="Six NOAA RCC regions (CHE)")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--width", type=float, default=180.0,
                    help="figure width in mm (85 for a single column)")
    ap.add_argument("--no-centroids", action="store_true",
                    help="do not mark the area-weighted region centroids")
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    codes = Path(args.codes)
    states = codes / "us_states.json"
    small = args.width < 120
    plt = cm.style(7.0 if small else 8.0)
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D

    # check that every CONUS state is assigned once
    names = set(f["properties"]["name"]
                for f in json.load(open(states))["features"])
    assigned = [s for _, _, ss in REGIONS for s in ss]
    missing = sorted(names - set(assigned) - {"Alaska", "Hawaii"})
    if missing or len(assigned) != len(set(assigned)):
        raise SystemExit("state assignment incomplete: %s" % missing)

    W = args.width
    aspect = (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    key_mm = 0.0 if args.no_centroids else (6.0 if small else 7.0)
    H = W * aspect + key_mm
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))
    ax = fig.add_axes([0.0, key_mm / H, 1.0, W * aspect / H])

    cm.fill_polygons(ax, codes / "na_countries.geojson", color="#F2F2F2",
                     zorder=0, skip=("United States of America",))
    cm.draw_lines(ax, codes / "na_countries.geojson", color="#9A9A9A",
                  lw=0.3, zorder=1, skip=("United States of America",))
    for _, col, ss in REGIONS:
        cm.fill_polygons(ax, states, color=tint(col, 0.38), zorder=2,
                         only=tuple(ss))
    cm.draw_lines(ax, states, color="#8C8C8C", lw=0.35, zorder=3,
                  skip=("Alaska", "Hawaii"))
    cm.draw_lines(ax, codes / "rcc_regions.geojson", color=cm.INK,
                  lw=0.9 if small else 1.1, zorder=4)

    cents = json.load(open(codes / "rcc_centroids.json"))
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    for name, col, _ in REGIONS:
        la, lo = cents[name]["lat"], cents[name]["lon"]
        if not args.no_centroids:
            x, y = cm.albers().transform(lo, la)
            ax.plot(x, y, marker="+", color=cm.INK, ms=6 if small else 8,
                    mew=1.4, zorder=6)
        dy, dx = LABEL_OFFSET[name]
        if args.no_centroids:
            dy = 0.0
        tx, ty = cm.albers().transform(lo + dx, la + dy)
        ax.text(tx, ty, name, ha="center",
                va="top" if not args.no_centroids else "center",
                fontsize=7.5 if small else 10, fontweight="bold",
                color=col, zorder=7, path_effects=halo)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    if not args.no_centroids:
        fig.legend(handles=[Line2D([], [], ls="none", marker="+",
                                   color=cm.INK, ms=7, mew=1.4,
                                   label="Area-weighted region centroid "
                                         "(Adaptation B cross centre)")],
                   loc="center", bbox_to_anchor=(0.5, 0.5 * key_mm / H),
                   fontsize=7 if small else 8, handletextpad=0.4,
                   borderaxespad=0)
    cm.save(fig, args.figdir, NAME + ("_%dmm" % W if W != 180 else ""),
            not args.no_show, args.png_dpi)


if __name__ == "__main__":
    main()
