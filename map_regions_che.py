#!/usr/bin/env python3
r"""map_regions_che.py

The Adaptation B regionalizations of CONUS in the CHE house style:
  (a) the six NOAA Regional Climate Center regions, state membership as in
      DeGaetano et al. (2010, BAMS 91, 1633-1644, Fig. 1), the Adaptation B
      zones of the headline run (rcc_centroids.json, rcc_regions.geojson);
  (b) the nine NCEI U.S. climate regions (Karl and Koss, 1984), the ncei9
      zonation of the sensitivity analysis (state lists as in
      sens_zones.py; outlines in ncei_regions.geojson);
  (c) four zones, the RCC regions with High Plains, Midwest and Northeast
      merged into a northern tier, the merge4 zonation of the sensitivity
      analysis (outlines in merge4_regions.geojson).
Each state is tinted in its region's colour, and regions that broadly
match across the panels share a colour (Western and West, High Plains
and Northern Rockies and Plains, Midwest and Upper Midwest, Southern and
South, Southeast, Northeast). Thin gray state lines, black region boundaries, and a plus at
each region's area-weighted centroid, where its Adaptation B cross is
centred (panels b and c: the centroids written by sens_zones.py to
results\sensitivity\zonemaps\ncei9.nc and merge4.nc). Albers equal-area
(EPSG:5070), bold panel letters, 2 x 2 layout with the key in the fourth
cell, 180 mm wide; PDF, SVG, 300 dpi
preview and 1200 dpi PNG; the preview opens on screen.

Needs che_maps.py, us_states.json, rcc_regions.geojson, ncei_regions.geojson,
merge4_regions.geojson, rcc_centroids.json and na_countries.geojson in the
codes folder; pyproj is optional.

Usage (Anaconda Prompt, from the codes folder):
    python map_regions_che.py
    python map_regions_che.py --no-centroids --no-show
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "map_regions_rcc_ncei_che"

OCHRE, STEEL, TAUPE = "#B8892B", "#5B8DB8", "#6E625B"
BRICK, PLUM, SAGE = "#A23B2A", "#7B4F8A", "#4F7F5A"
TEAL, MAUVE, OLIVE = "#3F8F8A", "#B07AA1", "#8A8A3C"
SLATE = "#5F6F7E"

# (region, colour, postal codes, label)
RCC6 = [
    ("Western", OCHRE, "WA OR CA NV ID MT UT AZ NM", "Western"),
    ("High Plains", STEEL, "ND SD NE KS WY CO", "High Plains"),
    ("Midwest", TAUPE, "MN IA MO WI IL MI IN OH KY", "Midwest"),
    ("Southern", BRICK, "TX OK AR LA MS TN", "Southern"),
    ("Southeast", PLUM, "VA NC SC GA AL FL", "Southeast"),
    ("Northeast", SAGE, "ME NH VT MA RI CT NY NJ PA DE MD WV", "Northeast"),
]
NCEI9 = [
    ("Northwest", TEAL, "WA OR ID", "Northwest"),
    ("West", OCHRE, "CA NV", "West"),
    ("Southwest", MAUVE, "AZ CO NM UT", "Southwest"),
    ("Northern Rockies and Plains", STEEL, "MT NE ND SD WY",
     "Northern Rockies\nand Plains"),
    ("Upper Midwest", TAUPE, "IA MI MN WI", "Upper\nMidwest"),
    ("Ohio Valley", OLIVE, "IL IN KY MO OH TN WV", "Ohio\nValley"),
    ("South", BRICK, "AR KS LA MS OK TX", "South"),
    ("Southeast", PLUM, "AL FL GA NC SC VA", "Southeast"),
    ("Northeast", SAGE, "CT DE ME MD MA NH NJ NY PA RI VT", "Northeast"),
]
MERGE4 = [
    ("Western", OCHRE, "WA OR CA NV ID MT UT AZ NM", "Western"),
    ("Northern tier", SLATE,
     "ND SD NE KS WY CO MN IA MO WI IL MI IN OH KY "
     "ME NH VT MA RI CT NY NJ PA DE MD WV", "Northern tier"),
    ("Southern", BRICK, "TX OK AR LA MS TN", "Southern"),
    ("Southeast", PLUM, "VA NC SC GA AL FL", "Southeast"),
]
XLIM = (-2420000.0, 2330000.0)         # EPSG:5070 frame of the CONUS maps
YLIM = (240000.0, 3230000.0)


def tint(hex_colour, f):
    """Mix a colour with white: f = 0 white, f = 1 the colour itself."""
    h = hex_colour.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return tuple(1.0 - f * (1.0 - rgb))


def zone_centroids(results, variant):
    """{region: (lat, lon)} from a sens_zones.py zonemap, or {}."""
    path = Path(results) / "sensitivity" / "zonemaps" / ("%s.nc" % variant)
    try:
        import xarray as xr
        with xr.open_dataset(path) as z:
            names = str(z.attrs["zone_names"]).split("|")
            la = [float(v) for v in str(z.attrs["zone_lat"]).split()]
            lo = [float(v) for v in str(z.attrs["zone_lon"]).split()]
        return dict(zip(names, zip(la, lo)))
    except Exception as exc:
        print("centroids not read from %s (%s); no plus signs there"
              % (path, exc))
        return {}


def panel(ax, codes, regions, outline, cents, small, show_cents):
    import matplotlib.patheffects as pe
    states = codes / "us_states.json"
    gj = json.load(open(states))
    name_of = dict((f.get("id"), f["properties"]["name"])
                   for f in gj["features"])
    assigned = [c for _, _, cc, _ in regions for c in cc.split()]
    lower48 = set(name_of) - {"AK", "HI"}
    if set(assigned) != lower48 or len(assigned) != len(set(assigned)):
        raise SystemExit("state assignment incomplete or repeated")
    cm.fill_polygons(ax, codes / "na_countries.geojson", color="#F2F2F2",
                     zorder=0, skip=("United States of America",))
    cm.draw_lines(ax, codes / "na_countries.geojson", color="#9A9A9A",
                  lw=0.3, zorder=1, skip=("United States of America",))
    for _, col, cc, _ in regions:
        cm.fill_polygons(ax, states, color=tint(col, 0.38), zorder=2,
                         only=tuple(name_of[c] for c in cc.split()))
    cm.draw_lines(ax, states, color="#8C8C8C", lw=0.3, zorder=3,
                  skip=("Alaska", "Hawaii"))
    cm.draw_lines(ax, codes / outline, color=cm.INK, lw=0.9, zorder=4)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for name, col, _, label in regions:
        if name not in cents:
            continue
        la, lo = cents[name]
        if show_cents:
            x, y = cm.albers().transform(lo, la)
            ax.plot(x, y, marker="+", color=cm.INK, ms=5.5, mew=1.2,
                    zorder=6)
            tx, ty = cm.albers().transform(lo, la - 1.2)
            va = "top"
        else:
            tx, ty = cm.albers().transform(lo, la)
            va = "center"
        ax.text(tx, ty, label, ha="center", va=va,
                fontsize=6.6 if small else 7.2, fontweight="bold",
                color=col, linespacing=1.08, zorder=7, path_effects=halo)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description="RCC and NCEI regions (CHE)")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--no-centroids", action="store_true")
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    codes = Path(args.codes)
    show_cents = not args.no_centroids
    plt = cm.style(7.5)
    from matplotlib.lines import Line2D

    rc = json.load(open(codes / "rcc_centroids.json"))
    rcc_cents = dict((z, (v["lat"], v["lon"])) for z, v in rc.items())
    ncei_cents = zone_centroids(args.results, "ncei9")
    merge_cents = zone_centroids(args.results, "merge4")

    W, left, right, gap, vgap = 180.0, 0.5, 0.5, 3.0, 7.0
    top, bot = 6.0, 0.5
    pw = (W - left - right - gap) / 2.0
    ph = pw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    H = top + 2 * ph + vgap + bot
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))

    def add(col, row):
        x = left + col * (pw + gap)
        y = bot + (1 - row) * (ph + vgap)
        return fig.add_axes([x / W, y / H, pw / W, ph / H])

    ax_a, ax_b, ax_c = add(0, 0), add(1, 0), add(0, 1)
    panel(ax_a, codes, RCC6, "rcc_regions.geojson", rcc_cents, True,
          show_cents)
    panel(ax_b, codes, NCEI9, "ncei_regions.geojson", ncei_cents, True,
          show_cents)
    panel(ax_c, codes, MERGE4, "merge4_regions.geojson", merge_cents, True,
          show_cents)
    cm.letter(ax_a, "a", "Six NOAA Regional Climate Center regions",
              size=9.5, y=1.025, title_size=8.5)
    cm.letter(ax_b, "b", "Nine NCEI climate regions", size=9.5, y=1.025,
              title_size=8.5)
    cm.letter(ax_c, "c", "Four zones (northern tier merged)", size=9.5,
              y=1.025, title_size=8.5)
    if show_cents:
        # key in the free fourth cell
        xc = (left + pw + gap + pw / 2.0) / W
        yc = (bot + ph / 2.0) / H
        fig.legend(handles=[Line2D([], [], ls="none", marker="+",
                                   color=cm.INK, ms=6.5, mew=1.3,
                                   label="Area-weighted region centroid\n"
                                         "(Adaptation B cross centre)")],
                   loc="center", bbox_to_anchor=(xc, yc), fontsize=8,
                   handletextpad=0.5, borderaxespad=0)
    cm.save(fig, args.figdir, NAME, not args.no_show, args.png_dpi)


if __name__ == "__main__":
    main()
