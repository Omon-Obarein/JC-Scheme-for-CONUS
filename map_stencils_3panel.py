#!/usr/bin/env python3
r"""map_stencils_3panel.py

Three-panel map of the JC cross stencils over CONUS for a landscape page,
with no panel titles (describe the panels in the caption). The baseline sits
on top, centred above the two adaptations:
  (a) whole-domain baseline: one 16-point cross at 39.5N, 98.5W;
  (b) Adaptation A: the 240 classification-cell centres (2.5 deg) and one
      example cross re-centred on a cell (EXAMPLE_A below);
  (c) Adaptation B: one cross per NOAA RCC region, each region lightly
      shaded in its cross colour (set SHADE_REGIONS = False to drop the fill).
The legend sits in the free space beside panel (a).

Stencil geometry matches jcconus.jc_scheme.CrossGeometry.points(): 16 points
at longitude offsets (-15, -5, +5, +15) and latitude offsets
(-10, -5, 0, +5, +10) in the cross pattern (10 x 5 deg spacing).

Outputs: map_stencils_3panel.png (300 dpi) and .pdf in the figures folder.
Needs rcc_regions.geojson in the same folder as this script.

Usage (Anaconda Prompt, from the codes folder):
    python map_stencils_3panel.py
    python map_stencils_3panel.py --out C:\path\map_stencils_3panel
"""

import argparse
import json
import ssl
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Tahoma", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import shape

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

HERE = Path(__file__).resolve().parent
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "map_stencils_3panel"
REGIONS_GEOJSON = HERE / "rcc_regions.geojson"
SAVE_DPI = 300
SHADE_REGIONS = True

PROJ = ccrs.AlbersEqualArea(central_longitude=-96.0, central_latitude=37.5,
                            standard_parallels=(29.5, 45.5))
PC = ccrs.PlateCarree()
EXTENT = [-131.5, -58.5, 19.0, 53.5]      # every stencil point stays inside

# stencil geometry (matches CrossGeometry.points, dlon=10, dlat=5)
DLON, DLAT = 10.0, 5.0
OFFSETS = np.array([
    (+2*DLAT, -DLON/2), (+2*DLAT, +DLON/2),
    (+DLAT, -1.5*DLON), (+DLAT, -DLON/2), (+DLAT, +DLON/2), (+DLAT, +1.5*DLON),
    (0.0, -1.5*DLON), (0.0, -DLON/2), (0.0, +DLON/2), (0.0, +1.5*DLON),
    (-DLAT, -1.5*DLON), (-DLAT, -DLON/2), (-DLAT, +DLON/2), (-DLAT, +1.5*DLON),
    (-2*DLAT, -DLON/2), (-2*DLAT, +DLON/2),
])

BASELINE = (39.5, -98.5)
EXAMPLE_A = (40.0, -75.0)                  # an Adaptation A cell on the east coast

# Adaptation B: six NOAA RCC regions, area-weighted centroids (lat, lon),
# colour, and label offset from the centroid in degrees (dlat, dlon)
ZONE_B = [
    ("High Plains", 42.12, -102.41, "#2166AC", (-1.4, 0.0)),
    ("Midwest",     42.29,  -89.23, "#D8632A", (-1.4, 0.0)),
    ("Northeast",   42.11,  -75.23, "#1B7837", (-1.4, 0.0)),
    ("Southeast",   33.20,  -82.25, "#762A83", (-1.4, 0.0)),
    ("Southern",    32.87,  -95.85, "#B2182B", (-1.4, 0.0)),
    ("Western",     40.45, -114.14, "#C98A00", (-1.4, 0.0)),
]

BLUE, ORANGE = "#2166AC", "#D8632A"


def stencil_points(psi, lam):
    return np.column_stack([psi + OFFSETS[:, 0], lam + OFFSETS[:, 1]])


def grid_a_centers(lat_min=25.0, lat_max=47.5, lon_min=-125.0, lon_max=-67.5, step=2.5):
    lats = np.arange(lat_min, lat_max + 1e-9, step)
    lons = np.arange(lon_min, lon_max + 1e-9, step)
    return [(float(la), float(lo)) for la in lats for lo in lons]


def base_map(ax):
    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="0.94")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.25, edgecolor="0.6")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, edgecolor="0.3")
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="0.3")
    ax.spines["geo"].set_visible(False)          # no frame around the maps


def draw_cross(ax, psi, lam, color, pt_size=18, zorder=5):
    pts = stencil_points(psi, lam)
    ax.scatter(pts[:, 1], pts[:, 0], s=pt_size, c=color, transform=PC, zorder=zorder,
               edgecolor="white", linewidth=0.4)
    ax.scatter([lam], [psi], s=pt_size * 2.4, c=color, marker="+", transform=PC,
               zorder=zorder + 1, linewidth=1.5)


def shade_regions(ax):
    if not REGIONS_GEOJSON.exists():
        print("%s not found; regions not shaded" % REGIONS_GEOJSON)
        return
    gj = json.load(open(REGIONS_GEOJSON))
    colour = dict((z[0], z[3]) for z in ZONE_B)
    for feat in gj["features"]:
        name = feat["properties"].get("zone")
        if name in colour:
            geom = shape(feat["geometry"])
            ax.add_geometries([geom], crs=PC, facecolor=colour[name], edgecolor="none",
                              alpha=0.14, zorder=2)
            ax.add_geometries([geom], crs=PC, facecolor="none", edgecolor="0.35",
                              linewidth=0.7, zorder=3)


def panel_letter(ax, letter):
    ax.text(0.015, 0.975, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=11, fontweight="bold", zorder=10)


def main():
    ap = argparse.ArgumentParser(description="Three-panel JC stencil map")
    ap.add_argument("--out", default=str(FIGDIR / OUT), help="output path without extension")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    # each map is 5.42 x 3.02 in; baseline on top, centred over the two adaptations
    W, H = 11.0, 6.15
    mw, mh = 5.42 / W, 3.02 / H
    gap = 0.004
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([(1 - mw) / 2, 1 - mh - gap, mw, mh], projection=PROJ)
    ax_b = fig.add_axes([0.5 - mw - gap, gap, mw, mh], projection=PROJ)
    ax_c = fig.add_axes([0.5 + gap, gap, mw, mh], projection=PROJ)

    # (a) baseline cross
    base_map(ax_a)
    draw_cross(ax_a, BASELINE[0], BASELINE[1], BLUE, pt_size=30, zorder=7)
    panel_letter(ax_a, "(a)")

    # (b) Adaptation A cell centres and one example cross
    base_map(ax_b)
    centers = grid_a_centers()
    ax_b.scatter([c[1] for c in centers], [c[0] for c in centers], s=5, c=ORANGE,
                 transform=PC, zorder=4, alpha=0.8, linewidths=0)
    draw_cross(ax_b, EXAMPLE_A[0], EXAMPLE_A[1], ORANGE, pt_size=26, zorder=6)
    panel_letter(ax_b, "(b)")

    # (c) Adaptation B: one cross per RCC region
    base_map(ax_c)
    if SHADE_REGIONS:
        shade_regions(ax_c)
    for name, psi, lam, col, (dy, dx) in ZONE_B:
        draw_cross(ax_c, psi, lam, col, pt_size=22, zorder=6)
        ax_c.text(lam + dx, psi + dy, name, transform=PC, fontsize=8, ha="center", va="top",
                  color=col, fontweight="bold", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    panel_letter(ax_c, "(c)")

    # legend in the free space to the right of panel (a)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=6, mfc=BLUE, mec="white", mew=0.4,
               label="Baseline cross\n(39.5\u00b0N, 98.5\u00b0W)"),
        Line2D([], [], ls="none", marker="o", ms=2.6, mfc=ORANGE, mec="none",
               label="Adaptation A cell centres (%d)" % len(centers)),
        Line2D([], [], ls="none", marker="o", ms=5.5, mfc=ORANGE, mec="white", mew=0.4,
               label="Example Adaptation A cross\n(%.1f\u00b0N, %.1f\u00b0W)"
               % (EXAMPLE_A[0], -EXAMPLE_A[1])),
        Line2D([], [], ls="none", marker="o", ms=5.5, mfc="0.55", mec="white", mew=0.4,
               label="Adaptation B crosses, coloured\nby RCC region"),
        Line2D([], [], ls="none", marker="+", ms=7, mew=1.5, color="0.25",
               label="Cross centre"),
    ]
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=((1 + mw) / 2 + 0.012, 1 - mh / 2 - gap), fontsize=8.5,
               frameon=False, handletextpad=0.4, labelspacing=0.9, borderaxespad=0)

    for ext in ("png", "pdf"):
        try:
            fig.savefig("%s.%s" % (out, ext), dpi=SAVE_DPI, bbox_inches="tight",
                        pad_inches=0.02, facecolor="white")
            print("wrote %s.%s" % (out, ext))
        except Exception as exc:                        # FreeType raster issue on some builds
            print("%s not written (%s)" % (ext.upper(), exc))


if __name__ == "__main__":
    main()
