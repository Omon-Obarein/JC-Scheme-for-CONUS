#!/usr/bin/env python3
r"""map_stencils_che.py

The JC cross stencils over CONUS in the CHE house style (geometry and points
copied unchanged from map_stencils_3panel.py):
  (a) Baseline: one 16-point cross at 39.5N, 98.5W (gray);
  (b) Adaptation A: the 240 classification-cell centres (2.5 deg) and one
      example cross re-centred on a cell (navy);
  (c) Adaptation B: one cross per NOAA RCC region, each region lightly
      shaded in its cross colour.
Colours follow the seasonal-cycle figure (Baseline gray #9A9A9A,
Adaptation A navy). The key sits in the free cell beside
panel (a). Albers equal-area (EPSG:5070), frameless maps (CONUS filled, neighbours
outlined), region names with a thin halo instead of boxes, bold letters,
180 mm wide. No panel titles: the caption describes the panels.

Needs che_maps.py, rcc_regions.geojson, us_states.json and
na_countries.geojson in the codes folder. pyproj is optional.

Outputs (figures folder): map_stencils_che.pdf / .svg / .png and
map_stencils_che_preview.png (opened on screen).

Usage (Anaconda Prompt, from the codes folder):
    python map_stencils_che.py
    python map_stencils_che.py --no-show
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
NAME = "map_stencils_che"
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

BASE_GRAY = "#9A9A9A"                      # Baseline gray of the seasonal cycle
BASELINE = (39.5, -98.5)
EXAMPLE_A = (40.0, -75.0)                  # an Adaptation A cell on the east coast

# Adaptation B: six NOAA RCC regions, area-weighted centroids (lat, lon),
# a muted colour each, and the label offset from the centroid (dlat, dlon)
ZONE_B = [
    ("High Plains", 42.12, -102.41, "#5B8DB8", (-2.5, 0.0)),
    ("Midwest",     42.29,  -89.23, "#6E625B", (-2.5, 0.0)),
    ("Northeast",   42.11,  -75.23, "#4F7F5A", (-2.5, 0.0)),
    ("Southeast",   33.20,  -82.25, "#7B4F8A", (-2.5, 0.0)),
    ("Southern",    32.87,  -95.85, "#A23B2A", (-2.5, 0.0)),
    ("Western",     40.45, -114.14, "#B8892B", (-2.5, 0.0)),
]


def stencil_points(psi, lam):
    return np.column_stack([psi + OFFSETS[:, 0], lam + OFFSETS[:, 1]])


def grid_a_centers(lat_min=25.0, lat_max=47.5, lon_min=-125.0,
                   lon_max=-67.5, step=2.5):
    lats = np.arange(lat_min, lat_max + 1e-9, step)
    lons = np.arange(lon_min, lon_max + 1e-9, step)
    return [(float(la), float(lo)) for la in lats for lo in lons]


def xy(lat, lon):
    return cm.albers().transform(np.asarray(lon, float), np.asarray(lat, float))


def map_limits():
    """Bounding box of the projected lon/lat extent (as cartopy's
    set_extent does), so every stencil point stays inside."""
    lo = np.linspace(EXTENT[0], EXTENT[1], 200)
    la = np.linspace(EXTENT[2], EXTENT[3], 200)
    edge_lon = np.concatenate([lo, np.full(la.size, EXTENT[1]), lo[::-1],
                               np.full(la.size, EXTENT[0])])
    edge_lat = np.concatenate([np.full(lo.size, EXTENT[2]), la,
                               np.full(lo.size, EXTENT[3]), la[::-1]])
    x, y = xy(edge_lat, edge_lon)
    return (x.min(), x.max()), (y.min(), y.max())


def base_map(ax, codes, xlim, ylim):
    """Frameless map: CONUS filled, neighbouring countries as thin outlines
    only, so no filled land runs into the panel edge."""
    cm.fill_polygons(ax, codes / "us_states.json", color=cm.LAND,
                     zorder=0, skip=("Alaska", "Hawaii", "Puerto Rico"))
    cm.draw_lines(ax, codes / "na_countries.geojson", color="#C4C4C4",
                  lw=0.35, zorder=1, skip=("United States of America",))
    cm.draw_lines(ax, codes / "us_states.json", color="#ADADAD", lw=0.3,
                  zorder=1, skip=("Alaska", "Hawaii", "Puerto Rico"))
    cm.draw_lines(ax, codes / "us_outline.geojson", color=cm.MIDGRAY,
                  lw=0.55, zorder=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_cross(ax, psi, lam, color, pt_size=18, zorder=5):
    pts = stencil_points(psi, lam)
    x, y = xy(pts[:, 0], pts[:, 1])
    ax.scatter(x, y, s=pt_size, c=color, zorder=zorder, edgecolor="white",
               linewidth=0.5)
    cx, cy = xy(psi, lam)
    ax.scatter([cx], [cy], s=pt_size * 2.4, c=color, marker="+",
               zorder=zorder + 1, linewidth=1.5)


def shade_regions(ax, codes):
    path = codes / "rcc_regions.geojson"
    if not path.exists():
        print("%s not found; regions not shaded" % path)
        return
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    colour = dict((z[0], z[3]) for z in ZONE_B)
    for feat in json.load(open(path))["features"]:
        name = feat["properties"].get("zone")
        if name not in colour:
            continue
        g = feat["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" \
            else g["coordinates"]
        verts, codes_ = [], []
        for p in polys:
            for ring in p:
                r = np.asarray(ring, float)
                x, y = xy(r[:, 1], r[:, 0])
                v = np.column_stack([x, y])
                c = np.full(len(v), MPath.LINETO, dtype=np.uint8)
                c[0] = MPath.MOVETO
                verts.append(v)
                codes_.append(c)
        path_ = MPath(np.concatenate(verts), np.concatenate(codes_))
        ax.add_patch(PathPatch(path_, facecolor=colour[name], edgecolor="none",
                               alpha=0.16, zorder=2))
        ax.add_patch(PathPatch(path_, facecolor="none", edgecolor="#3A3A3A",
                               lw=0.6, zorder=3))


def main():
    ap = argparse.ArgumentParser(description="Three-panel JC stencil map (CHE)")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    codes = Path(args.codes)
    plt = cm.style(8.0)
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D

    xlim, ylim = map_limits()
    aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    W = 180.0                                   # mm
    left, right, gap, top, mid, bot = 0.6, 0.6, 3.0, 5.0, 6.0, 0.6
    pw = (W - left - right - gap) / 2.0
    ph = pw * aspect
    H = top + ph + mid + ph + bot
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))

    def add(col, row):
        x = left + col * (pw + gap)
        y = bot + (1 - row) * (ph + mid)
        return fig.add_axes([x / W, y / H, pw / W, ph / H])

    ax_a, ax_b, ax_c = add(0, 0), add(0, 1), add(1, 1)

    # (a) Baseline cross
    base_map(ax_a, codes, xlim, ylim)
    draw_cross(ax_a, BASELINE[0], BASELINE[1], BASE_GRAY, pt_size=26,
               zorder=7)
    cm.letter(ax_a, "a", size=10, y=1.02)

    # (b) Adaptation A cell centres and one example cross
    base_map(ax_b, codes, xlim, ylim)
    centers = grid_a_centers()
    cx, cy = xy([c[0] for c in centers], [c[1] for c in centers])
    ax_b.scatter(cx, cy, s=4, c=cm.NAVY, zorder=4, alpha=0.85,
                 linewidths=0)
    draw_cross(ax_b, EXAMPLE_A[0], EXAMPLE_A[1], cm.NAVY, pt_size=22,
               zorder=6)
    cm.letter(ax_b, "b", size=10, y=1.02)

    # (c) Adaptation B: one cross per RCC region
    base_map(ax_c, codes, xlim, ylim)
    shade_regions(ax_c, codes)
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    for name, psi, lam, col, (dy, dx) in ZONE_B:
        draw_cross(ax_c, psi, lam, col, pt_size=18, zorder=6)
        tx, ty = xy(psi + dy, lam + dx)
        ax_c.text(tx, ty, name, fontsize=7, ha="center", va="center",
                  color=col, fontweight="bold", zorder=8, path_effects=halo)
    cm.letter(ax_c, "c", size=10, y=1.02)

    # key in the free cell beside panel (a)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=5.5, mfc=BASE_GRAY,
               mec="white", mew=0.5,
               label="Baseline cross (39.5\u00b0N, 98.5\u00b0W)"),
        Line2D([], [], ls="none", marker="o", ms=2.4, mfc=cm.NAVY,
               mec="none", label="Adaptation A cell centres (%d)"
               % len(centers)),
        Line2D([], [], ls="none", marker="o", ms=5.0, mfc=cm.NAVY,
               mec="white", mew=0.5,
               label="Example Adaptation A cross (%.1f\u00b0N, %.1f\u00b0W)"
               % (EXAMPLE_A[0], -EXAMPLE_A[1])),
        tuple(Line2D([], [], ls="none", marker="o", ms=4.6, mfc=z[3],
                     mec="white", mew=0.5) for z in ZONE_B[::2]),
        Line2D([], [], ls="none", marker="+", ms=7, mew=1.5, color="#3A3A3A",
               label="Cross centre"),
    ]
    labels = [h.get_label() for h in handles[:3]] + [
        "Adaptation B crosses, coloured by RCC region", "Cross centre"]
    x0 = (left + pw + gap + 4.0) / W
    yc = (bot + ph + mid + ph / 2.0) / H
    from matplotlib.legend_handler import HandlerTuple
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(x0, yc),
               fontsize=8, handletextpad=0.5, labelspacing=0.9,
               borderaxespad=0, handlelength=2.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)})
    cm.save(fig, args.figdir, NAME, not args.no_show, args.png_dpi)


if __name__ == "__main__":
    main()
