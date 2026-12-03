#!/usr/bin/env python3
r"""map_ncei_regions_che.py

The nine NCEI U.S. climate regions (Karl and Koss 1984; "U.S. Standard
Regions for Temperature and Precipitation"), built from state boundaries,
in the CHE house style used for the stencil map: Albers equal-area
(EPSG:5070), frameless, CONUS filled and neighbouring countries outlined,
region names with a thin white halo.

Regions (current NCEI name; 1984 name in brackets) and states:
  Northwest                                   WA OR ID
  West                                        CA NV
  Southwest                                   AZ NM UT CO
  Northern Rockies and Plains (W N Central)   MT WY ND SD NE
  Upper Midwest (E N Central)                 MN WI MI IA
  Ohio Valley (Central)                       IL IN OH KY MO TN WV
  South                                       KS OK TX AR LA MS
  Southeast                                   AL GA FL SC NC VA
  Northeast                                   ME NH VT MA RI CT NY NJ PA DE MD

Also writes ncei_regions.geojson (one dissolved polygon per region, in
lon/lat) next to this script, for use in other figures or zonations.

Needs che_maps.py, us_states.json, na_countries.geojson and
us_outline.geojson in the same folder, and shapely (for the dissolved
region outlines and the GeoJSON).

Usage (Anaconda Prompt, from the final_codes folder):
    python map_ncei_regions_che.py
    python map_ncei_regions_che.py --no-show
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
NAME = "map_ncei_regions_che"
XLIM = (-2420000.0, 2330000.0)      # as in the evaluation maps (EPSG:5070)
YLIM = (240000.0, 3230000.0)

# name, label (line breaks allowed), colour, states, label offset (km)
REGIONS = [
    ("Northwest", "Northwest", "#5B8DB8",
     ["Washington", "Oregon", "Idaho"], (0, 0)),
    ("West", "West", "#B8892B", ["California", "Nevada"], (60, 0)),
    ("Southwest", "Southwest", "#C8692A",
     ["Arizona", "New Mexico", "Utah", "Colorado"], (0, 0)),
    ("Northern Rockies and Plains", "Northern Rockies\nand Plains",
     "#4F7F5A", ["Montana", "Wyoming", "North Dakota", "South Dakota",
                 "Nebraska"], (0, 0)),
    ("Upper Midwest", "Upper\nMidwest", "#7B4F8A",
     ["Minnesota", "Wisconsin", "Michigan", "Iowa"], (-60, 0)),
    ("Ohio Valley", "Ohio Valley", "#6E625B",
     ["Illinois", "Indiana", "Ohio", "Kentucky", "Missouri", "Tennessee",
      "West Virginia"], (0, 0)),
    ("South", "South", "#A23B2A",
     ["Kansas", "Oklahoma", "Texas", "Arkansas", "Louisiana",
      "Mississippi"], (0, 0)),
    ("Southeast", "Southeast", "#2A9D8F",
     ["Alabama", "Georgia", "Florida", "South Carolina", "North Carolina",
      "Virginia"], (0, 0)),
    ("Northeast", "Northeast", "#1F4E79",
     ["Maine", "New Hampshire", "Vermont", "Massachusetts", "Rhode Island",
      "Connecticut", "New York", "New Jersey", "Pennsylvania", "Delaware",
      "Maryland"], (0, 0)),
]


def state_geoms(path):
    """{state name: shapely geometry in lon/lat}."""
    from shapely.geometry import shape
    out = {}
    for f in json.load(open(path))["features"]:
        out[f["properties"]["name"]] = shape(f["geometry"])
    return out


def to_path(geom):
    """Matplotlib Path of a (multi)polygon in EPSG:5070."""
    from matplotlib.path import Path as MPath
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    verts, codes = [], []
    for p in polys:
        for ring in [p.exterior] + list(p.interiors):
            a = np.asarray(ring.coords)[:, :2]
            x, y = cm.albers().transform(a[:, 0], a[:, 1])
            v = np.column_stack([x, y])
            c = np.full(len(v), MPath.LINETO, dtype=np.uint8)
            c[0] = MPath.MOVETO
            verts.append(v)
            codes.append(c)
    return MPath(np.concatenate(verts), np.concatenate(codes))


def main():
    ap = argparse.ArgumentParser(description="NCEI nine climate regions")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    codes = Path(args.codes)
    from shapely.ops import unary_union
    from shapely.geometry import mapping
    import matplotlib.patheffects as pe
    from matplotlib.patches import PathPatch

    states = state_geoms(codes / "us_states.json")
    used = set()
    regions = []
    for name, label, col, members, off in REGIONS:
        missing = [s for s in members if s not in states]
        if missing:
            raise SystemExit("states not found: %s" % ", ".join(missing))
        geom = unary_union([states[s].buffer(0) for s in members])
        regions.append((name, label, col, geom, off))
        used.update(members)
    left = sorted(set(states) - used - {"Alaska", "Hawaii"})
    if left:
        print("states in no region: %s" % ", ".join(left))

    # GeoJSON of the dissolved regions (lon/lat)
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": n},
         "geometry": mapping(g)} for n, _, _, g, _ in regions]}
    with open(codes / "ncei_regions.geojson", "w") as f:
        json.dump(gj, f)
    print("wrote %s" % (codes / "ncei_regions.geojson"))

    plt = cm.style(8.0)
    W = 120.0
    aspect = (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    H = W * aspect
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    cm.draw_lines(ax, codes / "na_countries.geojson", color="#C4C4C4",
                  lw=0.35, zorder=1, skip=("United States of America",))
    for name, label, col, geom, off in regions:
        p = to_path(geom)
        ax.add_patch(PathPatch(p, facecolor=col, edgecolor="none",
                               alpha=0.30, zorder=2))
    cm.draw_lines(ax, codes / "us_states.json", color="white", lw=0.5,
                  zorder=3, skip=("Alaska", "Hawaii", "Puerto Rico"))
    for name, label, col, geom, off in regions:
        ax.add_patch(PathPatch(to_path(geom), facecolor="none",
                               edgecolor="#3A3A3A", lw=0.7, zorder=4))
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    for name, label, col, geom, off in regions:
        rp = geom.representative_point() if name != "Southeast" else \
            geom.intersection(states["Georgia"]).centroid
        if name == "Northeast":
            rp = states["Pennsylvania"].union(states["New York"]).centroid
        x, y = cm.albers().transform(rp.x, rp.y)
        ax.text(x + off[0] * 1000.0, y + off[1] * 1000.0, label,
                ha="center", va="center", fontsize=7.6, fontweight="bold",
                color=col, linespacing=1.0, zorder=6, path_effects=halo)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cm.save(fig, args.figdir, NAME, show=not args.no_show,
            png_dpi=args.png_dpi)


if __name__ == "__main__":
    main()
