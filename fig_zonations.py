#!/usr/bin/env python3
r"""fig_zonations.py

Map of the Adaptation B zonations used in the sensitivity analysis
(section 2.7): the six NOAA RCC regions of the headline run, three of the
eight boundary displacements (2 deg east, north and west), the 4-zone
merge and the nine NCEI climate regions (Karl and Koss, 1984). Each panel
shows the zone of every 0.25 deg land cell and the centre of each zone's
JC cross; the black lines are the official RCC boundaries, so the shifted
panels show how far each boundary moved.

Inputs (written by sens_zones.py and evaluate_jc_fast.py):
    results\sensitivity\zonemaps\<variant>.nc
    results\eval_0p25\eval_masks.nc        (land mask)
    codes\rcc_regions.geojson              (RCC outlines)

Output:
    figures\fig_zonations.png / .pdf

Usage (Anaconda Prompt, from the codes folder):
    python fig_zonations.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")

PANELS = [("rcc6", "Six NOAA RCC regions (headline)"),
          ("shift_E2", "Boundaries displaced 2 deg east"),
          ("shift_N2", "Boundaries displaced 2 deg north"),
          ("shift_W2", "Boundaries displaced 2 deg west"),
          ("merge4", "Four zones (northern tier merged)"),
          ("ncei9", "Nine NCEI climate regions")]
# categorical slots of the reference palette, plus a neutral ninth
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#4a3aa7", "#e34948", "#8a8984"]
INK, INK_2, OUTLINE = "#0b0b0b", "#52514e", "#1f1f1e"
EXTENT = (-125.5, -66.5, 24.3, 49.8)
SHORT = {"Northern Rockies and Plains": "N. Rockies\n& Plains",
         "Northern tier": "Northern tier", "Upper Midwest": "Upper\nMidwest",
         "Ohio Valley": "Ohio\nValley", "High Plains": "High\nPlains"}


def rings(path):
    out = []
    if not path.exists():
        return out
    for f in json.load(open(path))["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" \
            else g["coordinates"]
        out += [np.asarray(p[0], dtype=float) for p in polys]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--zonemaps", default=None,
                    help="default: <results>\\sensitivity\\zonemaps")
    ap.add_argument("--masks", default=None,
                    help="default: <results>\\eval_0p25\\eval_masks.nc")
    ap.add_argument("--figdir", default=None,
                    help="default: the figures folder next to results")
    args = ap.parse_args()
    results = Path(args.results)
    zdir = Path(args.zonemaps) if args.zonemaps else \
        results / "sensitivity" / "zonemaps"
    mpath = Path(args.masks) if args.masks else \
        results / "eval_0p25" / "eval_masks.nc"
    figdir = Path(args.figdir) if args.figdir else results.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    land = xr.open_dataset(mpath)["land"].values.astype(bool)
    outline = rings(Path(args.codes) / "rcc_regions.geojson")

    plt.rcParams.update({"font.size": 8.5, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 6.9))
    for ax, (name, title), letter in zip(axes.ravel(), PANELS, "abcdef"):
        z = xr.open_dataset(zdir / ("%s.nc" % name))
        names = str(z.attrs["zone_names"]).split("|")
        zla = [float(v) for v in str(z.attrs["zone_lat"]).split()]
        zlo = [float(v) for v in str(z.attrs["zone_lon"]).split()]
        zz = np.where(land, z["zone"].values.astype(float), np.nan)
        cmap = ListedColormap(COLORS[:len(names)])
        ax.pcolormesh(z["lon"].values, z["lat"].values, zz, cmap=cmap,
                      vmin=-0.5, vmax=len(names) - 0.5, shading="nearest",
                      alpha=0.55, linewidth=0, rasterized=True)
        for r in outline:
            ax.plot(r[:, 0], r[:, 1], color=OUTLINE, lw=0.7)
        for k, nm in enumerate(names):
            ax.plot(zlo[k], zla[k], marker="+", ms=9, mew=1.6, color=INK)
            ax.text(zlo[k], zla[k] + 0.7, SHORT.get(nm, nm), ha="center",
                    va="bottom", fontsize=7.2, color=INK, linespacing=0.95)
        ax.set_title("(%s) %s" % (letter, title), loc="left", fontsize=9.5,
                     color=INK)
        ax.set_xlim(EXTENT[0], EXTENT[1])
        ax.set_ylim(EXTENT[2], EXTENT[3])
        ax.set_aspect(1.0 / np.cos(np.deg2rad(37.0)))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.5, 0.01, "Shading: Adaptation B zone of each 0.25 deg land "
             "cell. Plus signs: centre of each zone's JC cross (area-weighted "
             "polygon centroid). Black lines: official NOAA RCC boundaries.",
             ha="center", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / ("fig_zonations." + ext), dpi=220,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote %s" % (figdir / "fig_zonations.png"))


if __name__ == "__main__":
    main()
