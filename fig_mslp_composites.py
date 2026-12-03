#!/usr/bin/env python3
"""Composite 2.5-deg MSLP fields for the main JC types.

Two jobs. First, the conventional one: every JC paper carries composites so a
reader can confirm the classification produces physically coherent patterns
and that the vorticity sign convention is right. An "A" composite must show a
closed high and a "C" composite a closed low, or something is wrong upstream.

Second, and the reason this is now a priority: the Z diagnostic found a large
cyclonic maximum over the interior West in winter (peak +6.4 at 35N 110W, in a
domain whose median is -2.07), sitting exactly over the highest terrain in
CONUS. Sea-level pressure over high terrain is an extrapolation below ground
and is least reliable in winter. Compositing at a Colorado Plateau cell shows
directly whether there is a real closed low there or an artifact of the
reduction.

    python fig_mslp_composites.py                 # baseline composites
    python fig_mslp_composites.py --cell 35 -110  # add a local-cell panel row
    python fig_mslp_composites.py --season DJF
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

from classify_configurations import (
    MSLP_GLOB, RESULTS, BASELINE_CENTER, OFFSETS, TYPE_NAMES,
)

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "fig_mslp_composites"

# types to composite, by code: pure A, pure C, and four pure directionals
PANELS = [9, 10, 1, 3, 5, 7]        # A, C, N, E, S, W

CLEV = np.arange(960, 1061, 2)      # contour interval 2 hPa
C_HIGH = "#B03A2E"
C_LOW = "#1F6FA8"


def composite(da, codes, want, season_sel):
    sel = (np.asarray(codes) == want) & season_sel
    n = int(sel.sum())
    if n == 0:
        return None, 0
    return da.isel(time=np.where(sel)[0]).mean("time"), n


def season_mask(time, season):
    if season == "ALL":
        return np.ones(time.size, dtype=bool)
    mon = time.dt.month.values
    tab = {"DJF": [12, 1, 2], "MAM": [3, 4, 5],
           "JJA": [6, 7, 8], "SON": [9, 10, 11],
           "COLD": [11, 12, 1, 2, 3, 4], "WARM": [5, 6, 7, 8, 9, 10]}
    return np.isin(mon, tab[season])


def draw(ax, fld, title, n, centre):
    lon = fld.lon.values; lat = fld.lat.values
    X, Y = np.meshgrid(lon, lat)
    cs = ax.contour(X, Y, fld.values, levels=CLEV, colors="0.35",
                    linewidths=0.6, zorder=2)
    ax.clabel(cs, cs.levels[::2], inline=True, fontsize=6, fmt="%d")

    # mark the pressure extremes so highs and lows are unambiguous
    v = fld.values
    jy, jx = np.unravel_index(np.nanargmax(v), v.shape)
    ky, kx = np.unravel_index(np.nanargmin(v), v.shape)
    ax.text(lon[jx], lat[jy], "H", color=C_HIGH, fontsize=13,
            fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(lon[kx], lat[ky], "L", color=C_LOW, fontsize=13,
            fontweight="bold", ha="center", va="center", zorder=5)

    # the cross itself, so the reader sees what was sampled
    psi, lam = centre
    ax.scatter(lam + OFFSETS[:, 1], psi + OFFSETS[:, 0], s=5, color="#009E73",
               zorder=4, linewidths=0)
    ax.scatter([lam], [psi], s=26, marker="+", color="#009E73", zorder=5,
               linewidths=1.4)

    ax.set_title("%s  (n = %d)" % (title, n), fontsize=9, loc="left", pad=4)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    ax.set_xticks([-130, -110, -90, -70]); ax.set_yticks([20, 30, 40, 50])
    ax.tick_params(labelsize=7, length=2)
    ax.grid(alpha=0.15, linewidth=0.4, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="DJF",
                    help="DJF MAM JJA SON COLD WARM ALL")
    ap.add_argument("--cell", nargs=2, type=float, metavar=("LAT", "LON"),
                    help="add a row of composites for one Adaptation A cell, "
                         "e.g. --cell 35 -110 for the Colorado Plateau")
    args = ap.parse_args()
    FIGDIR.mkdir(parents=True, exist_ok=True)

    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var].load()
    smask = season_mask(da.time, args.season)
    print("season %s: %d days" % (args.season, smask.sum()))

    base = xr.open_dataarray(RESULTS / "labels_baseline.nc").values
    rows = [("Baseline", base, BASELINE_CENTER)]

    if args.cell:
        A = xr.open_dataarray(RESULTS / "labels_adapt_A.nc")
        clat = A.cell_lat.values; clon = A.cell_lon.values
        d2 = (clat - args.cell[0]) ** 2 + (clon - args.cell[1]) ** 2
        i = int(d2.argmin())
        lbl = "Adaptation A cell %.1fN %.1fW" % (clat[i], abs(clon[i]))
        rows.append((lbl, A.values[i], (float(clat[i]), float(clon[i]))))
        print("local cell: %s" % lbl)

    fig, axes = plt.subplots(len(rows), len(PANELS),
                             figsize=(2.05 * len(PANELS), 2.15 * len(rows)),
                             squeeze=False)

    for r, (rowlab, codes, centre) in enumerate(rows):
        for c, t in enumerate(PANELS):
            fld, n = composite(da, codes, t, smask)
            ax = axes[r][c]
            if fld is None:
                ax.text(0.5, 0.5, "no days", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="0.5")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            draw(ax, fld, TYPE_NAMES[t], n, centre)
            if c > 0:
                ax.set_yticklabels([])
            if r < len(rows) - 1:
                ax.set_xticklabels([])
        axes[r][0].set_ylabel(rowlab, fontsize=9)

    fig.tight_layout()
    stem = "%s_%s" % (OUT, args.season)
    save_figure(fig, FIGDIR, stem)

    # ---- the diagnostic the Z result actually calls for ----
    print("\n" + "=" * 64)
    print("CENTRAL PRESSURE OF EACH COMPOSITE (hPa)")
    print("  An 'A' composite should show a closed high and 'C' a closed low.")
    print("  If they do not, the sign convention or the classification is off.")
    print("=" * 64)
    print("%-32s%8s%10s%10s%9s" % ("row / type", "n", "at centre",
                                   "dom max", "dom min"))
    for rowlab, codes, centre in rows:
        for t in PANELS:
            fld, n = composite(da, codes, t, smask)
            if fld is None:
                continue
            at = float(fld.interp(lat=centre[0], lon=centre[1]))
            print("%-32s%8d%10.1f%10.1f%9.1f"
                  % ("%s / %s" % (rowlab[:18], TYPE_NAMES[t]), n, at,
                     float(fld.max()), float(fld.min())))

    print("\nseasonal-mean field at the cross centres (no type selection):")
    for rowlab, codes, centre in rows:
        m = da.isel(time=np.where(smask)[0]).mean("time")
        print("  %-30s %.1f hPa at %.1fN %.1fW"
              % (rowlab[:28], float(m.interp(lat=centre[0], lon=centre[1])),
                 centre[0], abs(centre[1])))


def save_figure(fig, figdir, stem):
    """Save PNG and PDF, tolerating a Windows file lock on either."""
    from datetime import datetime
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        target = figdir / ("%s.%s" % (stem, ext))
        try:
            fig.savefig(target, bbox_inches="tight", **kw)
            print("wrote %s" % target)
        except PermissionError:
            alt = figdir / ("%s_%s.%s" % (stem, datetime.now().strftime("%H%M%S"), ext))
            try:
                fig.savefig(alt, bbox_inches="tight", **kw)
                print("  %s was locked; wrote %s instead" % (target.name, alt))
            except PermissionError:
                print("  could not write %s: %s is not writable" % (ext.upper(), figdir))


if __name__ == "__main__":
    main()
