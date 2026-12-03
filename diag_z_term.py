#!/usr/bin/env python3
"""Why the baseline cross reverses the sign of winter vorticity.

The seasonal figure showed that in November-April the baseline falls outside
the interquartile range of the 240 Adaptation A cells for BOTH the
anticyclonic and cyclonic families, with mirrored errors of 10-14 points.
That establishes THAT the single cross gets the sign wrong. This script tests
WHY, by going behind the classification to the vorticity term itself.

Hypothesis: the cross spans 20 deg of latitude centred at 39.5N, so it reaches
from 29.5N to 49.5N. In winter the jet sits near 30-35N, well south of the
cross centre, so the cross integrates the cyclonic shear on the poleward flank
of the westerlies. Local crosses in the southern half of the domain sit closer
to or south of the jet axis and see anticyclonic curvature instead. If this is
right, the baseline Z should sit systematically on the cyclonic side of the
local Z distribution in winter, the offset should scale with latitude, and it
should weaken in summer when the jet retreats north.

Control: the baseline centre (39.5, -98.5) is NOT on the 2.5 deg grid, so its
16 stencil points are linearly interpolated, while every Adaptation A cell
sits on a node and is sampled exactly. Interpolation damps second differences
and Z is a second difference, so this script also computes the baseline at the
nearest grid node (40.0, -97.5) to separate the sampling artifact from the
latitude effect.

All formulas are imported from classify_configurations.py so the diagnostic
uses the same code path as the catalogue. Nothing is reimplemented.

    python diag_z_term.py
    python diag_z_term.py --check     # 1979 only, fast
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
from matplotlib.lines import Line2D

from classify_configurations import (
    MSLP_GLOB, RESULTS, BASELINE_CENTER, A_LAT, A_LON, OFFSETS,
    sample_stencil, indices, load_threshold,
)

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "fig_z_diagnostic"

NEAREST_NODE = (40.0, -97.5)   # interpolation control

C_LOCAL = "#009E73"    # distribution across the 240 local crosses
C_BASE = "#0072B2"     # baseline as used in the manuscript
C_NODE = "#B03A2E"     # baseline recomputed on a grid node

COLD = [11, 12, 1, 2, 3, 4]    # months flagged by the seasonal figure


def z_series(da, psi, lam):
    """Vorticity term Z = ZW + ZS at one cross centre, all days."""
    P = sample_stencil(da, psi, lam)
    WF, SF, ZW, ZS = indices(P, psi)
    return ZW + ZS, np.hypot(WF, SF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    FIGDIR.mkdir(parents=True, exist_ok=True)

    thr = load_threshold()
    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var]
    if args.check:
        da = da.sel(time="1979")
        print("[check] %d days" % da.sizes["time"])
    da = da.load()
    time = da.time
    month = time.dt.month.values

    # ---- baseline, as the manuscript computes it (interpolated) ----
    print("computing baseline Z ...")
    bpsi, blam = BASELINE_CENTER
    z_base, f_base = z_series(da, bpsi, blam)

    # ---- baseline control on the nearest grid node (no interpolation) ----
    print("computing baseline Z at nearest grid node (control) ...")
    z_node, _ = z_series(da, NEAREST_NODE[0], NEAREST_NODE[1])

    # ---- the 240 local crosses ----
    centers = [(float(la), float(lo)) for la in A_LAT for lo in A_LON]
    print("computing Z for %d local crosses ..." % len(centers))
    Z = np.empty((len(centers), time.size), dtype=np.float32)
    for k, (psi, lam) in enumerate(centers):
        Z[k], _ = z_series(da, psi, lam)
        if (k + 1) % 40 == 0:
            print("    %d/%d" % (k + 1, len(centers)), end="\r")
    print()
    clat = np.array([c[0] for c in centers])

    # ---- 1. where does the baseline sit in the local distribution? ----
    print("\n" + "=" * 68)
    print("1. BASELINE PERCENTILE WITHIN THE LOCAL Z DISTRIBUTION, BY MONTH")
    print("   50 = baseline is typical. >50 = baseline more cyclonic than")
    print("   most cells. Z > 0 is cyclonic in this scheme.")
    print("=" * 68)
    print("%7s%10s%10s%12s%12s%10s" % ("month", "base Z", "local med",
                                       "base pctile", "node pctile", "cold?"))
    pct_base = np.full(12, np.nan)
    pct_node = np.full(12, np.nan)
    for mi in range(12):
        sel = month == (mi + 1)
        if not sel.any():
            continue
        loc = Z[:, sel].mean(axis=1)          # each cell's monthly mean Z
        b = z_base[sel].mean()
        n = z_node[sel].mean()
        pct_base[mi] = 100.0 * (loc < b).mean()
        pct_node[mi] = 100.0 * (loc < n).mean()
        flag = "  *" if (mi + 1) in COLD else ""
        print("%7d%10.2f%10.2f%12.1f%12.1f%10s"
              % (mi + 1, b, np.median(loc), pct_base[mi], pct_node[mi], flag))

    # ---- 2. latitude dependence ----
    print("\n" + "=" * 68)
    print("2. LOCAL Z BY LATITUDE BAND (monthly mean, averaged over months)")
    print("   If the jet-straddling explanation holds, southern bands should")
    print("   be anticyclonic (Z < 0) in winter while the baseline is not.")
    print("=" * 68)
    cold_sel = np.isin(month, COLD)
    warm_sel = ~cold_sel
    print("%9s%6s%14s%14s" % ("lat band", "n", "cold-season Z", "warm-season Z"))
    for la in sorted(set(clat)):
        m = clat == la
        zc = Z[np.ix_(m, cold_sel)].mean()
        zw = Z[np.ix_(m, warm_sel)].mean()
        print("%8.1fN%6d%14.2f%14.2f" % (la, m.sum(), zc, zw))
    print("\n  baseline    cold-season Z %.2f   warm-season Z %.2f"
          % (z_base[cold_sel].mean(), z_base[warm_sel].mean()))
    print("  node ctrl   cold-season Z %.2f   warm-season Z %.2f"
          % (z_node[cold_sel].mean(), z_node[warm_sel].mean()))

    # ---- 2b. longitude dependence, and the baseline cell's rank ----
    clon = np.array([c[1] for c in centers])
    print("\n" + "=" * 68)
    print("2b. LOCAL Z BY LONGITUDE BAND")
    print("    Block 2 ruled out latitude. If the baseline is unrepresentative")
    print("    because the CONUS centroid sits in the lee-of-the-Rockies winter")
    print("    cyclogenesis corridor, cold-season Z should peak (most cyclonic)")
    print("    near 100W and fall away to both east and west.")
    print("=" * 68)
    print("%10s%6s%14s%14s" % ("lon band", "n", "cold-season Z", "warm-season Z"))
    lon_cold = {}
    for lo2 in sorted(set(clon)):
        m = clon == lo2
        zc = Z[np.ix_(m, cold_sel)].mean()
        zw = Z[np.ix_(m, warm_sel)].mean()
        lon_cold[lo2] = zc
        mark = "  <-" if abs(lo2 - BASELINE_CENTER[1]) <= 1.25 else ""
        print("%9.1fW%6d%14.2f%14.2f%s" % (abs(lo2), m.sum(), zc, zw, mark))

    lons = np.array(sorted(lon_cold))
    zc_lon = np.array([lon_cold[l] for l in lons])
    peak = lons[zc_lon.argmax()]
    print("\n  most cyclonic longitude band in the cold season: %.1fW (Z %+.2f)"
          % (abs(peak), zc_lon.max()))
    print("  baseline cross longitude: %.1fW" % abs(BASELINE_CENTER[1]))
    print("  east-west spread across longitude bands: %.2f" % np.ptp(zc_lon))
    print("  north-south spread across latitude bands (block 2): %.2f"
          % np.ptp([Z[np.ix_(clat == la, cold_sel)].mean() for la in sorted(set(clat))]))

    # rank of the single cell nearest the baseline centre, among all 240
    d2 = (clat - BASELINE_CENTER[0]) ** 2 + (clon - BASELINE_CENTER[1]) ** 2
    ci = int(d2.argmin())
    print("\n  nearest cell to the baseline centre: %.1fN %.1fW (cell %d)"
          % (clat[ci], abs(clon[ci]), ci))
    cold_cell = Z[:, cold_sel].mean(axis=1)
    rank = int((cold_cell < cold_cell[ci]).sum())
    print("  its cold-season Z %+.2f ranks %d of %d (percentile %.1f)"
          % (cold_cell[ci], rank + 1, len(centers), 100.0 * rank / len(centers)))
    print("  domain median cold-season Z %+.2f" % np.median(cold_cell))
    print("  -> if this percentile is high, the centroid is an outlier LOCATION,")
    print("     which is a different claim from the cross being too wide.")

    # ---- 2c. two-dimensional structure ----
    # Blocks 2 and 2b average over rows and columns. If the cyclonic maximum
    # is a tilted band (the winter storm track runs SW-NE out of the Rockies
    # lee), both marginals smear it and neither predicts the baseline cell.
    # This block looks at the field itself.
    print("\n" + "=" * 68)
    print("2c. TWO-DIMENSIONAL STRUCTURE OF COLD-SEASON Z")
    print("=" * 68)

    ordr = np.argsort(cold_cell)[::-1]
    print("  15 most cyclonic cells (cold season):")
    print("%6s%9s%9s%10s%8s" % ("rank", "lat", "lon", "Z", "base?"))
    for r, i in enumerate(ordr[:15]):
        mark = "  <<<" if i == ci else ""
        print("%6d%8.1fN%8.1fW%10.2f%8s"
              % (r + 1, clat[i], abs(clon[i]), cold_cell[i], mark))

    top = ordr[:24]          # top decile of 240
    print("\n  top-decile (24 cells) centroid: %.1fN %.1fW"
          % (clat[top].mean(), abs(clon[top].mean())))
    print("  baseline cell (%.1fN %.1fW) is in the top decile: %s"
          % (clat[ci], abs(clon[ci]), ci in set(top.tolist())))

    # orientation of the top-decile cloud: principal axis of the scatter
    if len(top) > 2:
        x = clon[top] - clon[top].mean()
        y = clat[top] - clat[top].mean()
        cov = np.cov(np.vstack([x, y]))
        w, v = np.linalg.eigh(cov)
        ax1 = v[:, np.argmax(w)]
        tilt = np.degrees(np.arctan2(ax1[1], ax1[0]))
        tilt = (tilt + 90.0) % 180.0 - 90.0
        elong = np.sqrt(max(w) / max(min(w), 1e-9))
        print("  principal axis tilt %+.0f deg from zonal "
              "(+ = SW-NE), elongation %.2f" % (tilt, elong))
        print("  a tilt near +30 to +50 with elongation > 1.5 is the")
        print("  storm-track signature; near 0 or elongation ~1 is not.")

    print("\n  cold-season Z on the cell grid (rows = lat N, cols = lon W):")
    lats_s = np.array(sorted(set(clat)))[::-1]
    lons_s = np.array(sorted(set(clon)))
    show = lons_s[::2]        # every other column, to fit the width
    print("%7s" % "" + "".join("%7.0f" % abs(l) for l in show))
    for la in lats_s:
        row = "%6.1fN" % la
        for lo2 in show:
            m = (clat == la) & (clon == lo2)
            row += "%7.1f" % cold_cell[m][0] if m.any() else "%7s" % "."
        print(row)
    print("  (every other longitude column shown)")

    # ---- 3. interpolation control ----
    print("\n" + "=" * 68)
    print("3. INTERPOLATION CONTROL")
    print("   baseline (39.5,-98.5) is interpolated; the node (40.0,-97.5) is")
    print("   not. A large gap here means part of the effect is a sampling")
    print("   artifact rather than geography.")
    print("=" * 68)
    d = z_base - z_node
    print("  mean  Z  interpolated %.3f   on node %.3f   diff %+.3f"
          % (z_base.mean(), z_node.mean(), d.mean()))
    print("  std   Z  interpolated %.3f   on node %.3f   ratio %.3f"
          % (z_base.std(), z_node.std(), z_base.std() / z_node.std()))
    print("  correlation of the two series  r = %.4f"
          % np.corrcoef(z_base, z_node)[0, 1])
    print("  sign disagreement on %.1f%% of days"
          % (100.0 * np.mean(np.sign(z_base) != np.sign(z_node))))
    print("  cold-season percentile gap (base - node): %+.1f points"
          % np.nanmean(pct_base[[m - 1 for m in COLD]]
                       - pct_node[[m - 1 for m in COLD]]))

    # ---- 4. sign fractions, the quantity the families reflect ----
    print("\n" + "=" * 68)
    print("4. FRACTION OF DAYS WITH CYCLONIC Z (> 0)")
    print("=" * 68)
    print("%7s%12s%12s%12s" % ("month", "baseline", "node ctrl", "local med"))
    for mi in range(12):
        sel = month == (mi + 1)
        if not sel.any():
            continue
        fb = 100.0 * np.mean(z_base[sel] > 0)
        fn = 100.0 * np.mean(z_node[sel] > 0)
        fl = np.median(100.0 * np.mean(Z[:, sel] > 0, axis=1))
        print("%7d%12.1f%12.1f%12.1f" % (mi + 1, fb, fn, fl))

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    ax = axes[0]
    mon = np.arange(1, 13)
    q = np.full((12, 3), np.nan)
    bb = np.full(12, np.nan); nn = np.full(12, np.nan)
    for mi in range(12):
        sel = month == (mi + 1)
        if not sel.any():
            continue
        loc = Z[:, sel].mean(axis=1)
        q[mi] = np.percentile(loc, [25, 50, 75])
        bb[mi] = z_base[sel].mean(); nn[mi] = z_node[sel].mean()
    ax.fill_between(mon, q[:, 0], q[:, 2], color=C_LOCAL, alpha=0.30,
                    linewidth=0, zorder=2)
    ax.plot(mon, q[:, 1], color=C_LOCAL, linewidth=2.0, marker="o",
            markersize=3.6, markeredgecolor="white", markeredgewidth=0.5,
            zorder=4)
    ax.plot(mon, bb, color=C_BASE, linewidth=1.6, linestyle=(0, (5, 2)),
            zorder=5)
    ax.plot(mon, nn, color=C_NODE, linewidth=1.2, linestyle=(0, (1, 1.6)),
            zorder=5)
    ax.axhline(0, color="0.45", linewidth=0.9, zorder=1)
    ax.set_xticks(mon); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_ylabel("vorticity term Z (hPa per unit)")
    ax.set_title("(a) Seasonal cycle of Z", fontsize=11, loc="left", pad=8)
    ax.grid(alpha=0.2, linewidth=0.4, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    lats = np.array(sorted(set(clat)))
    zc = np.array([Z[np.ix_(clat == la, cold_sel)].mean() for la in lats])
    zw = np.array([Z[np.ix_(clat == la, warm_sel)].mean() for la in lats])
    ax.plot(zc, lats, color="#3E7CB1", linewidth=2.0, marker="o",
            markersize=4.0, markeredgecolor="white", markeredgewidth=0.5,
            label="cold season (NDJFMA)")
    ax.plot(zw, lats, color="#D2703F", linewidth=2.0, marker="s",
            markersize=4.0, markeredgecolor="white", markeredgewidth=0.5,
            label="warm season (MJJASO)")
    ax.axvline(0, color="0.45", linewidth=0.9, zorder=1)
    ax.axhline(BASELINE_CENTER[0], color=C_BASE, linewidth=1.0,
               linestyle=(0, (5, 2)), zorder=1)
    ax.annotate("baseline cross centre",
                xy=(ax.get_xlim()[0], BASELINE_CENTER[0]),
                xytext=(3, 3), textcoords="offset points",
                fontsize=7.5, style="italic", color=C_BASE)
    ax.set_xlabel("mean vorticity term Z")
    ax.set_ylabel("latitude of local cross (deg N)")
    ax.set_title("(b) Z by cross latitude", fontsize=11, loc="left", pad=8)
    ax.grid(alpha=0.2, linewidth=0.4, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="best")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = [
        Line2D([], [], color=C_LOCAL, linewidth=2.0, marker="o", markersize=3.6),
        plt.Rectangle((0, 0), 1, 1, fc=C_LOCAL, alpha=0.30, ec="none"),
        Line2D([], [], color=C_BASE, linewidth=1.6, linestyle=(0, (5, 2))),
        Line2D([], [], color=C_NODE, linewidth=1.2, linestyle=(0, (1, 1.6))),
    ]
    fig.legend(handles,
               ["local crosses, median of %d" % len(centers),
                "interquartile range across crosses",
                "baseline (39.5N, 98.5W)",
                "baseline on grid node (control)"],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    save_figure(fig, FIGDIR, OUT)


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
