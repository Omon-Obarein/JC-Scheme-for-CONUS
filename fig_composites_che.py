#!/usr/bin/env python3
r"""fig_composites_che.py

Composite MSLP anomaly fields for the main JC types (manuscript Figures 7
and 8) in the CHE house style. The compositing is copied unchanged from
fig_composites_manuscript.py: one row per cross (the Baseline, then the
Adaptation A cells nearest the requested points, then the requested
Adaptation B regional crosses at their area-weighted RCC centroids), one
column per type, each
panel the mean field on the days that cross assigned the type minus the
seasonal mean, all rows on one colour scale (default limit from the data,
interval limit/8).

Look (see che_maps.py): Albers equal-area conic projection (EPSG:5070)
cropped to the largest rectangle inside the projected domain, the US
outline (us_outline.geojson, smoothed) drawn heavier than other borders,
dotted parallels (30, 40, 50N) and meridians (120, 100, 80W) with their
labels on the first column, configuration names in bold,
Times serif, full black frame, navy (low) to
orange (high) scale with lightness even on both sides, thin gray contours
every second level and a darker zero line, country outlines drawn from
na_countries.geojson (no cartopy), 180 mm wide, PDF + SVG + PNG.

Usage (Anaconda Prompt, from the codes folder):
    python fig_composites_che.py --season DJF
    python fig_composites_che.py --season JJA --vmax 14
    python fig_composites_che.py --season DJF --b-zones ""   (no B rows)
    python fig_composites_che.py --season DJF --states --no-show
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm
from classify_configurations import (MSLP_GLOB, RESULTS, BASELINE_CENTER,
                                     OFFSETS, TYPE_NAMES)

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "fig_composites_che"

DEFAULT_TYPES = "A,C,N,E,S,W"
# Chosen from the richness grid: each passes the >=16 type criterion in every
# season, and together they span the domain west to east.
DEFAULT_CELLS = "42.5,-115;40,-100;32.5,-85"
# Adaptation B rows: one western and one eastern regional cross
DEFAULT_B = "Western,Southeast"

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11], "COLD": [11, 12, 1, 2, 3, 4],
           "WARM": [5, 6, 7, 8, 9, 10], "ALL": list(range(1, 13))}

# how far from the cross to look for the composite's extremum, in degrees
SEARCH_LAT, SEARCH_LON = 20.0, 25.0


def to_hpa(da):
    m = float(da.isel(time=0).mean())
    if m > 5000:
        print("  values look like Pa (mean %.0f), converting to hPa" % m)
        return da / 100.0
    return da


def open_mslp(pattern):
    """All yearly files, one at a time (no dask needed)."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit("no MSLP files match %s" % pattern)
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
            parts.append(ds[var].load())
    return xr.concat(parts, dim="time").sortby("time")


def composites(fld, codes, sel, types):
    """Anomaly composites from the seasonal mean, for one code series."""
    sub = fld[sel]
    clim = sub.mean(axis=0)
    c = np.asarray(codes)[sel]
    out, counts = [], []
    for t in types:
        m = c == t
        counts.append(int(m.sum()))
        out.append(sub[m].mean(axis=0) - clim if m.any()
                   else np.full(clim.shape, np.nan))
    return np.array(out), counts


def extremum_offset(Z, lat, lon, centre, want_max, extent):
    """Distance from the cross to the composite's local extremum, searched
    within SEARCH_LAT/SEARCH_LON of the cross and inside the plotted
    extent."""
    psi, lam = centre
    ml = (np.abs(lat - psi) <= SEARCH_LAT) & (lat >= extent[2]) & (lat <= extent[3])
    mn = (np.abs(lon - lam) <= SEARCH_LON) & (lon >= extent[0]) & (lon <= extent[1])
    if not ml.any() or not mn.any():
        return np.nan, np.nan, np.nan
    sub = Z[np.ix_(ml, mn)]
    if np.all(~np.isfinite(sub)):
        return np.nan, np.nan, np.nan
    f = np.nanargmax if want_max else np.nanargmin
    j, i = np.unravel_index(f(sub), sub.shape)
    elat = lat[ml][j]
    elon = lon[mn][i]
    dy = (elat - psi) * 111.0
    dx = (elon - lam) * 111.0 * np.cos(np.deg2rad(0.5 * (elat + psi)))
    return float(np.hypot(dx, dy)), float(elat), float(elon)


def deg(v, axis):
    if axis == "x":
        return "%d\u00b0%s" % (abs(v), "W" if v < 0 else "E")
    return "%d\u00b0%s" % (abs(v), "N" if v >= 0 else "S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="DJF", choices=sorted(SEASONS))
    ap.add_argument("--types", default=DEFAULT_TYPES,
                    help="comma-separated type names, e.g. A,C,N,E,S,W")
    ap.add_argument("--cells", default=DEFAULT_CELLS,
                    help="semicolon-separated lat,lon of Adaptation A cells; "
                         "the nearest cell to each is used")
    ap.add_argument("--b-zones", default=DEFAULT_B,
                    help="comma-separated NOAA RCC regions whose Adaptation B "
                         "cross gets a row; empty for none")
    ap.add_argument("--no-baseline", dest="baseline", action="store_false",
                    help="omit the baseline row")
    ap.add_argument("--extent", nargs=4, type=float, default=None,
                    metavar=("W", "E", "S", "N"),
                    help="map extent; default is the full analysis domain")
    ap.add_argument("--states", action="store_true", help="add US state lines")
    ap.add_argument("--stencil", action="store_true",
                    help="mark the 16 stencil points as well as the centre")
    ap.add_argument("--vmax", type=float, default=None,
                    help="symmetric colour limit in hPa; default from the data")
    ap.add_argument("--mslp-glob", default=MSLP_GLOB)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--letter", default=None,
                    help="panel letter at the top left; default a for DJF, "
                         "b for JJA, none otherwise ('' to omit)")
    args = ap.parse_args()
    results = Path(args.results)
    codes_dir = Path(args.codes)

    names = [s.strip() for s in args.types.split(",") if s.strip()]
    try:
        types = [TYPE_NAMES.index(s) for s in names]
    except ValueError as exc:
        raise SystemExit("unknown type name: %s\nvalid: %s"
                         % (exc, ", ".join(TYPE_NAMES)))

    print("opening 2.5-deg MSLP ...")
    da = to_hpa(open_mslp(args.mslp_glob))
    lat = np.asarray(da.lat.values, dtype=float)
    lon = np.asarray(da.lon.values, dtype=float)
    fld = da.values.astype(np.float32)
    mon = da["time"].dt.month.values
    sel = np.isin(mon, SEASONS[args.season])
    print("season %s: %d days" % (args.season, sel.sum()))

    base = xr.open_dataarray(results / "labels_baseline.nc")
    A = xr.open_dataarray(results / "labels_adapt_A.nc")
    if base.sizes["time"] != da.sizes["time"] or not np.array_equal(
            base.time.values.astype("datetime64[D]"),
            da.time.values.astype("datetime64[D]")):
        raise SystemExit("MSLP days and label days do not match")
    clat = np.asarray(A.cell_lat.values, dtype=float)
    clon = np.asarray(A.cell_lon.values, dtype=float)

    flags = {}
    try:
        from cell_mask import cell_keep
        for s in ("DJF", "MAM", "JJA", "SON"):
            flags[s] = cell_keep(A, "richness", s)[0]
    except Exception as exc:
        print("  cell_mask unavailable (%s); applicability not reported"
              % type(exc).__name__)

    rows = []
    if args.baseline:
        rows.append(("Baseline\n(%.1f\u00b0N, %.1f\u00b0W)"
                     % (BASELINE_CENTER[0], abs(BASELINE_CENTER[1])),
                     np.asarray(base.values), BASELINE_CENTER))
    for spec in [s for s in args.cells.split(";") if s.strip()]:
        la, lo = [float(x) for x in spec.split(",")]
        k = int(np.argmin((clat - la) ** 2 + (clon - lo) ** 2))
        note = ""
        if flags:
            bad = [s for s in ("DJF", "MAM", "JJA", "SON") if not flags[s][k]]
            note = "  FLAGGED in %s" % ",".join(bad) if bad else "  passes all seasons"
        print("  cell %.1fN %.1fW%s" % (clat[k], abs(clon[k]), note))
        rows.append(("A-cell\n(%.1f\u00b0N, %.1f\u00b0W)"
                     % (clat[k], abs(clon[k])),
                     A.values[k], (float(clat[k]), float(clon[k]))))

    bz = [z.strip() for z in args.b_zones.split(",") if z.strip()]
    if bz:
        B = xr.open_dataarray(results / "labels_adapt_B.nc")
        if not np.array_equal(B.time.values, base.time.values):
            raise SystemExit("Adaptation B days and Baseline days differ")
        zones = [str(z) for z in B.zone.values]
        for z in bz:
            if z not in zones:
                raise SystemExit("unknown RCC region %s\nvalid: %s"
                                 % (z, ", ".join(zones)))
            k = zones.index(z)
            zla = float(B.zone_lat.values[k])
            zlo = float(B.zone_lon.values[k])
            print("  Adaptation B %s cross %.2fN %.2fW" % (z, zla, abs(zlo)))
            rows.append(("B-reg\n%s\n(%.1f\u00b0N, %.1f\u00b0W)"
                         % (z, zla, abs(zlo)), np.asarray(B.values[k]),
                         (zla, zlo)))

    print("compositing %d rows ..." % len(rows))
    comps, counts = [], []
    for _, codes, _ in rows:
        c, n = composites(fld, codes, sel, types)
        comps.append(c)
        counts.append(n)

    vmax = args.vmax
    if vmax is None:
        vmax = float(np.nanmax([np.nanmax(np.abs(c)) for c in comps]))
        vmax = float(np.ceil(vmax / 2.0) * 2.0)
    step = max(vmax / 8.0, 0.5)
    levels = np.arange(-vmax, vmax + 1e-9, step)
    print("colour scale: +/- %.1f hPa, interval %.2f" % (vmax, step))

    extent = (list(args.extent) if args.extent
              else [lon.min(), lon.max(), lat.min(), lat.max()])

    # ---------------- figure ----------------
    plt = cm.style(7.0)
    cmap = cm.colormaps()["pressure"]
    nrow, ncol = len(rows), len(types)
    # Albers equal-area conic (EPSG:5070), cropped to the largest rectangle
    # inside the projected domain so that no panel has empty corners
    xlim, ylim = cm.inscribed_limits(extent)
    aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    W = 180.0
    left, right, gap, rgap = 14.5, 1.2, 1.6, 2.4          # mm
    top, below, cbar_h, bot = 5.0, 8.0, 2.4, 7.0           # mm
    pw = (W - left - right - (ncol - 1) * gap) / ncol
    ph = pw / aspect
    H = top + nrow * ph + (nrow - 1) * rgap + below + cbar_h + bot
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))

    LO, LA = np.meshgrid(lon, lat)
    X, Y = cm.albers().transform(LO, LA)
    lines = [l for l in levels[::2] if abs(l) > 1e-9]
    # degree labels where parallels meet the left frame and meridians the
    # bottom frame
    GLATS, GLONS = (30, 40, 50), (-120, -100, -80)
    yt, xt = cm.edge_ticks(xlim, ylim, lats=GLATS, lons=GLONS)
    countries = codes_dir / "na_countries.geojson"
    USA = ("United States of America",)
    # a smoothed outline of the lower 48 reads better than the full coast
    us_file = codes_dir / "us_outline.geojson"
    if not us_file.exists():
        us_file = countries
    cf = None
    for r, (label, _, centre) in enumerate(rows):
        for c, t in enumerate(types):
            x0 = left + c * (pw + gap)
            y0 = H - top - (r + 1) * ph - r * rgap
            ax = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H])
            Z = comps[r][c]
            cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap,
                             extend="both", zorder=1)
            ax.contour(X, Y, Z, levels=lines, colors="#5A5A5A",
                       linewidths=0.3, zorder=2)
            ax.contour(X, Y, Z, levels=[0], colors="#4A4A4A",
                       linewidths=0.5, zorder=3)
            # other countries thin and gray, the US outline heavier and black
            cm.draw_lines(ax, countries, color="#6A6A6A", lw=0.3, zorder=4,
                          skip=USA)
            if args.states:
                cm.draw_lines(ax, codes_dir / "us_states.json",
                              color="#8C8C8C", lw=0.2, zorder=4,
                              skip=("Alaska", "Hawaii", "Puerto Rico"))
            cm.draw_lines(ax, us_file, color=cm.INK, lw=0.8, zorder=5,
                          only=USA)
            cm.draw_graticule(ax, GLATS, GLONS)
            if args.stencil:
                sx, sy = cm.albers().transform(centre[1] + OFFSETS[:, 1],
                                               centre[0] + OFFSETS[:, 0])
                ax.scatter(sx, sy, s=2.0, color="#262626", linewidths=0,
                           zorder=5)
            cx, cy_ = cm.albers().transform(centre[1], centre[0])
            ax.plot(cx, cy_, marker="+", color=cm.INK, markersize=5.5,
                    markeredgewidth=1.1, zorder=6)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            if c == 0:
                # ticks and labels on the first column only
                ax.set_xticks([v for v, _ in xt])
                ax.set_yticks([v for v, _ in yt])
                # every second longitude labelled, so the labels do not touch
                ax.set_xticklabels([deg(v, "x") if k % 2 == 0 else ""
                                    for k, (_, v) in enumerate(xt)]
                                   if r == nrow - 1 else [])
                ax.set_yticklabels([deg(v, "y") for _, v in yt])
                ax.tick_params(labelsize=6.0, length=2.2, width=0.6,
                               pad=1.5)
            else:
                ax.set_xticks([])
                ax.set_yticks([])
            if r == 0:
                ax.text(0.5, 1.06, TYPE_NAMES[t], transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=9,
                        fontweight="bold")
            ax.text(0.03, 0.05, "n = %s" % "{:,}".format(counts[r][c]),
                    transform=ax.transAxes, fontsize=5.8, zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.7))
        # row label: configuration name in bold, the rest regular, one
        # rotated line each from left to right
        y = H - top - (r + 0.5) * ph - r * rgap
        line_mm = 5.8 * 1.15 * 25.4 / 72.0
        for k, part in enumerate(label.split("\n")):
            fig.text((1.0 + k * line_mm) / W, y / H, part, rotation=90,
                     va="center", ha="left", fontsize=5.8,
                     fontweight="bold" if k == 0 else "normal")

    letter = args.letter
    if letter is None:
        letter = {"DJF": "a", "JJA": "b"}.get(args.season, "")
    if letter:
        fig.text(1.0 / W, (H - 0.8) / H, "(%s)" % letter, ha="left",
                 va="top", fontsize=10, fontweight="bold")

    cw = 0.46 * W
    cy = bot
    cax = fig.add_axes([(left + (W - left - right - cw) / 2) / W, cy / H,
                        cw / W, cbar_h / H])
    cm.colorbar(fig, cax, cf, levels[::2],
                "MSLP anomaly from the %s mean (hPa)" % args.season, "both",
                size=7.0)

    stem = "%s_%s" % (OUT, args.season)
    cm.save(fig, args.figdir, stem, not args.no_show, args.png_dpi)

    print("\n" + "=" * 78)
    print("COMPOSITE AMPLITUDE AND WHERE THE SYSTEM SITS")
    print("  'A' must be positive on its own cross and 'C' negative, in every")
    print("  row. 'offset' is the distance from the cross to the composite's")
    print("  extremum: small means the cross is detecting a system centred on")
    print("  itself. Both columns are meaningful for A and C only; a")
    print("  directional type's signature is the gradient, not the centre.")
    print("=" * 78)
    for r, (label, _, centre) in enumerate(rows):
        print("\n%s at %.1fN %.1fW"
              % (" ".join(label.split("\n")[:-1]), centre[0],
                 abs(centre[1])))
        print("  %-5s%9s%12s%11s%18s"
              % ("type", "n", "centre hPa", "offset km", "extremum at"))
        for c, t in enumerate(types):
            Z = comps[r][c]
            ic = (int(np.argmin(np.abs(lat - centre[0]))),
                  int(np.argmin(np.abs(lon - centre[1]))))
            want_max = TYPE_NAMES[t].startswith("A")
            d, elat, elon = extremum_offset(Z, lat, lon, centre,
                                            want_max, extent)
            print("  %-5s%9d%12.2f%11.0f%13.1fN %.1fW"
                  % (TYPE_NAMES[t], counts[r][c], Z[ic], d, elat, abs(elon)))


if __name__ == "__main__":
    main()
