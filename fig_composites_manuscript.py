#!/usr/bin/env python3
"""Composite MSLP anomaly fields for the main JC types: manuscript figure.

One row per cross, all in absolute coordinates with the CONUS boundary drawn,
columns by weather type. The baseline cross is the top row; the rest are
individual Adaptation A cells.

Why this design rather than a pooled Adaptation A composite. Pooling the 240
cells in absolute coordinates averages a high over Arizona against a high over
Maine and returns a smeared field, and pooling them in a cell-relative frame
cannot carry a geographic boundary and is damped by averaging cells whose
systems differ in amplitude and whose JC coefficients differ with latitude. A
small number of named cells avoids both problems and shows the thing that
matters: the same type label at different cells corresponds to systems centred
in different places, which is the argument for classifying per cell.

All three configurations call the same classify() function and differ only in
where the cross sits, so the sign convention is a property of the code and is
verified once. An 'A' composite must show a positive anomaly on its own cross
and 'C' a negative one, in every row.

Fields are anomalies from the seasonal mean, so every row shares one colour
scale and the rows are directly comparable.

    python fig_composites_manuscript.py --season DJF
    python fig_composites_manuscript.py --season JJA --extent -135 -60 20 55
    python fig_composites_manuscript.py --cells "45,-120;37.5,-95" --no-baseline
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

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    HAVE_CARTOPY = False

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "fig_composites"

DEFAULT_TYPES = "A,C,N,E,S,W"
# Chosen from the richness grid: each passes the >=16 type criterion in every
# season, and together they span the domain west to east.
DEFAULT_CELLS = "42.5,-115;40,-100;32.5,-85"

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11], "COLD": [11, 12, 1, 2, 3, 4],
           "WARM": [5, 6, 7, 8, 9, 10], "ALL": list(range(1, 13))}

# how far from the cross to look for the composite's extremum, in degrees
SEARCH_LAT, SEARCH_LON = 20.0, 25.0

# Diverging: two hues with a neutral midpoint, no hue at the centre.
# RdBu_r is the field convention for pressure anomaly (red high, blue low).
CMAP = "RdBu_r"


def to_hpa(da):
    m = float(da.isel(time=0).mean())
    if m > 5000:
        print("  values look like Pa (mean %.0f), converting to hPa" % m)
        return da / 100.0
    return da


def add_geo(ax, extent, scale, states):
    """Coastline, borders and optionally states, defensively.

    Natural Earth data downloads on first use, so a failure must not take the
    figure with it.
    """
    try:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    except Exception as exc:
        print("  set_extent failed (%s)" % type(exc).__name__)
    for feat, lw, ec in (("COASTLINE", 0.5, "0.25"), ("BORDERS", 0.4, "0.40")):
        try:
            ax.add_feature(getattr(cfeature, feat).with_scale(scale),
                           linewidth=lw, edgecolor=ec, facecolor="none", zorder=4)
        except Exception as exc:
            print("  %s at %s failed (%s); drawn without it"
                  % (feat, scale, type(exc).__name__))
    if states:
        try:
            ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.2,
                           edgecolor="0.62", facecolor="none", zorder=4)
        except Exception as exc:
            print("  STATES failed (%s)" % type(exc).__name__)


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
    """Distance from the cross to the composite's local extremum.

    Searched within SEARCH_LAT/SEARCH_LON of the cross so an unrelated
    extremum at the far edge is not picked up, and clipped to the plotted
    extent so the table never names a place the figure does not show.
    """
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
    elat = lat[ml][j]; elon = lon[mn][i]
    dy = (elat - psi) * 111.0
    dx = (elon - lam) * 111.0 * np.cos(np.deg2rad(0.5 * (elat + psi)))
    return float(np.hypot(dx, dy)), float(elat), float(elon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="DJF", choices=sorted(SEASONS))
    ap.add_argument("--types", default=DEFAULT_TYPES,
                    help="comma-separated type names, e.g. A,C,N,E,S,W")
    ap.add_argument("--cells", default=DEFAULT_CELLS,
                    help="semicolon-separated lat,lon of Adaptation A cells; "
                         "the nearest cell to each is used")
    ap.add_argument("--no-baseline", dest="baseline", action="store_false",
                    help="omit the baseline row")
    ap.add_argument("--extent", nargs=4, type=float, default=None,
                    metavar=("W", "E", "S", "N"),
                    help="map extent, e.g. --extent -135 -60 20 55; "
                         "default is the full analysis domain")
    ap.add_argument("--scale", default="110m", choices=["110m", "50m"],
                    help="Natural Earth resolution; 50m downloads if not cached")
    ap.add_argument("--states", action="store_true", help="add US state lines")
    ap.add_argument("--stencil", action="store_true",
                    help="mark the 16 stencil points as well as the centre")
    ap.add_argument("--vmax", type=float, default=None,
                    help="symmetric colour limit in hPa; default from the data")
    ap.add_argument("--colwidth", type=float, default=1.75,
                    help="panel width in inches")
    args = ap.parse_args()
    FIGDIR.mkdir(parents=True, exist_ok=True)

    names = [s.strip() for s in args.types.split(",") if s.strip()]
    try:
        types = [TYPE_NAMES.index(s) for s in names]
    except ValueError as exc:
        raise SystemExit("unknown type name: %s\nvalid: %s"
                         % (exc, ", ".join(TYPE_NAMES)))

    if not HAVE_CARTOPY:
        print("cartopy not available: maps drawn without the CONUS boundary")

    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = to_hpa(ds[var]).load()
    lat = np.asarray(da.lat.values, dtype=float)
    lon = np.asarray(da.lon.values, dtype=float)
    fld = da.values.astype(np.float32)

    mon = da["time"].dt.month.values
    sel = np.isin(mon, SEASONS[args.season])
    print("season %s: %d days" % (args.season, sel.sum()))

    base = xr.open_dataarray(RESULTS / "labels_baseline.nc")
    A = xr.open_dataarray(RESULTS / "labels_adapt_A.nc")
    clat = np.asarray(A.cell_lat.values, dtype=float)
    clon = np.asarray(A.cell_lon.values, dtype=float)

    # applicability of each requested cell, reported rather than enforced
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
        rows.append(("Baseline\n%.1fN %.1fW"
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
        rows.append(("Adaptation A\n%.1fN %.1fW" % (clat[k], abs(clon[k])),
                     A.values[k], (float(clat[k]), float(clon[k]))))

    print("compositing %d rows ..." % len(rows))
    comps, counts = [], []
    for _, codes, _ in rows:
        c, n = composites(fld, codes, sel, types)
        comps.append(c); counts.append(n)

    vmax = args.vmax
    if vmax is None:
        vmax = float(np.nanmax([np.nanmax(np.abs(c)) for c in comps]))
        vmax = float(np.ceil(vmax / 2.0) * 2.0)
    step = max(vmax / 8.0, 0.5)
    levels = np.arange(-vmax, vmax + 1e-9, step)
    print("colour scale: +/- %.1f hPa, interval %.2f" % (vmax, step))

    extent = (list(args.extent) if args.extent
              else [lon.min(), lon.max(), lat.min(), lat.max()])

    # Equal degree aspect fixes each panel's height from its width, so the
    # figure height is derived from that geometry rather than guessed.
    nrow, ncol = len(rows), len(types)
    aspect = (extent[1] - extent[0]) / (extent[3] - extent[2])
    LEFT, RIGHT, WSPACE, HSPACE_IN = 0.062, 0.985, 0.08, 0.26
    TOP_IN, BOT_IN = 0.28, 0.85
    fig_w = args.colwidth * ncol
    panel_w = fig_w * (RIGHT - LEFT) / (ncol + WSPACE * (ncol - 1))
    panel_h = panel_w / aspect
    fig_h = nrow * panel_h + (nrow - 1) * HSPACE_IN + TOP_IN + BOT_IN

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(nrow, ncol, wspace=WSPACE, hspace=HSPACE_IN / panel_h,
                          left=LEFT, right=RIGHT,
                          top=1.0 - TOP_IN / fig_h, bottom=BOT_IN / fig_h)

    X, Y = np.meshgrid(lon, lat)
    lines = [l for l in levels[::2] if abs(l) > 1e-9]
    cf = None
    for r, (label, _, centre) in enumerate(rows):
        for c, t in enumerate(types):
            kw = {"projection": ccrs.PlateCarree()} if HAVE_CARTOPY else {}
            ax = fig.add_subplot(gs[r, c], **kw)
            Z = comps[r][c]
            cf = ax.contourf(X, Y, Z, levels=levels, cmap=CMAP,
                             extend="both", zorder=1)
            ax.contour(X, Y, Z, levels=lines, colors="0.30",
                       linewidths=0.35, zorder=2)
            ax.contour(X, Y, Z, levels=[0], colors="0.25",
                       linewidths=0.7, zorder=3)
            if HAVE_CARTOPY:
                add_geo(ax, extent, args.scale, args.states)
            else:
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
                ax.set_aspect("equal")

            tk = {"transform": ccrs.PlateCarree()} if HAVE_CARTOPY else {}
            if args.stencil:
                ax.scatter(centre[1] + OFFSETS[:, 1], centre[0] + OFFSETS[:, 0],
                           s=2.5, color="0.15", linewidths=0, zorder=5, **tk)
            ax.plot(centre[1], centre[0], marker="+", color="0.10",
                    markersize=6, markeredgewidth=1.2, zorder=6, **tk)

            if r == 0:
                ax.set_title(TYPE_NAMES[t], fontsize=10, pad=4)
            ax.text(0.03, 0.05, "n = %s" % "{:,}".format(counts[r][c]),
                    transform=ax.transAxes, fontsize=6.5, color="0.15",
                    zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.65, pad=1.0))
            set_ticks(ax, left=(c == 0), bottom=(r == nrow - 1))

        y = 1.0 - (TOP_IN + (r + 0.5) * panel_h + r * HSPACE_IN) / fig_h
        fig.text(0.008, y, label, rotation=90, va="center", ha="center",
                 fontsize=8)

    cax = fig.add_axes([0.32, 0.30 / fig_h, 0.38, 0.09 / fig_h])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels[::2])
    cb.set_label("MSLP anomaly from the %s mean (hPa)" % args.season, fontsize=8)
    cb.ax.tick_params(labelsize=7)

    stem = "%s_%s" % (OUT, args.season)
    save_figure(fig, FIGDIR, stem)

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
              % (label.split("\n")[0], centre[0], abs(centre[1])))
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


def set_ticks(ax, left, bottom):
    xt, yt = [-120, -100, -80], [25, 35, 45]
    if HAVE_CARTOPY:
        try:
            ax.set_xticks(xt, crs=ccrs.PlateCarree())
            ax.set_yticks(yt, crs=ccrs.PlateCarree())
            from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
            ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f"))
            ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f"))
        except Exception:
            pass
    else:
        ax.set_xticks(xt); ax.set_yticks(yt)
    ax.tick_params(labelsize=6.5, length=2)
    if not left:
        ax.set_yticklabels([])
    if not bottom:
        ax.set_xticklabels([])


def save_figure(fig, figdir, stem):
    """Save PNG and PDF, tolerating a Windows file lock on either."""
    from datetime import datetime
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        target = figdir / ("%s.%s" % (stem, ext))
        try:
            fig.savefig(target, bbox_inches="tight", **kw)
            print("wrote %s" % target)
        except PermissionError:
            alt = figdir / ("%s_%s.%s"
                            % (stem, datetime.now().strftime("%H%M%S"), ext))
            try:
                fig.savefig(alt, bbox_inches="tight", **kw)
                print("  %s was locked; wrote %s instead" % (target.name, alt))
            except PermissionError:
                print("  could not write %s: %s is not writable"
                      % (ext.upper(), figdir))


if __name__ == "__main__":
    main()
