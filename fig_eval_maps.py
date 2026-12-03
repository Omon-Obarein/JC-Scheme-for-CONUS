#!/usr/bin/env python3
r"""fig_eval_maps.py

Figures for the JC-CONUS evaluation (outputs of evaluate_jc_fast.py), in the
style of the CONUS basin maps: Albers equal-area (EPSG:5070) coordinates,
state lines, serif type, black frame, scale bar, 180 mm wide.

  fig_eval_SS        skill score: columns (a) Baseline, (b) Adaptation A,
                     (c) Adaptation B; rows DJF, MAM, JJA, SON
  fig_eval_omega2    omega squared, same layout
  fig_eval_dSS       skill differences: (a) A - Baseline, (b) B - Baseline,
                     (c) A - B; only cells significant after FDR are
                     coloured; dots mark 0.25 deg cells whose parent 2.5 deg
                     cell fails the richness test in that season
  fig_eval_regions   median skill score by NOAA RCC region (bar chart)

Files for a run other than eval_0p25 get a suffix (e.g. _wetday_0p25).
Colour bars give the unit only; the rest belongs in the caption. Lines on the
maps: state boundaries (grey), NOAA RCC regions (black) and the dashed
33.75N parallel, the northern edge of the 2.5 deg cells centred south of
33.5N. Needs us_states.json and rcc_regions.geojson in the codes folder and
pyproj (installed with cartopy or geopandas).

Usage (Anaconda Prompt, from the codes folder):
    python fig_eval_maps.py
    python fig_eval_maps.py --eval-name eval_wetday_0p25
    python fig_eval_maps.py --eval-name eval_tmax_0p25
    python fig_eval_maps.py --eval-name eval_tmin_0p25
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import xarray as xr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import (LinearSegmentedColormap, Normalize,
                                   TwoSlopeNorm)
    from pyproj import Transformer
except ImportError as e:
    print("Missing package: %s" % e)
    sys.exit(1)

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
CODES = Path(__file__).resolve().parent
EVAL_NAME = "eval_0p25"
FIG_DIR_NAME = "figures"

SEASONS = ["DJF", "MAM", "JJA", "SON"]
CONFIGS = [("baseline", "Baseline"), ("adapt_A", "Adaptation A"),
           ("adapt_B", "Adaptation B")]
MINUS = "\u2212"
COMPARISONS = [("adapt_A", "baseline", "A %s Baseline" % MINUS),
               ("adapt_B", "baseline", "B %s Baseline" % MINUS),
               ("adapt_A", "adapt_B", "A %s B" % MINUS)]
NOT_CONUS = ("Alaska", "Hawaii", "Puerto Rico")

INK, STATE, REGION, DOT = "#000000", "#7A7A7A", "#1A1A1A", "#1E1E1E"
NODATA = "#FFFFFF"
# diverging: red (negative) - neutral - blue (positive)
DIVERGING = ["#9c1f1f", "#e34948", "#f2a39b", "#f0efec",
             "#86b6ef", "#2a78d6", "#104281"]
SEQUENTIAL = ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#256abf",
              "#104281"]
CONFIG_COLORS = {"baseline": "#8a8986", "adapt_A": "#2a78d6",
                 "adapt_B": "#eb6834"}
BAND_EDGE = 33.75
BAND_LON = (-118.6, -78.4)      # the parallel drawn from coast to coast

# map frame in EPSG:5070 metres (as in the basin maps)
XLIM = (-2420000.0, 2330000.0)
YLIM = (240000.0, 3230000.0)
MM = 1 / 25.4
DPI = 600

TO_ALBERS = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif",
                       "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "mathtext.default": "regular",
        "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0, "axes.linewidth": 0.6, "axes.edgecolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def rings_from_geojson(path, skip=()):
    """Outer and inner rings of every polygon, projected to EPSG:5070."""
    out = []
    if not path.exists():
        print("%s not found; those lines are not drawn" % path)
        return out
    for f in json.load(open(path))["features"]:
        name = f.get("properties", {}).get("name", "")
        if name in skip:
            continue
        geom = f["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" \
            else geom["coordinates"]
        for poly in polys:
            for ring in poly:
                r = np.asarray(ring, dtype=float)
                x, y = TO_ALBERS.transform(r[:, 0], r[:, 1])
                out.append(np.column_stack([x, y]))
    return out


def cell_corners(lat, lon):
    """Projected corners of the regular lat-lon cells (for pcolormesh)."""
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    la = np.concatenate([lat - dlat / 2, [lat[-1] + dlat / 2]])
    lo = np.concatenate([lon - dlon / 2, [lon[-1] + dlon / 2]])
    LO, LA = np.meshgrid(lo, la)
    return TO_ALBERS.transform(LO, LA)


def cmap(colors, under=None):
    c = LinearSegmentedColormap.from_list("m", colors, N=256)
    c.set_bad(NODATA)
    if under is not None:
        c.set_under(under)
    return c


def frame(ax, states, regions):
    ax.add_collection(LineCollection(states, colors=STATE, linewidths=0.3,
                                     zorder=6))
    ax.add_collection(LineCollection(regions, colors=REGION, linewidths=0.55,
                                     zorder=7))
    lo = np.linspace(BAND_LON[0], BAND_LON[1], 200)
    x, y = TO_ALBERS.transform(lo, np.full(lo.size, BAND_EDGE))
    ax.plot(x, y, color=INK, lw=0.6, ls=(0, (3.5, 2.0)), zorder=8)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def scale_bar(fig, ax):
    """0-250-500 km bar in a strip just below the given map, on the same
    horizontal scale, so it covers no part of any map."""
    pos = ax.get_position()
    h = 0.022
    sax = fig.add_axes([pos.x0, pos.y0 - h - 0.004, pos.width, h])
    sax.set_xlim(*XLIM)
    sax.set_ylim(0, 1)
    sax.axis("off")
    x0, x1 = XLIM[0] + 60000, XLIM[0] + 560000
    sax.plot([x0, x1], [0.85, 0.85], color=INK, lw=1.0, clip_on=False)
    for x, lab in ((x0, "0"), ((x0 + x1) / 2, "250"), (x1, "500 km")):
        sax.plot([x, x], [0.85, 0.55], color=INK, lw=0.5, clip_on=False)
        sax.text(x, 0.45, lab, ha="left" if lab.endswith("km") else "center",
                 va="top", fontsize=6.0)


def grid_axes(fig_w_mm=180.0):
    """4 rows (seasons) x 3 columns of maps, room for headers and colour bar.
    Returns the figure, the axes array and the colour-bar axes."""
    left, right, gap = 7.0, 1.0, 1.6           # mm
    top, cbar_h, bottom = 6.0, 2.6, 9.0        # mm
    pw = (fig_w_mm - left - right - 2 * gap) / 3.0
    ph = pw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    maps_h = 4 * ph + 3 * gap
    fig_h = top + maps_h + 4.5 + cbar_h + bottom
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h * MM))
    axes = np.empty((4, 3), dtype=object)
    for i in range(4):
        for j in range(3):
            x = left + j * (pw + gap)
            y = fig_h - top - (i + 1) * ph - i * gap
            axes[i, j] = fig.add_axes([x / fig_w_mm, y / fig_h,
                                       pw / fig_w_mm, ph / fig_h])
    cw = 0.42 * fig_w_mm
    cy = fig_h - top - maps_h - 4.5 - cbar_h
    cax = fig.add_axes([(left + (fig_w_mm - left - right - cw) / 2) / fig_w_mm,
                        cy / fig_h, cw / fig_w_mm, cbar_h / fig_h])
    return fig, axes, cax


def headers(fig, axes, titles):
    for j, t in enumerate(titles):
        ax = axes[0, j]
        ax.text(0.0, 1.03, "(%s)" % "abc"[j], transform=ax.transAxes,
                ha="left", va="bottom", fontsize=9, fontweight="bold")
        ax.text(0.085, 1.03, t, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7.8)
    for i, s in enumerate(SEASONS):
        axes[i, 0].text(-0.035, 0.5, s, transform=axes[i, 0].transAxes,
                        ha="right", va="center", rotation=90, fontsize=8)
    scale_bar(fig, axes[3, 0])


def colorbar(fig, cax, mesh, ticks, unit, extend):
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend=extend,
                      extendfrac=0.04)
    cb.outline.set_linewidth(0.5)
    cb.set_ticks(ticks)
    cb.set_ticklabels([("%g" % t).replace("-", MINUS) for t in ticks])
    cb.ax.tick_params(labelsize=7, width=0.5, length=2.5, pad=1.5)
    cb.set_label(unit, fontsize=7.5, labelpad=2)


def stipple(ax, masks, X, Y, season):
    """Tiny dots on every second 0.25 deg land cell whose parent 2.5 deg
    cell fails the richness test in this season."""
    land = masks["land"].values.astype(bool)
    app = masks["applicable_%s" % season].values.astype(bool)
    flag = land & ~app
    jj, ii = np.nonzero(flag)
    keep = (jj % 2 == 0) & (ii % 2 == 0)
    jj, ii = jj[keep], ii[keep]
    xc = 0.25 * (X[jj, ii] + X[jj + 1, ii] + X[jj, ii + 1] + X[jj + 1, ii + 1])
    yc = 0.25 * (Y[jj, ii] + Y[jj + 1, ii] + Y[jj, ii + 1] + Y[jj + 1, ii + 1])
    ax.scatter(xc, yc, s=0.12, c=DOT, linewidths=0, zorder=9,
               rasterized=True)


def nice_ticks(lo, hi):
    span = hi - lo
    step = 10.0 if span >= 40 else 5.0 if span >= 16 else 2.0
    first = np.ceil(lo / step) * step
    return np.arange(first, hi + 1e-9, step)


def limits(arrays, q=99, floor=2.0, step=2.0):
    v = np.concatenate([np.abs(a[np.isfinite(a)]).ravel() for a in arrays])
    top = np.percentile(v, q) if v.size else floor
    return max(floor, np.ceil(top / step) * step)


def save(fig, figdir, name, dpi):
    for ext in ("pdf", "png"):
        try:
            fig.savefig(figdir / (name + "." + ext), dpi=dpi,
                        bbox_inches="tight", pad_inches=0.03)
        except Exception as exc:          # FreeType raster issue on some builds
            print("%s.%s not written (%s)" % (name, ext, exc))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--codes", default=str(CODES))
    ap.add_argument("--eval-name", default=EVAL_NAME)
    ap.add_argument("--dpi", type=int, default=DPI)
    args = ap.parse_args()

    results = Path(args.results)
    codes = Path(args.codes)
    edir = results / args.eval_name
    tag = "" if args.eval_name == EVAL_NAME else \
        "_" + args.eval_name.replace("eval_", "")
    figdir = results.parent / FIG_DIR_NAME
    figdir.mkdir(parents=True, exist_ok=True)
    ev = dict((c, xr.open_dataset(edir / ("eval_%s.nc" % c)))
              for c, _ in CONFIGS)
    masks = xr.open_dataset(edir / "eval_masks.nc")
    lat = ev["baseline"].lat.values.astype(float)
    lon = ev["baseline"].lon.values.astype(float)
    if lat[0] > lat[-1]:
        raise RuntimeError("expected latitude increasing in %s" % edir)
    X, Y = cell_corners(lat, lon)
    states = rings_from_geojson(codes / "us_states.json", skip=NOT_CONUS)
    regions = rings_from_geojson(codes / "rcc_regions.geojson")
    style()

    # ---------------- skill score and omega^2 ----------------
    ss = dict(((c, s), 100 * ev[c]["SS_%s" % s].values)
              for c, _ in CONFIGS for s in SEASONS)
    om = dict(((c, s), 100 * ev[c]["omega2_%s" % s].values)
              for c, _ in CONFIGS for s in SEASONS)
    for field, name in ((ss, "fig_eval_SS"), (om, "fig_eval_omega2")):
        vmax = limits(list(field.values()), q=99)
        if name == "fig_eval_omega2":
            norm = Normalize(vmin=0.0, vmax=vmax)
            fcm = cmap(SEQUENTIAL, under=SEQUENTIAL[0])
            ticks, extend = nice_ticks(0.0, vmax), "max"
        else:
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            fcm = cmap(DIVERGING)
            ticks, extend = nice_ticks(-vmax, vmax), "both"
        fig, axes, cax = grid_axes()
        mesh = None
        for j, (c, _) in enumerate(CONFIGS):
            for i, s in enumerate(SEASONS):
                ax = axes[i, j]
                mesh = ax.pcolormesh(X, Y, np.ma.masked_invalid(field[(c, s)]),
                                     cmap=fcm, norm=norm, shading="flat",
                                     rasterized=True, zorder=1)
                frame(ax, states, regions)
        headers(fig, axes, [t for _, t in CONFIGS])
        colorbar(fig, cax, mesh, ticks, "%", extend)
        save(fig, figdir, name + tag, args.dpi)

    # ---------------- skill differences ----------------
    d = {}
    for ca, cb_, _ in COMPARISONS:
        for s in SEASONS:
            x = 100 * ev[ca]["dSS_vs_%s_%s" % (cb_, s)].values
            sig = ev[ca]["sig_vs_%s_%s" % (cb_, s)].values.astype(bool)
            d[(ca, cb_, s)] = (x, sig)
    dmax = limits([np.where(v[1], v[0], np.nan) for v in d.values()], q=99)
    dnorm = TwoSlopeNorm(vmin=-dmax, vcenter=0.0, vmax=dmax)
    dcm = cmap(DIVERGING)
    fig, axes, cax = grid_axes()
    mesh = None
    for j, (ca, cb_, _) in enumerate(COMPARISONS):
        for i, s in enumerate(SEASONS):
            ax = axes[i, j]
            x, sig = d[(ca, cb_, s)]
            shown = np.where(np.isfinite(x), np.where(sig, x, 0.0), np.nan)
            mesh = ax.pcolormesh(X, Y, np.ma.masked_invalid(shown), cmap=dcm,
                                 norm=dnorm, shading="flat", rasterized=True,
                                 zorder=1)
            frame(ax, states, regions)
            stipple(ax, masks, X, Y, s)
            land = np.isfinite(x)
            pos = 100.0 * np.mean(sig[land] & (x[land] > 0))
            neg = 100.0 * np.mean(sig[land] & (x[land] < 0))
            ax.text(0.015, 0.035, "better %.0f%%\nworse %.0f%%" % (pos, neg),
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=6.0, linespacing=1.1, zorder=10)
    headers(fig, axes, [t for _, _, t in COMPARISONS])
    colorbar(fig, cax, mesh, nice_ticks(-dmax, dmax), "percentage points",
             "both")
    save(fig, figdir, "fig_eval_dSS" + tag, args.dpi)

    # ---------------- regional medians ----------------
    names = masks["region"].attrs.get("names", "").split(",")
    region = masks["region"].values
    ss_name = "Brier skill score" if ev["baseline"].attrs.get(
        "transform", "none") == "wetday" else "skill score"
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 62 * MM), sharey=True)
    width = 0.26
    for j, s in enumerate(SEASONS):
        ax = axes[j]
        app = masks["applicable_%s" % s].values.astype(bool)
        xs = np.arange(len(names))
        for i, (c, cname) in enumerate(CONFIGS):
            med = []
            for r in range(len(names)):
                sel = app & (region == r)
                med.append(np.nanmedian(ss[(c, s)][sel]) if sel.any()
                           else np.nan)
            ax.bar(xs + (i - 1) * width, med, width * 0.92,
                   color=CONFIG_COLORS[c], label=cname)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6.5)
        ax.text(0.0, 1.02, "(%s)" % "abcd"[j], transform=ax.transAxes,
                ha="left", va="bottom", fontsize=9, fontweight="bold")
        ax.text(0.16, 1.02, s, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7.8)
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Median %s (%%)" % ss_name)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.subplots_adjust(wspace=0.08)
    save(fig, figdir, "fig_eval_regions" + tag, args.dpi)
    print("wrote fig_eval_SS%s, fig_eval_omega2%s, fig_eval_dSS%s and "
          "fig_eval_regions%s (pdf, png) to %s" % (tag, tag, tag, tag, figdir))


if __name__ == "__main__":
    main()
