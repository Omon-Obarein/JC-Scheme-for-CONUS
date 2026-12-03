#!/usr/bin/env python3
r"""fig_eval_maps_che.py

The JC-CONUS evaluation figures (outputs of evaluate_jc_fast.py) in the CHE
house style. The data handling is copied unchanged from fig_eval_maps.py:
same fields, same colour limits (99th percentile of |value|), same FDR
masking, same richness dots and the same better/worse shares. Only the look
changes (see che_maps.py):

  fig_eval_SS_che       skill score: (a) Baseline, (b) Adaptation A,
                        (c) Adaptation B; rows DJF, MAM, JJA, SON;
                        orange to navy scale, navy is skill
  fig_eval_omega2_che   omega squared, same layout, near-white to navy
  fig_eval_dSS_che      (a) skill differences, columns Adaptation A -
                        Baseline, Adaptation B - Baseline and Adaptation A -
                        Adaptation B, rows DJF to SON; cells significant
                        after FDR are coloured, the rest light gray; dots
                        mark 0.25 deg cells whose parent 2.5 deg cell fails
                        the richness test in that season.
                        (b) median skill score by NOAA RCC region over
                        applicable cells, one panel per season (bars:
                        Baseline gray, Adaptation A navy, Adaptation B
                        orange, as in the seasonal-cycle figure)
  fig_eval_regions_che  the bars of (b) on their own

Files for a run other than eval_0p25 get a suffix (e.g. _wetday_0p25).
Needs us_states.json, rcc_regions.geojson and che_maps.py in the codes
folder. pyproj is used if installed but is not required.

Usage (Anaconda Prompt, from the codes folder):
    python fig_eval_maps_che.py
    python fig_eval_maps_che.py --eval-name eval_wetday_0p25
    python fig_eval_maps_che.py --eval-name eval_tmax_0p25
    python fig_eval_maps_che.py --eval-name eval_tmin_0p25
    python fig_eval_maps_che.py --no-show
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

try:
    import xarray as xr
except ImportError as e:
    print("Missing package: %s" % e)
    sys.exit(1)

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
EVAL_NAME = "eval_0p25"
FIG_DIR_NAME = "figures"

SEASONS = ["DJF", "MAM", "JJA", "SON"]
CONFIGS = [("baseline", "Baseline"), ("adapt_A", "Adaptation A"),
           ("adapt_B", "Adaptation B")]
COMPARISONS = [("adapt_A", "baseline", "Adaptation A %s Baseline" % cm.MINUS),
               ("adapt_B", "baseline", "Adaptation B %s Baseline" % cm.MINUS),
               ("adapt_A", "adapt_B",
                "Adaptation A %s Adaptation B" % cm.MINUS)]
BASE_GRAY = "#9A9A9A"           # Baseline gray of the seasonal-cycle figure
CONFIG_COLORS = {"baseline": BASE_GRAY, "adapt_A": cm.NAVY,
                 "adapt_B": cm.ORANGE}
NOT_CONUS = ("Alaska", "Hawaii", "Puerto Rico")

STATE, REGION, DOT = "#8C8C8C", "#1A1A1A", "#1E1E1E"
BAND_EDGE = 33.75
BAND_LON = (-118.6, -78.4)      # the parallel drawn from coast to coast

# map frame in EPSG:5070 metres (as in fig_eval_maps.py)
XLIM = (-2420000.0, 2330000.0)
YLIM = (240000.0, 3230000.0)
MM = cm.MM


def cell_corners(lat, lon):
    """Projected corners of the regular lat-lon cells (for pcolormesh)."""
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    la = np.concatenate([lat - dlat / 2, [lat[-1] + dlat / 2]])
    lo = np.concatenate([lon - dlon / 2, [lon[-1] + dlon / 2]])
    LO, LA = np.meshgrid(lo, la)
    return cm.albers().transform(LO, LA)


def frame(ax, states, regions):
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(states, colors=STATE, linewidths=0.3,
                                     zorder=6))
    ax.add_collection(LineCollection(regions, colors=REGION, linewidths=0.6,
                                     zorder=7))
    lo = np.linspace(BAND_LON[0], BAND_LON[1], 200)
    x, y = cm.albers().transform(lo, np.full(lo.size, BAND_EDGE))
    ax.plot(x, y, color=cm.INK, lw=0.65, ls=(0, (3.5, 2.0)), zorder=8)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def scale_bar(fig, ax):
    """0-250-500 km bar just below the given map, on the same scale."""
    pos = ax.get_position()
    h = 0.022
    sax = fig.add_axes([pos.x0, pos.y0 - h - 0.004, pos.width, h])
    sax.set_xlim(*XLIM)
    sax.set_ylim(0, 1)
    sax.axis("off")
    x0, x1 = XLIM[0] + 60000, XLIM[0] + 560000
    sax.plot([x0, x1], [0.85, 0.85], color=cm.INK, lw=1.0, clip_on=False)
    for x, lab in ((x0, "0"), ((x0 + x1) / 2, "250"), (x1, "500 km")):
        sax.plot([x, x], [0.85, 0.55], color=cm.INK, lw=0.6, clip_on=False)
        sax.text(x, 0.40, lab, ha="left" if lab.endswith("km") else "center",
                 va="top", fontsize=6.5)


def grid_axes(fig_w_mm=180.0):
    """4 rows (seasons) x 3 columns of maps, headers and a colour bar."""
    left, right, gap = 7.5, 1.0, 1.8           # mm
    top, cbar_h, bottom = 6.5, 2.6, 10.0       # mm
    pw = (fig_w_mm - left - right - 2 * gap) / 3.0
    ph = pw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    maps_h = 4 * ph + 3 * gap
    fig_h = top + maps_h + 5.0 + cbar_h + bottom
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h * MM))
    axes = np.empty((4, 3), dtype=object)
    for i in range(4):
        for j in range(3):
            x = left + j * (pw + gap)
            y = fig_h - top - (i + 1) * ph - i * gap
            axes[i, j] = fig.add_axes([x / fig_w_mm, y / fig_h,
                                       pw / fig_w_mm, ph / fig_h])
    cw = 0.46 * fig_w_mm
    cy = fig_h - top - maps_h - 5.0 - cbar_h
    cax = fig.add_axes([(left + (fig_w_mm - left - right - cw) / 2) / fig_w_mm,
                        cy / fig_h, cw / fig_w_mm, cbar_h / fig_h])
    return fig, axes, cax


def combined_axes(fig_w_mm=180.0):
    """Difference maps (4 seasons x 3 comparisons) with their colour bar on
    top, and the regional bar charts (4 seasons) underneath. Returns the
    figure, map axes, colour-bar axes, bar axes and the heights (figure
    fractions) at which to put the block letters (a) and (b)."""
    import matplotlib.pyplot as plt
    W = fig_w_mm
    left, right, gap, top = 7.5, 1.0, 1.8, 6.0               # maps, mm
    gap_c, cbar_h, cbar_lab = 5.0, 2.6, 7.5                  # colour bar
    bhead, hb, blab, bkey, bot = 8.0, 27.0, 12.5, 6.0, 0.8   # bar block
    bleft, bgap = 14.5, 2.5
    pw = (W - left - right - 2 * gap) / 3.0
    ph = pw * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    maps_h = 4 * ph + 3 * gap
    H = top + maps_h + gap_c + cbar_h + cbar_lab + bhead + hb + blab + bkey \
        + bot
    fig = plt.figure(figsize=(W * MM, H * MM))
    axes = np.empty((4, 3), dtype=object)
    for i in range(4):
        for j in range(3):
            x = left + j * (pw + gap)
            y = H - top - (i + 1) * ph - i * gap
            axes[i, j] = fig.add_axes([x / W, y / H, pw / W, ph / H])
    cw = 0.46 * W
    cy = H - top - maps_h - gap_c - cbar_h
    cax = fig.add_axes([(left + (W - left - right - cw) / 2) / W, cy / H,
                        cw / W, cbar_h / H])
    pwb = (W - bleft - right - 3 * bgap) / 4.0
    yb = bot + bkey + blab
    bax = []
    for k in range(4):
        rect = [(bleft + k * (pwb + bgap)) / W, yb / H, pwb / W, hb / H]
        bax.append(fig.add_axes(rect, sharey=bax[0] if bax else None))
    ya = (H - top + 0.03 * ph) / H
    yb_letter = (yb + hb + 0.04 * hb) / H
    key_y = (bot + bkey / 2.0) / H
    return fig, axes, cax, bax, ya, yb_letter, key_y


def headers(fig, axes, titles, letters=True):
    for j, t in enumerate(titles):
        if letters:
            cm.letter(axes[0, j], "abc"[j], t, size=9.5, title_size=8.5)
        else:
            axes[0, j].text(0.5, 1.03, t, transform=axes[0, j].transAxes,
                            ha="center", va="bottom", fontsize=8.5)
    for i, s in enumerate(SEASONS):
        axes[i, 0].text(-0.035, 0.5, s, transform=axes[i, 0].transAxes,
                        ha="right", va="center", rotation=90, fontsize=8.5)
    scale_bar(fig, axes[3, 0])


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
    ax.scatter(xc, yc, s=0.15, c=DOT, linewidths=0, zorder=9,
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


def draw_bars(bax, ss, masks, ss_name, two_line=False):
    """Median skill score by NOAA RCC region over applicable cells, one
    panel per season (season name as the title, no letters)."""
    from matplotlib.ticker import MultipleLocator
    names = masks["region"].attrs.get("names", "").split(",")
    region = masks["region"].values
    width = 0.27
    top = 0.0
    for j, s in enumerate(SEASONS):
        ax = bax[j]
        app = masks["applicable_%s" % s].values.astype(bool)
        xs = np.arange(len(names))
        for i, (c, cname) in enumerate(CONFIGS):
            med = []
            for r in range(len(names)):
                sel = app & (region == r)
                med.append(np.nanmedian(ss[(c, s)][sel]) if sel.any()
                           else np.nan)
            top = max(top, np.nanmax(med))
            ax.bar(xs + (i - 1) * width, med, width * 0.9,
                   color=CONFIG_COLORS[c], edgecolor=CONFIG_COLORS[c],
                   lw=0.5, zorder=3, label=cname)
        ax.axhline(0, color=cm.INK, lw=0.6, zorder=4)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=40, ha="right",
                           rotation_mode="anchor", fontsize=7.2)
        ax.tick_params(axis="x", which="both", top=False, length=0, pad=2)
        ax.tick_params(axis="y", labelsize=7.2)
        if j > 0:
            ax.tick_params(axis="y", labelleft=False)
        ax.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.text(0.5, 1.04, s, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8.5)
    step = 10.0 if top > 24 else 5.0
    for ax in bax:
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_minor_locator(MultipleLocator(step / 2.0))
    label = "Median %s (%%)" % ss_name
    if two_line:
        label = label.replace("Median ", "Median\n") if ss_name == \
            "skill score" else label.replace(" skill", "\nskill")
    bax[0].set_ylabel(label, fontsize=8, linespacing=1.1)


def config_key(fig, y, x=0.53, fontsize=8):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=CONFIG_COLORS[c], edgecolor=CONFIG_COLORS[c],
                     label=t) for c, t in CONFIGS]
    fig.legend(handles=handles, loc="center", ncol=3, fontsize=fontsize,
               bbox_to_anchor=(x, y), handlelength=1.4, columnspacing=1.8,
               borderaxespad=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--eval-name", default=EVAL_NAME)
    ap.add_argument("--figdir", default=None,
                    help="default: the figures folder next to results")
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    results = Path(args.results)
    codes = Path(args.codes)
    edir = results / args.eval_name
    tag = "" if args.eval_name == EVAL_NAME else \
        "_" + args.eval_name.replace("eval_", "")
    figdir = Path(args.figdir) if args.figdir else \
        results.parent / FIG_DIR_NAME
    show = not args.no_show
    ev = dict((c, xr.open_dataset(edir / ("eval_%s.nc" % c)))
              for c, _ in CONFIGS)
    masks = xr.open_dataset(edir / "eval_masks.nc")
    lat = ev["baseline"].lat.values.astype(float)
    lon = ev["baseline"].lon.values.astype(float)
    if lat[0] > lat[-1]:
        raise RuntimeError("expected latitude increasing in %s" % edir)
    X, Y = cell_corners(lat, lon)
    states = cm.rings(codes / "us_states.json", skip=NOT_CONUS)
    regions = cm.rings(codes / "rcc_regions.geojson")
    plt = cm.style(7.5)
    from matplotlib.colors import Normalize, TwoSlopeNorm
    cmaps = cm.colormaps()

    # ---------------- skill score and omega^2 ----------------
    ss = dict(((c, s), 100 * ev[c]["SS_%s" % s].values)
              for c, _ in CONFIGS for s in SEASONS)
    om = dict(((c, s), 100 * ev[c]["omega2_%s" % s].values)
              for c, _ in CONFIGS for s in SEASONS)
    for field, name in ((ss, "fig_eval_SS"), (om, "fig_eval_omega2")):
        vmax = limits(list(field.values()), q=99)
        if name == "fig_eval_omega2":
            norm = Normalize(vmin=0.0, vmax=vmax)
            fcm = cmaps["sequential"]
            fcm.set_under(fcm(0.0))
            ticks, extend = nice_ticks(0.0, vmax), "max"
        else:
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            fcm = cmaps["skill"]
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
        cm.colorbar(fig, cax, mesh, ticks, "%", extend)
        print("%s%s: colour limit %g" % (name, tag, vmax))
        cm.save(fig, figdir, name + "_che" + tag, show, args.png_dpi)

    # ---------------- skill differences ----------------
    d = {}
    for ca, cb_, _ in COMPARISONS:
        for s in SEASONS:
            x = 100 * ev[ca]["dSS_vs_%s_%s" % (cb_, s)].values
            sig = ev[ca]["sig_vs_%s_%s" % (cb_, s)].values.astype(bool)
            d[(ca, cb_, s)] = (x, sig)
    dmax = limits([np.where(v[1], v[0], np.nan) for v in d.values()], q=99)
    dnorm = TwoSlopeNorm(vmin=-dmax, vcenter=0.0, vmax=dmax)
    dcm = cmaps["skill"]
    from matplotlib.colors import ListedColormap
    gray = ListedColormap([cm.NOTSIG])
    fig, axes, cax, bax, ya, yb, key_y = combined_axes()
    mesh = None
    shares = []
    for j, (ca, cb_, title) in enumerate(COMPARISONS):
        for i, s in enumerate(SEASONS):
            ax = axes[i, j]
            x, sig = d[(ca, cb_, s)]
            land = np.isfinite(x)
            ax.pcolormesh(X, Y, np.ma.masked_where(~(land & ~sig),
                                                   np.zeros_like(x)),
                          cmap=gray, shading="flat", rasterized=True,
                          zorder=1)
            shown = np.where(land & sig, x, np.nan)
            mesh = ax.pcolormesh(X, Y, np.ma.masked_invalid(shown), cmap=dcm,
                                 norm=dnorm, shading="flat", rasterized=True,
                                 zorder=2)
            frame(ax, states, regions)
            stipple(ax, masks, X, Y, s)
            pos = 100.0 * np.mean(sig[land] & (x[land] > 0))
            neg = 100.0 * np.mean(sig[land] & (x[land] < 0))
            shares.append((title, s, pos, neg))
            ax.text(0.018, 0.04, "better %.0f%%\nworse %.0f%%" % (pos, neg),
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=6.5, linespacing=1.1, zorder=10)
    headers(fig, axes, [t for _, _, t in COMPARISONS], letters=False)
    cm.colorbar(fig, cax, mesh, nice_ticks(-dmax, dmax), "percentage points",
                "both")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    p = cax.get_position()
    fig.legend(handles=[
        Patch(facecolor=cm.NOTSIG, edgecolor="#9A9A9A", lw=0.4,
              label="Not significant"),
        Line2D([], [], ls="none", marker="o", ms=1.1, color=DOT,
               label="Fewer than 16 types")],
        loc="center left", bbox_to_anchor=(p.x1 + 0.03, p.y0 + p.height / 2),
        fontsize=7, handlelength=1.6, handleheight=1.0, labelspacing=0.35,
        borderaxespad=0, numpoints=3)
    ss_name = "Brier skill score" if ev["baseline"].attrs.get(
        "transform", "none") == "wetday" else "skill score"
    draw_bars(bax, ss, masks, ss_name, two_line=True)
    config_key(fig, key_y)
    for yy, s_ in ((ya, "a"), (yb, "b")):
        fig.text(0.0, yy, "(%s)" % s_, ha="left", va="bottom", fontsize=10,
                 fontweight="bold")
    print("fig_eval_dSS%s: colour limit %g" % (tag, dmax))
    for t, s, p, n in shares:
        print("  %-16s %s  better %4.0f%%  worse %4.0f%%" % (t, s, p, n))
    cm.save(fig, figdir, "fig_eval_dSS_che" + tag, show, args.png_dpi)

    # ---------------- regional medians (on their own) ----------------
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 62 * MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.31,
                        wspace=0.08)
    draw_bars(axes, ss, masks, ss_name)
    config_key(fig, 0.04)
    cm.save(fig, figdir, "fig_eval_regions_che" + tag, show, args.png_dpi)


if __name__ == "__main__":
    main()
