#!/usr/bin/env python3
"""Descriptive figure of the JC weather-type catalogues (bar charts only).

(a) Weather-type FAMILY frequencies for the three configurations, all put on
    a COMMON per-cell (area-weighted) basis so the bars differ only because
    the classifications differ:
      - Adaptation A is already per-cell (240 cells).
      - Baseline's single daily domain type is broadcast to all 240 cells.
      - Adaptation B's six regional types are mapped to the 240 cells via the
        NOAA RCC assignment, so each cell takes its region's type.
    Every configuration is then pooled over the same 240 cell-days.

(b) Adaptation B family frequencies BY REGION (six RCC zones).

    python fig_catalogue_descriptive_v2.py
"""

from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import argparse
from cell_mask import report

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
CODES = Path(__file__).resolve().parent
OUT = "fig_catalogue_families_v2"

FAMILIES = ["LF", "Directional", "Anticyclonic", "Cyclonic"]
FAM_COLORS = {"LF": "#8C8C8C", "Directional": "#5B8C5A",
              "Anticyclonic": "#C1614F", "Cyclonic": "#3E6B99"}
# Configuration is encoded by hue in panel (a); family by axis position.
# Three soft palettes; set PALETTE to 1, 2 or 3.
#   1 muted        - desaturated Okabe-Ito, balanced
#   2 pastel       - lightest, with a tinted edge stroke to hold definition
#   3 soft mid-tone- softest that still separates well for colourblind readers
PALETTE = 1

_PALETTES = {
    1: ({"Baseline": "#6BAED6", "Adaptation A": "#74C7A8", "Adaptation B": "#EE9A6E"},
        None),
    2: ({"Baseline": "#9EC5E8", "Adaptation A": "#A6DEC2", "Adaptation B": "#F2B49B"},
        {"Baseline": "#3E7CB1", "Adaptation A": "#3FA37B", "Adaptation B": "#D2703F"}),
    3: ({"Baseline": "#5B8FC7", "Adaptation A": "#6FBF9B", "Adaptation B": "#E28B6F"},
        None),
}
CONFIG_COLORS, CONFIG_EDGES = _PALETTES[PALETTE]

# --- panels (c) and (d): agreement of Adaptation A with the Baseline --------
# Baseline cross centre
CTR_LAT, CTR_LON = 39.5, -98.5
R_EARTH = 6371.0

# Displacement direction classes. The three curves proved indistinguishable
# on the real catalogues, so the split is no longer plotted; it is retained
# only as a console diagnostic so the null can be reported in the text.
ORIENT_CLASSES = [("zonal", 0.0, 30.0),
                  ("oblique", 30.0, 60.0),
                  ("meridional", 60.0, 90.0001)]

DECAY_COLOR = "#6A3D9A"     # single median curve
CHANCE_COLOR = "#B03A2E"    # independence reference
NBINS = 8          # distance bins for the median lines
MIN_PER_BIN = 4    # do not draw a median from fewer cells than this


def family_of(codes):
    codes = np.asarray(codes)
    fam = np.full(codes.shape, -1, dtype=int)
    fam[codes == 0] = 0
    fam[(codes >= 1) & (codes <= 8)] = 1
    fam[(codes == 9) | ((codes >= 11) & (codes <= 18))] = 2
    fam[(codes == 10) | ((codes >= 19) & (codes <= 26))] = 3
    return fam


def freqs(codes):
    fam = family_of(codes).ravel()
    fam = fam[fam >= 0]
    return np.array([np.mean(fam == k) for k in range(4)]) * 100


def build_common_basis(rule='none'):
    base = xr.open_dataarray(RESULTS / "labels_baseline.nc")
    A = xr.open_dataarray(RESULTS / "labels_adapt_A.nc")
    B = xr.open_dataarray(RESULTS / "labels_adapt_B.nc")

    ncell = A.sizes["cell"]; ntime = A.sizes["time"]
    clat = A.cell_lat.values; clon = A.cell_lon.values

    base_cells = np.broadcast_to(base.values, (ncell, ntime))

    # cell -> region index from a precomputed lookup (no geopandas/pyproj)
    import json
    lut = json.load(open(CODES / "cell_zone_lookup.json"))
    znames = lut["zone_names"]; amap = lut["assignment"]
    zone_ids = np.array([amap[f"{la:.2f},{lo:.2f}"] for la, lo in zip(clat, clon)])
    bz = list(B.zone.values)
    order = [bz.index(z) for z in znames]
    Bvals = B.values[order]
    B_cells = Bvals[zone_ids]

    fb = freqs(base_cells); fA = freqs(A.values); fB = freqs(B_cells)
    per_region = {z: freqs(B.sel(zone=z).values) for z in B.zone.values}
    keep, mask_lbl = report(A, rule, "worst")
    agree = agreement_geometry(A.values[keep], np.asarray(base.values),
                               clat[keep], clon[keep])
    agree["mask"] = mask_lbl
    return (fb, fA, fB), per_region, list(B.zone.values), agree


def agreement_geometry(a_codes, b_codes, clat, clon):
    """Per-cell agreement of Adaptation A with the Baseline, plus the
    displacement of each cell from the baseline cross centre."""
    if a_codes.shape[1] != b_codes.size:
        raise ValueError(f"time mismatch: A has {a_codes.shape[1]}, "
                         f"baseline has {b_codes.size}")

    valid = (a_codes >= 0) & (b_codes[None, :] >= 0)
    agree27 = np.sum((a_codes == b_codes[None, :]) & valid, axis=1) / np.sum(valid, axis=1)

    a_fam = family_of(a_codes); b_fam = family_of(b_codes)
    vfam = (a_fam >= 0) & (b_fam[None, :] >= 0)
    agreefam = np.sum((a_fam == b_fam[None, :]) & vfam, axis=1) / np.sum(vfam, axis=1)

    # equirectangular displacement from the cross centre
    lon = np.where(np.asarray(clon, float) > 180, np.asarray(clon, float) - 360,
                   np.asarray(clon, float))
    lat = np.asarray(clat, float)
    mlat = np.deg2rad(0.5 * (lat + CTR_LAT))
    dx = np.deg2rad(lon - CTR_LON) * R_EARTH * np.cos(mlat)
    dy = np.deg2rad(lat - CTR_LAT) * R_EARTH

    # Expected agreement if the two classifications were independent, computed
    # per cell from the actual marginals. The plateau of the observed curve
    # should be read against this, not against zero.
    ncell = a_codes.shape[0]
    chance27 = np.empty(ncell); chancefam = np.empty(ncell)
    bt = np.asarray(b_codes); bt = bt[bt >= 0]
    p_base27 = np.array([np.mean(bt == t) for t in range(27)])
    bf = b_fam[b_fam >= 0]
    p_basefam = np.array([np.mean(bf == k) for k in range(4)])
    for i in range(ncell):
        row = a_codes[i]; row = row[row >= 0]
        p_a27 = np.array([np.mean(row == t) for t in range(27)])
        chance27[i] = np.sum(p_a27 * p_base27)
        rf = a_fam[i]; rf = rf[rf >= 0]
        p_afam = np.array([np.mean(rf == k) for k in range(4)])
        chancefam[i] = np.sum(p_afam * p_basefam)

    return {"dist": np.hypot(dx, dy),
            "ang": np.degrees(np.arctan2(np.abs(dy), np.abs(dx))),
            "fam": agreefam * 100,
            "t27": agree27 * 100,
            "fam_chance": chancefam * 100,
            "t27_chance": chance27 * 100}


def binned_median(d, v, edges):
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() >= MIN_PER_BIN:
            xs.append(np.median(d[m])); ys.append(np.median(v[m]))
    return np.array(xs), np.array(ys)


def binned_quantile(d, v, edges, q):
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() >= MIN_PER_BIN:
            xs.append(np.median(d[m])); ys.append(np.percentile(v[m], q))
    return np.array(xs), np.array(ys)


def draw_decay(ax, dist, vals, title, chance=None):
    edges = np.linspace(0, dist.max() * 1.001, NBINS + 1)

    if chance is not None:
        cx, cy = binned_median(dist, chance, edges)
        ax.plot(cx / 1000.0, cy, color=CHANCE_COLOR, linewidth=1.3,
                linestyle=(0, (5, 2)), zorder=3)
        ax.fill_between(cx / 1000.0, 0, cy, color=CHANCE_COLOR, alpha=0.06,
                        zorder=1)
        ax.annotate("expected by chance", xy=(cx[0] / 1000.0, cy[0]),
                    xytext=(2, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.5, style="italic",
                    color=CHANCE_COLOR, zorder=5)

    ax.scatter(dist / 1000.0, vals, s=13, color=DECAY_COLOR, alpha=0.28,
               linewidths=0, zorder=2)

    qx, q1 = binned_quantile(dist, vals, edges, 25)
    _, q3 = binned_quantile(dist, vals, edges, 75)
    if qx.size >= 2:
        ax.fill_between(qx / 1000.0, q1, q3, color=DECAY_COLOR, alpha=0.16,
                        linewidth=0, zorder=3)

    bx, by = binned_median(dist, vals, edges)
    if bx.size >= 2:
        ax.plot(bx / 1000.0, by, color=DECAY_COLOR, linewidth=1.9, marker="o",
                markersize=4.0, markeredgecolor="white", markeredgewidth=0.5,
                zorder=4)

    ax.set_xlabel("distance from baseline cross (1000 km)")
    ax.set_ylabel("days matching Baseline (%)")
    ax.set_title(title, fontsize=11, loc="left", pad=8)
    ax.set_xlim(0, dist.max() / 1000.0 * 1.04)
    ax.grid(alpha=0.2, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def draw_panel_a(ax, fb, fA, fB):
    """Family frequencies on the common 240-cell basis.

    Hue encodes CONFIGURATION; family is encoded by axis position only.
    """
    series = list(zip(CONFIG_COLORS.keys(), [fb, fA, fB]))
    y = np.arange(len(FAMILIES))
    hh = 0.8 / len(series)

    for si, (cfg, vals) in enumerate(series):
        off = (si - (len(series) - 1) / 2) * hh
        ec = "white" if CONFIG_EDGES is None else CONFIG_EDGES[cfg]
        lw = 0.6 if CONFIG_EDGES is None else 0.9
        ax.barh(y + off, vals, height=hh * 0.90,
                color=CONFIG_COLORS[cfg], edgecolor=ec,
                linewidth=lw, zorder=3)

    # faint separators so the four family groups read as blocks
    for yb in y[:-1] + 0.5:
        ax.axhline(yb, color="0.90", linewidth=0.7, zorder=0)

    ax.set_yticks(y); ax.set_yticklabels(FAMILIES); ax.invert_yaxis()
    ax.set_ylim(len(FAMILIES) - 0.45, -0.55)
    ax.set_xlim(0, max(max(v) for _, v in series) * 1.05)
    ax.set_xlabel("frequency (% of cell-days)")
    ax.set_title("(a) Weather-type frequency by family",
                 fontsize=11, loc="left", pad=8)
    ax.legend([Patch(fc=CONFIG_COLORS[c],
                     ec=("white" if CONFIG_EDGES is None else CONFIG_EDGES[c]),
                     lw=(0 if CONFIG_EDGES is None else 0.9))
               for c in CONFIG_COLORS],
              list(CONFIG_COLORS.keys()), loc="best", fontsize=8,
              frameon=False, handlelength=1.1, handleheight=1.1)
    ax.grid(axis="x", alpha=0.2, linewidth=0.4, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    return ax


def save_figure(fig, figdir, stem):
    """Save PNG and PDF, tolerating a Windows file lock on either.

    A viewer holding the previous output open raises PermissionError, which
    would otherwise kill the run before the diagnostic tables are printed.
    Falls back to a timestamped filename so the output is never lost.
    """
    from datetime import datetime
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        target = figdir / f"{stem}.{ext}"
        try:
            fig.savefig(target, bbox_inches="tight", **kw)
            print(f"wrote {target}")
        except PermissionError:
            alt = figdir / f"{stem}_{datetime.now():%H%M%S}.{ext}"
            try:
                fig.savefig(alt, bbox_inches="tight", **kw)
                print(f"  {target.name} was locked (open in another program); "
                      f"wrote {alt} instead")
            except PermissionError:
                print(f"  could not write {ext.upper()}: {figdir} is not writable")


def main():
    plt.rcParams.update({"font.size": 9})
    FIGDIR.mkdir(parents=True, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="none", choices=["none", "richness", "lat"],
                    help="applicability flag for Adaptation A cells (see cell_mask.py)")
    args = ap.parse_args()

    (fb, fA, fB), per_region, zone_names, agree = build_common_basis(args.mask)

    fig = plt.figure(figsize=(7.6, 11.4))
    # Two gridspecs rather than one, so the (a)-(b) gap and the (b)-(c,d) gap
    # can differ. A single gridspec forces one uniform hspace, which left (b)
    # visually grouped with the agreement panels instead of the bar panel.
    gs_top = fig.add_gridspec(2, 1, left=0.14, right=0.96,
                              top=0.965, bottom=0.425,
                              height_ratios=[1.0, 1.25], hspace=0.36)
    gs_bot = fig.add_gridspec(1, 2, left=0.14, right=0.96,
                              top=0.345, bottom=0.055, wspace=0.32)

    # ---- (a) grouped horizontal bars, common basis ----
    axa = fig.add_subplot(gs_top[0])
    draw_panel_a(axa, fb, fA, fB)

    # ---- (b) B by region, stacked horizontal ----
    axb = fig.add_subplot(gs_top[1])
    order = sorted(zone_names)
    stacks = np.array([[per_region[z][k] for k in range(4)] for z in order])
    left = np.zeros(len(order))
    top_labels = []   # family names annotated above the first row, in place
    for k, fam in enumerate(FAMILIES):                        # of a legend
        axb.barh(np.arange(len(order)), stacks[:, k], left=left, height=0.62,
                 color=FAM_COLORS[fam], edgecolor="white", linewidth=0.7,
                 zorder=3)
        for i, (l, v) in enumerate(zip(left, stacks[:, k])):
            if v > 4:
                axb.text(l + v / 2, i, f"{v:.0f}", va="center", ha="center",
                         fontsize=6.5, color="white", fontweight="bold")
        top_labels.append((left[0] + stacks[0, k] / 2, fam, FAM_COLORS[fam]))
        left += stacks[:, k]

    for xc, fam, colour in top_labels:
        axb.text(xc, -0.52, fam, ha="center", va="bottom", fontsize=8,
                 color=colour, fontweight="bold", clip_on=False)

    axb.set_yticks(np.arange(len(order))); axb.set_yticklabels(order); axb.invert_yaxis()
    axb.set_ylim(len(order) - 0.5, -0.95)
    axb.set_xlim(0, 100); axb.set_xlabel("frequency (%)")
    axb.set_title("(b) Adaptation B: family frequencies by NOAA RCC region",
                  fontsize=11, loc="left", pad=16)
    for s in ("top", "right", "left"):
        axb.spines[s].set_visible(False)
    axb.tick_params(length=0)
    axb.grid(axis="x", alpha=0.2, linewidth=0.4, zorder=0)

    # ---- (c) and (d) agreement of Adaptation A with the Baseline ----
    axc = fig.add_subplot(gs_bot[0])
    draw_decay(axc, agree["dist"], agree["fam"],
               "(c) Family-level agreement", chance=agree["fam_chance"])
    axd = fig.add_subplot(gs_bot[1])
    draw_decay(axd, agree["dist"], agree["t27"],
               "(d) 27-type agreement", chance=agree["t27_chance"])

    stem = OUT if args.mask == "none" else "%s_%s" % (OUT, args.mask)
    save_figure(fig, FIGDIR, stem)

    print("\n(a) common-basis family frequencies (%):")
    print(f"{'family':14s}{'baseline':>10}{'adaptA':>9}{'adaptB':>9}")
    for k, f in enumerate(FAMILIES):
        print(f"{f:14s}{fb[k]:10.1f}{fA[k]:9.1f}{fB[k]:9.1f}")
    print("\n(b) B by region (%):  " + "  ".join(FAMILIES))
    for z in order:
        print(f"  {z:12s} " + " ".join(f"{per_region[z][k]:5.1f}" for k in range(4)))

    print("\n(c,d) displacement-direction null (diagnostic only, not plotted):")
    print(f"{'class':12s}{'n':>5}{'family %':>11}{'27-type %':>11}")
    for label, lo, hi in ORIENT_CLASSES:
        m = (agree["ang"] >= lo) & (agree["ang"] < hi)
        if m.any():
            print(f"{label:12s}{m.sum():5d}{np.median(agree['fam'][m]):11.1f}"
                  f"{np.median(agree['t27'][m]):11.1f}")
    print(f"  all cells: family {np.median(agree['fam']):.1f}%, "
          f"27-type {np.median(agree['t27']):.1f}%")
    print(f"  all cells: chance family {np.median(agree['fam_chance']):.1f}%, "
          f"chance 27-type {np.median(agree['t27_chance']):.1f}%")
    print(f"  distance range: {agree['dist'].min():.0f} to "
          f"{agree['dist'].max():.0f} km")

    print("\n  observed vs chance by distance bin (family / 27-type):")
    e = np.linspace(0, agree["dist"].max() * 1.001, NBINS + 1)
    print(f"{'bin (km)':>16}{'n':>5}{'obs':>8}{'chance':>8}{'obs27':>8}{'chn27':>8}")
    for lo, hi in zip(e[:-1], e[1:]):
        m = (agree["dist"] >= lo) & (agree["dist"] < hi)
        if m.sum() == 0:
            continue
        print(f"{lo:7.0f}-{hi:<8.0f}{m.sum():5d}"
              f"{np.median(agree['fam'][m]):8.1f}{np.median(agree['fam_chance'][m]):8.1f}"
              f"{np.median(agree['t27'][m]):8.1f}{np.median(agree['t27_chance'][m]):8.1f}")


if __name__ == "__main__":
    main()
