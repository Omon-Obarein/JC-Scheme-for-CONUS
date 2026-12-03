#!/usr/bin/env python3
"""Seasonal cycle of weather-type family frequency.

Adaptation A is the basis, because it is the only configuration that resolves
space and therefore the only one where the monthly climatology has a
distribution rather than a single value. For each calendar month the panel
shows the median across the ~240 cells, with a band spanning the
interquartile range across cells, so the spread is the spatial spread.

The Baseline is overlaid as a dashed line. It tests whether the single
domain-wide cross reproduces the seasonal cycle even though it fails
spatially: if it tracks the Adaptation A median it is a spatial failure only,
and if it leaves the band in particular months that is a second failure mode.

Months follow the 07Z start-label convention used through the pipeline, so a
day belongs to the month in which its averaging window begins.

    python fig_seasonal_cycle.py
"""

from pathlib import Path
import argparse
import json
import numpy as np
import xarray as xr
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from cell_mask import cell_keep, report

# the applicability flag is seasonal: a cell that fails only in JJA is not
# excluded from the winter analysis. DJF has zero failures domain-wide.
MONTH_SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
                6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
CODES = Path(__file__).resolve().parent
OUT = "fig_seasonal_cycle"

FAMILIES = ["LF", "Directional", "Anticyclonic", "Cyclonic"]
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

C_A = "#009E73"        # Adaptation A median
C_A_BAND = "#74C7A8"   # spread across cells
C_BASE = "#0072B2"     # Baseline reference
C_B = "#D55E00"        # Adaptation B, mapped to the same 240 cells


def family_of(codes):
    codes = np.asarray(codes)
    fam = np.full(codes.shape, -1, dtype=int)
    fam[codes == 0] = 0
    fam[(codes >= 1) & (codes <= 8)] = 1
    fam[(codes == 9) | ((codes >= 11) & (codes <= 18))] = 2
    fam[(codes == 10) | ((codes >= 19) & (codes <= 26))] = 3
    return fam


def load(rule='none'):
    base = xr.open_dataarray(RESULTS / "labels_baseline.nc")
    A = xr.open_dataarray(RESULTS / "labels_adapt_A.nc")
    B = xr.open_dataarray(RESULTS / "labels_adapt_B.nc")

    months = A["time"].dt.month.values           # 07Z start-label date
    b_fam = family_of(np.asarray(base.values))   # (time,)
    a_fam = family_of(A.values)                  # (cell, time)
    ncell = a_fam.shape[0]

    # Adaptation B on the SAME 240-cell basis as A: each cell takes the type
    # of the NOAA RCC region containing it, so the two medians answer the same
    # question ("what does a typical cell experience").
    lut = json.load(open(CODES / "cell_zone_lookup.json"))
    znames = lut["zone_names"]; amap = lut["assignment"]
    clat = A.cell_lat.values; clon = A.cell_lon.values
    zone_ids = np.array([amap["%.2f,%.2f" % (la, lo)] for la, lo in zip(clat, clon)])
    bz = list(B.zone.values)
    order = [bz.index(z) for z in znames]
    bb_fam = family_of(B.values[order][zone_ids])   # (cell, time)

    # one keep array per season, applied month by month, so a cell that
    # fails only in summer still contributes to the winter medians
    if rule == "none":
        keeps = {s2: np.ones(ncell, dtype=bool) for s2 in
                 ("DJF", "MAM", "JJA", "SON")}
        mask_lbl = "all %d cells" % ncell
        print("cell flag [none]: %s" % mask_lbl)
    else:
        keeps = {}
        print("cell flag [%s], applied per season:" % rule)
        for s2 in ("DJF", "MAM", "JJA", "SON"):
            k2, lbl2 = cell_keep(A, rule, s2)
            keeps[s2] = k2
            print("  %s  keeping %d of %d (%s)"
                  % (s2, k2.sum(), ncell, lbl2))
        n_lo = min(int(k.sum()) for k in keeps.values())
        n_hi = max(int(k.sum()) for k in keeps.values())
        mask_lbl = ("%s, %d-%d cells by season" % (rule, n_lo, n_hi)
                    if n_lo != n_hi else "%s, %d cells" % (rule, n_lo))

    # per-cell monthly frequency -> (12, ncell, 4)
    a_month = np.full((12, ncell, 4), np.nan)
    # pooled monthly frequency: all cell-days in the month treated as one
    # sample, which is the statistic panel (a) of the catalogue figure uses.
    # It differs from the median across cells whenever the spatial
    # distribution is skewed, so both are reported.
    a_pooled = np.full((12, 4), np.nan)
    bb_month = np.full((12, ncell, 4), np.nan)
    b_month = np.full((12, 4), np.nan)
    counts = np.zeros(12, dtype=int)

    for mi in range(12):
        sel = months == (mi + 1)
        counts[mi] = sel.sum()
        if counts[mi] == 0:
            continue

        bm = b_fam[sel]; bm = bm[bm >= 0]
        if bm.size:
            b_month[mi] = [np.mean(bm == k) for k in range(4)]

        sub = a_fam[:, sel]                       # (cell, days_in_month)
        valid = (sub >= 0).sum(axis=1).astype(float)
        valid[valid == 0] = np.nan
        for k in range(4):
            a_month[mi, :, k] = (sub == k).sum(axis=1) / valid

        kp = keeps[MONTH_SEASON[mi + 1]]
        a_month[mi, ~kp, :] = np.nan

        flat = sub[kp].ravel(); flat = flat[flat >= 0]
        if flat.size:
            a_pooled[mi] = [np.mean(flat == k) for k in range(4)]

        sb = bb_fam[:, sel]
        vb = (sb >= 0).sum(axis=1).astype(float)
        vb[vb == 0] = np.nan
        for k in range(4):
            bb_month[mi, :, k] = (sb == k).sum(axis=1) / vb
        bb_month[mi, ~kp, :] = np.nan

    return (a_month * 100, a_pooled * 100, bb_month * 100,
            b_month * 100, counts, ncell, mask_lbl)


def main():
    plt.rcParams.update({"font.size": 9})
    FIGDIR.mkdir(parents=True, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="none", choices=["none", "richness", "lat"],
                    help="applicability flag for Adaptation A cells (see cell_mask.py)")
    args = ap.parse_args()

    a_month, a_pooled, bb_month, b_month, counts, ncell, mask_lbl = load(args.mask)
    x = np.arange(12)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.8), sharex=True)
    for k, (ax, fam) in enumerate(zip(axes.ravel(), FAMILIES)):
        med = np.nanmedian(a_month[:, :, k], axis=1)
        q1 = np.nanpercentile(a_month[:, :, k], 25, axis=1)
        q3 = np.nanpercentile(a_month[:, :, k], 75, axis=1)

        ax.fill_between(x, q1, q3, color=C_A_BAND, alpha=0.35, linewidth=0,
                        zorder=2)
        ax.plot(x, med, color=C_A, linewidth=2.0, marker="o", markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.plot(x, np.nanmedian(bb_month[:, :, k], axis=1), color=C_B,
                linewidth=1.5, linestyle=(0, (4, 1, 1, 1)), zorder=3)
        ax.plot(x, b_month[:, k], color=C_BASE, linewidth=1.4,
                linestyle=(0, (5, 2)), zorder=3)

        ax.set_title(f"({'abcd'[k]}) {fam}", fontsize=10, loc="left", pad=6)
        ax.set_xticks(x); ax.set_xticklabels(MONTHS)
        ax.set_xlim(-0.4, 11.4)
        ax.grid(alpha=0.2, linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(y=0.16)
        if k % 2 == 0:
            ax.set_ylabel("frequency (% of days at a cell)")

    handles = [
        Line2D([], [], color=C_A, linewidth=2.0, marker="o", markersize=3.6),
        plt.Rectangle((0, 0), 1, 1, fc=C_A_BAND, alpha=0.35, ec="none"),
        Line2D([], [], color=C_B, linewidth=1.5, linestyle=(0, (4, 1, 1, 1))),
        Line2D([], [], color=C_BASE, linewidth=1.4, linestyle=(0, (5, 2))),
    ]
    fig.legend(handles,
               ["Adaptation A, median across cells",
                "interquartile range across cells",
                "Adaptation B, same cells",
                "Baseline"],
               loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.015))

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    stem = OUT if args.mask == "none" else "%s_%s" % (OUT, args.mask)
    save_figure(fig, FIGDIR, stem)

    print("\nmonthly family frequency (%%), Adaptation A median across cells "
          "[%s]; Baseline in brackets" % mask_lbl)
    hdr = "".join(f"{m:>16}" for m in FAMILIES)
    print(f"{'month':>7}{'ndays':>8}{hdr}")
    for mi in range(12):
        row = f"{mi + 1:>7}{counts[mi]:>8}"
        for k in range(4):
            med = np.nanmedian(a_month[mi, :, k])
            row += f"{med:>9.1f} [{b_month[mi, k]:4.1f}]"
        print(row)

    print("\nwinter (DJF) to summer (JJA) change, Adaptation A median:")
    djf = [0, 1, 11]; jja = [5, 6, 7]
    for k, fam in enumerate(FAMILIES):
        w = np.nanmedian(a_month[djf, :, k]); s = np.nanmedian(a_month[jja, :, k])
        ratio = s / w if w > 0 else np.nan
        print(f"  {fam:14s}{w:6.1f} -> {s:5.1f}   (x{ratio:.2f})")

    print("\npooled vs median across cells, Adaptation A (%):")
    print("  pooled treats every cell-day as one sample, as panel (a) of the")
    print("  catalogue figure does; the median is what this figure plots.")
    print(f"{'month':>7}" + "".join(f"{f:>22}" for f in FAMILIES))
    for mi in range(12):
        row = f"{mi + 1:>7}"
        for k in range(4):
            row += (f"{a_pooled[mi, k]:9.1f}/"
                    f"{np.nanmedian(a_month[mi, :, k]):<5.1f}"
                    f"{a_pooled[mi, k] - np.nanmedian(a_month[mi, :, k]):+6.1f}")
        print(row)

    wts = counts / counts.sum()
    ann_pool = (a_pooled * wts[:, None]).sum(axis=0)
    ann_med = np.array([(np.nanmedian(a_month[:, :, k], axis=1) * wts).sum()
                        for k in range(4)])
    print("\n  annual, day-weighted:")
    print(f"  {'family':14s}{'pooled':>9}{'median':>9}{'diff':>8}")
    for k, fam in enumerate(FAMILIES):
        print(f"  {fam:14s}{ann_pool[k]:9.1f}{ann_med[k]:9.1f}"
              f"{ann_pool[k] - ann_med[k]:+8.1f}")
    print(f"  {'TOTAL':14s}{ann_pool.sum():9.1f}{ann_med.sum():9.1f}")
    print("  pooled should sum to 100 and should match panel (a) of the")
    print("  catalogue figure; the median column need not sum to 100.")

    print("\nA vs B seasonal agreement (both as median across the same cells):")
    print("  If the two spatial treatments converge while the Baseline dissents,")
    print("  the disagreement is a property of the single cross, not of A.")
    print("%14s%12s%13s%12s%14s" % ("family", "corr A-B", "corr A-base",
                                     "max |A-B|", "max |A-base|"))
    for k, fam in enumerate(FAMILIES):
        a = np.nanmedian(a_month[:, :, k], axis=1)
        b = np.nanmedian(bb_month[:, :, k], axis=1)
        z = b_month[:, k]
        print("%14s%12.2f%13.2f%12.1f%14.1f"
              % (fam, np.corrcoef(a, b)[0, 1], np.corrcoef(a, z)[0, 1],
                 np.nanmax(np.abs(a - b)), np.nanmax(np.abs(a - z))))

    print("\n  peak month (A / B / Baseline):")
    for k, fam in enumerate(FAMILIES):
        a = np.nanmedian(a_month[:, :, k], axis=1)
        b = np.nanmedian(bb_month[:, :, k], axis=1)
        print("    %-14s %2d / %2d / %2d"
              % (fam, a.argmax() + 1, b.argmax() + 1, b_month[:, k].argmax() + 1))

    print("\nmonths where each configuration falls outside the interquartile")
    print("range of the Adaptation A cells:")
    for label, series in (("Baseline", b_month),
                          ("Adaptation B", None)):
        print("  %s:" % label)
        for k, fam in enumerate(FAMILIES):
            out = []
            for mi in range(12):
                q1 = np.nanpercentile(a_month[mi, :, k], 25)
                q3 = np.nanpercentile(a_month[mi, :, k], 75)
                v = (b_month[mi, k] if series is not None
                     else np.nanmedian(bb_month[mi, :, k]))
                if not (q1 <= v <= q3):
                    out.append(mi + 1)
            print("    %-14s" % fam + (", ".join(map(str, out)) if out else "none"))


def save_figure(fig, figdir, stem):
    """Save PNG and PDF, tolerating a Windows file lock on either."""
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


if __name__ == "__main__":
    main()
