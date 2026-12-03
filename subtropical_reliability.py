#!/usr/bin/env python3
"""subtropical_reliability.py

Section 1.1: reliability of the geostrophic classification in the
subtropical South.

A Jenkinson-Collison cross spans 10 deg of latitude either side of its
centre, so a cross centred south of 33.5N samples pressure south of the
~23.5N applicability limit (Fernandez-Granja et al., 2023). For Adaptation A
this is every 2.5 deg cell centred at 25-32.5N (the "subtropical band");
for Adaptation B it is any regional cross centred south of 33.5N; the
Baseline cross (39.5N) never reaches below 29.5N.

Diagnostics, per Adaptation A cell and season, and for every B cross and
the Baseline cross, over the full 1979-2025 catalogue:
  LF fraction          share of days classified LF (weak flow)
  richness             number of the 27 types on more than 0.1% of days
                       (applicability questionable below 16)
  effective types      exp(Shannon entropy) of the 27 type frequencies

Band cells are compared with mid-latitude cells (centred at 35-47.5N) by
season. A band cell-season counts as COLLAPSED when richness is below 16
(the published criterion, as in cell_mask.py); LF inflation is reported as
the number of band cells above the mid-latitude 95th percentile.

Using the evaluation output (evaluate_jc_fast.py, results/eval_0p25) it
then reports:
  - A - B and A - Baseline skill differences inside the band, split into
    collapsed and non-collapsed parent cells, and by latitude row;
  - a dose-response check across band cells: Spearman correlation of the
    A - B difference with the LF fraction and with the effective number of
    types. If A's advantage were an artifact of the degraded geostrophic
    estimate, it would grow with LF and shrink with diversity;
  - area-weighted mean SS and omega^2 of each configuration over full CONUS
    and over mid-latitude cells only, the resulting rankings, and the
    domain bootstrap intervals for A - B in each subset.

Outputs: results/subtropical_reliability/
           reliability_cells.csv, reliability_crosses.csv,
           band_skill_by_flag.csv, domain_means.csv, summary.txt
         figures/fig_subtropical_reliability.png/.pdf

Usage (Anaconda Prompt, from the codes folder):
    python subtropical_reliability.py
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

try:
    import xarray as xr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    print("Missing package: %s" % e)
    sys.exit(1)

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
EVAL_NAME = "eval_0p25"
OUT_NAME = "subtropical_reliability"

SUBTROPICAL_LAT = 33.5
CROSS_HALF_SPAN = 10.0
APPLICABILITY_LAT = 23.5
NTYPES = 27
RICH_MIN_FRAC = 0.001
RICH_WARN = 16
LF_PCTL = 95
WEST_LON = -100.0

SEASONS = [("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]), ("JJA", [6, 7, 8]),
           ("SON", [9, 10, 11]), ("ANN", None)]
CONFIGS = [("baseline", "Baseline"), ("adapt_A", "A"), ("adapt_B", "B")]

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
WEST_C = "#eb6834"
EAST_C = "#2a78d6"


# ============================================================
# DIAGNOSTICS
# ============================================================

def diagnostics(codes):
    """codes (n_series, n_days) -> LF fraction, richness, effective types."""
    n = codes.shape[1]
    lf = np.empty(codes.shape[0])
    rich = np.empty(codes.shape[0], dtype=int)
    neff = np.empty(codes.shape[0])
    for i in range(codes.shape[0]):
        c = np.bincount(codes[i].astype(np.int64), minlength=NTYPES)
        p = c / float(n)
        lf[i] = p[0]
        rich[i] = int((c > RICH_MIN_FRAC * n).sum())
        nz = p[p > 0]
        neff[i] = float(np.exp(-(nz * np.log(nz)).sum()))
    return lf, rich, neff


def ranks(x):
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    r[order] = np.arange(1, x.size + 1)
    xs = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def q(a, pct):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, pct)) if a.size else np.nan


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(dict((k, ("%.5g" % v) if isinstance(v, float) else v)
                            for k, v in r.items()))


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--eval-name", default=EVAL_NAME)
    args = ap.parse_args()

    results = Path(args.results)
    tag = "" if args.eval_name == EVAL_NAME else \
        "_" + args.eval_name.replace("eval_", "")
    outdir = results / (OUT_NAME + tag)
    outdir.mkdir(parents=True, exist_ok=True)
    figdir = results.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    base = xr.open_dataarray(results / "labels_baseline.nc")
    A = xr.open_dataarray(results / "labels_adapt_A.nc").transpose("cell",
                                                                    "time")
    B = xr.open_dataarray(results / "labels_adapt_B.nc").transpose("zone",
                                                                    "time")
    months = A["time"].dt.month.values
    A_lat = np.asarray(A.cell_lat.values, dtype=float)
    A_lon = np.asarray(A.cell_lon.values, dtype=float)
    band = A_lat < SUBTROPICAL_LAT
    west = A_lon < WEST_LON
    edir = results / args.eval_name
    masks = xr.open_dataset(edir / "eval_masks.nc")
    land = masks["land"].values.astype(bool)
    parent = masks["parent_A"].values.astype(int)
    region = masks["region"].values.astype(int)
    used = np.zeros(A_lat.size, dtype=bool)
    used[np.unique(parent[land])] = True
    zones = [str(z) for z in B.zone.values]
    z_lat = np.asarray(B.zone_lat.values, dtype=float)
    base_lat = float(base.attrs.get("center_lat", 39.5))

    L = []
    add = L.append
    add("SUBTROPICAL RELIABILITY OF THE GEOSTROPHIC CLASSIFICATION")
    add("=" * 74)
    add("cross half-span %.0f deg: a cross centred south of %.1fN samples "
        "pressure south of %.1fN" % (CROSS_HALF_SPAN, SUBTROPICAL_LAT,
                                     APPLICABILITY_LAT))
    add("Adaptation A: %d of %d cells centred south of %.1fN (rows %s); "
        "%d of them contain CONUS land and are used below (%d mid-latitude)"
        % (band.sum(), band.size, SUBTROPICAL_LAT,
           ", ".join("%.1f" % v for v in sorted(set(A_lat[band]))),
           (band & used).sum(), (~band & used).sum()))
    add("Baseline cross: %.1fN, southern edge %.1fN" % (
        base_lat, base_lat - CROSS_HALF_SPAN))
    exposed = [(zn, la) for zn, la in zip(zones, z_lat)
               if la < SUBTROPICAL_LAT]
    add("Adaptation B crosses south of %.1fN: %s" % (SUBTROPICAL_LAT, ", ".join(
        "%s (%.2fN, southern edge %.2fN)" % (zn, la, la - CROSS_HALF_SPAN)
        for zn, la in exposed) if exposed else "none"))
    exp_idx = [k for k, la in enumerate(z_lat) if la < SUBTROPICAL_LAT]
    in_exp = land & np.isin(region, exp_idx)
    sub_all = land & (A_lat[parent] < SUBTROPICAL_LAT)
    add("  these crosses set the B types for %.0f%% of evaluated cells; "
        "%.0f%% of those cells lie north of the band, so excluding the band "
        "does not remove B's exposure"
        % (100.0 * in_exp.sum() / land.sum(),
           100.0 * (in_exp & ~sub_all).sum() / max(in_exp.sum(), 1)))
    add("")

    # ---------------- per-cell and per-cross diagnostics ----------------
    cell_rows, cross_rows = [], []
    D = {}
    for s, mons in SEASONS:
        sel = np.ones(months.size, bool) if mons is None \
            else np.isin(months, mons)
        lf, rich, neff = diagnostics(A.values[:, sel])
        D[s] = (lf, rich, neff)
        lf_cut = q(lf[~band & used], LF_PCTL)
        degraded = band & (rich < RICH_WARN)
        D[s + "_degraded"] = degraded
        D[s + "_lfhigh"] = band & used & (lf > lf_cut)
        D[s + "_lfcut"] = lf_cut
        for i in range(A_lat.size):
            cell_rows.append({
                "season": s, "cell": i, "lat": A_lat[i], "lon": A_lon[i],
                "subtropical_band": int(band[i]), "west_of_100W": int(west[i]),
                "contains_conus_land": int(used[i]),
                "lf_pct": 100 * lf[i], "richness": int(rich[i]),
                "effective_types": neff[i], "collapsed": int(degraded[i]),
                "lf_above_midlat_p95": int(D[s + "_lfhigh"][i])})
        blf, brich, bneff = diagnostics(base.values[None, sel])
        cross_rows.append({"season": s, "cross": "Baseline", "lat": base_lat,
                           "southern_edge": base_lat - CROSS_HALF_SPAN,
                           "lf_pct": 100 * blf[0], "richness": int(brich[0]),
                           "effective_types": bneff[0]})
        zlf, zrich, zneff = diagnostics(B.values[:, sel])
        for k, zn in enumerate(zones):
            cross_rows.append({"season": s, "cross": "B " + zn,
                               "lat": z_lat[k],
                               "southern_edge": z_lat[k] - CROSS_HALF_SPAN,
                               "lf_pct": 100 * zlf[k],
                               "richness": int(zrich[k]),
                               "effective_types": zneff[k]})
    write_csv(cell_rows, outdir / "reliability_cells.csv")
    write_csv(cross_rows, outdir / "reliability_crosses.csv")

    add("1. ADAPTATION A CELLS CONTAINING CONUS LAND: subtropical band vs "
        "mid-latitude, median [interquartile range]")
    add("-" * 74)
    add("%-4s %-9s %22s %22s %22s %10s %8s"
        % ("", "", "LF %", "richness", "effective types", "collapsed",
           "LF>p95"))
    for s, _ in SEASONS:
        lf, rich, neff = D[s]
        for lbl, m in (("band", band & used), ("mid-lat", ~band & used)):
            deg = "%d/%d" % (D[s + "_degraded"][m].sum(), m.sum()) \
                if lbl == "band" else ""
            lfh = "%d/%d" % (D[s + "_lfhigh"][m].sum(), m.sum()) \
                if lbl == "band" else "%.1f" % (100 * D[s + "_lfcut"])
            add("%-4s %-9s %6.1f [%5.1f,%5.1f] %6.0f [%5.0f,%5.0f] "
                "%6.1f [%5.1f,%5.1f] %10s %8s"
                % (s, lbl, 100 * np.median(lf[m]), 100 * q(lf[m], 25),
                   100 * q(lf[m], 75), np.median(rich[m]), q(rich[m], 25),
                   q(rich[m], 75), np.median(neff[m]), q(neff[m], 25),
                   q(neff[m], 75), deg, lfh))
    add("collapsed = richness < %d; LF>p95 = band cells above the mid-latitude "
        "%dth percentile of LF (value shown on the mid-lat line)"
        % (RICH_WARN, LF_PCTL))
    add("")
    add("By latitude row, JJA and DJF: mean LF %% | mean effective types, "
        "west / east of 100W")
    for s in ("DJF", "JJA"):
        lf, rich, neff = D[s]
        add("  %s" % s)
        for la in sorted(set(A_lat)):
            r = (A_lat == la) & used
            add("   %5.1fN%s  LF %5.1f / %5.1f   eff %5.1f / %5.1f   "
                "richness<16: %d"
                % (la, " *" if la < SUBTROPICAL_LAT else "  ",
                   100 * lf[r & west].mean() if (r & west).any() else np.nan,
                   100 * lf[r & ~west].mean() if (r & ~west).any() else np.nan,
                   neff[r & west].mean() if (r & west).any() else np.nan,
                   neff[r & ~west].mean() if (r & ~west).any() else np.nan,
                   int((rich[r] < RICH_WARN).sum())))
    add("   (* = subtropical band)")
    add("")

    add("2. CROSSES (Baseline and Adaptation B): LF % | richness | "
        "effective types")
    add("-" * 74)
    for s, _ in SEASONS:
        line = "%-4s" % s
        for r in cross_rows:
            if r["season"] != s:
                continue
            short = r["cross"].replace("B ", "")
            mark = "*" if r["lat"] < SUBTROPICAL_LAT else ""
            line += "  %s%s %.1f|%d|%.1f" % (short[:9], mark, r["lf_pct"],
                                             r["richness"],
                                             r["effective_types"])
        add(line)
    add("(* = cross centred south of %.1fN)" % SUBTROPICAL_LAT)
    add("")

    # ---------------- evaluation inside and outside the band ----------------
    ev = dict((c, xr.open_dataset(edir / ("eval_%s.nc" % c)))
              for c, _ in CONFIGS)
    elat = masks["lat"].values
    add("Evaluation target for sections 3-5: %s"
        % ev["baseline"].attrs.get("target", "daily precipitation"))
    add("")
    wgt = np.cos(np.deg2rad(elat))[:, None] * np.ones(land.shape)
    sub = land & (A_lat[parent] < SUBTROPICAL_LAT)

    add("3. SKILL DIFFERENCES IN THE SUBTROPICAL BAND by richness of the "
        "parent cell")
    add("   area-weighted mean dSS (points) and % of cells significantly "
        "better / worse")
    add("-" * 74)
    flag_rows = []
    for s, _ in SEASONS:
        deg_cell = D[s + "_degraded"][parent]
        for comp, ca, cb in (("A - B", "adapt_A", "adapt_B"),
                             ("A - Base", "adapt_A", "baseline")):
            d = 100 * ev[ca]["dSS_vs_%s_%s" % (cb, s)].values
            sg = ev[ca]["sig_vs_%s_%s" % (cb, s)].values.astype(bool)
            parts = []
            for lbl, m in (("band, collapsed", sub & deg_cell),
                           ("band, >=16 types", sub & ~deg_cell),
                           ("mid-latitude", land & ~sub)):
                ok = m & np.isfinite(d)
                if not ok.any():
                    parts.append("%s: none" % lbl)
                    flag_rows.append({"season": s, "comparison": comp,
                                      "group": lbl, "n_cells": 0})
                    continue
                mean = float(np.average(d[ok], weights=wgt[ok]))
                better = 100 * np.mean(sg[ok] & (d[ok] > 0))
                worse = 100 * np.mean(sg[ok] & (d[ok] < 0))
                parts.append("%s %+.1f (%.0f/%.0f%%, n=%d)"
                             % (lbl, mean, better, worse, ok.sum()))
                flag_rows.append({"season": s, "comparison": comp,
                                  "group": lbl, "n_cells": int(ok.sum()),
                                  "mean_dSS_pts": mean,
                                  "pct_sig_better": better,
                                  "pct_sig_worse": worse})
            add("%-4s %-8s %s" % (s, comp, " | ".join(parts)))
    write_csv(flag_rows, outdir / "band_skill_by_flag.csv")
    add("")

    # by latitude row, A - B
    add("A - B by latitude row of the parent cell (area-weighted mean, "
        "points)")
    rows_lat = sorted(set(A_lat))
    add("%-4s " % "" + "".join("%7.1fN" % la for la in rows_lat))
    for s, _ in SEASONS:
        d = 100 * ev["adapt_A"]["dSS_vs_adapt_B_%s" % s].values
        line = "%-4s " % s
        for la in rows_lat:
            m = land & (A_lat[parent] == la) & np.isfinite(d)
            line += "%8s" % ("%+.1f" % np.average(d[m], weights=wgt[m])
                             if m.any() else "-")
        add(line)
    add("")

    # dose-response across band parent cells
    add("Dose-response across band cells: Spearman rho of the A - B "
        "difference with LF and with effective types")
    add("(an artifact of degraded geostrophy predicts rho(LF) > 0 and "
        "rho(eff) < 0)")
    for s, _ in SEASONS:
        d = 100 * ev["adapt_A"]["dSS_vs_adapt_B_%s" % s].values
        lf, rich, neff = D[s]
        cells, vals = [], []
        for a in np.nonzero(band)[0]:
            m = land & (parent == a) & np.isfinite(d)
            if m.sum() >= 3:
                cells.append(a)
                vals.append(np.average(d[m], weights=wgt[m]))
        cells = np.array(cells, dtype=int)
        vals = np.array(vals)
        if cells.size >= 5:
            add("%-4s n=%2d  rho(dSS, LF) = %+.2f   rho(dSS, effective "
                "types) = %+.2f"
                % (s, cells.size, spearman(vals, lf[cells]),
                   spearman(vals, neff[cells])))
    add("")

    # ---------------- domain means, full vs excluding the band ----------------
    add("4. DOMAIN-AVERAGED SKILL: full CONUS vs excluding the subtropical band")
    add("   area-weighted mean SS and omega^2 (x100); ranking by mean SS")
    add("-" * 74)
    dom_rows = []
    for s, _ in SEASONS:
        for lbl, m in (("full CONUS", land), ("excluding band", land & ~sub)):
            vals = {}
            line = "%-4s %-15s" % (s, lbl)
            for c, cn in CONFIGS:
                ss = ev[c]["SS_%s" % s].values
                om = ev[c]["omega2_%s" % s].values
                ok = m & np.isfinite(ss)
                oko = m & np.isfinite(om)
                vals[cn] = float(np.average(ss[ok], weights=wgt[ok]))
                omv = float(np.average(om[oko], weights=wgt[oko]))
                line += "  %s SS %5.2f w2 %5.2f" % (cn, 100 * vals[cn],
                                                    100 * omv)
                dom_rows.append({"season": s, "subset": lbl, "config": cn,
                                 "SS_mean_x100": 100 * vals[cn],
                                 "omega2_mean_x100": 100 * omv})
            rank = " > ".join(sorted(vals, key=lambda k: -vals[k]))
            add(line + "   rank: " + rank)
    write_csv(dom_rows, outdir / "domain_means.csv")

    dt = edir / "domain_tests.csv"
    if dt.exists():
        rows = list(csv.DictReader(open(dt)))
        add("")
        add("A - B, area-weighted mean dSS with 95% bootstrap interval "
            "(points)")
        for s, _ in SEASONS:
            line = "%-4s" % s
            for subset, lbl in (("all", "full"), ("midlatitude", "excl. band"),
                                ("subtropical", "band only")):
                for r in rows:
                    if (r["comparison"] == "adapt_A_minus_adapt_B" and
                            r["season"] == s and r["subset"] == subset and
                            r["region"] == "CONUS"):
                        line += "  %s %+.2f [%+.2f,%+.2f]" % (
                            lbl, float(r["mean_dSS_pts"]),
                            float(r["ci_low_pts"]), float(r["ci_high_pts"]))
            add(line)
        add("")
        add("5. A - B north of the band, by region (mid-latitude cells), "
            "points [95% interval]")
        add("   * = region whose B cross is centred south of %.1fN"
            % SUBTROPICAL_LAT)
        for s, _ in SEASONS:
            line = "%-4s" % s
            for k, zn in enumerate(zones):
                for r in rows:
                    if (r["comparison"] == "adapt_A_minus_adapt_B" and
                            r["season"] == s and
                            r["subset"] == "midlatitude" and
                            r["region"] == zn):
                        line += "  %s%s %+.1f [%+.1f,%+.1f]" % (
                            zn[:9], "*" if k in exp_idx else "",
                            float(r["mean_dSS_pts"]),
                            float(r["ci_low_pts"]), float(r["ci_high_pts"]))
            add(line)
    else:
        add("(domain_tests.csv not found; rerun evaluate_jc_fast.py)")

    text = "\n".join(L)
    (outdir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

    if not tag:   # the diagnostics do not depend on the evaluation target
        make_figure(D, A_lat, west & used, ~west & used, cross_rows, figdir,
                    used.sum())


# ============================================================
# FIGURE
# ============================================================

def make_figure(D, A_lat, west, east, cross_rows, figdir, nused):
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK_2,
                         "axes.linewidth": 0.6, "xtick.color": INK_2,
                         "ytick.color": INK_2, "savefig.facecolor": "white"})
    seasons = ["DJF", "MAM", "JJA", "SON"]
    metrics = [(0, "LF fraction (%)", 100.0), (1, "Richness (types > 0.1%)",
                                                1.0),
               (2, "Effective number of types", 1.0)]
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 9.0), sharex=True)
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.45, 0.45, A_lat.size)
    for j, s in enumerate(seasons):
        for i, (k, ylab, scale) in enumerate(metrics):
            ax = axes[i, j]
            v = D[s][k] * scale
            ax.axvspan(23.0, SUBTROPICAL_LAT, color="#f0efec", zorder=0)
            ax.axvline(SUBTROPICAL_LAT, color=INK, lw=0.8, ls=(0, (3, 2)))
            ax.scatter(A_lat[west] + jit[west], v[west], s=12, color=WEST_C,
                       edgecolor="white", linewidth=0.3,
                       label="A cells west of 100W", zorder=3)
            ax.scatter(A_lat[east] + jit[east], v[east], s=12,
                       color=EAST_C, edgecolor="white", linewidth=0.3,
                       label="A cells east of 100W", zorder=3)
            for r in cross_rows:
                if r["season"] != s:
                    continue
                key = {0: "lf_pct", 1: "richness", 2: "effective_types"}[k]
                mk = "*" if r["cross"] == "Baseline" else "D"
                ax.scatter(r["lat"], r[key], marker=mk, s=46 if mk == "*"
                           else 26, color=INK, zorder=4,
                           label="Baseline cross" if mk == "*"
                           else "Adaptation B crosses")
            if k == 1:
                ax.axhline(RICH_WARN, color=INK_2, lw=0.7, ls=":")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title("(%s) %s" % ("abcd"[j], s), loc="left",
                             fontsize=9.5, color=INK)
            if i == 2:
                ax.set_xlabel("Latitude of cross centre (N)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(list(uniq.values()), list(uniq.keys()), loc="upper center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "Points: the %d Adaptation A cells containing CONUS "
             "land. Shaded: crosses centred south of %.1fN, which sample "
             "pressure south of %.1fN. Dotted line: richness of %d types "
             "(applicability warning)."
             % (nused, SUBTROPICAL_LAT, APPLICABILITY_LAT, RICH_WARN),
             ha="center", fontsize=8, color=INK_2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / ("fig_subtropical_reliability." + ext), dpi=220,
                    bbox_inches="tight")
    plt.close(fig)
    print("\nwrote %s" % (figdir / "fig_subtropical_reliability.png"))


if __name__ == "__main__":
    main()
