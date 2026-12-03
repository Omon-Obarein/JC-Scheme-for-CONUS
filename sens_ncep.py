#!/usr/bin/env python3
r"""sens_ncep.py

Reanalysis sensitivity: the three configurations reclassified from
NCEP/NCAR Reanalysis 1 sea-level pressure instead of ERA5, everything else
unchanged (standard cross, 27 types, RCC centroids, cell-by-cell zones).
NCEP/NCAR is natively 2.5 deg, so it is used without regridding, while ERA5
was coarsened to 2.5 deg; the comparison therefore tests both the
reanalysis and the coarsening step.

Steps
  1. Read the NCEP daily files (download_ncep_slp.py) and the ERA5 files and
     check that days and grid are identical.
  2. Compare the two pressure fields: mean difference, RMS difference and
     daily anomaly correlation at every grid point.
  3. Re-tune the LF threshold on the NCEP training years with the headline
     rule (pooled over the Adaptation A cells, flattest 10% of days,
     snapped to the 0.5 hPa candidate grid).
  4. Classify Baseline, Adaptation A and Adaptation B with that threshold
     (labels\ncep). If it is not 4.0, the catalogues are also built with the
     headline 4.0 (labels\ncep_lf40), so threshold and reanalysis effects can
     be separated.
  5. Agreement of the NCEP catalogues with the headline ERA5 catalogues: the
     share of days with the same type and the same family, by configuration
     and season, and the family frequencies of each.

Outputs (under --out, default results\sensitivity):
  labels\ncep\labels_{baseline,adapt_A,adapt_B}.nc  (+ labels\ncep_lf40)
  labels\ncep\ncep_report.txt

Then run the evaluations and the summary:
  python sens_run_all.py --only ncep --workers 2
  python sens_summarize.py

Usage (Anaconda Prompt, from the codes folder):
  python sens_ncep.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

import jc_core as jc

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
DATA = Path(r"C:\Users\patan\jc_data")
RCC_ORDER = ["High Plains", "Midwest", "Northeast", "Southeast", "Southern",
             "Western"]
SEASONS = [("ANN", None), ("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)),
           ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))]
HEADLINE_LF = 4.0


def family(codes):
    """0 LF, 1 directional, 2 anticyclonic (A + hybrids), 3 cyclonic."""
    c = np.asarray(codes)
    f = np.zeros(c.shape, dtype=np.int8)
    f[(c >= 1) & (c <= 8)] = 1
    f[(c == jc.A_TYPE) | ((c >= 11) & (c <= 18))] = 2
    f[(c == jc.C_TYPE) | (c >= 19)] = 3
    return f


def table(rows, selected, t_exact, med, name):
    L = ["LF tuning on %s, standard cross, pooled Adaptation A cells, "
         "training 1979-2014" % name,
         "median F %.2f, median |Z| %.2f (hPa per 10 deg latitude)" % med,
         "%7s %9s %7s %7s %7s %7s" % ("thresh", "LF frac", "DJF", "MAM",
                                      "JJA", "SON")]
    for t, f, s in rows:
        L.append("%7.1f %9.4f %7.4f %7.4f %7.4f %7.4f%s"
                 % (t, f, s["DJF"], s["MAM"], s["JJA"], s["SON"],
                    "  *" if t == selected else ""))
    L.append("interpolated %.3f -> selected %.1f" % (t_exact, selected))
    return "\n".join(L)


def field_report(era, ncep):
    e = era.values.astype(np.float64)
    n = ncep.values.astype(np.float64)
    d = n - e
    ea = e - e.mean(axis=0)
    na = n - n.mean(axis=0)
    r = (ea * na).sum(axis=0) / np.sqrt((ea ** 2).sum(axis=0) *
                                        (na ** 2).sum(axis=0))
    lon = era.lon.values
    lat = era.lat.values
    conus = (lat[:, None] >= 25) & (lat[:, None] <= 50) & \
        (lon[None, :] >= -125) & (lon[None, :] <= -67.5)
    west = conus & (lon[None, :] < -100)
    east = conus & (lon[None, :] >= -100)
    L = ["PRESSURE FIELDS, NCEP minus ERA5, daily means 1979-2025",
         "%-22s %10s %10s %14s" % ("area", "mean hPa", "RMS hPa",
                                   "anomaly r")]
    for name, m in (("whole 2.5 deg window", np.ones_like(conus)),
                    ("CONUS box", conus), ("CONUS west of 100W", west),
                    ("CONUS east of 100W", east)):
        L.append("%-22s %+10.2f %10.2f %9.3f (min %.3f)"
                 % (name, d.mean(axis=0)[m].mean(),
                    np.sqrt((d ** 2).mean(axis=0))[m].mean(),
                    np.median(r[m]), r[m].min()))
    return "\n".join(L)


def agreement(era_lab, ncep_lab, months):
    """Rows of (configuration, season, % same type, % same family)."""
    out = []
    for cfg in ("base", "A", "B"):
        a = np.atleast_2d(era_lab[cfg])
        b = np.atleast_2d(ncep_lab[cfg])
        for s, mons in SEASONS:
            sel = np.ones(months.size, bool) if mons is None else \
                np.isin(months, mons)
            same = (a[:, sel] == b[:, sel]).mean(axis=1)
            fam = (family(a[:, sel]) == family(b[:, sel])).mean(axis=1)
            out.append((cfg, s, 100 * np.median(same), 100 * same.min(),
                        100 * same.max(), 100 * np.median(fam)))
    return out


def family_freq(lab):
    f = family(lab)
    return [100 * np.mean(f == k) for k in range(4)]


def load_era5_labels(folder):
    base = xr.open_dataarray(Path(folder) / "labels_baseline.nc")
    A = xr.open_dataarray(Path(folder) / "labels_adapt_A.nc") \
        .transpose("cell", "time")
    B = xr.open_dataarray(Path(folder) / "labels_adapt_B.nc") \
        .transpose("zone", "time")
    return base, A, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncep", default=str(DATA / "ncep_mslp_2p5" /
                                          "mslp_2p5_*.nc"))
    ap.add_argument("--era5", default=str(DATA / "era5_mslp_2p5" /
                                          "mslp_2p5_*.nc"))
    ap.add_argument("--headline-labels", default=str(RESULTS),
                    help="folder with the ERA5 labels_*.nc")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--out", default=str(RESULTS / "sensitivity"))
    args = ap.parse_args()

    era = jc.open_mslp(args.era5)
    ncep = jc.open_mslp(args.ncep)
    if not (np.array_equal(era.time.values, ncep.time.values) and
            np.allclose(era.lat.values, ncep.lat.values) and
            np.allclose(era.lon.values, ncep.lon.values)):
        raise SystemExit("NCEP and ERA5 files differ in days or grid: "
                         "%d / %d days" % (ncep.time.size, era.time.size))
    time = ncep.time
    months = time.dt.month.values
    print("NCEP and ERA5: %d days, %d x %d grid" % (time.size, ncep.lat.size,
                                                    ncep.lon.size), flush=True)
    rep = [field_report(era, ncep), ""]
    print(rep[0], flush=True)

    sel_e, ex_e, rows_e, med_e = jc.tune_lf(era, jc.STANDARD)
    sel_n, ex_n, rows_n, med_n = jc.tune_lf(ncep, jc.STANDARD)
    rep += [table(rows_e, sel_e, ex_e, med_e, "ERA5"), "",
            table(rows_n, sel_n, ex_n, med_n, "NCEP/NCAR"), ""]
    print("\n".join(rep[-4:]), flush=True)
    if sel_e != HEADLINE_LF:
        raise SystemExit("ERA5 tuning gives %.1f, not the headline %.1f"
                         % (sel_e, HEADLINE_LF))

    cj = json.load(open(Path(args.codes) / "rcc_centroids.json"))
    cents = jc.a_centres(ncep, jc.STANDARD)
    base_e, A_e, B_e = load_era5_labels(args.headline_labels)
    if [(float(a), float(b)) for a, b in zip(A_e.cell_lat.values,
                                            A_e.cell_lon.values)] != cents:
        raise SystemExit("Adaptation A cells differ from the headline")
    if [str(z) for z in B_e.zone.values] != RCC_ORDER:
        raise SystemExit("Adaptation B zone order differs from the headline")
    era_lab = {"base": base_e.values, "A": A_e.values, "B": B_e.values}

    runs = [("ncep", sel_n)]
    if sel_n != HEADLINE_LF:
        runs.append(("ncep_lf40", HEADLINE_LF))
    for name, thr in runs:
        base = jc.classify_center(ncep, jc.BASELINE_CENTER[0],
                                  jc.BASELINE_CENTER[1], thr, jc.STANDARD)
        A = np.empty((len(cents), time.size), dtype=np.int8)
        for k, (psi, lam) in enumerate(cents):
            A[k] = jc.classify_center(ncep, psi, lam, thr, jc.STANDARD)
        B = np.empty((len(RCC_ORDER), time.size), dtype=np.int8)
        for k, z in enumerate(RCC_ORDER):
            B[k] = jc.classify_center(ncep, cj[z]["lat"], cj[z]["lon"], thr,
                                      jc.STANDARD)
        od = Path(args.out) / "labels" / name
        jc.write_labels(od, time, base, A, cents, B, RCC_ORDER,
                        [cj[z]["lat"] for z in RCC_ORDER],
                        [cj[z]["lon"] for z in RCC_ORDER], thr, jc.STANDARD,
                        note="NCEP/NCAR Reanalysis 1 MSLP, LF %.1f" % thr)
        lab = {"base": base, "A": A, "B": B}
        rep += ["CATALOGUE AGREEMENT WITH ERA5, %s (LF %.1f)" % (name, thr),
                "  % of days with the same type (Adaptation A and B: median "
                "[min, max] over cells or zones) and the same family",
                "%-6s %-4s %10s %18s %10s" % ("config", "seas", "same type",
                                             "range", "same fam.")]
        for cfg, s, med, lo, hi, fam in agreement(era_lab, lab, months):
            rep.append("%-6s %-4s %9.1f%% %8.1f-%5.1f%% %9.1f%%"
                       % ({"base": "Base"}.get(cfg, cfg), s, med, lo, hi, fam))
        rep += ["", "FAMILY FREQUENCIES (%), LF / directional / "
                "anticyclonic / cyclonic, all cell-days (zone-days for B)"]
        for cfg in ("base", "A", "B"):
            fe = family_freq(era_lab[cfg])
            fn = family_freq(lab[cfg])
            rep.append("%-5s ERA5 %5.1f %5.1f %5.1f %5.1f   NCEP %5.1f %5.1f "
                       "%5.1f %5.1f" % ((cfg,) + tuple(fe) + tuple(fn)))
        rep.append("")
        print("\n".join(rep[-22:]), flush=True)
    od = Path(args.out) / "labels" / "ncep"
    (od / "ncep_report.txt").write_text("\n".join(rep) + "\n")
    print("wrote %s" % (od / "ncep_report.txt"))


if __name__ == "__main__":
    main()
