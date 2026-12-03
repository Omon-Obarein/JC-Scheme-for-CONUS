#!/usr/bin/env python3
"""LF-threshold calibration for CONUS: pooled, training-years-only,
circulation-based selection.

    python tune_lf_threshold.py            # full screening, writes CSV + report
    python tune_lf_threshold.py --quick    # subsample cells/days for a fast look

Design (manuscript "Tuning the unclassified-type threshold"):
  * TRAINING YEARS ONLY (1979-2014). The withheld decade is never touched.
  * Circulation-based objective ONLY. Precipitation plays no role in
    selection; the wet/dry check is post hoc and lives elsewhere.
  * POOLED across all Adaptation A classification cells, so the calibration
    reflects the whole domain rather than a single centroid's flow regime.
  * Criterion (i): pooled training LF fraction within physically reasonable
    bounds -- large enough that genuinely weak-gradient days are captured,
    small enough that LF does not absorb classifiable circulation.
  * Criterion (ii) is REPORTED, not enforced: seasonal LF fractions are
    tabulated so any anomalous summer inflation is visible.
  * Selection rule: the largest admissible candidate (most conservative
    against forcing weak-gradient days into spurious directional types).

Inputs : C:\\Users\\patan\\jc_data\\era5_mslp_2p5\\mslp_2p5_*.nc
Outputs: lf_tuning_table.csv, lf_tuning_report.txt, lf_selected.txt
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

DATA = Path(r"C:\Users\patan\jc_data")
MSLP_GLOB = str(DATA / "era5_mslp_2p5" / "mslp_2p5_*.nc")
OUTDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")

TRAIN = (1979, 2014)
CANDIDATES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
FRAC_BOUNDS = (0.01, 0.15)          # reported admissibility band (diagnostic)
LF_PERCENTILE = 10.0                # LF := flattest X% of the pooled training record
SELECTION = "pooled_percentile"

# Adaptation A classification-cell centres (land-side CONUS envelope)
A_LAT = np.arange(25.0, 47.5 + 1e-9, 2.5)
A_LON = np.arange(-125.0, -67.5 + 1e-9, 2.5)

# ---- JC stencil geometry (identical to jcconus.jc_scheme.CrossGeometry) ----
DLON, DLAT = 10.0, 5.0
OFFSETS = np.array([
    (+2 * DLAT, -DLON / 2), (+2 * DLAT, +DLON / 2),
    (+DLAT, -1.5 * DLON), (+DLAT, -DLON / 2), (+DLAT, +DLON / 2), (+DLAT, +1.5 * DLON),
    (0.0, -1.5 * DLON), (0.0, -DLON / 2), (0.0, +DLON / 2), (0.0, +1.5 * DLON),
    (-DLAT, -1.5 * DLON), (-DLAT, -DLON / 2), (-DLAT, +DLON / 2), (-DLAT, +1.5 * DLON),
    (-2 * DLAT, -DLON / 2), (-2 * DLAT, +DLON / 2),
])


def coefficients(psi_deg, dlat=DLAT):
    psi = np.deg2rad(psi_deg); d = np.deg2rad(dlat)
    return (1.0 / np.cos(psi),
            np.sin(psi) / np.sin(psi - d),
            np.sin(psi) / np.sin(psi + d),
            1.0 / (2.0 * np.cos(psi) ** 2))


def indices_from_stencil(P, psi_deg):
    """P: (ntime, 16) hPa -> F, Z (hPa per 10 deg latitude)."""
    c1, c2, c3, c4 = coefficients(psi_deg)
    p = lambda i: P[:, i - 1]
    WF = 0.5 * (p(12) + p(13)) - 0.5 * (p(4) + p(5))
    SF = c1 * (0.25 * (p(5) + 2 * p(9) + p(13)) - 0.25 * (p(4) + 2 * p(8) + p(12)))
    F = np.hypot(WF, SF)
    ZW = c2 * (0.5 * (p(15) + p(16)) - 0.5 * (p(8) + p(9))) \
        - c3 * (0.5 * (p(8) + p(9)) - 0.5 * (p(1) + p(2)))
    ZS = c4 * (0.25 * (p(6) + 2 * p(10) + p(14))
               - 0.25 * (p(5) + 2 * p(9) + p(13))
               - 0.25 * (p(4) + 2 * p(8) + p(12))
               + 0.25 * (p(3) + 2 * p(7) + p(11)))
    return F, ZW + ZS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="subsample cells and days for a fast trial run")
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var]
    da = da.sel(time=slice(f"{TRAIN[0]}", f"{TRAIN[1]}"))   # TRAINING ONLY
    print(f"training period {TRAIN[0]}-{TRAIN[1]}: {da.sizes['time']} days")

    lats, lons = A_LAT, A_LON
    if args.quick:
        lats, lons = A_LAT[::3], A_LON[::4]
        da = da.isel(time=slice(0, 2000))
        print(f"[quick] {lats.size}x{lons.size} cells, {da.sizes['time']} days")

    da = da.load()                     # small enough: 18x36 grid
    season = da.time.dt.season.values

    # accumulate F and |Z| pooled over all classification cells
    F_all, Z_all, S_all = [], [], []
    n_cells = 0
    for psi in lats:
        for lam in lons:
            pts_lat = psi + OFFSETS[:, 0]
            pts_lon = lam + OFFSETS[:, 1]
            # stencil points must fall inside the 2.5-deg field
            if (pts_lat.min() < float(da.lat.min()) or pts_lat.max() > float(da.lat.max())
                    or pts_lon.min() < float(da.lon.min()) or pts_lon.max() > float(da.lon.max())):
                continue
            P = da.interp(lat=xr.DataArray(pts_lat, dims="pt"),
                          lon=xr.DataArray(pts_lon, dims="pt"),
                          method="linear").transpose("time", "pt").values
            F, Z = indices_from_stencil(P, psi)
            F_all.append(F); Z_all.append(np.abs(Z)); S_all.append(season)
            n_cells += 1
        print(f"  lat {psi:5.1f} done ({n_cells} cells so far)", end="\r")
    print(f"\npooled over {n_cells} classification cells")

    F = np.concatenate(F_all); absZ = np.concatenate(Z_all); S = np.concatenate(S_all)
    ok = np.isfinite(F) & np.isfinite(absZ)
    F, absZ, S = F[ok], absZ[ok], S[ok]
    print(f"pooled sample: {F.size:,} cell-days")
    print(f"F: median {np.median(F):.2f}, p10 {np.percentile(F,10):.2f} hPa/10degLat")
    print(f"|Z|: median {np.median(absZ):.2f}, p10 {np.percentile(absZ,10):.2f}")

    # ---- screen candidates ----
    rows = []
    seasons = ["DJF", "MAM", "JJA", "SON"]
    for t in CANDIDATES:
        lf = (F < t) & (absZ < t)
        frac = float(lf.mean())
        srow = {s: float(lf[S == s].mean()) for s in seasons}
        crit_i = FRAC_BOUNDS[0] <= frac <= FRAC_BOUNDS[1]
        rows.append({"threshold": t, "lf_fraction": frac, **srow, "crit_i": crit_i,
                     "summer_ratio": (srow["JJA"] / frac) if frac > 0 else np.nan})

    admissible = [r["threshold"] for r in rows if r["crit_i"]]

    # ---- selection: threshold giving the target POOLED LF fraction --------
    # LF is the joint condition F < t AND |Z| < t; find the value t* whose
    # pooled LF fraction equals LF_PERCENTILE%. Interpolate between the
    # bracketing candidate thresholds so the choice is set by the stated
    # percentile, not by the candidate spacing.
    target = LF_PERCENTILE / 100.0
    fr = np.array([r["lf_fraction"] for r in rows])
    th = np.array([r["threshold"] for r in rows])
    if target <= fr.min():
        t_exact = float(th[0])
    elif target >= fr.max():
        t_exact = float(th[-1])
    else:
        k = int(np.searchsorted(fr, target))       # fr increasing in th
        t0, t1, f0, f1 = th[k-1], th[k], fr[k-1], fr[k]
        t_exact = float(t0 + (target - f0) * (t1 - t0) / (f1 - f0))
    # snap to nearest candidate for a clean, reproducible reported value
    selected = float(th[int(np.argmin(np.abs(th - t_exact)))])

    # ---- report ----
    hdr = f"{'thresh':>7} {'LF frac':>9} {'DJF':>7} {'MAM':>7} {'JJA':>7} {'SON':>7} {'JJA/ann':>8}  crit(i)"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        mark = "*" if r["threshold"] == selected else " "
        lines.append(f"{r['threshold']:7.1f} {r['lf_fraction']:9.4f} "
                     f"{r['DJF']:7.4f} {r['MAM']:7.4f} {r['JJA']:7.4f} {r['SON']:7.4f} "
                     f"{r['summer_ratio']:8.2f}  {'yes' if r['crit_i'] else 'no'}{mark}")
    lines.append("")
    lines.append(f"pooled cells: {n_cells}   cell-days: {F.size:,}   "
                 f"training {TRAIN[0]}-{TRAIN[1]}")
    lines.append(f"reported admissibility band on pooled LF fraction: {FRAC_BOUNDS}  "
                 f"-> {admissible}")
    lines.append(f"SELECTION RULE: pooled LF = flattest {LF_PERCENTILE:.0f}% of the "
                 f"training record")
    lines.append(f"  target pooled LF fraction: {target:.3f}")
    lines.append(f"  interpolated threshold: {t_exact:.3f} hPa/10degLat")
    lines.append(f"  SELECTED (snapped to candidate): {selected}")
    lines.append("Seasonal LF fractions above are REPORTED, not enforced "
                 "(the summer/annual signal is preserved by design).")
    report = "\n".join(lines)
    print("\n" + report)

    (OUTDIR / "lf_tuning_report.txt").write_text(report)
    import csv
    with open(OUTDIR / "lf_tuning_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    if selected is not None:
        (OUTDIR / "lf_selected.txt").write_text(str(selected))
    print(f"\nwrote {OUTDIR / 'lf_tuning_table.csv'}")
    print(f"wrote {OUTDIR / 'lf_tuning_report.txt'}")
    print(f"wrote {OUTDIR / 'lf_selected.txt'}")


if __name__ == "__main__":
    main()
