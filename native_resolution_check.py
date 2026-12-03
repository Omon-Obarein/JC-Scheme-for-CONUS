#!/usr/bin/env python3
"""Does the 0.25 -> 2.5 deg coarsening contribute to the western signal?

The interpolation control in diag_z_term.py tested node versus interpolated
sampling on the EXISTING 2.5 deg field. It did not test the coarsening step
itself. Averaging MSLP across highly heterogeneous western terrain could
introduce curvature that the stencil then reads as vorticity, and the
saturated cells sit over exactly that terrain.

This script recomputes the JC indices for a handful of cells directly from
native 0.25 deg ERA5, using the same stencil, formulas and thresholds, and
compares the resulting classification against the catalogue.

If the native-resolution classification agrees closely, coarsening is cleared
and the remaining candidates are the real thermal low and the sea-level
reduction. If it disagrees substantially at the saturated cells and not at
the control, coarsening is implicated.

Point the --native argument at a directory of 0.25 deg ERA5 MSLP files with a
time coordinate matching the catalogue. Units must be hPa; the script converts
from Pa if the values look like Pa.

    python native_resolution_check.py --native C:\\Users\\patan\\jc_data\\era5_mslp_raw
    python native_resolution_check.py --native <dir> --season JJA
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import xarray as xr

from classify_configurations import (
    MSLP_GLOB, RESULTS, TYPE_NAMES, OFFSETS,
    sample_stencil, indices, classify, load_threshold, LF, A_TYPE, C_TYPE,
)

# cells to test: saturated western, plus controls
CELLS = [
    (35.0, -110.0, "saturated, Colorado Plateau"),
    (32.5, -107.5, "saturated, highest pure-C"),
    (30.0, -107.5, "saturated, winter-biased too"),
    (40.4, -114.1, "Adaptation B Western centroid"),
    (35.0, -90.0, "control, Mississippi valley"),
    (42.5, -89.2, "control, Midwest centroid"),
]

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11], "ALL": list(range(1, 13))}

ANTI_FAM = [9] + list(range(11, 19))
CYC_FAM = [10] + list(range(19, 27))


def open_field(glob_or_dir, label):
    print("opening %s ..." % label)
    ds = xr.open_mfdataset(glob_or_dir, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var]
    # ERA5 adds a scalar `number` (ensemble member); drop it
    for c in ("number", "expver"):
        if c in da.coords and da[c].ndim == 0:
            da = da.drop_vars(c)
        elif c in da.dims:
            da = da.isel({c: 0}, drop=True)
    # normalise coordinate names
    ren = {}
    if "latitude" in da.dims:
        ren["latitude"] = "lat"
    if "longitude" in da.dims:
        ren["longitude"] = "lon"
    if ren:
        da = da.rename(ren)
    if float(da.lon.max()) > 180:
        da = da.assign_coords(lon=(((da.lon + 180) % 360) - 180)).sortby("lon")
    return da


def to_hpa(da):
    m = float(da.isel(time=0).mean())
    if m > 5000:
        print("  values look like Pa (mean %.0f), converting to hPa" % m)
        return da / 100.0
    return da


def series(da, psi, lam, thr):
    P = sample_stencil(da, psi, lam)
    WF, SF, ZW, ZS = indices(P, psi)
    return classify(WF, SF, ZW, ZS, thr), np.hypot(WF, SF), ZW + ZS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True,
                    help="directory or glob of native-resolution ERA5 MSLP")
    ap.add_argument("--season", default="JJA", choices=sorted(SEASONS))
    ap.add_argument("--years", nargs=2, type=int, default=None,
                    metavar=("FIRST", "LAST"),
                    help="restrict to a year range, e.g. --years 1979 1990. "
                         "The test asks whether coarsening changes the "
                         "classification at specific cells, which a decade "
                         "answers as well as 47 years, at a fraction of the "
                         "memory.")
    args = ap.parse_args()

    thr = load_threshold()
    coarse = to_hpa(open_field(MSLP_GLOB, "2.5 deg (catalogue)"))

    nat = args.native
    if Path(nat).is_dir():
        nat = str(Path(nat) / "*.nc")
    native = to_hpa(open_field(nat, "native resolution"))

    # align on the overlapping times only
    common = np.intersect1d(coarse.time.values, native.time.values)
    if common.size == 0:
        raise SystemExit("no overlapping times between the two fields")
    print("  common days: %d" % common.size)
    coarse = coarse.sel(time=common)
    native = native.sel(time=common)

    # Subset to season (and years) BEFORE loading. The native field is ~106 MB
    # per year, so loading all 47 years would need ~5 GB; one season of a
    # decade needs a few hundred MB.
    mon = coarse["time"].dt.month.values
    yr = coarse["time"].dt.year.values
    keep = np.isin(mon, SEASONS[args.season])
    if args.years:
        keep &= (yr >= args.years[0]) & (yr <= args.years[1])
        print("  years %d-%d" % tuple(args.years))
    if not keep.any():
        raise SystemExit("no days left after the season/year filter")

    idx = np.where(keep)[0]
    coarse = coarse.isel(time=idx).load()
    print("  loading native field for %d days ..." % idx.size)
    native = native.isel(time=idx).load()

    nday = idx.size
    sel = np.ones(nday, dtype=bool)      # already subset
    print("season %s: %d days\n" % (args.season, nday))

    print("=" * 76)
    print("CLASSIFICATION AT 2.5 DEG vs NATIVE RESOLUTION, SAME STENCIL")
    print("=" * 76)
    print("%-34s%9s%11s%11s%11s%9s" % ("cell", "agree%", "pureC 2.5",
                                       "pureC nat", "meanZ 2.5", "  natZ"))
    for psi, lam, note in CELLS:
        c_lo, _, z_lo = series(coarse, psi, lam, thr)
        c_hi, _, z_hi = series(native, psi, lam, thr)
        a = 100.0 * np.mean(c_lo[sel] == c_hi[sel])
        print("%-34s%9.1f%11.1f%11.1f%11.2f%10.2f"
              % ("%.1fN %.1fW  %s" % (psi, abs(lam), note[:18]), a,
                 100.0 * np.mean(c_lo[sel] == C_TYPE),
                 100.0 * np.mean(c_hi[sel] == C_TYPE),
                 z_lo[sel].mean(), z_hi[sel].mean()))

    print("\n" + "=" * 76)
    print("FAMILY SHARES AND TYPE RICHNESS")
    print("=" * 76)
    print("%-34s%11s%9s%11s%9s" % ("cell", "antiF 2.5", "nat",
                                       "cycF 2.5", "nat"))
    for psi, lam, note in CELLS:
        c_lo, _, _ = series(coarse, psi, lam, thr)
        c_hi, _, _ = series(native, psi, lam, thr)
        print("%-34s%11.1f%9.1f%11.1f%9.1f"
              % ("%.1fN %.1fW  %s" % (psi, abs(lam), note[:18]),
                 100.0 * np.isin(c_lo[sel], ANTI_FAM).mean(),
                 100.0 * np.isin(c_hi[sel], ANTI_FAM).mean(),
                 100.0 * np.isin(c_lo[sel], CYC_FAM).mean(),
                 100.0 * np.isin(c_hi[sel], CYC_FAM).mean()))

    print("\nReading: if the saturated cells agree with native resolution as")
    print("closely as the controls do, coarsening is cleared. A large drop in")
    print("agreement confined to the western cells implicates it.")


if __name__ == "__main__":
    main()
