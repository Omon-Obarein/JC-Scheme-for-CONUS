#!/usr/bin/env python3
"""Does the tuned LF threshold explain the western pure-C saturation?

Context. The bias scan found western JJA cells labelling up to 52.8% of days
pure cyclonic, with type richness collapsing to 9-21 of 27. An expert review
points at the low-flow threshold as a likely cause. This catalogue uses a
CONUS-pooled tuned value of 4.0 hPa per 10 deg latitude; standard JC
implementations commonly use 6.0. Because LF is applied as an override only
when BOTH F < thr and |Z| < thr, a weak-gradient day such as F = 1.5, Z = 5 is
pure C under 4.0 (since |Z| > 2F) but LF under 6.0.

If a large share of western JJA pure-C days convert to LF at 6.0, the
saturation is a threshold artifact rather than a dynamical result, and it
connects directly to the published finding that JC applicability deteriorates
over the southwestern US in JJA.

Type richness is counted the way the global JC assessment counts it, as types
occurring on more than 0.1% of records, not as types occurring at least once.
That paper's applicability warning is at roughly 16 types.

Indices are computed once and cached, since the stencil sampling is the slow
part. Delete the cache to force a recompute.

    python threshold_sensitivity.py
    python threshold_sensitivity.py --season DJF
    python threshold_sensitivity.py --thresholds 4 6 --season JJA
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import xarray as xr

from classify_configurations import (
    MSLP_GLOB, RESULTS, A_LAT, A_LON, TYPE_NAMES,
    sample_stencil, indices, classify, LF, A_TYPE, C_TYPE,
)

CACHE = RESULTS / "indices_adapt_A.nc"
RICH_MIN_FRAC = 0.001       # 0.1% of records, per the global JC assessment
RICH_WARN = 16              # below this, applicability is questionable

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11], "ALL": list(range(1, 13))}

ANTI_FAM = [9] + list(range(11, 19))
CYC_FAM = [10] + list(range(19, 27))


def build_indices():
    """Compute WF, SF, ZW, ZS for all 240 cells and cache them."""
    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var].load()
    time = da.time

    centers = [(float(la), float(lo)) for la in A_LAT for lo in A_LON]
    n = len(centers)
    out = np.empty((4, n, time.size), dtype=np.float32)
    for k, (psi, lam) in enumerate(centers):
        P = sample_stencil(da, psi, lam)
        WF, SF, ZW, ZS = indices(P, psi)
        out[0, k] = WF; out[1, k] = SF; out[2, k] = ZW; out[3, k] = ZS
        if (k + 1) % 40 == 0:
            print("    %d/%d cells" % (k + 1, n), end="\r")
    print()

    ds_out = xr.Dataset(
        {"WF": (("cell", "time"), out[0]), "SF": (("cell", "time"), out[1]),
         "ZW": (("cell", "time"), out[2]), "ZS": (("cell", "time"), out[3])},
        coords={"time": time, "cell": np.arange(n),
                "cell_lat": ("cell", [c[0] for c in centers]),
                "cell_lon": ("cell", [c[1] for c in centers])})
    ds_out.to_netcdf(CACHE)
    print("cached indices to %s" % CACHE)
    return ds_out


def richness(codes, min_frac=RICH_MIN_FRAC):
    """Types occurring on more than min_frac of records, per cell."""
    n = codes.shape[1]
    out = np.empty(codes.shape[0], dtype=int)
    for i in range(codes.shape[0]):
        v, c = np.unique(codes[i], return_counts=True)
        out[i] = int((c > min_frac * n).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="JJA", choices=sorted(SEASONS))
    ap.add_argument("--thresholds", nargs=2, type=float, default=[4.0, 6.0],
                    metavar=("TUNED", "CANONICAL"))
    args = ap.parse_args()
    t_lo, t_hi = args.thresholds

    ds = xr.open_dataset(CACHE) if CACHE.exists() else build_indices()
    clat = np.asarray(ds.cell_lat.values, float)
    clon = np.asarray(ds.cell_lon.values, float)
    mon = ds["time"].dt.month.values
    sel = np.isin(mon, SEASONS[args.season])
    nday = int(sel.sum())
    print("season %s: %d days, %d cells" % (args.season, nday, clat.size))
    print("thresholds: tuned %.1f, canonical %.1f" % (t_lo, t_hi))

    WF = ds.WF.values[:, sel]; SF = ds.SF.values[:, sel]
    ZW = ds.ZW.values[:, sel]; ZS = ds.ZS.values[:, sel]
    lo = classify(WF, SF, ZW, ZS, t_lo)
    hi = classify(WF, SF, ZW, ZS, t_hi)

    pureC_lo = lo == C_TYPE
    convert = pureC_lo & (hi == LF)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(pureC_lo.sum(axis=1) > 0,
                        convert.sum(axis=1) / np.maximum(pureC_lo.sum(axis=1), 1),
                        np.nan)

    lf_lo = (lo == LF).mean(axis=1) * 100
    lf_hi = (hi == LF).mean(axis=1) * 100
    r_lo = richness(lo); r_hi = richness(hi)

    print("\n" + "=" * 74)
    print("1. THE HEADLINE TEST: P(pure C at %.1f  ->  LF at %.1f)" % (t_lo, t_hi))
    print("=" * 74)
    west = clon < -100.0
    for lbl, m in (("west of 100W", west), ("east of 100W", ~west)):
        f = frac[m]; f = f[np.isfinite(f)]
        print("  %-14s n=%3d   median %.1f%%   p90 %.1f%%   max %.1f%%"
              % (lbl, m.sum(), 100 * np.median(f), 100 * np.percentile(f, 90),
                 100 * f.max()))

    print("\n  cells with the largest pure-C populations at %.1f:" % t_lo)
    ordr = np.argsort(pureC_lo.sum(axis=1))[::-1]
    h_lo = "LF%% at %.0f" % t_lo
    h_hi = "LF%% at %.0f" % t_hi
    print("%9s%9s%10s%10s%12s%12s%9s" % ("lat", "lon", "pureC%", "->LF%",
                                         h_lo, h_hi, "dTypes"))
    for i in ordr[:15]:
        print("%8.1fN%8.1fW%10.1f%10.1f%12.1f%12.1f%9d"
              % (clat[i], abs(clon[i]),
                 100 * pureC_lo[i].mean(), 100 * frac[i],
                 lf_lo[i], lf_hi[i], r_hi[i] - r_lo[i]))

    print("\n" + "=" * 74)
    print("2. TYPE RICHNESS, counted as types on > %.1f%% of records" % (100 * RICH_MIN_FRAC))
    print("   The global JC assessment flags applicability below about %d types."
          % RICH_WARN)
    print("=" * 74)
    for lbl, m in (("west of 100W", west), ("east of 100W", ~west)):
        print("  %-14s at %.1f: median %2d, min %2d, cells below %d: %2d"
              % (lbl, t_lo, np.median(r_lo[m]), r_lo[m].min(), RICH_WARN,
                 int((r_lo[m] < RICH_WARN).sum())))
        print("  %-14s at %.1f: median %2d, min %2d, cells below %d: %2d"
              % ("", t_hi, np.median(r_hi[m]), r_hi[m].min(), RICH_WARN,
                 int((r_hi[m] < RICH_WARN).sum())))

    print("\n" + "=" * 74)
    print("3. SPATIAL PATTERN OF THE CONVERSION FRACTION (%)")
    print("   High values mean the pure-C label is threshold-dependent.")
    print("=" * 74)
    lats = np.array(sorted(set(clat)))[::-1]
    lons = np.array(sorted(set(clon)))
    print("%7s" % "" + "".join("%6.0f" % abs(l) for l in lons[::2]))
    for la in lats:
        row = "%6.1fN" % la
        for l2 in lons[::2]:
            m = (clat == la) & (clon == l2)
            if not m.any() or not np.isfinite(frac[m][0]):
                row += "%6s" % "."
            else:
                row += "%6.0f" % (100 * frac[m][0])
        print(row)
    print("  (every other longitude column shown)")

    print("\n" + "=" * 74)
    print("4. WHAT CHANGES DOMAIN-WIDE")
    print("=" * 74)
    for lbl, c in ((("LF, threshold %.1f" % t_lo), lo == LF),
                   (("LF, threshold %.1f" % t_hi), hi == LF)):
        print("  %-22s %.1f%% of cell-days" % (lbl, 100 * c.mean()))
    for nm, fam in (("anticyclonic family", ANTI_FAM), ("cyclonic family", CYC_FAM)):
        a = 100 * np.isin(lo, fam).mean(); b = 100 * np.isin(hi, fam).mean()
        print("  %-22s %.1f%% -> %.1f%%  (%+.1f)" % (nm, a, b, b - a))
    ra_lo = np.isin(lo, CYC_FAM).sum() / max(np.isin(lo, ANTI_FAM).sum(), 1)
    ra_hi = np.isin(hi, CYC_FAM).sum() / max(np.isin(hi, ANTI_FAM).sum(), 1)
    print("  cyclonic:anticyclonic  %.2f -> %.2f" % (ra_lo, ra_hi))


if __name__ == "__main__":
    main()
