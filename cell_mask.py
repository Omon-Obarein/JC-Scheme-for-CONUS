#!/usr/bin/env python3
"""Cell-season applicability flag for the Adaptation A catalogue.

The criterion is type richness, counted as the number of the 27 types
occurring on more than 0.1% of records in that cell and season. The global
JC assessment (Fernandez-Granja et al., Clim Dyn 2023) uses this count and
flags applicability as questionable below roughly 16 types.

This replaces an earlier version that flagged cells by their
cyclonic-to-anticyclonic ratio. That criterion was circular: it would have
deleted the Southwest summer thermal low precisely because the thermal low is
what makes the ratio large. Richness is independent of which types dominate,
so a cell can be strongly cyclonic and still pass, as long as it resolves the
variability around that state.

Threshold sensitivity is reported alongside but is NOT used to flag, because
it turned out to track latitude rather than the saturated cells: in JJA the
cells with the highest pure-C fractions convert to LF at only 1-6% when the
canonical 6.0 criterion is restored, while the 25-30N rows convert at 40-80%.

    python cell_mask.py                      # report all rules, all seasons
    python cell_mask.py --season JJA
"""

from __future__ import annotations
import numpy as np
import xarray as xr

RICH_MIN_FRAC = 0.001      # types on more than 0.1% of records
RICH_WARN = 16             # published applicability warning
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11], "ALL": list(range(1, 13))}

# geographic fallback, stated once in the manuscript rather than computed
MIN_LAT = 30.0             # the low-latitude applicability limit


def richness(codes, min_frac=RICH_MIN_FRAC):
    """Types occurring on more than min_frac of records, per cell."""
    n = codes.shape[1]
    out = np.empty(codes.shape[0], dtype=int)
    for i in range(codes.shape[0]):
        v, c = np.unique(codes[i], return_counts=True)
        out[i] = int((c > min_frac * n).sum())
    return out


def cell_keep(A, rule="richness", season="ALL"):
    """Return (keep, label) for an open labels_adapt_A DataArray.

    rule "none"      keep everything
    rule "richness"  drop cells below RICH_WARN types in the given season;
                     with season "worst", drop a cell if it fails in ANY season
    rule "lat"       drop cells south of MIN_LAT, geographic and seasonless
    """
    clat = np.asarray(A.cell_lat.values, dtype=float)
    n = clat.size

    if rule == "none":
        return np.ones(n, dtype=bool), "all %d cells" % n

    if rule == "lat":
        keep = clat >= MIN_LAT
        return keep, "cells at or north of %.1fN" % MIN_LAT

    if rule != "richness":
        raise ValueError("rule must be none, richness or lat")

    codes = A.values
    mon = A["time"].dt.month.values

    if season == "worst":
        keep = np.ones(n, dtype=bool)
        for s in ("DJF", "MAM", "JJA", "SON"):
            sel = np.isin(mon, SEASONS[s])
            keep &= richness(codes[:, sel]) >= RICH_WARN
        lbl = "types >= %d in every season" % RICH_WARN
    else:
        sel = np.isin(mon, SEASONS[season])
        keep = richness(codes[:, sel]) >= RICH_WARN
        lbl = "types >= %d in %s" % (RICH_WARN, season)
    return keep, lbl


def report(A, rule="richness", season="worst"):
    """Print what a rule drops, and return (keep, label)."""
    keep, lbl = cell_keep(A, rule, season)
    clat = np.asarray(A.cell_lat.values, dtype=float)
    clon = np.asarray(A.cell_lon.values, dtype=float)
    n = keep.size
    print("cell flag [%s]: %s" % (rule, lbl))
    print("  keeping %d of %d cells (%.0f%%), flagging %d"
          % (keep.sum(), n, 100.0 * keep.sum() / n, (~keep).sum()))
    if (~keep).any():
        d = np.where(~keep)[0]
        print("  flagged span %.1f-%.1fN, %.1f-%.1fW"
              % (clat[d].min(), clat[d].max(),
                 abs(clon[d].max()), abs(clon[d].min())))
        west = (clon[d] < -100.0).sum()
        print("  of those, %d west of 100W and %d east" % (west, d.size - west))
    return keep, lbl


def main():
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--results",
                    default=r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
    ap.add_argument("--season", default=None,
                    help="one season, or omit to report all")
    args = ap.parse_args()

    A = xr.open_dataarray(Path(args.results) / "labels_adapt_A.nc")
    clat = np.asarray(A.cell_lat.values, dtype=float)
    clon = np.asarray(A.cell_lon.values, dtype=float)
    codes = A.values
    mon = A["time"].dt.month.values

    seasons = [args.season] if args.season else ["DJF", "MAM", "JJA", "SON"]

    print("=" * 70)
    print("TYPE RICHNESS BY SEASON (types on > %.1f%% of records)"
          % (100 * RICH_MIN_FRAC))
    print("=" * 70)
    print("%8s%10s%8s%8s%16s%16s" % ("season", "median", "min", "max",
                                     "below 16 west", "below 16 east"))
    west = clon < -100.0
    for s in seasons:
        sel = np.isin(mon, SEASONS[s])
        r = richness(codes[:, sel])
        print("%8s%10d%8d%8d%16d%16d"
              % (s, np.median(r), r.min(), r.max(),
                 int((r[west] < RICH_WARN).sum()),
                 int((r[~west] < RICH_WARN).sum())))

    print("\n" + "=" * 70)
    print("SPATIAL PATTERN OF RICHNESS, worst season per cell")
    print("=" * 70)
    worst = np.full(clat.size, 99)
    for s in ("DJF", "MAM", "JJA", "SON"):
        sel = np.isin(mon, SEASONS[s])
        worst = np.minimum(worst, richness(codes[:, sel]))
    lats = np.array(sorted(set(clat)))[::-1]
    lons = np.array(sorted(set(clon)))
    print("%7s" % "" + "".join("%5.0f" % abs(l) for l in lons[::2]))
    for la in lats:
        row = "%6.1fN" % la
        for l2 in lons[::2]:
            m = (clat == la) & (clon == l2)
            row += "%5s" % "." if not m.any() else "%5d" % worst[m][0]
        print(row)
    print("  (every other longitude column shown; values below %d are flagged)"
          % RICH_WARN)

    print()
    for rule, season in (("none", "ALL"), ("richness", "worst"),
                         ("richness", "JJA"), ("lat", "ALL")):
        report(A, rule, season)
        print()


if __name__ == "__main__":
    main()
