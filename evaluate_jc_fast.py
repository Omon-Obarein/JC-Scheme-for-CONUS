#!/usr/bin/env python3
r"""evaluate_jc_fast.py

Full-CONUS evaluation of the three Jenkinson-Collison configurations
(Baseline, Adaptation A, Adaptation B) against gridMET daily precipitation on
the 0.25 deg grid (6 x 6 gridMET blocks; 1/8 deg as a sensitivity run),
annual and by season.

Same design as evaluate_configurations.py + assemble_eval.py:
  train 1979-2014, test 2015-2025
  omega^2, descriptive, over all years of the season
  cross-validated skill score SS = 1 - MSE_types / MSE_climatology:
      training-period type means predict the test days; a type unseen in
      training falls back to the training climatology (fallback fraction)
  paired year-block bootstrap of dSS between configurations (1000 resamples
      of the 11 test years), Benjamini-Hochberg FDR at q = 0.10
  overfitting diagnostic: omega^2 rises while SS falls relative to Baseline

What changed, and why the numbers are the same:
  - precipitation is read one latitude band at a time from the pre-coarsened
    file, so memory stays near 1-2 GB instead of loading 47 years at once;
  - omega^2 and SS are computed from per-type counts and sums (bincount),
    algebraically identical to the loop over types in eval_vectorized.py;
  - the bootstrap resamples test YEARS, so a replicate's error sum is a
    weighted sum of per-year error sums. Computing it that way gives exactly
    eval_bootstrap.paired_bootstrap and is fast enough for every cell, so
    the bootstrap is no longer thinned.

Additions:
  - applicability mask: an Adaptation A cell is flagged in a season when
    fewer than 16 types occur on more than 0.1% of its records (cell_mask.py
    rule). Each evaluation cell inherits the flag of its parent 2.5 deg cell;
    ANN uses the flag from any season. Summaries are given with and without
    the mask;
  - lag check: SS recomputed with the type series shifted by -1 and +1 day.
    Skill should peak at lag 0 when predictor and predictand are aligned;
  - domain test: the area-weighted mean dSS over CONUS and each region, with
    a 95% interval and p-value from the same year resamples applied to every
    cell at once (domain_tests.csv). This answers "which is better overall".
    Reported for all cells, applicable cells, mid-latitude cells, and the
    subtropical band (cells whose parent 2.5 deg cell is centred south of
    33.5N, so that its cross samples pressure south of 23.5N).

Each latitude band is saved as it finishes (results/eval_0p25/bands_v3), so an
interrupted run continues where it stopped, and --max-bands N stops cleanly
after N new bands. Outputs are assembled once every band is done.

Targets (--transform):
    none     daily precipitation amount (default)
    wetday   wet-day occurrence, precipitation >= 1 mm; SS is then the
             Brier skill score of the type-conditional wet-day probability
    anomaly  temperature anomaly from the 1979-2014 calendar-day climatology
             (+/-15 days), linearly detrended over 1979-2025 per cell, so
             that skill reflects day-to-day circulation control rather than
             the seasonal cycle or the warming trend

Sensitivity options (section 2.7); the defaults reproduce the headline run:
    --labels DIR       catalogues to evaluate (default: the results folder)
    --zone-map FILE    Adaptation B zone of every 0.25 deg cell (from
                       sens_zones.py). Default: results\zonemaps\rcc6.nc
                       when it exists (the headline, cell-by-cell RCC
                       regions); "none" gives each cell the region of its
                       parent 2.5 deg cell instead (the earlier mapping)
    --test-years A-B   withheld years; training uses all other years
    --types 10         aggregate the 27 types to the 10-type scheme (hybrids
                       fold into their directional type; A, C, LF kept). The
                       applicability mask still comes from the 27 types.
    --no-lags          skip the lag check (faster)

Usage (Anaconda Prompt, from the codes folder):
    python evaluate_jc_fast.py --check      a few latitude bands, quick test
    python evaluate_jc_fast.py              precipitation (resumes)
    python evaluate_jc_fast.py --transform wetday --out-name eval_wetday_0p25
    python evaluate_jc_fast.py --precip C:\Users\patan\jc_data\gridmet_t\tmmx_0p25_1979_2025.nc ^
        --var tmmx --transform anomaly --out-name eval_tmax_0p25
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import xarray as xr
    from netCDF4 import Dataset, num2date
except ImportError as e:
    print("Missing package: %s" % e)
    print("conda install -c conda-forge xarray netcdf4")
    sys.exit(1)


# ============================================================
# PATHS AND SETTINGS
# ============================================================

RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
PRECIP = Path(r"C:\Users\patan\jc_data\gridmet_pr\precip_0p25_1979_2025.nc")
OUT_NAME = "eval_0p25"
CODES = Path(__file__).resolve().parent

TRAIN = (1979, 2014)
TEST = (2015, 2025)
TRAIN_LABEL = "1979-2014"
SEASONS = [("ANN", None), ("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]),
           ("JJA", [6, 7, 8]), ("SON", [9, 10, 11])]
CONFIGS = ["baseline", "adapt_A", "adapt_B"]
COMPARISONS = [("adapt_A", "baseline"), ("adapt_B", "baseline"),
               ("adapt_A", "adapt_B")]
NTYPES = 27
NBOOT = 1000
ALPHA_FDR = 0.10
SEED = 42
BAND = 4                 # latitude rows per read
MIN_VALID_FRAC = 0.95    # a cell needs precipitation on 95% of days
LAGS = (-1, 1)

SUBTROPICAL_LAT = 33.5   # crosses centred south of this sample below 23.5N
SUBSETS = ("all", "applicable", "midlatitude", "subtropical")

CLIM_HALF_WINDOW = 15    # calendar-day climatology for anomalies
WET_MM = 1.0             # wet-day threshold

# 27 -> 10-type scheme (Supplement S1): hybrid types fold into their
# directional component; A, C and LF are kept
AGG10 = np.arange(27, dtype=np.int8)
AGG10[11:19] = np.arange(1, 9)
AGG10[19:27] = np.arange(1, 9)

RICH_MIN_FRAC = 0.001    # cell_mask.py: types on > 0.1% of records
RICH_WARN = 16           # cell_mask.py: applicability warning

T_START = time.time()


def log(msg):
    print("[%6.1f min] %s" % ((time.time() - T_START) / 60.0, msg),
          flush=True)


# ============================================================
# STATISTICS
# ============================================================

def type_sums(Y, G, ntypes=NTYPES):
    """Per-cell count and sum of precipitation for every type.

    Y (t, n) float, G (t, n) integer codes 0..ntypes-1.
    Returns cnt, tot with shape (ntypes, n); NaN precipitation is skipped.
    """
    t, n = Y.shape
    idx = G.astype(np.int64) * n + np.arange(n, dtype=np.int64)[None, :]
    fin = np.isfinite(Y)
    if fin.all():
        idx = idx.ravel()
        w = Y.ravel()
    else:
        idx = idx[fin]
        w = Y[fin]
    cnt = np.bincount(idx, minlength=ntypes * n).reshape(ntypes, n)
    tot = np.bincount(idx, weights=w, minlength=ntypes * n).reshape(ntypes, n)
    return cnt.astype(np.float64), tot


def omega2(Y, G):
    """Hays' omega^2 per cell, identical to eval_vectorized.omega_sq."""
    cnt, tot = type_sums(Y, G)
    n = cnt.sum(axis=0)
    S = tot.sum(axis=0)
    Y64 = np.where(np.isfinite(Y), Y, 0.0).astype(np.float64)
    S2 = np.einsum("ij,ij->j", Y64, Y64)
    del Y64
    K = (cnt > 0).sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        grand = S / n
        between_part = np.where(cnt > 0, tot * tot / np.maximum(cnt, 1),
                                0.0).sum(axis=0)
        ss_total = S2 - n * grand * grand
        ss_between = between_part - n * grand * grand
        ss_within = S2 - between_part
        df_within = n - K
        ms_within = np.where(df_within > 0, ss_within / df_within, np.nan)
        om = (ss_between - (K - 1) * ms_within) / (ss_total + ms_within)
    ok = (K >= 2) & (df_within > 0) & (ss_total > 1e-12)
    return np.where(ok, om, np.nan)


def skill(Ytr, Gtr, Yte, Gte, year_id, nyr):
    """Cross-validated SS per cell, fallback fraction, and per-test-year
    sums of squared errors (types and climatology) for the bootstrap.
    Identical to eval_vectorized.ss_vectorized / eval_bootstrap.precompute_se.
    """
    cnt, tot = type_sums(Ytr, Gtr)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        fin_tr = np.isfinite(Ytr)
        clim = np.where(fin_tr, Ytr, 0.0).sum(axis=0, dtype=np.float64) \
            / np.maximum(fin_tr.sum(axis=0), 1)
        clim = np.where(fin_tr.sum(axis=0) > 0, clim, np.nan)
    n = Yte.shape[1]
    pred = means[Gte.astype(np.int64), np.arange(n)[None, :]]
    fb = ~np.isfinite(pred)
    pred = np.where(fb, clim[None, :], pred)
    fin = np.isfinite(Yte)
    se_m = np.where(fin, (Yte - pred) ** 2, 0.0)
    se_c = np.where(fin, (Yte - clim[None, :]) ** 2, 0.0)
    del pred
    smy = np.zeros((nyr, n))
    scy = np.zeros((nyr, n))
    for k in range(nyr):
        rows = year_id == k
        if rows.any():
            smy[k] = se_m[rows].sum(axis=0)
            scy[k] = se_c[rows].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tot_c = scy.sum(axis=0)
        SS = np.where(tot_c > 0, 1.0 - smy.sum(axis=0) / tot_c, np.nan)
    fb_frac = fb.sum(axis=0) / max(Yte.shape[0], 1)
    return SS, fb_frac, smy, scy


def boot_counts(rng, nyr, nboot=NBOOT):
    """Year-resampling weights: how often each test year is drawn."""
    W = np.zeros((nboot, nyr))
    for b in range(nboot):
        W[b] = np.bincount(rng.integers(0, nyr, nyr), minlength=nyr)
    return W


def paired_p(smy_a, smy_b, scy, W):
    """Observed dSS = SS_a - SS_b and its two-sided bootstrap p-value,
    identical to eval_bootstrap.paired_bootstrap."""
    with np.errstate(invalid="ignore", divide="ignore"):
        obs = (smy_b.sum(axis=0) - smy_a.sum(axis=0)) / scy.sum(axis=0)
        boot = (W @ smy_b - W @ smy_a) / (W @ scy)
    p = 2.0 * np.minimum((boot <= 0).mean(axis=0), (boot >= 0).mean(axis=0))
    bad = ~np.isfinite(obs) | ~np.isfinite(boot).all(axis=0)
    p[bad] = np.nan
    return obs, p, boot


def bh_fdr(p, alpha=ALPHA_FDR):
    """Benjamini-Hochberg, as eval_core.bh_fdr. NaN is not significant."""
    p = np.asarray(p, dtype=float)
    sig = np.zeros(p.shape, dtype=bool)
    ok = np.isfinite(p)
    if not ok.any():
        return sig
    ps = np.sort(p[ok])
    m = ps.size
    below = ps <= alpha * np.arange(1, m + 1) / m
    if below.any():
        crit = ps[np.nonzero(below)[0].max()]
        sig[ok] = p[ok] <= crit
    return sig


def richness(codes, min_frac=RICH_MIN_FRAC):
    """cell_mask.py: number of types on more than min_frac of records."""
    out = np.empty(codes.shape[0], dtype=int)
    n = codes.shape[1]
    for i in range(codes.shape[0]):
        c = np.bincount(codes[i].astype(np.int64), minlength=NTYPES)
        out[i] = int((c > min_frac * n).sum())
    return out


def circular_window_sum(arr, half):
    """Circular moving sum over the first axis (366 calendar days)."""
    a = np.asarray(arr, dtype=np.float64)
    padded = np.concatenate([a[-half:], a, a[:half]], axis=0)
    csum = np.concatenate([np.zeros((1,) + a.shape[1:]),
                           np.cumsum(padded, axis=0)], axis=0)
    w = 2 * half + 1
    return csum[w:] - csum[:-w]


def calendar_day(months, days):
    """Fixed 366-day calendar: Feb 29 = 60, Mar 1 = 61 in every year."""
    start = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    return start[np.asarray(months) - 1] + np.asarray(days)


def transform_block(Y, args, cd, train):
    """Turn the raw daily field into the evaluation target."""
    if args.transform == "wetday":
        out = (Y >= args.wet_mm).astype(np.float32)
        out[~np.isfinite(Y)] = np.nan
        return out
    if args.transform != "anomaly":
        return Y
    n = Y.shape[1]
    fin = np.isfinite(Y)
    Y0 = np.where(fin, Y, 0.0)
    sums = np.zeros((366, n))
    cnts = np.zeros((366, n))
    for d in range(1, 367):
        rows = train & (cd == d)
        sums[d - 1] = Y0[rows].sum(axis=0, dtype=np.float64)
        cnts[d - 1] = fin[rows].sum(axis=0)
    sw = circular_window_sum(sums, CLIM_HALF_WINDOW)
    cw = circular_window_sum(cnts, CLIM_HALF_WINDOW)
    with np.errstate(invalid="ignore", divide="ignore"):
        clim = np.where(cw > 0, sw / cw, np.nan)
    A = Y.astype(np.float64) - clim[cd - 1]
    if not args.no_detrend:
        t = np.arange(Y.shape[0], dtype=np.float64)[:, None]
        fin = np.isfinite(A)
        cnt = np.maximum(fin.sum(axis=0), 1)
        tm = np.where(fin, t, 0.0).sum(axis=0) / cnt
        am = np.where(fin, A, 0.0).sum(axis=0) / cnt
        dt = np.where(fin, t - tm, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (dt * np.where(fin, A - am, 0.0)).sum(axis=0) \
                / (dt * dt).sum(axis=0)
        A = A - (am + slope * (t - tm))
    return A.astype(np.float32)


def target_label(args):
    if args.transform == "wetday":
        return "wet-day occurrence (precipitation >= %.1f mm)" % args.wet_mm
    if args.transform == "anomaly":
        name = {"tmmx": "maximum temperature", "tmmn": "minimum temperature"}
        return "daily %s anomaly%s" % (
            name.get(args.var, args.var),
            "" if args.no_detrend else ", detrended")
    return "daily precipitation"


# ============================================================
# INPUTS
# ============================================================

def to_days(values):
    return np.asarray(values).astype("datetime64[D]")


def load_labels(results):
    base = xr.open_dataarray(results / "labels_baseline.nc")
    A = xr.open_dataarray(results / "labels_adapt_A.nc")
    B = xr.open_dataarray(results / "labels_adapt_B.nc")
    days = to_days(base.time.values)
    for da in (A, B):
        if not np.array_equal(to_days(da.time.values), days):
            raise RuntimeError("Catalogue time axes differ.")
    A = A.transpose("cell", "time")
    B = B.transpose("zone", "time")
    return {
        "days": days,
        "base": base.values.astype(np.int8),
        "A": A.values.astype(np.int8),
        "A_lat": np.asarray(A.cell_lat.values, dtype=float),
        "A_lon": np.asarray(A.cell_lon.values, dtype=float),
        "B": B.values.astype(np.int8),
        "zones": [str(z) for z in B.zone.values],
    }


def parent_cells(lat, lon, A_lat, A_lon):
    """Nearest Adaptation A centre for every evaluation cell (flat)."""
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    fla, flo = LA.ravel(), LO.ravel()
    out = np.empty(fla.size, dtype=np.int64)
    step = 20000
    for i in range(0, fla.size, step):
        d = (fla[i:i + step, None] - A_lat[None, :]) ** 2 \
            + (flo[i:i + step, None] - A_lon[None, :]) ** 2
        out[i:i + step] = np.argmin(d, axis=1)
    return out


def zone_of_A(A_lat, A_lon, zones, lookup_path):
    lut = json.load(open(lookup_path))
    if [str(z) for z in lut["zone_names"]] != zones:
        raise RuntimeError("Zone order in cell_zone_lookup.json %s differs "
                           "from labels_adapt_B.nc %s"
                           % (lut["zone_names"], zones))
    keys = np.array([[float(x) for x in k.split(",")]
                     for k in lut["assignment"].keys()])
    vals = np.array(list(lut["assignment"].values()), dtype=np.int64)
    out = np.empty(A_lat.size, dtype=np.int64)
    for i in range(A_lat.size):
        d = (keys[:, 0] - A_lat[i]) ** 2 + (keys[:, 1] - A_lon[i]) ** 2
        out[i] = vals[int(np.argmin(d))]
    return out


def read_precip_axes(path):
    nc = Dataset(str(path), "r")
    tv = nc.variables["time"]
    dates = num2date(tv[:], tv.units, calendar=getattr(tv, "calendar",
                                                       "standard"),
                     only_use_cftime_datetimes=False,
                     only_use_python_datetimes=True)
    days = np.array([np.datetime64(d.strftime("%Y-%m-%d")) for d in dates])
    lat = np.asarray(nc.variables["lat"][:], dtype=float)
    lon = np.asarray(nc.variables["lon"][:], dtype=float)
    return nc, days, lat, lon


# ============================================================
# MAIN
# ============================================================

def main():
    global TRAIN, TEST, TRAIN_LABEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="only the bands covering 35-38N, as the old --check")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--precip", default=str(PRECIP),
                    help="input file (precipitation or temperature)")
    ap.add_argument("--var", default="precip",
                    help="variable name in the input file")
    ap.add_argument("--transform", default="none",
                    choices=("none", "wetday", "anomaly"))
    ap.add_argument("--wet-mm", type=float, default=WET_MM)
    ap.add_argument("--no-detrend", action="store_true",
                    help="anomaly targets: keep the long-term trend")
    ap.add_argument("--codes", default=str(CODES))
    ap.add_argument("--out-name", default=OUT_NAME,
                    help="results subfolder, e.g. eval_0p125 for 1/8 deg")
    ap.add_argument("--nboot", type=int, default=NBOOT)
    ap.add_argument("--max-bands", type=int, default=0,
                    help="process at most this many new bands, then stop")
    ap.add_argument("--labels", default=None,
                    help="folder with labels_*.nc (default: --results)")
    ap.add_argument("--zone-map", default=None,
                    help="0.25 deg Adaptation B zone map (sens_zones.py)")
    ap.add_argument("--test-years", default="%d-%d" % TEST,
                    help="withheld years, e.g. 1979-1987")
    ap.add_argument("--types", type=int, choices=(27, 10), default=27)
    ap.add_argument("--no-lags", action="store_true")
    args = ap.parse_args()
    a_, _, b_ = args.test_years.partition("-")
    TEST = (int(a_), int(b_ or a_))

    results = Path(args.results)
    outdir = results / (args.out_name + ("_check" if args.check else ""))
    outdir.mkdir(parents=True, exist_ok=True)
    banddir = outdir / "bands_v3"
    banddir.mkdir(exist_ok=True)

    lab = load_labels(Path(args.labels) if args.labels else results)
    nc, pdays, lat, lon = read_precip_axes(args.precip)
    if not np.array_equal(pdays, lab["days"]):
        raise RuntimeError("Precipitation days (%s..%s, %d) differ from the "
                           "catalogue days (%s..%s, %d)."
                           % (pdays[0], pdays[-1], pdays.size, lab["days"][0],
                              lab["days"][-1], lab["days"].size))
    T = pdays.size
    nlat, nlon = lat.size, lon.size
    log("precipitation %d x %d cells, %d days, aligned with catalogues"
        % (nlat, nlon, T))

    years = pdays.astype("datetime64[Y]").astype(int) + 1970
    months = pdays.astype("datetime64[M]").astype(int) % 12 + 1
    test = (years >= TEST[0]) & (years <= TEST[1])
    train = ~test
    TRAIN = (int(years[train].min()), int(years[train].max()))
    gap = set(range(TRAIN[0], TRAIN[1] + 1)) - set(years[train].tolist())
    TRAIN_LABEL = ("%d-%d" % TRAIN) if not gap else \
        ("%d-%d without %d-%d" % (TRAIN + TEST))
    if not test.any() or not train.any():
        raise RuntimeError("test years %d-%d leave no training or test data"
                           % TEST)
    test_years = np.arange(TEST[0], TEST[1] + 1)
    nyr = test_years.size
    year_id_all = years - TEST[0]

    smask = {}
    for s, mons in SEASONS:
        smask[s] = np.ones(T, bool) if mons is None else np.isin(months, mons)

    # parents, regions, applicability
    aidx = parent_cells(lat, lon, lab["A_lat"], lab["A_lon"])
    if args.zone_map is None and (results / "zonemaps" / "rcc6.nc").exists():
        args.zone_map = str(results / "zonemaps" / "rcc6.nc")
    if args.zone_map and args.zone_map.lower() == "none":
        args.zone_map = None
    if args.zone_map:
        zm = xr.open_dataset(args.zone_map)
        znames = str(zm.attrs["zone_names"]).split("|")
        if znames != lab["zones"]:
            raise RuntimeError("Zone order in %s %s differs from the B "
                               "catalogue %s" % (args.zone_map, znames,
                                                 lab["zones"]))
        if not (np.allclose(zm.lat.values, lat) and
                np.allclose(zm.lon.values, lon)):
            raise RuntimeError("%s is not on the evaluation grid"
                               % args.zone_map)
        cell_zone = zm.zone.values.astype(np.int64).ravel()
        log("Adaptation B zones from %s (cell by cell)" % args.zone_map)
    else:
        A_zone = zone_of_A(lab["A_lat"], lab["A_lon"], lab["zones"],
                           Path(args.codes) / "cell_zone_lookup.json")
        cell_zone = A_zone[aidx]
    keepA = {}
    for s, mons in SEASONS[1:]:
        keepA[s] = richness(lab["A"][:, smask[s]]) >= RICH_WARN
    keepA["ANN"] = np.logical_and.reduce([keepA[s] for s, _ in SEASONS[1:]])
    if args.types == 10:
        for k in ("base", "A", "B"):
            lab[k] = AGG10[lab[k]]
        log("types aggregated to the 10-type scheme (+ LF)")
    for s, _ in SEASONS:
        log("applicable Adaptation A cells %s: %d of %d"
            % (s, keepA[s].sum(), keepA[s].size))

    rng = np.random.default_rng(SEED)
    W = dict((s, boot_counts(rng, nyr, args.nboot)) for s, _ in SEASONS)

    # output fields
    def blank():
        return np.full(nlat * nlon, np.nan, dtype=np.float32)

    F = {}
    for c in CONFIGS:
        for s, _ in SEASONS:
            for k in ("SS", "omega2", "fallback", "SS_lagm1", "SS_lagp1"):
                F["%s_%s_%s" % (c, k, s)] = blank()
    for ca, cb in COMPARISONS:
        for s, _ in SEASONS:
            F["%s_dSS_vs_%s_%s" % (ca, cb, s)] = blank()
            F["%s_p_vs_%s_%s" % (ca, cb, s)] = blank()
    land = np.zeros(nlat * nlon, dtype=bool)

    pvar = nc.variables[args.var]
    dom_ = (pdays - pdays.astype("datetime64[M]")).astype(int) + 1
    cd_all = calendar_day(months, dom_)
    log("target: %s" % target_label(args))
    pvar.set_auto_maskandscale(True)
    bands = list(range(0, nlat, BAND))
    if args.check:
        bands = [b for b in bands if lat[b] >= 34.9 and lat[b] <= 38.1]
    base1d = lab["base"]
    lag_ok = {-1: np.arange(T) >= 1, 1: np.arange(T) <= T - 2}

    keys = list(F.keys())
    nreg = 1 + len(lab["zones"])
    dshape = (len(COMPARISONS), len(SEASONS), len(SUBSETS), nreg)
    dom_boot = np.zeros(dshape + (args.nboot,))
    dom_obs = np.zeros(dshape)
    dom_w = np.zeros(dshape)
    new_bands = 0
    for bi, b0 in enumerate(bands):
        b1 = min(b0 + BAND, nlat)
        bfile = banddir / ("band_%03d.npz" % b0)
        if bfile.exists():
            continue
        if args.max_bands and new_bands >= args.max_bands:
            break
        new_bands += 1
        raw = pvar[:, b0:b1, :]
        block = np.ma.filled(raw.astype(np.float32), np.nan) \
            if np.ma.isMaskedArray(raw) else np.asarray(raw, np.float32)
        Y = block.reshape(T, -1)
        cols = np.nonzero(np.isfinite(Y).mean(axis=0) >= MIN_VALID_FRAC)[0]
        if cols.size == 0:
            np.savez(bfile, flat=np.zeros(0, dtype=np.int64),
                 dom_boot=np.zeros(dshape + (args.nboot,)),
                 dom_obs=np.zeros(dshape), dom_w=np.zeros(dshape))
            continue
        Y = transform_block(np.ascontiguousarray(Y[:, cols]), args, cd_all,
                            train)
        flat = b0 * nlon + cols
        land[flat] = True
        a = aidx[flat]
        z = cell_zone[flat]
        n = cols.size

        wcell = np.cos(np.deg2rad(lat[flat // nlon]))
        b_boot = np.zeros(dshape + (args.nboot,))
        b_obs = np.zeros(dshape)
        b_w = np.zeros(dshape)
        G = {"baseline": np.broadcast_to(base1d[:, None], (T, n)),
             "adapt_A": np.ascontiguousarray(lab["A"][a].T),
             "adapt_B": np.ascontiguousarray(lab["B"][z].T)}
        Glag = {}
        for L in (() if args.no_lags else LAGS):
            Glag[L] = {"baseline": np.broadcast_to(
                np.roll(base1d, -L)[:, None], (T, n)),
                "adapt_A": np.roll(G["adapt_A"], -L, axis=0),
                "adapt_B": np.roll(G["adapt_B"], -L, axis=0)}

        for si, (s, _) in enumerate(SEASONS):
            sm = smask[s]
            tr = sm & train
            te = sm & test
            Ytr, Yte = Y[tr], Y[te]
            yid = year_id_all[te]
            errs = {}
            for c in CONFIGS:
                F["%s_omega2_%s" % (c, s)][flat] = omega2(Y[sm], G[c][sm])
                SS, fb, smy, scy = skill(Ytr, G[c][tr], Yte, G[c][te],
                                         yid, nyr)
                F["%s_SS_%s" % (c, s)][flat] = SS
                F["%s_fallback_%s" % (c, s)][flat] = fb
                errs[c] = (smy, scy)
                for L, key in (() if args.no_lags else
                               ((-1, "SS_lagm1"), (1, "SS_lagp1"))):
                    trL = tr & lag_ok[L]
                    teL = te & lag_ok[L]
                    SSL = skill(Y[trL], Glag[L][c][trL], Y[teL],
                                Glag[L][c][teL], year_id_all[teL], nyr)[0]
                    F["%s_%s_%s" % (c, key, s)][flat] = SSL
            for ci, (ca, cb) in enumerate(COMPARISONS):
                obs, p, boot = paired_p(errs[ca][0], errs[cb][0],
                                        errs[ca][1], W[s])
                F["%s_dSS_vs_%s_%s" % (ca, cb, s)][flat] = obs
                F["%s_p_vs_%s_%s" % (ca, cb, s)][flat] = p
                ok = np.isfinite(obs) & np.isfinite(boot).all(axis=0)
                app = keepA[s][a]
                sub = lab["A_lat"][a] < SUBTROPICAL_LAT
                for ui, use in enumerate((ok, ok & app, ok & ~sub, ok & sub)):
                    for ri in range(nreg):
                        sel = use if ri == 0 else use & (z == ri - 1)
                        if not sel.any():
                            continue
                        w = wcell[sel]
                        b_boot[ci, si, ui, ri] = boot[:, sel] @ w
                        b_obs[ci, si, ui, ri] = obs[sel] @ w
                        b_w[ci, si, ui, ri] = w.sum()
        tmp = banddir / ("band_%03d.tmp.npz" % b0)
        np.savez(tmp, flat=flat, dom_boot=b_boot, dom_obs=b_obs, dom_w=b_w,
                 **dict((k, F[k][flat]) for k in keys))
        os.replace(tmp, bfile)      # never leaves a half-written band
        elapsed = time.time() - T_START
        left = elapsed / new_bands * (len(bands) - bi - 1) / 60.0
        log("band %d/%d (%.2f-%.2fN): %d cells; about %.0f min left"
            % (bi + 1, len(bands), lat[b0], lat[b1 - 1], n, left))
    nc.close()

    # assemble from the saved bands
    missing = [b for b in bands
               if not (banddir / ("band_%03d.npz" % b)).exists()]
    if missing:
        log("%d of %d bands done; rerun the same command to continue"
            % (len(bands) - len(missing), len(bands)))
        return
    for b0 in bands:
        z = np.load(banddir / ("band_%03d.npz" % b0))
        if "dom_obs" not in z.files:
            raise RuntimeError("%s comes from an older version of this script; "
                               "delete the bands folder and rerun."
                               % (banddir / ("band_%03d.npz" % b0)))
        dom_boot += z["dom_boot"]
        dom_obs += z["dom_obs"]
        dom_w += z["dom_w"]
        flat = z["flat"]
        if flat.size == 0:
            continue
        land[flat] = True
        for k in keys:
            F[k][flat] = z[k]
    log("all %d bands done; assembling outputs" % len(bands))

    # significance after all cells are in
    S = {}
    for ca, cb in COMPARISONS:
        for s, _ in SEASONS:
            S["%s_sig_vs_%s_%s" % (ca, cb, s)] = bh_fdr(
                F["%s_p_vs_%s_%s" % (ca, cb, s)])

    applic = {}
    for s, _ in SEASONS:
        applic[s] = keepA[s][aidx] & land
    region = np.where(land, cell_zone, -1)
    subtrop = land & (lab["A_lat"][aidx] < SUBTROPICAL_LAT)

    write_outputs(outdir, F, S, applic, region, aidx, land, lat, lon,
                  lab["zones"], subtrop, target_label(args), args.transform)
    table = summarize(F, S, applic, region, land, lat, lon, lab["zones"],
                      subtrop)
    table_path = outdir / "summary_by_region_season.csv"
    write_csv(table, table_path)
    dom = domain_tests(dom_boot, dom_obs, dom_w, lab["zones"])
    write_csv(dom, outdir / "domain_tests.csv")
    text = summary_text(table, args, land, keepA, abs(lat[1] - lat[0]), dom)
    (outdir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    log("wrote outputs to %s" % outdir)


# ============================================================
# OUTPUTS
# ============================================================

def write_outputs(outdir, F, S, applic, region, aidx, land, lat, lon, zones,
                  subtrop, target, transform):
    shape = (lat.size, lon.size)
    coords = {"lat": lat, "lon": lon}
    for c in CONFIGS:
        data = {}
        for s, _ in SEASONS:
            for k in ("SS", "omega2", "fallback", "SS_lagm1", "SS_lagp1"):
                data["%s_%s" % (k, s)] = (("lat", "lon"),
                                          F["%s_%s_%s" % (c, k, s)]
                                          .reshape(shape))
        for ca, cb in COMPARISONS:
            if ca != c:
                continue
            for s, _ in SEASONS:
                data["dSS_vs_%s_%s" % (cb, s)] = (
                    ("lat", "lon"), F["%s_dSS_vs_%s_%s" % (ca, cb, s)]
                    .reshape(shape))
                data["p_vs_%s_%s" % (cb, s)] = (
                    ("lat", "lon"), F["%s_p_vs_%s_%s" % (ca, cb, s)]
                    .reshape(shape))
                data["sig_vs_%s_%s" % (cb, s)] = (
                    ("lat", "lon"), S["%s_sig_vs_%s_%s" % (ca, cb, s)]
                    .reshape(shape).astype(np.int8))
        ds = xr.Dataset(data, coords=coords)
        ds.attrs["target"] = target
        ds.attrs["transform"] = transform
        ds.attrs["train"] = TRAIN_LABEL
        ds.attrs["test"] = "%d-%d" % TEST
        ds.attrs["fdr"] = "Benjamini-Hochberg q=%.2f over all land cells" \
            % ALPHA_FDR
        ds.to_netcdf(outdir / ("eval_%s.nc" % c))

    od = {}
    for c in ("adapt_A", "adapt_B"):
        for s, _ in SEASONS:
            dom = F["%s_omega2_%s" % (c, s)] - F["baseline_omega2_%s" % s]
            dss = F["%s_SS_%s" % (c, s)] - F["baseline_SS_%s" % s]
            od["%s_overfit_%s" % (c, s)] = (("lat", "lon"), (
                (dom > 0) & (dss < 0)).reshape(shape).astype(np.int8))
            od["%s_dOmega2_%s" % (c, s)] = (("lat", "lon"), dom.reshape(shape))
            od["%s_dSS_%s" % (c, s)] = (("lat", "lon"), dss.reshape(shape))
    xr.Dataset(od, coords=coords).to_netcdf(outdir / "eval_overfitting.nc")

    md = {"land": (("lat", "lon"), land.reshape(shape).astype(np.int8)),
          "region": (("lat", "lon"), region.reshape(shape).astype(np.int8)),
          "parent_A": (("lat", "lon"), aidx.reshape(shape).astype(np.int16)),
          "subtropical_band": (("lat", "lon"),
                               subtrop.reshape(shape).astype(np.int8))}
    for s, _ in SEASONS:
        md["applicable_%s" % s] = (("lat", "lon"),
                                   applic[s].reshape(shape).astype(np.int8))
    mds = xr.Dataset(md, coords=coords)
    mds["region"].attrs["names"] = ",".join(zones)
    mds["region"].attrs["note"] = "-1 = no data"
    mds.to_netcdf(outdir / "eval_masks.nc")


def summarize(F, S, applic, region, land, lat, lon, zones, subtrop):
    LA = np.repeat(lat, lon.size)
    wts = np.cos(np.deg2rad(LA))
    rows = []
    regs = [("CONUS", land)] + [(zn, region == i) for i, zn in enumerate(zones)]
    for subset in SUBSETS:
        for s, _ in SEASONS:
            base_sel = {"all": land, "applicable": applic[s],
                        "midlatitude": land & ~subtrop,
                        "subtropical": subtrop}[subset]
            for rname, rsel in regs:
                sel = base_sel & rsel
                r = {"subset": subset, "season": s, "region": rname,
                     "n_cells": int(sel.sum())}
                if sel.sum() == 0:
                    rows.append(r)
                    continue
                w = wts[sel]
                for c in CONFIGS:
                    ss = F["%s_SS_%s" % (c, s)][sel]
                    om = F["%s_omega2_%s" % (c, s)][sel]
                    ok = np.isfinite(ss)
                    r["%s_SS_mean" % c] = float(np.average(ss[ok], weights=w[ok])) if ok.any() else np.nan
                    r["%s_SS_median" % c] = float(np.nanmedian(ss))
                    r["%s_pct_SS_pos" % c] = float(100 * np.mean(ss[ok] > 0)) if ok.any() else np.nan
                    r["%s_omega2_median" % c] = float(np.nanmedian(om))
                    oko = np.isfinite(om)
                    r["%s_omega2_mean" % c] = float(np.average(om[oko], weights=w[oko])) if oko.any() else np.nan
                    r["%s_fallback_mean" % c] = float(np.nanmean(F["%s_fallback_%s" % (c, s)][sel]))
                    lm = F["%s_SS_lagm1_%s" % (c, s)][sel]
                    lp = F["%s_SS_lagp1_%s" % (c, s)][sel]
                    okl = ok & np.isfinite(lm) & np.isfinite(lp)
                    r["%s_SS_median_lagm1" % c] = float(np.nanmedian(lm))
                    r["%s_SS_median_lagp1" % c] = float(np.nanmedian(lp))
                    r["%s_pct_lag0_best" % c] = float(100 * np.mean(
                        (ss[okl] >= lm[okl]) & (ss[okl] >= lp[okl]))) if okl.any() else np.nan
                for ca, cb in COMPARISONS:
                    d = F["%s_dSS_vs_%s_%s" % (ca, cb, s)][sel]
                    sg = S["%s_sig_vs_%s_%s" % (ca, cb, s)][sel]
                    ok = np.isfinite(d)
                    tag = "%s_vs_%s" % (ca, cb)
                    r["%s_dSS_median" % tag] = float(np.nanmedian(d))
                    r["%s_pct_sig_better" % tag] = float(100 * np.mean(sg[ok] & (d[ok] > 0))) if ok.any() else np.nan
                    r["%s_pct_sig_worse" % tag] = float(100 * np.mean(sg[ok] & (d[ok] < 0))) if ok.any() else np.nan
                for c in ("adapt_A", "adapt_B"):
                    dom = F["%s_omega2_%s" % (c, s)][sel] - F["baseline_omega2_%s" % s][sel]
                    dss = F["%s_SS_%s" % (c, s)][sel] - F["baseline_SS_%s" % s][sel]
                    ok = np.isfinite(dom) & np.isfinite(dss)
                    r["%s_pct_overfit" % c] = float(100 * np.mean((dom[ok] > 0) & (dss[ok] < 0))) if ok.any() else np.nan
                rows.append(r)
    return rows


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, "")
                vals.append("%.5g" % v if isinstance(v, float) else str(v))
            f.write(",".join(vals) + "\n")


def domain_tests(dom_boot, dom_obs, dom_w, zones):
    """Area-weighted mean dSS per comparison, season, subset and region,
    with a 95% bootstrap interval and two-sided p-value."""
    rows = []
    regs = ["CONUS"] + list(zones)
    for ci, (ca, cb) in enumerate(COMPARISONS):
        for si, (s, _) in enumerate(SEASONS):
            for ui, subset in enumerate(SUBSETS):
                for ri, rname in enumerate(regs):
                    w = dom_w[ci, si, ui, ri]
                    if w <= 0:
                        continue
                    m = dom_obs[ci, si, ui, ri] / w
                    bm = dom_boot[ci, si, ui, ri] / w
                    p = 2.0 * min((bm <= 0).mean(), (bm >= 0).mean())
                    rows.append({
                        "comparison": "%s_minus_%s" % (ca, cb),
                        "season": s, "subset": subset, "region": rname,
                        "mean_dSS_pts": 100.0 * m,
                        "ci_low_pts": 100.0 * float(np.percentile(bm, 2.5)),
                        "ci_high_pts": 100.0 * float(np.percentile(bm, 97.5)),
                        "p_value": max(p, 1.0 / bm.size)})
    return rows


def summary_text(rows, args, land, keepA, res, dom=None):
    L = []
    add = L.append
    add("JC-CONUS EVALUATION, %.3f deg gridMET, train %s, test %d-%d"
        % ((res, TRAIN_LABEL) + TEST))
    extra = []
    if args.labels:
        extra.append("catalogues %s" % args.labels)
    if args.zone_map:
        extra.append("B zones %s" % Path(args.zone_map).stem)
    if args.types == 10:
        extra.append("10-type scheme")
    if extra:
        add("sensitivity run: " + "; ".join(extra))
    add("target: %s%s" % (target_label(args), "; SS is the Brier skill score"
                          if args.transform == "wetday" else ""))
    add("=" * 74)
    add("land cells evaluated: %d    bootstrap: %d year-block resamples, "
        "BH-FDR q = %.2f" % (land.sum(), args.nboot, ALPHA_FDR))
    add("applicability: Adaptation A cells with >= %d types on > 0.1%% of "
        "records" % RICH_WARN)
    add("")
    for subset in ("applicable", "all"):
        add("CONUS, %s cells" % subset)
        add("-" * 74)
        add("%-4s %7s | %-17s | %-17s | %-23s"
            % ("", "cells", "median SS x100", "median omega2 x100",
               "% cells sig. better"))
        add("%-4s %7s | %5s %5s %5s | %5s %5s %5s | %7s %7s %7s"
            % ("", "", "Base", "A", "B", "Base", "A", "B", "A>Base",
               "B>Base", "A>B / B>A"))
        for r in rows:
            if r["subset"] != subset or r["region"] != "CONUS":
                continue
            if r["n_cells"] == 0:
                continue
            add("%-4s %7d | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %7.1f %7.1f %5.1f/%-5.1f"
                % (r["season"], r["n_cells"],
                   100 * r["baseline_SS_median"], 100 * r["adapt_A_SS_median"],
                   100 * r["adapt_B_SS_median"],
                   100 * r["baseline_omega2_median"],
                   100 * r["adapt_A_omega2_median"],
                   100 * r["adapt_B_omega2_median"],
                   r["adapt_A_vs_baseline_pct_sig_better"],
                   r["adapt_B_vs_baseline_pct_sig_better"],
                   r["adapt_A_vs_adapt_B_pct_sig_better"],
                   r["adapt_A_vs_adapt_B_pct_sig_worse"]))
        add("")
    add("By region, applicable cells, median SS x100 (Base / A / B) and "
        "% cells A sig. better than B / B sig. better than A")
    add("-" * 74)
    for r in rows:
        if r["subset"] != "applicable" or r["region"] == "CONUS":
            continue
        if r["n_cells"] == 0:
            continue
        add("%-4s %-12s %6d | %5.1f %5.1f %5.1f | %5.1f / %-5.1f"
            % (r["season"], r["region"], r["n_cells"],
               100 * r["baseline_SS_median"], 100 * r["adapt_A_SS_median"],
               100 * r["adapt_B_SS_median"],
               r["adapt_A_vs_adapt_B_pct_sig_better"],
               r["adapt_A_vs_adapt_B_pct_sig_worse"]))
    add("")
    add("Lag check, applicable cells: median SS x100 at lag -1 / 0 / +1, "
        "and % cells where lag 0 is best")
    add("-" * 74)
    for r in rows:
        if r["subset"] != "applicable" or r["region"] != "CONUS":
            continue
        for c, nm in (("baseline", "Base"), ("adapt_A", "A"),
                      ("adapt_B", "B")):
            add("%-4s %-4s %6.1f %6.1f %6.1f   lag 0 best in %5.1f%%"
                % (r["season"], nm, 100 * r["%s_SS_median_lagm1" % c],
                   100 * r["%s_SS_median" % c],
                   100 * r["%s_SS_median_lagp1" % c],
                   r["%s_pct_lag0_best" % c]))
    add("")
    add("Overfitting (omega2 up but SS down vs Baseline), applicable cells, %")
    add("-" * 74)
    for r in rows:
        if r["subset"] != "applicable" or r["region"] != "CONUS":
            continue
        add("%-4s A %5.1f   B %5.1f" % (r["season"], r["adapt_A_pct_overfit"],
                                       r["adapt_B_pct_overfit"]))
    add("")
    if dom:
        add("")
        add("Overall: area-weighted mean dSS, percentage points "
            "[95% interval], by cell subset")
        add("-" * 74)
        for subset in SUBSETS:
            add("%s cells" % subset)
            for comp, lab_ in (("adapt_A_minus_baseline", "A - Base"),
                               ("adapt_B_minus_baseline", "B - Base"),
                               ("adapt_A_minus_adapt_B", "A - B")):
                line = "  %-9s" % lab_
                for s, _ in SEASONS:
                    for d in dom:
                        if (d["comparison"] == comp and d["season"] == s and
                                d["subset"] == subset and
                                d["region"] == "CONUS"):
                            line += "  %s %+.1f [%+.1f,%+.1f]" % (
                                s, d["mean_dSS_pts"], d["ci_low_pts"],
                                d["ci_high_pts"])
                add(line)
    add("")
    add("Runtime: %.1f minutes" % ((time.time() - T_START) / 60.0))
    return "\n".join(L)


if __name__ == "__main__":
    main()
