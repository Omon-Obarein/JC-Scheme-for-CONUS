#!/usr/bin/env python3
r"""download_gridmet_temperature_ncss.py

Fast route to gridMET daily Tmax (tmmx) and Tmin (tmmn), 1979-2025, on the
0.25 deg evaluation grid of precip_0p25_1979_2025.nc.

Instead of downloading the full 1/24 deg yearly files, the THREDDS NetCDF
Subset Service (NCSS) on the gridMET server is asked for every 6th native
pixel in latitude and longitude (horizStride=6). Each 6 x 6 block of the
0.25 deg grid then holds exactly one native pixel, about 3 km from the block
centre. This cuts the transfer by a factor of 36 (roughly 1.5 to 3 GB in
total for both variables). The 0.25 deg value is that pixel, not the 6 x 6
block mean used for precipitation. For daily temperature anomalies the
difference is small, and all three classification configurations are scored
against the same target.

If the server ignores the stride and returns more pixels, the script falls
back to the mean of all pixels inside each block, so the output is always on
the precipitation grid. A year that NCSS cannot deliver is taken from the
native yearly file instead, sampled at the same pixels.

Cells that are not valid in the precipitation file are set to missing, so
temperature and precipitation are evaluated over the same land cells.

Output (degrees C, same layout as before, so the evaluation commands are
unchanged):
    C:\Users\patan\jc_data\gridmet_t\tmmx_0p25_1979_2025.nc
    C:\Users\patan\jc_data\gridmet_t\tmmn_0p25_1979_2025.nc

The run is resumable: each output records the years already written.

Usage (Anaconda Prompt, from the codes folder):
    python download_gridmet_temperature_ncss.py --check
        one year of tmmx (about 15-35 MB), validation and a time estimate
    python download_gridmet_temperature_ncss.py
        tmmx and tmmn, 1979-2025
    python download_gridmet_temperature_ncss.py --var tmmn
        one variable only
    python download_gridmet_temperature_ncss.py --years 1979-1995
        part of the period (rerun later for the rest)

Requirements: requests, netcdf4, numpy
"""

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

try:
    import requests
    from netCDF4 import Dataset, num2date
except ImportError as e:
    print("Missing package: %s" % e)
    print("conda install -c conda-forge requests netcdf4")
    sys.exit(1)

NCSS_BASE = "http://thredds.northwestknowledge.net:8080/thredds/ncss"
NATIVE_BASE = "http://www.northwestknowledge.net/metdata/data"
DATA = Path(r"C:\Users\patan\jc_data")
OUTDIR = DATA / "gridmet_t"
PRECIP_GRID = DATA / "gridmet_pr" / "precip_0p25_1979_2025.nc"
YEARS = list(range(1979, 2026))
VARS = ["tmmx", "tmmn"]
NCSS_NAME = {"tmmx": "daily_maximum_temperature",
             "tmmn": "daily_minimum_temperature"}
LONG = {"tmmx": "daily maximum near-surface air temperature",
        "tmmn": "daily minimum near-surface air temperature"}

STRIDE = 6                 # 6 native pixels = 0.25 deg
NATIVE = 1.0 / 24.0        # native gridMET spacing (deg)
METHOD = "ncss_stride6"    # written to the output; guards against mixing
SLAB = 61
CHUNK = 1 << 20
MAX_RETRIES = 4
RETRY_WAIT_S = 20
MIN_DAY_COVER = 0.90       # share of land cells that must be valid each day

T0 = time.time()
STOP = threading.Event()      # set to stop pending downloads after an abort


def log(msg):
    print("[%6.1f min] %s" % ((time.time() - T0) / 60.0, msg), flush=True)


class BadYear(Exception):
    pass


# ============================================================
# TARGET GRID
# ============================================================

def target_grid(path):
    """Block centres (ascending) and the precipitation land mask."""
    with Dataset(str(path), "r") as nc:
        lat = np.asarray(nc.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(nc.variables["lon"][:], dtype=np.float64)
        pv = [v for v in nc.variables.values() if len(v.dimensions) == 3][0]
        first = np.ma.filled(pv[:31, :, :].astype(np.float32), np.nan)
    if lat[0] > lat[-1]:
        raise RuntimeError("%s: expected ascending latitude" % path)
    land = np.isfinite(first).any(axis=0)
    return lat, lon, land


def ncss_params(var, year, lat, lon, stride):
    """Bounding box whose north-west corner is a native pixel centre, so the
    stride lands one pixel inside every 0.25 deg block."""
    half = NATIVE / 2.0
    eps = 1e-5
    return {
        "var": NCSS_NAME[var],
        "north": "%.6f" % (lat[-1] + half + eps),
        "south": "%.6f" % (lat[0] - 0.1),
        "west": "%.6f" % (lon[0] - half - eps),
        "east": "%.6f" % (lon[-1] + 0.1),
        "disableProjSubset": "on",
        "horizStride": str(stride),
        "time_start": "%d-01-01T00:00:00Z" % year,
        "time_end": "%d-12-31T00:00:00Z" % year,
        "timeStride": "1",
        "addLatLon": "true",
        "accept": "netcdf",
    }


# ============================================================
# DOWNLOAD (worker threads: network and plain file writes only)
# ============================================================

def fetch(url, params, target, label, quiet=False):
    tmp = target.with_suffix(".part")
    t0 = time.time()
    for attempt in range(1, MAX_RETRIES + 1):
        if STOP.is_set():
            raise IOError("stopped")
        try:
            with requests.get(url, params=params, stream=True,
                              timeout=(30, 1200)) as r:
                if r.status_code != 200:
                    txt = r.text[:400].replace("\n", " ")
                    raise IOError("HTTP %d from %s : %s"
                                  % (r.status_code, r.url, txt))
                total = int(r.headers.get("Content-Length", 0))
                got = 0
                with open(tmp, "wb") as f:
                    for part in r.iter_content(CHUNK):
                        if STOP.is_set():
                            raise IOError("stopped")
                        f.write(part)
                        got += len(part)
                        if not quiet and total:
                            print("\r  %s: %6.0f / %.0f MB"
                                  % (label, got / 1e6, total / 1e6),
                                  end="", flush=True)
                if not quiet and total:
                    print()
            if total and got != total:
                raise IOError("size mismatch %d != %d" % (got, total))
            with open(tmp, "rb") as f:
                magic = f.read(4)
            if magic[:3] != b"CDF" and magic != b"\x89HDF":
                raise IOError("response is not a netCDF file")
            tmp.replace(target)
            return target, got, time.time() - t0
        except Exception as e:
            print("\n  %s: attempt %d/%d failed: %s"
                  % (label, attempt, MAX_RETRIES, e), flush=True)
            if tmp.exists():
                tmp.unlink()
            if attempt == MAX_RETRIES or STOP.is_set():
                raise
            STOP.wait(RETRY_WAIT_S)


def ncss_url(var, base):
    return "%s/agg_met_%s_1979_CurrentYear_CONUS.nc" % (base, var)


def full_url(var, year, lat, lon, base, stride):
    return requests.Request("GET", ncss_url(var, base),
                            params=ncss_params(var, year, lat, lon,
                                               stride)).prepare().url


def fetch_ncss(var, year, lat, lon, workdir, base, stride):
    target = workdir / ("%s_%d_ncss.nc" % (var, year))
    if target.exists():
        return target, target.stat().st_size, 0.0
    return fetch(ncss_url(var, base), ncss_params(var, year, lat, lon, stride), target,
                 "%s %d" % (var, year), quiet=True)


def fetch_native(var, year, workdir, base):
    target = workdir / ("%s_%d.nc" % (var, year))
    if target.exists():
        return target, target.stat().st_size, 0.0
    url = "%s/%s_%d.nc" % (base, var, year)
    return fetch(url, None, target, "%s %d native" % (var, year))


# ============================================================
# READING AND MAPPING (main thread only)
# ============================================================

def describe(path):
    """Variable, axis order, coordinates and dates of a gridMET file."""
    with Dataset(str(path), "r") as nc:
        v3 = [n for n, v in nc.variables.items() if len(v.dimensions) == 3]
        if len(v3) != 1:
            raise BadYear("%s: expected one 3-D variable, found %s"
                          % (path.name, v3))
        name = v3[0]
        v = nc.variables[name]
        dims = list(v.dimensions)
        ilat = [i for i, d in enumerate(dims) if "lat" in d.lower()
                or d.lower() == "y"]
        ilon = [i for i, d in enumerate(dims) if "lon" in d.lower()
                or d.lower() == "x"]
        if len(ilat) != 1 or len(ilon) != 1:
            raise BadYear("%s: cannot tell latitude from longitude in %s"
                          % (path.name, dims))
        it = [i for i in range(3) if i not in (ilat[0], ilon[0])][0]

        def coord(dimname, keys):
            if dimname in nc.variables:
                return np.asarray(nc.variables[dimname][:], dtype=np.float64)
            for k in keys:
                if k in nc.variables and nc.variables[k].ndim == 1:
                    return np.asarray(nc.variables[k][:], dtype=np.float64)
            raise BadYear("%s: no coordinate for %s" % (path.name, dimname))

        lat = coord(dims[ilat[0]], ("lat", "latitude"))
        lon = coord(dims[ilon[0]], ("lon", "longitude"))
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        tv = nc.variables[dims[it]]
        dates = num2date(tv[:], tv.units,
                         calendar=getattr(tv, "calendar", "standard"),
                         only_use_cftime_datetimes=False,
                         only_use_python_datetimes=True)
        units = str(getattr(v, "units", "K"))
    days = np.array([np.datetime64(d.strftime("%Y-%m-%d")) for d in dates])
    return {"name": name, "order": (it, ilat[0], ilon[0]), "lat": lat,
            "lon": lon, "days": days, "units": units}


def indicator(coords, centres):
    """M[b, k] = 1 when returned pixel k lies inside block b."""
    step = centres[1] - centres[0]
    idx = np.rint((coords - centres[0]) / step).astype(np.int64)
    ok = (idx >= 0) & (idx < centres.size)
    ok[ok] &= np.abs(coords[ok] - centres[idx[ok]]) <= step / 2.0 + 1e-6
    M = np.zeros((centres.size, coords.size), dtype=np.float32)
    M[idx[ok], np.nonzero(ok)[0]] = 1.0
    return M


def mapping(info, lat, lon):
    R = indicator(info["lat"], lat)                 # (nlat_out, nlat_in)
    C = indicator(info["lon"], lon).T               # (nlon_in, nlon_out)
    nr, nc = R.sum(axis=1), C.sum(axis=0)
    if (nr == 0).any() or (nc == 0).any():
        raise BadYear("returned grid leaves %d latitude rows and %d longitude "
                      "columns of the 0.25 deg grid empty"
                      % ((nr == 0).sum(), (nc == 0).sum()))
    return R, C, np.outer(nr, nc)


def to_celsius(x, units):
    u = units.strip().lower()
    return x - 273.15 if u in ("k", "kelvin", "degk", "degrees_k") else x


def read_year(path, info, R, C, P, year, land, rows=None, cols=None):
    """(days, nlat, nlon) float32 in C on the target grid."""
    expect = np.arange(np.datetime64("%d-01-01" % year),
                       np.datetime64("%d-01-01" % (year + 1)))
    if info["days"].size != expect.size or not np.all(info["days"] == expect):
        raise BadYear("%s holds %d days, not every day of %d in order"
                      % (path.name, info["days"].size, year))
    it, ila, ilo = info["order"]
    out = np.empty((expect.size, R.shape[0], C.shape[1]), dtype=np.float32)
    with Dataset(str(path), "r") as nc:
        v = nc.variables[info["name"]]
        v.set_auto_maskandscale(True)
        npix = v.size // max(v.shape[it], 1)
        slab = int(min(SLAB, max(5, 2e7 // npix)))     # keep memory modest
        for s0 in range(0, expect.size, slab):
            s1 = min(s0 + slab, expect.size)
            sl = [slice(None)] * 3
            sl[it] = slice(s0, s1)
            x = np.ma.filled(np.ma.asarray(v[tuple(sl)]).astype(np.float32),
                             np.nan)
            x = np.transpose(x, (it, ila, ilo))
            if rows is not None:
                x = x[:, rows, :][:, :, cols]
            fin = np.isfinite(x)
            s = R @ np.where(fin, x, 0.0).astype(np.float32) @ C
            n = R @ fin.astype(np.float32) @ C
            with np.errstate(invalid="ignore", divide="ignore"):
                blk = np.where(2 * n > P, s / np.maximum(n, 1), np.nan)
            out[s0:s1] = to_celsius(blk, info["units"])
    out[:, ~land] = np.nan
    cover = np.isfinite(out[:, land]).mean(axis=1)
    if cover.min() < MIN_DAY_COVER:
        bad = expect[cover < MIN_DAY_COVER]
        raise BadYear("%d: %d day(s) with fewer than %.0f%% of land cells "
                      "valid (first %s)" % (year, bad.size,
                                            100 * MIN_DAY_COVER, bad[0]))
    lo, hi = np.nanmin(out), np.nanmax(out)
    if lo < -65 or hi > 60:
        raise BadYear("%d: values %.1f..%.1f C are not plausible" %
                      (year, lo, hi))
    return out


def sample_coords(info, R, C, P):
    """Mean coordinate of the returned pixels inside each block."""
    slat = (R @ info["lat"].astype(np.float32)) / R.sum(axis=1)
    slon = (info["lon"].astype(np.float32) @ C) / C.sum(axis=0)
    return slat.astype(np.float64), slon.astype(np.float64)


def native_rows_cols(info, slat, slon):
    """Native pixels nearest the sample coordinates used for the NCSS years."""
    rows = np.array([np.argmin(np.abs(info["lat"] - y)) for y in slat])
    cols = np.array([np.argmin(np.abs(info["lon"] - x)) for x in slon])
    if (np.abs(info["lat"][rows] - slat).max() > NATIVE / 4 or
            np.abs(info["lon"][cols] - slon).max() > NATIVE / 4):
        raise BadYear("native grid does not contain the NCSS sample pixels")
    return rows, cols


# ============================================================
# OUTPUT
# ============================================================

def open_output(path, var, lat, lon, all_days):
    if path.exists():
        nc = Dataset(str(path), "a")
        if getattr(nc, "method", "") == METHOD:
            done = set(int(y) for y in str(nc.years_complete).split() if y)
            return nc, done
        nc.close()
        old = path.with_name(path.stem + "_blockmean_partial.nc")
        path.replace(old)
        log("existing %s came from the block-mean script; renamed to %s"
            % (path.name, old.name))
    nc = Dataset(str(path), "w", format="NETCDF4")
    nc.createDimension("time", all_days.size)
    nc.createDimension("lat", lat.size)
    nc.createDimension("lon", lon.size)
    t = nc.createVariable("time", "i4", ("time",))
    t.units = "days since %s" % all_days[0]
    t.calendar = "standard"
    t[:] = (all_days - all_days[0]).astype(np.int32)
    la = nc.createVariable("lat", "f8", ("lat",))
    la.units = "degrees_north"
    la[:] = lat
    lo = nc.createVariable("lon", "f8", ("lon",))
    lo.units = "degrees_east"
    lo[:] = lon
    for n, d, u in (("sample_lat", "lat", "degrees_north"),
                    ("sample_lon", "lon", "degrees_east")):
        s = nc.createVariable(n, "f8", (d,), fill_value=np.nan)
        s.units = u
        s.long_name = "mean coordinate of the native pixels used per block"
    v = nc.createVariable(var, "f4", ("time", "lat", "lon"), zlib=True,
                          complevel=4, shuffle=True,
                          chunksizes=(61, 4, lon.size),
                          fill_value=np.float32(np.nan))
    v.units = "degC"
    v.long_name = "gridMET %s on the 0.25 deg grid" % LONG[var]
    v.note = ("native 1/24 deg pixel sampled every %d pixels (THREDDS NCSS "
              "horizStride), one pixel per 0.25 deg block; cells invalid in "
              "precip_0p25 set to missing; gridMET day ends at midnight MST "
              "(07 UTC)" % STRIDE)
    nc.method = METHOD
    nc.points_per_block = ""
    nc.native_fallback_years = ""
    nc.years_complete = ""
    return nc, set()


def write_year(nc, var, data, year, all_days, done, P, slat, slon,
               native=False):
    g0 = int(np.nonzero(all_days == np.datetime64("%d-01-01" % year))[0][0])
    nc.variables[var][g0:g0 + data.shape[0], :, :] = data
    if not np.isfinite(nc.variables["sample_lat"][:].filled(np.nan)).any():
        nc.variables["sample_lat"][:] = slat
        nc.variables["sample_lon"][:] = slon
    ppb = "%d-%d" % (P.min(), P.max())
    if ppb not in str(nc.points_per_block).split():
        nc.points_per_block = (str(nc.points_per_block) + " " + ppb).strip()
    if native:
        nc.native_fallback_years = (str(nc.native_fallback_years) + " %d"
                                    % year).strip()
    done.add(year)
    nc.years_complete = " ".join(str(d) for d in sorted(done))
    nc.sync()


# ============================================================
# MAIN
# ============================================================

def check_report(info, R, C, P, data, land, lat, lon, nbytes, secs, args,
                 n_requests):
    slat, slon = sample_coords(info, R, C, P)
    dlat = (slat - lat) * 111.2
    dlon = (slon - lon) * 111.2 * np.cos(np.radians(lat.mean()))
    print("  returned grid: %d x %d pixels, %s"
          % (info["lat"].size, info["lon"].size,
             "one per 0.25 deg block" if P.max() == 1 else
             "%d-%d per block (stride not applied; block means used)"
             % (P.min(), P.max())))
    a, b = np.median(dlat), np.median(dlon)
    print("  sample pixel offset from block centre: %.1f km %s, %.1f km %s"
          % (abs(a), "N" if a >= 0 else "S", abs(b), "E" if b >= 0 else "W"))
    print("  days %d, units %s -> degC, range %.1f..%.1f C"
          % (data.shape[0], info["units"], np.nanmin(data), np.nanmax(data)))
    miss = land & ~np.isfinite(data).any(axis=0)
    print("  precipitation land cells %d, without temperature %d"
          % (land.sum(), miss.sum()))
    jan, jul = np.nanmean(data[:31, land]), np.nanmean(data[181:212, land])
    print("  CONUS land mean: January %.1f C, July %.1f C" % (jan, jul))
    print("  transfer %.1f MB in %.0f s" % (nbytes / 1e6, secs))
    if secs > 0:
        est = secs * n_requests / max(args.workers, 1) / 60.0
        print("  estimate for %d requests with %d workers: about %.0f min"
              % (n_requests, args.workers, est))
    ok = (P.max() == 1 and miss.sum() <= 0.03 * land.sum()
          and -5 < jan < 10 and 20 < jul < 35)
    print("  CHECK %s" % ("PASSED" if ok else "NEEDS A LOOK"))


def run_var(var, years, args, lat, lon, land, workdir):
    all_days = np.arange(np.datetime64("%d-01-01" % YEARS[0]),
                         np.datetime64("%d-01-01" % (YEARS[-1] + 1)))
    if args.check:
        out = Path(args.outdir) / ("%s_0p25_check.nc" % var)
        if out.exists():
            out.unlink()
    else:
        out = Path(args.outdir) / ("%s_0p25_%d_%d.nc"
                                   % (var, YEARS[0], YEARS[-1]))
    nc, done = open_output(out, var, lat, lon, all_days)
    todo = [y for y in years if y not in done]
    if done:
        log("%s: %d years already written, %d to do"
            % (var, len(done & set(years)), len(todo)))
    sl = nc.variables["sample_lat"][:].filled(np.nan)
    slat_ref = sl if np.isfinite(sl).all() else None
    failed = []

    def handle(y, path, nbytes, secs):
        nonlocal slat_ref
        info = describe(path)
        R, C, P = mapping(info, lat, lon)
        data = read_year(path, info, R, C, P, y, land)
        slat, slon = sample_coords(info, R, C, P)
        if slat_ref is not None and np.abs(slat - slat_ref).max() > NATIVE / 4:
            raise BadYear("%d: sample pixels differ from earlier years" % y)
        write_year(nc, var, data, y, all_days, done, P, slat, slon)
        slat_ref = slat
        if args.check:
            check_report(info, R, C, P, data, land, lat, lon, nbytes, secs,
                         args, 2 * len(YEARS))
        log("%s %d written (%.1f MB, %.0f s)" % (var, y, nbytes / 1e6, secs))
        if not args.keep_yearly and not args.check:
            path.unlink()

    if args.check:
        p = workdir / ("%s_%d_ncss.nc" % (var, todo[0]))
        if p.exists():
            p.unlink()                  # fresh request, so the timing is real
    ok_count = [0]
    last_err = [None]
    ex = ThreadPoolExecutor(max_workers=max(args.workers, 1))
    futs = dict((ex.submit(fetch_ncss, var, y, lat, lon, workdir,
                           args.ncss_base, STRIDE), y) for y in todo)
    try:
        for fut in as_completed(futs):
            y = futs[fut]
            try:
                path, nbytes, secs = fut.result()
                handle(y, path, nbytes, secs)
                ok_count[0] += 1
            except Exception as e:
                log("%s %d: subset service failed: %s" % (var, y, e))
                last_err[0] = e
                p = workdir / ("%s_%d_ncss.nc" % (var, y))
                if p.exists():
                    p.unlink()
                failed.append(y)
                if (ok_count[0] == 0 and slat_ref is None and
                        len(failed) >= min(3, len(todo))):
                    STOP.set()
                    break
    finally:
        ex.shutdown(wait=True, cancel_futures=True)

    if STOP.is_set():
        nc.close()
        print("\nThe subset service did not deliver any year. Last error:")
        print("  %s" % last_err[0])
        print("Request that failed (paste into a browser to see the server "
              "reply):")
        print("  %s" % full_url(var, failed[0], lat, lon, args.ncss_base,
                                STRIDE))
        raise SystemExit(1)

    for y in sorted(failed):
        # one more subset request, then the native file at the same pixels
        try:
            path, nbytes, secs = fetch_ncss(var, y, lat, lon, workdir,
                                            args.ncss_base, STRIDE)
            handle(y, path, nbytes, secs)
            continue
        except Exception as e:
            log("%s %d: subset service failed again (%s); using the native "
                "file" % (var, y, e))
            p = workdir / ("%s_%d_ncss.nc" % (var, y))
            if p.exists():
                p.unlink()
        path, nbytes, secs = fetch_native(var, y, workdir, args.native_base)
        info = describe(path)
        sl = nc.variables["sample_lat"][:].filled(np.nan)
        so = nc.variables["sample_lon"][:].filled(np.nan)
        if not np.isfinite(sl).all():
            # nothing from NCSS yet: same pixels the stride would pick
            sl, so = lat + NATIVE / 2.0, lon - NATIVE / 2.0
        rows, cols = native_rows_cols(info, sl, so)
        sub = dict(info, lat=info["lat"][rows], lon=info["lon"][cols])
        R, C, P = mapping(sub, lat, lon)
        data = read_year(path, info, R, C, P, y, land, rows, cols)
        write_year(nc, var, data, y, all_days, done, P, sl, so, native=True)
        log("%s %d written from the native file" % (var, y))
        if not args.keep_yearly:
            path.unlink()
    nc.close()
    left = [y for y in YEARS if y not in done]
    log("%s: %s (%d of %d years complete)"
        % (var, out, len(YEARS) - len(left), len(YEARS)))


def parse_years(s):
    if not s:
        return YEARS
    a, _, b = s.partition("-")
    ys = list(range(int(a), int(b or a) + 1))
    bad = [y for y in ys if y not in YEARS]
    if bad:
        raise SystemExit("years must lie in %d-%d" % (YEARS[0], YEARS[-1]))
    return ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="tmmx for 1979 only, written to a _check file")
    ap.add_argument("--var", choices=VARS, default=None,
                    help="one variable only (default: both)")
    ap.add_argument("--years", default="",
                    help="range such as 1979-1995 (default 1979-2025)")
    ap.add_argument("--workers", type=int, default=3,
                    help="parallel requests (default 3)")
    ap.add_argument("--precip-grid", default=str(PRECIP_GRID),
                    help="0.25 deg precipitation file that sets the grid")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--keep-yearly", action="store_true",
                    help="keep the downloaded yearly files")
    ap.add_argument("--ncss-base", default=NCSS_BASE)
    ap.add_argument("--native-base", default=NATIVE_BASE)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    workdir = outdir / "_yearly"
    workdir.mkdir(parents=True, exist_ok=True)
    pg = Path(args.precip_grid)
    if not pg.exists():
        raise SystemExit("Precipitation grid not found: %s" % pg)
    lat, lon, land = target_grid(pg)
    log("target grid %d x %d from %s, %d land cells"
        % (lat.size, lon.size, pg.name, land.sum()))
    years = YEARS[:1] if args.check else parse_years(args.years)
    vars_ = ["tmmx"] if args.check else ([args.var] if args.var else VARS)
    log("variables %s, years %d-%d, %d parallel requests, output %s"
        % (", ".join(vars_), years[0], years[-1], args.workers, outdir))
    for var in vars_:
        run_var(var, years, args, lat, lon, land, workdir)
    log("done")


if __name__ == "__main__":
    main()
