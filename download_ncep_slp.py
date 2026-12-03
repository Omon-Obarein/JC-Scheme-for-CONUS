#!/usr/bin/env python3
r"""download_ncep_slp.py

NCEP/NCAR Reanalysis 1 sea-level pressure for the reanalysis sensitivity
check of the JC-CONUS study: 6-hourly SLP on the native 2.5 deg grid,
reduced to daily means on the gridMET day and written in exactly the layout
of the ERA5 classification files (era5_mslp_2p5\mslp_2p5_<year>.nc), so the
classification code reads either reanalysis unchanged.

Day convention. gridMET day D runs from 07 UTC on D to 07 UTC on D+1, and
ERA5 is averaged over the 24 hourly fields in that window. NCEP/NCAR has
four analyses a day, so day D is the mean of 12, 18 UTC on D and 00, 06 UTC
on D+1 (each analysis standing for the 6 hours around it, the window is
09 UTC to 09 UTC, two hours later than ERA5's).

Grid. NCEP/NCAR is natively 2.5 deg with points on multiples of 2.5 deg, so
the 15.0-57.5 N, 140.0-52.5 W window is taken as is: no regridding.

Download. Each year is requested from the PSL THREDDS subset service for
the CONUS window only (about 1 MB a year). If that fails, the global yearly
file (about 30 MB) is downloaded and cut. 2026 is needed only for the 00 and
06 UTC analyses of 1 January 2026, which close 31 December 2025.

Output: C:\Users\patan\jc_data\ncep_mslp_2p5\mslp_2p5_1979.nc ... _2025.nc
        (variable mslp, hPa, daily, lat 57.5..15.0, lon -140.0..-52.5)

Usage (Anaconda Prompt, from the codes folder):
    python download_ncep_slp.py --check    1979 only, compared with ERA5
    python download_ncep_slp.py            1979-2025 (resumes)

Requirements: requests, netcdf4, numpy
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

try:
    import requests
    from netCDF4 import Dataset, num2date
except ImportError as e:
    print("Missing package: %s" % e)
    print("pip install requests   (and conda install -c conda-forge netcdf4)")
    sys.exit(1)

DATA = Path(r"C:\Users\patan\jc_data")
OUTDIR = DATA / "ncep_mslp_2p5"
ERA5_DIR = DATA / "era5_mslp_2p5"
YEARS = list(range(1979, 2026))
LAT = np.arange(57.5, 15.0 - 1e-6, -2.5)        # 18 rows, as ERA5 files
LON = np.arange(-140.0, -52.5 + 1e-6, 2.5)      # 36 columns
HOURS = (12, 18, 24, 30)                        # 12Z, 18Z D; 00Z, 06Z D+1

SOURCES = [
    ("subset", "https://psl.noaa.gov/thredds/ncss/grid/Datasets/"
               "ncep.reanalysis/surface/slp.%d.nc"),
    ("subset", "https://psl.noaa.gov/thredds/ncss/Datasets/"
               "ncep.reanalysis/surface/slp.%d.nc"),
    ("file", "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/"
             "surface/slp.%d.nc"),
    ("file", "https://psl.noaa.gov/thredds/fileServer/Datasets/"
             "ncep.reanalysis/surface/slp.%d.nc"),
]
MAX_RETRIES = 3
WAIT_S = 15
T0 = time.time()


def log(msg):
    print("[%5.1f min] %s" % ((time.time() - T0) / 60.0, msg), flush=True)


# ============================================================
# DOWNLOAD
# ============================================================

def subset_params(year):
    last = "%d-01-01T18:00:00Z" % year if year == YEARS[-1] + 1 else \
        "%d-12-31T18:00:00Z" % year
    return {"var": "slp", "north": "57.5", "south": "15.0",
            "west": "220.0", "east": "307.5", "horizStride": "1",
            "time_start": "%d-01-01T00:00:00Z" % year, "time_end": last,
            "timeStride": "1", "accept": "netcdf"}


def is_netcdf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    return magic[:3] == b"CDF" or magic == b"\x89HDF"


def fetch_raw(year, rawdir, sources):
    target = rawdir / ("slp_%d.nc" % year)
    if target.exists() and is_netcdf(target):
        try:
            read_raw(target)
            return target
        except Exception:
            target.unlink()
    tmp = target.with_suffix(".part")
    errors = []
    for kind, pattern in sources:
        url = pattern % year
        params = subset_params(year) if kind == "subset" else None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with requests.get(url, params=params, stream=True,
                                  timeout=(30, 600)) as r:
                    if r.status_code != 200:
                        raise IOError("HTTP %d" % r.status_code)
                    with open(tmp, "wb") as f:
                        for part in r.iter_content(1 << 20):
                            f.write(part)
                if not is_netcdf(tmp):
                    raise IOError("reply is not a netCDF file")
                tmp.replace(target)
                read_raw(target)                  # raises if unusable
                log("slp %d from %s (%s, %.1f MB)"
                    % (year, url.split("/")[2], kind,
                       target.stat().st_size / 1e6))
                return target
            except Exception as e:
                if tmp.exists():
                    tmp.unlink()
                if target.exists():
                    target.unlink()
                errors.append("%s: %s" % (url, e))
                if "HTTP 4" in str(e) or "not a netCDF" in str(e):
                    break                         # no point retrying
                if attempt < MAX_RETRIES:
                    time.sleep(WAIT_S)
    raise IOError("slp %d could not be downloaded:\n  %s"
                  % (year, "\n  ".join(errors[-len(sources):])))


# ============================================================
# READING AND DAILY MEANS
# ============================================================

def read_raw(path):
    """6-hourly SLP on the 18 x 36 window, hPa, with UTC times."""
    with Dataset(str(path), "r") as nc:
        names = [n for n, v in nc.variables.items() if v.ndim == 3]
        name = "slp" if "slp" in names else names[0]
        v = nc.variables[name]
        dims = [d.lower() for d in v.dimensions]
        it = [i for i, d in enumerate(dims) if "time" in d][0]
        ila = [i for i, d in enumerate(dims) if "lat" in d][0]
        ilo = [i for i, d in enumerate(dims) if "lon" in d][0]
        lat = np.asarray(nc.variables[v.dimensions[ila]][:], dtype=float)
        lon = np.asarray(nc.variables[v.dimensions[ilo]][:], dtype=float)
        tv = nc.variables[v.dimensions[it]]
        times = num2date(tv[:], tv.units,
                         calendar=getattr(tv, "calendar", "standard"),
                         only_use_cftime_datetimes=False,
                         only_use_python_datetimes=True)
        v.set_auto_maskandscale(True)
        x = np.ma.filled(np.ma.asarray(v[:]).astype(np.float64), np.nan)
        units = str(getattr(v, "units", "Pa")).lower()
    x = np.transpose(x, (it, ila, ilo))
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    rows = [int(np.argmin(np.abs(lat - y))) for y in LAT]
    cols = [int(np.argmin(np.abs(lon - z))) for z in LON]
    if (np.abs(lat[rows] - LAT).max() > 1e-3 or
            np.abs(lon[cols] - LON).max() > 1e-3):
        raise IOError("%s does not cover the 15-57.5 N, 140-52.5 W window "
                      "on the 2.5 deg grid" % path.name)
    x = x[:, rows, :][:, :, cols]
    if "pa" in units and "hpa" not in units or np.nanmedian(x) > 2000:
        x = x / 100.0
    stamps = np.array([np.datetime64(t.strftime("%Y-%m-%dT%H:00"))
                       for t in times])
    if not np.isfinite(x).all():
        raise IOError("%s has missing values in the window" % path.name)
    return stamps, x


def daily_means(year, raw_this, raw_next):
    s1, x1 = raw_this
    s2, x2 = raw_next
    stamps = np.concatenate([s1, s2])
    x = np.concatenate([x1, x2])
    index = dict((s, i) for i, s in enumerate(stamps))
    days = np.arange(np.datetime64("%d-01-01" % year),
                     np.datetime64("%d-01-01" % (year + 1)))
    out = np.empty((days.size, LAT.size, LON.size), dtype=np.float32)
    for k, day in enumerate(days):
        base = day.astype("datetime64[h]")
        try:
            rows = [index[base + np.timedelta64(h, "h")] for h in HOURS]
        except KeyError as e:
            raise IOError("analysis %s missing for %s" % (e, day))
        out[k] = x[rows].mean(axis=0)
    return days, out


def write_year(path, days, x):
    tmp = path.with_suffix(".part")
    with Dataset(str(tmp), "w", format="NETCDF4") as nc:
        nc.createDimension("time", days.size)
        nc.createDimension("lat", LAT.size)
        nc.createDimension("lon", LON.size)
        t = nc.createVariable("time", "i4", ("time",))
        t.units = "days since %s 00:00:00" % days[0]
        t.calendar = "standard"
        t[:] = (days - days[0]).astype(np.int32)
        la = nc.createVariable("lat", "f8", ("lat",))
        la.units = "degrees_north"
        la[:] = LAT
        lo = nc.createVariable("lon", "f8", ("lon",))
        lo.units = "degrees_east"
        lo[:] = LON
        v = nc.createVariable("mslp", "f4", ("time", "lat", "lon"),
                              zlib=True, complevel=4)
        v.units = "hPa"
        v.grid = "2.5 deg, native NCEP/NCAR Reanalysis 1 grid (no regridding)"
        v.day = ("mean of the 12, 18 UTC analyses on day D and the 00, 06 "
                 "UTC analyses on D+1 (gridMET day, 07 UTC start)")
        v[:] = x
        nc.source = "NCEP/NCAR Reanalysis 1, NOAA PSL (slp, 4x daily)"
    tmp.replace(path)


def complete(path, year):
    if not path.exists():
        return False
    try:
        with Dataset(str(path), "r") as nc:
            n = nc.dimensions["time"].size
        return n == (366 if year % 4 == 0 else 365)
    except Exception:
        return False


def compare_era5(year, x, era5_dir):
    p = era5_dir / ("mslp_2p5_%d.nc" % year)
    if not p.exists():
        print("  (no ERA5 file for %d at %s; comparison skipped)" % (year, p))
        return
    with Dataset(str(p), "r") as nc:
        e = np.asarray(nc.variables["mslp"][:], dtype=np.float64)
        la = np.asarray(nc.variables["lat"][:], dtype=float)
        lo = np.asarray(nc.variables["lon"][:], dtype=float)
    if not (np.allclose(la, LAT) and np.allclose(lo, LON)):
        print("  ERA5 grid differs; comparison skipped")
        return
    d = x - e
    ea = e - e.mean(axis=0)
    na = x - x.mean(axis=0)
    r = (ea * na).sum(axis=0) / np.sqrt((ea ** 2).sum(axis=0) *
                                        (na ** 2).sum(axis=0))
    print("  NCEP minus ERA5, %d: mean %+.2f hPa, RMS %.2f hPa, daily "
          "anomaly correlation median %.3f (min %.3f)"
          % (year, d.mean(), np.sqrt((d ** 2).mean()), np.median(r), r.min()))
    lag = []
    for L in (-1, 0, 1):
        a = ea[max(0, -L):ea.shape[0] - max(0, L)]
        b = na[max(0, L):na.shape[0] - max(0, -L)]
        rr = (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) *
                                           (b ** 2).sum(axis=0))
        lag.append(np.median(rr))
    print("  day alignment: median correlation with NCEP shifted -1/0/+1 "
          "day: %.3f / %.3f / %.3f (0 must be largest)" % tuple(lag))
    ok = lag[1] > max(lag[0], lag[2]) and np.median(r) > 0.9
    print("  CHECK %s" % ("PASSED" if ok else "NEEDS A LOOK"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="1979 only, compared with the ERA5 file")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--era5-dir", default=str(ERA5_DIR))
    ap.add_argument("--file-only", action="store_true",
                    help="skip the subset service, download whole files")
    ap.add_argument("--mirror", default=None,
                    help="replace https://<PSL host> in every source URL "
                         "with this base (testing or a moved server)")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    rawdir = outdir / "_raw"
    rawdir.mkdir(parents=True, exist_ok=True)
    sources = [s for s in SOURCES if not (args.file_only and
                                          s[0] == "subset")]
    if args.mirror:
        sources = [(k, re.sub(r"^https://[^/]+", args.mirror.rstrip("/"), p))
                   for k, p in sources]
    years = YEARS[:1] if args.check else YEARS
    todo = [y for y in years
            if args.check or not complete(outdir / ("mslp_2p5_%d.nc" % y), y)]
    log("%d of %d years to do, output %s" % (len(todo), len(years), outdir))
    cache = {}

    def raw(y):
        if y not in cache:
            cache[y] = read_raw(fetch_raw(y, rawdir, sources))
        return cache[y]

    for y in todo:
        for k in [k for k in cache if k < y]:
            del cache[k]
        days, x = daily_means(y, raw(y), raw(y + 1))
        out = outdir / ("mslp_2p5_%d.nc" % y)
        write_year(out, days, x)
        log("%d written (%d days, %.1f..%.1f hPa)"
            % (y, days.size, np.nanmin(x), np.nanmax(x)))
        if args.check:
            compare_era5(y, x.astype(np.float64), Path(args.era5_dir))
    log("done")


if __name__ == "__main__":
    main()
