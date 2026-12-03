#!/usr/bin/env python3
"""Download ERA5 MSLP for the JC-CONUS study.

Two modes:

    python download_era5_mslp.py verify   # run FIRST (one month, both routes)
    python download_era5_mslp.py full     # 1979-2025 via the daily service

Route: CDS "derived-era5-single-levels-daily-statistics" with
daily_statistic=daily_mean, frequency=1_hourly, time_zone=utc+12:00.
A UTC+12 "local day" d runs 12:00 UTC (d-1) -> 12:00 UTC (d): exactly the
gridMET precipitation-day window, labelled by ending date. The service
adds the preceding UTC day internally and removes partial periods, so
1979-01-01 (which needs 1978-12-31 hours) is handled server-side.

``verify`` downloads January 1995 BOTH ways -- the daily service, and the
raw hourly fields averaged locally with the same 12Z-12Z windowing used
in the analysis package -- and asserts (a) values agree to packing
tolerance and (b) date labels align (the failure mode to fear is a
one-day label offset, not wrong averaging). Only proceed to ``full``
after verify prints PASSED.

Requirements:  pip install cdsapi xarray netcdf4
Credentials:   ~/.cdsapirc   (url + key; new-CDS personal access token)
Licences:      accept the licence once on each dataset's CDS page
               (derived-era5-single-levels-daily-statistics and
               reanalysis-era5-single-levels) or requests will 403.
"""

from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Configuration (matches config.yaml of the jc-conus package)
# --------------------------------------------------------------------------

AREA = [60, -145, 12.5, -50]          # N, W, S, E  -- padded stencil envelope
YEARS = list(range(1979, 2026))       # study record through 2025
VERIFY_YEAR, VERIFY_MONTH = 1995, 1   # arbitrary mid-record month
OUTDIR = Path(r"C:\Users\patan\jc_data\era5_mslp")


DAILY_DATASET = "derived-era5-single-levels-daily-statistics"
HOURLY_DATASET = "reanalysis-era5-single-levels"

ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_TIMES = [f"{h:02d}:00" for h in range(24)]

TOL_HPA = 0.05                        # verify tolerance (packing-level)
MAX_RETRIES = 5
RETRY_WAIT_S = 120


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def client():
    import cdsapi
    return cdsapi.Client()


def ensure_netcdf(path: Path) -> Path:
    """The daily service may deliver a zip containing one .nc; unwrap it."""
    with open(path, "rb") as f:
        magic = f.read(2)
    if magic != b"PK":
        return path
    with zipfile.ZipFile(path) as z:
        members = [m for m in z.namelist() if m.endswith(".nc")]
        assert members, f"no netCDF inside {path}"
        z.extract(members[0], path.parent)
    extracted = path.parent / members[0]
    final = path.with_suffix(".unzipped.nc")
    extracted.replace(final)
    path.unlink()
    return final


def open_mslp(path: Path):
    """Open a CDS netCDF robustly: normalise time coord name, pick the msl
    variable, squeeze singleton dims (e.g. expver on ERA5T-era files)."""
    import xarray as xr
    ds = xr.open_dataset(path)
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    var = "msl" if "msl" in ds else [v for v in ds.data_vars][0]
    da = ds[var].squeeze(drop=True)
    if "expver" in da.dims:  # ERA5 + ERA5T side by side: prefer final ERA5
        da = da.sel(expver=da.expver.values[0]).combine_first(
            da.sel(expver=da.expver.values[-1]))
    return da


def to_gridmet_days(mslp_hourly):
    """Identical to jcconus.data_prep.to_gridmet_days (kept inline so this
    script is standalone): mean over 12Z(d-1)..11Z(d), 24 left-closed
    fields, labelled by ending date d, partial windows dropped."""
    grouped = mslp_hourly.resample(time="24h", offset="12h", label="left")
    day = grouped.mean()
    cnt = grouped.count()
    spatial = [d for d in cnt.dims if d != "time"]
    complete = (cnt == 24).all(spatial) if spatial else (cnt == 24)
    day = day.assign_coords(time=(day.time + np.timedelta64(24, "h")).dt.floor("D"))
    return day.sel(time=complete.values)


def retrieve(dataset: str, request: dict, target: Path) -> Path:
    """Retrieve with polite retries; skip if the file already exists."""
    if target.exists() or target.with_suffix(".unzipped.nc").exists():
        print(f"  exists, skipping: {target.name}")
        return target if target.exists() else target.with_suffix(".unzipped.nc")
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client().retrieve(dataset, request, str(target))
            return ensure_netcdf(target)
        except Exception as e:  # queue hiccups, transient 5xx
            print(f"  attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_WAIT_S)


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------

def daily_request(year: int, months=ALL_MONTHS) -> dict:
    # NOTE: if the CDS rejects a value string, open the dataset page, click
    # "Show API request", and copy the exact spelling -- formats have
    # occasionally changed (e.g. time_zone / frequency value strings).
    return {
        "product_type": "reanalysis",
        "variable": ["mean_sea_level_pressure"],
        "year": str(year),
        "month": list(months),
        "day": ALL_DAYS,
        "daily_statistic": "daily_mean",
        "time_zone": "utc+12:00",      # local day == 12Z(d-1) -> 12Z(d)
        "frequency": "1_hourly",
        "area": AREA,
    }


def hourly_request(year: int, month: int, days) -> dict:
    return {
        "product_type": ["reanalysis"],
        "variable": ["mean_sea_level_pressure"],
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in days],
        "time": ALL_TIMES,
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def verify():
    """One month, both routes; assert values AND labels agree."""
    import xarray as xr
    OUTDIR.mkdir(exist_ok=True)
    y, m = VERIFY_YEAR, VERIFY_MONTH

    print("[1/3] daily service, UTC+12 window ...")
    p_svc = retrieve(DAILY_DATASET, daily_request(y, months=[f"{m:02d}"]),
                     OUTDIR / f"verify_daily_{y}{m:02d}.nc")

    print("[2/3] raw hourly (incl. preceding day for the first window) ...")
    # Window for day 1 needs 12Z of the last day of the previous month.
    py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
    from calendar import monthrange
    last_prev = monthrange(py, pm)[1]
    p_prev = retrieve(HOURLY_DATASET, hourly_request(py, pm, [last_prev]),
                      OUTDIR / f"verify_hourly_{py}{pm:02d}{last_prev}.nc")
    p_month = retrieve(HOURLY_DATASET, hourly_request(y, m, range(1, 32)),
                       OUTDIR / f"verify_hourly_{y}{m:02d}.nc")

    print("[3/3] comparing ...")
    svc = open_mslp(Path(p_svc))
    hourly = xr.concat([open_mslp(Path(p_prev)), open_mslp(Path(p_month))],
                       dim="time").sortby("time")
    own = to_gridmet_days(hourly)

    svc = svc.assign_coords(time=svc.time.dt.floor("D"))
    common = np.intersect1d(svc.time.values, own.time.values)
    print(f"    common labelled days: {len(common)}")

    if len(common) < 25:
        # Diagnose a possible one-day label offset in the service output.
        for shift in (-1, +1):
            shifted = own.assign_coords(
                time=own.time + np.timedelta64(shift * 24, "h"))
            c2 = np.intersect1d(svc.time.values, shifted.time.values)
            if len(c2) >= 25:
                d = float(abs(svc.sel(time=c2) - shifted.sel(time=c2)).max())
                print(f"    !! labels align only at shift {shift:+d} day "
                      f"(max|diff|={d/100:.4f} hPa)")
                print("    -> the service labels differently than assumed;"
                      " DO NOT run full; report this shift back.")
                sys.exit(1)
        print("    !! labels do not align at any shift; inspect files.")
        sys.exit(1)

    diff = svc.sel(time=common) - own.sel(time=common)
    max_hpa = float(abs(diff).max()) / 100.0        # both in Pa
    print(f"    max |service - own| = {max_hpa:.4f} hPa (tolerance {TOL_HPA})")

    if max_hpa < TOL_HPA:
        print("\nVERIFICATION PASSED -- the UTC+12 daily service reproduces "
              "the 12Z-12Z gridMET-aligned mean. Safe to run: full")
    else:
        print("\nVERIFICATION FAILED -- fall back to the hourly route "
              "(download hourly per year and reduce with to_gridmet_days).")
        sys.exit(1)


def full():
    """Per-year daily-service downloads, 1979-2025 (~47 small requests)."""
    OUTDIR.mkdir(exist_ok=True)
    for y in YEARS:
        print(f"[{y}]")
        retrieve(DAILY_DATASET, daily_request(y),
                 OUTDIR / f"era5_mslp_daily_utc12_{y}.nc")
    print("\nDone. Next: concatenate, divide msl by 100 (Pa -> hPa), and "
          "coarsen to 2.5 deg -- the resample step of scripts/01 is no "
          "longer needed for service files. Check 2025 files for an "
          "'expver' dimension (ERA5T); open_mslp() here shows the handling.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "verify":
        verify()
    elif mode == "full":
        full()
    elif mode == "sample":
        sample(int(sys.argv[2]), int(sys.argv[3]))
    else:
        print(__doc__)
        print("usage: python download_era5_mslp.py [verify|full]")


# ==========================================================================
# Extra mode: one-month HOURLY sample, for convention arbitration
#   python download_era5_mslp.py sample 1995 1
# Writes era5_mslp/hourly_sample_<Y><M>.nc  (all 24 hours, full AREA).
# Small (~one month, one variable, regional) -- minutes in the queue.
# ==========================================================================

def sample(year: int, month: int):
    """Download one month of HOURLY MSLP for the arbitration script."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    # Include the last day of the previous month: the 12Z-12Z (and 07Z-07Z)
    # windows for day 1 reach back into the prior day.
    from calendar import monthrange
    py, pm = (year - 1, 12) if month == 1 else (year, month - 1)
    last_prev = monthrange(py, pm)[1]

    print(f"[sample] previous-day tail {py}-{pm:02d}-{last_prev} ...")
    retrieve(HOURLY_DATASET, hourly_request(py, pm, [last_prev]),
             OUTDIR / f"hourly_sample_{py}{pm:02d}{last_prev:02d}_tail.nc")

    print(f"[sample] month {year}-{month:02d} ...")
    retrieve(HOURLY_DATASET, hourly_request(year, month, range(1, 32)),
             OUTDIR / f"hourly_sample_{year}{month:02d}.nc")
    print(f"\nSample ready. Next:\n"
          f"  python arbitrate_day_convention.py {year} {month}")
