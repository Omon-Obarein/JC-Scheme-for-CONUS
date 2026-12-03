#!/usr/bin/env python3
"""Stream ERA5 MSLP into gridMET-aligned daily means, one year at a time,
deleting the bulky hourly files as soon as each year is reduced.

For each year Y:
  1. download hourly MSLP for Y  (plus 01-07 Jan of Y+1 as the tail, so the
     final gridMET day D=31 Dec Y, whose 07Z->07Z window runs into Y+1, is
     complete);
  2. average to daily means with the 07Z(D)->06Z(D+1) start-label window
     (gridMET convention), in hPa;
  3. write daily_mslp_<Y>.nc  (~100 MB);
  4. DELETE the hourly files for Y.

Peak disk use is therefore ~one year of hourly (a few GB) plus the growing
set of small daily files -- never the whole hourly archive at once.

    python stream_era5_daily.py                # all years in YEARS
    python stream_era5_daily.py --start 1990 --end 1995
    python stream_era5_daily.py --keep-hourly  # don't delete (debug)

Depends on download_era5_mslp.py (retrieve, hourly_request, HOURLY_DATASET,
AREA, OUTDIR) and average_era5_gridmet_day.py (to_gridmet_daily, load_hourly)
sitting alongside this file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

import download_era5_mslp as dl
from average_era5_gridmet_day import to_gridmet_daily, load_hourly

YEARS = list(range(1979, 2026))
HOURLY_DIR = dl.OUTDIR                       # era5_mslp/ (raw hourly, transient)
DAILY_DIR = Path("era5_mslp_daily")          # finished daily means (kept)
TAIL_DAYS = [1, 2, 3, 4, 5, 6, 7]            # Jan of Y+1 needed for D=31 Dec Y


def hourly_paths(year: int) -> list[Path]:
    """All hourly files this year's reduction reads (main year + Jan tail)."""
    return [HOURLY_DIR / f"stream_hourly_{year}.nc",
            HOURLY_DIR / f"stream_hourly_{year + 1}_jantail.nc"]


def download_year(year: int) -> list[Path]:
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    main, tail = hourly_paths(year)

    print(f"  downloading {year} (12 months) ...")
    dl.retrieve(dl.HOURLY_DATASET,
                dl.hourly_request(year, month=None, days=range(1, 32))
                if _accepts_full_year() else _year_request(year),
                main)

    print(f"  downloading {year + 1} Jan 01-07 (tail) ...")
    dl.retrieve(dl.HOURLY_DATASET, _tail_request(year + 1), tail)
    return [main, tail]


def _accepts_full_year() -> bool:
    return False   # be explicit: use a full-year request builder below


def _year_request(year: int) -> dict:
    """Hourly request for all 12 months of a year over the study AREA."""
    return {
        "product_type": ["reanalysis"],
        "variable": ["mean_sea_level_pressure"],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": dl.AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def _tail_request(year: int) -> dict:
    """Hourly request for Jan 01-07 of a year (the next-year tail)."""
    return {
        "product_type": ["reanalysis"],
        "variable": ["mean_sea_level_pressure"],
        "year": [str(year)],
        "month": ["01"],
        "day": [f"{d:02d}" for d in TAIL_DAYS],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": dl.AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def reduce_year(year: int, paths: list[Path]) -> Path:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in paths if p.exists()]
    da = load_hourly(existing)
    daily = to_gridmet_daily(da)
    # keep only days labelled within THIS year (the tail contributes hours,
    # not its own labelled days)
    daily = daily.sel(time=str(year))
    out = DAILY_DIR / f"daily_mslp_{year}.nc"
    daily.to_netcdf(out)
    n = daily.time.size
    lo = str(daily.time.values[0])[:10] if n else "-"
    hi = str(daily.time.values[-1])[:10] if n else "-"
    print(f"  reduced -> {out.name}: {n} days ({lo}..{hi})")
    if n < 365:
        print(f"  WARNING: {year} has {n} days (<365) -- check for gaps "
              f"or a missing tail; the last day drops if Jan {year+1} 00-06Z "
              f"is absent.")
    return out


def process_year(year: int, keep_hourly: bool = False) -> None:
    print(f"[{year}]")
    out = DAILY_DIR / f"daily_mslp_{year}.nc"
    if out.exists():
        print(f"  {out.name} exists, skipping")
        return
    paths = download_year(year)
    reduce_year(year, paths)
    if not keep_hourly:
        for p in paths:
            if p.exists():
                sz = p.stat().st_size / 1e6
                p.unlink()
                print(f"  deleted {p.name} ({sz:.0f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=YEARS[0])
    ap.add_argument("--end", type=int, default=YEARS[-1])
    ap.add_argument("--keep-hourly", action="store_true",
                    help="do not delete hourly files after reducing")
    args = ap.parse_args()

    years = [y for y in YEARS if args.start <= y <= args.end]
    print(f"Streaming ERA5 -> daily for {years[0]}-{years[-1]}")
    print(f"  hourly (transient): {HOURLY_DIR}")
    print(f"  daily   (kept):     {DAILY_DIR}\n")
    for y in years:
        try:
            process_year(y, keep_hourly=args.keep_hourly)
        except Exception as e:
            print(f"  {y}: FAILED -- {e}\n  (rerun to resume; finished "
                  f"years are skipped)")
    print("\nDone. Daily means are in", DAILY_DIR,
          "-- next: concatenate and coarsen to 2.5 deg.")


if __name__ == "__main__":
    main()
