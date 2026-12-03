#!/usr/bin/env python3
"""Download gridMET daily precipitation for the JC-CONUS study.

    python download_gridmet_pr.py              # download 1979-2025
    python download_gridmet_pr.py --check      # download + inspect one file

gridMET is served by the University of Idaho over plain HTTP -- no account,
no API, one NetCDF per variable-year. Precipitation variable = "pr"
(NetCDF variable name: precipitation_amount), units mm, ~4 km (1/24 deg),
CONUS, 1979-present. File naming: pr_<year>.nc

    base: http://www.northwestknowledge.net/metdata/data/

Full-CONUS files are small (~50-150 MB/year compressed); the whole 47-year
precip record is a few GB. We keep the native grid (no spatial subsetting):
the JC classification is on ERA5 MSLP, and every CONUS gridMET cell is a
predictand, so nothing is cropped.

------------------------------------------------------------------------
IMPORTANT -- DAY-DEFINITION CAVEAT (read before pairing with ERA5)
------------------------------------------------------------------------
The gridMET documentation states a day is "midnight-to-midnight Mountain
Standard Time (7 UTC)", whereas the PRISM precipitation lineage it draws
on uses a 24 h window ending 12 UTC. These imply DIFFERENT ERA5 windows
(UTC+7 vs UTC+12 local-day). Do NOT assume; let the lag +/-1 check decide:
after classifying, evaluate skill at gridMET-day shifts of -1, 0, +1 and
also compare ERA5 windows ending 07 UTC vs 12 UTC. Adopt whichever
maximises lag-0 skill, and report it. This script only fetches the data;
the arbitration happens in the evaluation step.
------------------------------------------------------------------------

Requirements:  pip install requests xarray netcdf4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE = "http://www.northwestknowledge.net/metdata/data"
YEARS = list(range(1979, 2026))          # study record through 2025
OUTDIR = Path(r"C:\Users\patan\jc_data\gridmet_pr")
CHUNK = 1 << 20                          # 1 MiB streaming chunks
MAX_RETRIES = 4
RETRY_WAIT_S = 30


def url_for(year: int) -> str:
    return f"{BASE}/pr_{year}.nc"


def download_one(year: int) -> Path:
    """Stream one year's file to disk; resume-safe by size check."""
    import requests

    target = OUTDIR / f"pr_{year}.nc"
    tmp = target.with_suffix(".part")
    url = url_for(year)

    # Skip if a complete file already exists (size matches server length).
    try:
        head = requests.head(url, allow_redirects=True, timeout=60)
        remote = int(head.headers.get("Content-Length", 0))
    except Exception:
        remote = 0
    if target.exists() and remote and target.stat().st_size == remote:
        print(f"  {year}: exists ({remote/1e6:.0f} MB), skipping")
        return target

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                got = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        got += len(chunk)
                        if total:
                            pct = 100 * got / total
                            print(f"\r  {year}: {got/1e6:6.0f}/{total/1e6:.0f} MB "
                                  f"({pct:5.1f}%)", end="", flush=True)
                print()
            if total and got != total:
                raise IOError(f"size mismatch {got} != {total}")
            tmp.replace(target)
            return target
        except Exception as e:
            print(f"\n  {year}: attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if tmp.exists():
                tmp.unlink()
            if attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_WAIT_S)


def inspect(path: Path) -> None:
    """Print the essentials needed to confirm units, grid, and calendar."""
    import xarray as xr

    ds = xr.open_dataset(path)
    var = "precipitation_amount" if "precipitation_amount" in ds else \
        [v for v in ds.data_vars][0]
    da = ds[var]
    tname = "day" if "day" in da.dims else [d for d in da.dims if d not in ("lat", "lon")][0]
    print(f"\n  file: {path.name}")
    print(f"  variable: {var}  units: {da.attrs.get('units', '?')}")
    print(f"  dims: {dict(da.sizes)}")
    print(f"  lat: {float(ds.lat.min()):.3f}..{float(ds.lat.max()):.3f}  "
          f"lon: {float(ds.lon.min()):.3f}..{float(ds.lon.max()):.3f}")
    t0 = ds[tname].values[0]
    t1 = ds[tname].values[-1]
    print(f"  time[{tname}]: {t0} .. {t1}  (n={ds[tname].size})")
    print("  NOTE: confirm whether 'day' labels denote the accumulation-"
          "ENDING date; this is what the lag +/-1 check will pin down.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="download 1979 only and inspect it")
    ap.add_argument("--start", type=int, default=YEARS[0])
    ap.add_argument("--end", type=int, default=YEARS[-1])
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)

    if args.check:
        p = download_one(1979)
        inspect(p)
        print("\nCheck complete. If units/grid/time look right, run without "
              "--check for the full record.")
        return

    years = [y for y in YEARS if args.start <= y <= args.end]
    print(f"Downloading gridMET pr for {years[0]}-{years[-1]} "
          f"({len(years)} files) to {OUTDIR}/")
    failed = []
    for y in years:
        try:
            download_one(y)
        except Exception as e:
            print(f"  {y}: GAVE UP -- {e}")
            failed.append(y)
    if failed:
        print(f"\nFailed years (rerun to retry): {failed}")
        sys.exit(1)
    print("\nDone. Next: confirm the day convention with the lag +/-1 check "
          "before pairing with ERA5 MSLP.")


if __name__ == "__main__":
    main()
