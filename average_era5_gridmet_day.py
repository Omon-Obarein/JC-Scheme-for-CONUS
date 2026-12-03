#!/usr/bin/env python3
"""Average hourly ERA5 MSLP into gridMET-aligned daily means.

Convention (per gridMET NetCDF metadata: "days ... ending at midnight
Mountain Standard Time, 7 UTC the next calendar day"), START-DAY label:

    gridMET day D  <->  ERA5 MSLP averaged over  07:00 UTC D .. 06:00 UTC D+1
    (24 hourly instantaneous fields), assigned to date D.

    p_D = mean( MSLP at 07Z,08Z,...,23Z on D  and  00Z,...,06Z on D+1 )

Note this is a FORWARD window from the labelled date -- the opposite of
PRISM's 12Z end-labelled convention. Do not conflate the two.

Usage:
    python average_era5_gridmet_day.py INPUT.nc [INPUT2.nc ...] -o OUT.nc

Reads hourly ERA5 (variable 'msl' or 'mean_sea_level_pressure', Pa),
writes daily-mean MSLP in hPa on a date-only time axis, keeping only days
with all 24 hourly fields present. Multiple input files are concatenated
in time first (so a year plus the next Jan-01 tail combine correctly).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

SHIFT_HOURS = 7   # 07Z start boundary -> subtract 7h so a "day" starts at 00


def _timename(ds) -> str:
    for c in ("time", "valid_time"):
        if c in ds.coords or c in ds.dims:
            return c
    raise ValueError("no time/valid_time coordinate found")


def _varname(ds) -> str:
    for v in ("msl", "mean_sea_level_pressure"):
        if v in ds:
            return v
    data = [v for v in ds.data_vars]
    if len(data) == 1:
        return data[0]
    raise ValueError(f"can't identify MSLP variable among {data}")


def load_hourly(paths) -> xr.DataArray:
    ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords") \
        if len(paths) > 1 else xr.open_dataset(str(paths[0]))
    tname = _timename(ds)
    da = ds[_varname(ds)]
    if tname != "time":
        da = da.rename({tname: "time"})
    # squeeze ERA5T expver if present (prefer final ERA5 where overlapping)
    if "expver" in da.dims:
        da = da.sel(expver=da.expver.values[0]).combine_first(
            da.sel(expver=da.expver.values[-1]))
    return da.sortby("time")


def to_gridmet_daily(mslp_hourly: xr.DataArray) -> xr.DataArray:
    """07Z(D)->06Z(D+1) mean, labelled D, in hPa; incomplete days dropped."""
    # Shift clock back 7h: the 07Z boundary becomes 00Z, so a plain calendar
    # 'day' after shifting is exactly the gridMET window, already labelled by
    # the START date D.
    shifted = mslp_hourly.assign_coords(
        time=mslp_hourly["time"] - np.timedelta64(SHIFT_HOURS, "h"))
    grp = shifted.resample(time="1D")
    daily = grp.mean()
    cnt = grp.count()
    spatial = [d for d in cnt.dims if d != "time"]
    complete = (cnt == 24).all(spatial) if spatial else (cnt == 24)
    complete = complete.compute()
    daily = daily.where(complete, drop=True)
    daily = (daily / 100.0)
    daily = daily.assign_coords(time=daily["time"].dt.floor("D"))
    daily.attrs["units"] = "hPa"
    daily.attrs["daily_window"] = (
        "07:00 UTC on labelled date D to 07:00 UTC on D+1 "
        "(gridMET nominal midnight-to-midnight MST); start-day label")
    daily.name = "mslp"
    return daily


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="hourly ERA5 netCDF file(s)")
    ap.add_argument("-o", "--output", required=True, help="output netCDF")
    args = ap.parse_args()

    da = load_hourly([Path(p) for p in args.inputs])
    daily = to_gridmet_daily(da)

    n = daily.time.size
    print(f"input hourly steps: {da.time.size}")
    print(f"output daily means: {n}")
    if n:
        print(f"first day: {str(daily.time.values[0])[:10]}  "
              f"last day: {str(daily.time.values[-1])[:10]}")
        print(f"units: {daily.attrs['units']}   "
              f"value range: {float(daily.min()):.1f}..{float(daily.max()):.1f} hPa")
    daily.to_netcdf(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
