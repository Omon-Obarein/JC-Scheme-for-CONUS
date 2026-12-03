#!/usr/bin/env python3
"""Coarsen daily ERA5 MSLP (0.25 deg) to the 2.5 deg classification grid,
conservatively (cos-lat area-weighted), landing cell centres exactly on the
2.5-degree values the JC classification samples.

    python coarsen_mslp.py --check      # one file; print grid, verify centres
    python coarsen_mslp.py              # all years -> era5_mslp_2p5/

Why not a plain 10x block-average: naive block coarsening places the coarse
centres at 58.875, 56.375, ... (offset > 1 deg from the 57.5, 55.0, ... grid
the cross sampling needs). We instead define the target 2.5 grid explicitly
and average each fine cell into the coarse cell centred on those values.
Weighting is cos(lat) so meridian convergence doesn't over-weight northern
rows (conservative / area-preserving for the smooth MSLP field).
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import xarray as xr

DATA = Path(r"C:\Users\patan\jc_data")
IN_DIR = DATA / "era5_mslp_daily"
OUT_DIR = DATA / "era5_mslp_2p5"

# Target classification grid (matches config.yaml adaptation_a envelope).
TARGET_LATS = np.arange(57.5, 15.0 - 1e-6, -2.5)     # 57.5 .. 15.0
TARGET_LONS = np.arange(-140.0, -52.5 + 1e-6, 2.5)   # -140 .. -52.5
HALF = 1.25                                          # half of 2.5 deg cell


def _coord_names(da):
    lat = "lat" if "lat" in da.coords else "latitude"
    lon = "lon" if "lon" in da.coords else "longitude"
    return lat, lon


def coarsen_to_grid(da, target_lats=TARGET_LATS, target_lons=TARGET_LONS,
                    half=HALF):
    """Conservative cos-lat weighted average of ``da`` (dims time,lat,lon)
    into 2.5 deg cells centred on target_lats/target_lons. Vectorised over
    time; loops the (small) 18x36 coarse grid."""
    latn, lonn = _coord_names(da)
    if latn != "lat":
        da = da.rename({latn: "lat"})
    if lonn != "lon":
        da = da.rename({lonn: "lon"})
    # normalise longitudes to [-180,180] if needed
    if float(da.lon.max()) > 180:
        da = da.assign_coords(lon=(((da.lon + 180) % 360) - 180)).sortby("lon")

    w = np.cos(np.deg2rad(da.lat))
    daw = da * w
    latv = da.lat.values
    lonv = da.lon.values
    nt = da.sizes.get("time", 1)

    out = np.full((nt, target_lats.size, target_lons.size), np.nan, dtype="float32")
    for i, tla in enumerate(target_lats):
        lat_sel = (latv >= tla - half) & (latv < tla + half)
        if not lat_sel.any():
            continue
        wsum_lat = float(w.values[lat_sel].sum())
        sub_w = daw.isel(lat=lat_sel)
        for j, tlo in enumerate(target_lons):
            lon_sel = (lonv >= tlo - half) & (lonv < tlo + half)
            if not lon_sel.any():
                continue
            num = sub_w.isel(lon=lon_sel).sum(dim=("lat", "lon")).values
            den = wsum_lat * int(lon_sel.sum())
            out[:, i, j] = (num / den).astype("float32")

    coords = {"time": da.time, "lat": target_lats, "lon": target_lons} \
        if "time" in da.dims else {"lat": target_lats, "lon": target_lons}
    dims = ("time", "lat", "lon") if "time" in da.dims else ("lat", "lon")
    res = xr.DataArray(np.squeeze(out), coords=coords, dims=dims, name="mslp")
    res.attrs["units"] = "hPa"
    res.attrs["grid"] = "2.5 deg, conservative cos-lat coarsening from ERA5 0.25 deg"
    return res


def process_file(path: Path, out_dir: Path):
    ds = xr.open_dataset(path)
    var = "mslp" if "mslp" in ds else ("msl" if "msl" in ds else list(ds.data_vars)[0])
    da = ds[var]
    coarse = coarsen_to_grid(da)
    out = out_dir / path.name.replace("daily_mslp_", "mslp_2p5_")
    coarse.to_netcdf(out)
    return out, coarse


def check():
    files = sorted(IN_DIR.glob("daily_mslp_*.nc"))
    if not files:
        print(f"no input files in {IN_DIR}"); return
    f = files[0]
    print(f"checking on {f.name} ...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out, c = process_file(f, OUT_DIR)
    print(f"\ncoarse grid: {c.lat.size} lats x {c.lon.size} lons")
    print(f"lat centres: {c.lat.values[:4]} ... {c.lat.values[-2:]}")
    print(f"lon centres: {c.lon.values[:4]} ...")
    on_grid = np.allclose(c.lat.values % 2.5, 0) and np.allclose(c.lon.values % 2.5, 0)
    print(f"centres on 2.5 grid: {'YES' if on_grid else 'NO'}")
    print(f"value range: {float(c.min()):.1f} .. {float(c.max()):.1f} hPa "
          f"(mean {float(c.mean()):.1f})")
    print(f"any NaN: {bool(np.isnan(c.values).any())}")
    print(f"\nwrote {out}\nIf grid + values look right, run without --check.")


def run_all():
    files = sorted(IN_DIR.glob("daily_mslp_*.nc"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"coarsening {len(files)} files -> {OUT_DIR}")
    for f in files:
        out = OUT_DIR / f.name.replace("daily_mslp_", "mslp_2p5_")
        if out.exists():
            print(f"  {out.name} exists, skipping"); continue
        _, c = process_file(f, OUT_DIR)
        print(f"  {f.name} -> {out.name}  ({c.sizes.get('time','?')} days, "
              f"{float(c.mean()):.1f} hPa)")
    print("\nDone. Next: threshold tuning + classification on the 2.5 grid.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    check() if args.check else run_all()
