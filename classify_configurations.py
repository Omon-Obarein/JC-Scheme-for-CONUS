#!/usr/bin/env python3
"""Classify daily 2.5-deg MSLP into the 27 JC weather types for all three
configurations, all years (1979-2025). Writes three NetCDF catalogues.

    python classify_configurations.py            # all three
    python classify_configurations.py --check    # 1 year, print summaries

Configurations (manuscript 2.4):
  baseline : one cross at the domain centroid -> one type series, broadcast
             to every gridMET-relevant classification cell.
  adapt_A  : cross re-centred at every 2.5-deg cell -> a type FIELD
             (ncells x time).
  adapt_B  : one cross per NOAA RCC region -> six region series; each cell
             inherits its region's series (mapping applied at evaluation).

Uses the tuned LF threshold from results/lf_selected.txt (4.0).
Outputs (results/):
  labels_baseline.nc   dims (time)               + centroid attrs
  labels_adapt_A.nc    dims (cell, time)         + cell lat/lon
  labels_adapt_B.nc    dims (zone, time)         + zone names/centroids
"""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import xarray as xr

DATA = Path(r"C:\Users\patan\jc_data")
MSLP_GLOB = r"E:\jc_data\era5_mslp_2p5\mslp_2p5_*.nc"   # moved to E: (Dec 2026)
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
CODES = Path(__file__).resolve().parent

BASELINE_CENTER = (39.5, -98.5)
A_LAT = np.arange(25.0, 47.5 + 1e-9, 2.5)
A_LON = np.arange(-125.0, -67.5 + 1e-9, 2.5)

# ---- type registry (matches jcconus.jc_scheme) ----
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
TYPE_NAMES = (["LF"] + DIRECTIONS + ["A", "C"]
              + ["A" + d for d in DIRECTIONS] + ["C" + d for d in DIRECTIONS])
LF, A_TYPE, C_TYPE = 0, 9, 10

# ---- stencil geometry ----
DLON, DLAT = 10.0, 5.0
OFFSETS = np.array([
    (+2*DLAT, -DLON/2), (+2*DLAT, +DLON/2),
    (+DLAT, -1.5*DLON), (+DLAT, -DLON/2), (+DLAT, +DLON/2), (+DLAT, +1.5*DLON),
    (0.0, -1.5*DLON), (0.0, -DLON/2), (0.0, +DLON/2), (0.0, +1.5*DLON),
    (-DLAT, -1.5*DLON), (-DLAT, -DLON/2), (-DLAT, +DLON/2), (-DLAT, +1.5*DLON),
    (-2*DLAT, -DLON/2), (-2*DLAT, +DLON/2),
])


def coefficients(psi_deg, dlat=DLAT):
    psi = np.deg2rad(psi_deg); d = np.deg2rad(dlat)
    return (1.0/np.cos(psi), np.sin(psi)/np.sin(psi-d),
            np.sin(psi)/np.sin(psi+d), 1.0/(2.0*np.cos(psi)**2))


def indices(P, psi_deg):
    c1, c2, c3, c4 = coefficients(psi_deg)
    p = lambda i: P[:, i-1]
    WF = 0.5*(p(12)+p(13)) - 0.5*(p(4)+p(5))
    SF = c1*(0.25*(p(5)+2*p(9)+p(13)) - 0.25*(p(4)+2*p(8)+p(12)))
    ZW = c2*(0.5*(p(15)+p(16)) - 0.5*(p(8)+p(9))) \
        - c3*(0.5*(p(8)+p(9)) - 0.5*(p(1)+p(2)))
    ZS = c4*(0.25*(p(6)+2*p(10)+p(14)) - 0.25*(p(5)+2*p(9)+p(13))
             - 0.25*(p(4)+2*p(8)+p(12)) + 0.25*(p(3)+2*p(7)+p(11)))
    return WF, SF, ZW, ZS


def direction_sector(WF, SF):
    D = np.mod(270.0 - np.degrees(np.arctan2(SF, WF)), 360.0)
    return (np.floor(((D + 22.5) % 360.0) / 45.0)).astype(int)


def classify(WF, SF, ZW, ZS, thr):
    F = np.hypot(WF, SF)
    Z = ZW + ZS
    absZ = np.abs(Z)
    sec = direction_sector(WF, SF)
    directional = 1 + sec
    rotational = np.where(Z > 0, C_TYPE, A_TYPE)
    hybrid = np.where(Z > 0, 19 + sec, 11 + sec)
    out = np.where(absZ < F, directional, np.where(absZ > 2*F, rotational, hybrid))
    out = np.where((F < thr) & (absZ < thr), LF, out)
    return out.astype(np.int8)


def sample_stencil(da, psi, lam):
    pts_lat = psi + OFFSETS[:, 0]
    pts_lon = lam + OFFSETS[:, 1]
    P = da.interp(lat=xr.DataArray(pts_lat, dims="pt"),
                  lon=xr.DataArray(pts_lon, dims="pt"),
                  method="linear").transpose("time", "pt").values
    return P


def classify_center(da, psi, lam, thr):
    P = sample_stencil(da, psi, lam)
    WF, SF, ZW, ZS = indices(P, psi)
    return classify(WF, SF, ZW, ZS, thr)


def load_threshold():
    f = RESULTS / "lf_selected.txt"
    thr = float(f.read_text().strip())
    print(f"LF threshold (from {f.name}): {thr}")
    return thr


def type_summary(codes):
    vals, counts = np.unique(codes, return_counts=True)
    tot = counts.sum()
    top = sorted(zip(vals, counts), key=lambda x: -x[1])[:6]
    return "  ".join(f"{TYPE_NAMES[v]}:{100*c/tot:.1f}%" for v, c in top)


def seasonal_summary(codes, time):
    """Print DJF vs JJA type breakdown to sanity-check seasonal physics."""
    seas = time.dt.season.values
    for s in ("DJF", "JJA"):
        sel = seas == s
        if sel.sum():
            print(f"      {s}: {type_summary(np.asarray(codes)[sel])}")
    # cyclonic vs anticyclonic family shares (C/CX vs A/AX), annual
    codes = np.asarray(codes)
    cyc = np.isin(codes, [C_TYPE] + list(range(19, 27)))
    anti = np.isin(codes, [A_TYPE] + list(range(11, 19)))
    west = np.isin(codes, [7])  # pure W; westerly-family check is looser
    print(f"      cyclonic-family {100*cyc.mean():.1f}%   "
          f"anticyclonic-family {100*anti.mean():.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    thr = load_threshold()
    print("opening 2.5-deg MSLP ...")
    ds = xr.open_mfdataset(MSLP_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    da = ds[var]
    if args.check:
        da = da.sel(time="1979")
        print(f"[check] {da.sizes['time']} days")
    da = da.load()
    time = da.time

    lo = float(da.lat.min()); hi = float(da.lat.max())
    wlo = float(da.lon.min()); whi = float(da.lon.max())
    def in_domain(psi, lam):
        pl = psi + OFFSETS[:, 0]; pn = lam + OFFSETS[:, 1]
        return (pl.min() >= lo and pl.max() <= hi and pn.min() >= wlo and pn.max() <= whi)

    # ---- baseline ----
    print("classifying baseline ...")
    bpsi, blam = BASELINE_CENTER
    bcodes = classify_center(da, bpsi, blam, thr)
    xr.DataArray(bcodes, dims=("time",), coords={"time": time},
                 name="wtype",
                 attrs={"center_lat": bpsi, "center_lon": blam,
                        "lf_threshold": thr,
                        "type_names": ",".join(TYPE_NAMES)}
                 ).to_netcdf(RESULTS / "labels_baseline.nc")
    print("  baseline:", type_summary(bcodes))
    if args.check:
        seasonal_summary(bcodes, time)

    # ---- adaptation A ----
    print("classifying Adaptation A (per cell) ...")
    centers = [(float(la), float(lo2)) for la in A_LAT for lo2 in A_LON if in_domain(la, lo2)]
    A = np.empty((len(centers), time.size), dtype=np.int8)
    for k, (psi, lam) in enumerate(centers):
        A[k] = classify_center(da, psi, lam, thr)
        if (k+1) % 40 == 0:
            print(f"    {k+1}/{len(centers)} cells", end="\r")
    print(f"\n  A cells: {len(centers)}   ", type_summary(A.ravel()))
    xr.DataArray(A, dims=("cell", "time"),
                 coords={"time": time,
                         "cell_lat": ("cell", [c[0] for c in centers]),
                         "cell_lon": ("cell", [c[1] for c in centers])},
                 name="wtype",
                 attrs={"lf_threshold": thr, "type_names": ",".join(TYPE_NAMES)}
                 ).to_netcdf(RESULTS / "labels_adapt_A.nc")

    # ---- adaptation B ----
    print("classifying Adaptation B (six RCC zones) ...")
    cents = json.load(open(CODES / "rcc_centroids.json"))
    znames = list(cents.keys())
    B = np.empty((len(znames), time.size), dtype=np.int8)
    for k, zn in enumerate(znames):
        psi, lam = cents[zn]["lat"], cents[zn]["lon"]
        B[k] = classify_center(da, psi, lam, thr)
        print(f"  {zn:12s}", type_summary(B[k]))
    xr.DataArray(B, dims=("zone", "time"),
                 coords={"time": time, "zone": znames,
                         "zone_lat": ("zone", [cents[z]["lat"] for z in znames]),
                         "zone_lon": ("zone", [cents[z]["lon"] for z in znames])},
                 name="wtype",
                 attrs={"lf_threshold": thr, "type_names": ",".join(TYPE_NAMES)}
                 ).to_netcdf(RESULTS / "labels_adapt_B.nc")

    print("\nwrote labels_baseline.nc, labels_adapt_A.nc, labels_adapt_B.nc")
    print(f"LF fraction  baseline={100*np.mean(bcodes==LF):.1f}%  "
          f"A={100*np.mean(A==LF):.1f}%  B={100*np.mean(B==LF):.1f}%")


if __name__ == "__main__":
    main()
