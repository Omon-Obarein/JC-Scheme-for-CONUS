#!/usr/bin/env python3
r"""Adaptation B zonations for the sensitivity analysis, mapped cell by cell
onto the 0.25 deg evaluation grid, and their B catalogues.

Variants
  rcc6        the six NOAA RCC regions (headline; official centroids)
  shift_E1 .. shift_S2
              interior RCC boundaries displaced 1 or 2 deg east, west, north
              or south. The coast and the national border stay fixed: the
              partition is translated, clipped to CONUS, and any strip the
              translation uncovers keeps its original region.
  merge4      High Plains, Midwest and Northeast merged into one northern
              tier (Western, Northern tier, Southern, Southeast)
  ncei9       the nine NCEI U.S. climate regions (Karl and Koss, 1984),
              built from state polygons

Every zone's cross is centred on the area-weighted centroid of its polygon
(Albers equal-area, EPSG:5070, the method that reproduces Table 1 exactly).
Each 0.25 deg cell takes the zone whose polygon contains its centre; cells
outside every polygon (coast, lakes) take the nearest polygon. (A nearest-
centroid rule misplaces coastal cells once regions are merged.)

Outputs (under --out):
  zonemaps/<variant>.nc            zone index per 0.25 deg cell (rcc6.nc is
                                   also copied to results\zonemaps, where
                                   the headline evaluation reads it)
  labels/<variant>/labels_adapt_B.nc  B catalogue (standard cross, LF 4.0)
  zones_summary.txt                centroids and cell counts per variant

The headline baseline and Adaptation A catalogues are copied into every
variant folder, so each holds a complete set of three catalogues.

Usage (Anaconda Prompt, from the codes folder; needs geopandas):
  python sens_zones.py
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import geopandas as gpd
from shapely import affinity
from shapely.ops import unary_union
from netCDF4 import Dataset

import jc_core as jc

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
DATA = Path(r"C:\Users\patan\jc_data")
SENS = RESULTS / "sensitivity"
MSLP_GLOB = str(DATA / "era5_mslp_2p5" / "mslp_2p5_*.nc")

RCC_ORDER = ["High Plains", "Midwest", "Northeast", "Southeast", "Southern",
             "Western"]
NCEI9 = {
    "Northwest": ["WA", "OR", "ID"],
    "West": ["CA", "NV"],
    "Southwest": ["AZ", "CO", "NM", "UT"],
    "Northern Rockies and Plains": ["MT", "NE", "ND", "SD", "WY"],
    "Upper Midwest": ["IA", "MI", "MN", "WI"],
    "Ohio Valley": ["IL", "IN", "KY", "MO", "OH", "TN", "WV"],
    "South": ["AR", "KS", "LA", "MS", "OK", "TX"],
    "Southeast": ["AL", "FL", "GA", "NC", "SC", "VA"],
    "Northeast": ["CT", "DE", "ME", "MD", "MA", "NH", "NJ", "NY", "PA", "RI",
                  "VT", "DC"],
}
SHIFTS = [("shift_E1", 1, 0), ("shift_E2", 2, 0), ("shift_W1", -1, 0),
          ("shift_W2", -2, 0), ("shift_N1", 0, 1), ("shift_N2", 0, 2),
          ("shift_S1", 0, -1), ("shift_S2", 0, -2)]
EA = "EPSG:5070"


def centroid(geom):
    g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(EA)
    c = gpd.GeoSeries([g.iloc[0].centroid], crs=EA).to_crs("EPSG:4326")
    return float(c.iloc[0].y), float(c.iloc[0].x)


def shifted(polys, dx, dy):
    conus = unary_union(list(polys.values()))
    moved = dict((z, affinity.translate(p, dx, dy).intersection(conus))
                 for z, p in polys.items())
    uncovered = conus.difference(unary_union(list(moved.values())))
    return dict((z, moved[z].union(polys[z].intersection(uncovered)))
                for z in polys)


def assign(lat, lon, polys, cents):
    names = list(polys)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(LO.ravel(), LA.ravel()),
                           crs="EPSG:4326")
    reg = gpd.GeoDataFrame({"zone": names}, geometry=[polys[z] for z in names],
                           crs="EPSG:4326")
    j = gpd.sjoin(pts, reg, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")].sort_index()
    zid = np.full(LA.size, -1, dtype=np.int64)
    hit = j["zone"].notna().values
    zid[hit] = [names.index(z) for z in j["zone"].values[hit]]
    miss = np.nonzero(zid < 0)[0]
    if miss.size:
        # nearest polygon (in degrees) for cells outside every polygon
        d = np.stack([reg.geometry.iloc[k].distance(pts.geometry.iloc[miss])
                      .values for k in range(len(names))], axis=1)
        zid[miss] = np.argmin(d, axis=1)
    return zid.reshape(LA.shape), hit.reshape(LA.shape)


def variants(codes):
    rcc = gpd.read_file(codes / "rcc_regions.geojson")
    polys = dict((z, rcc[rcc.zone == z].geometry.iloc[0]) for z in RCC_ORDER)
    official = json.load(open(codes / "rcc_centroids.json"))
    out = [("rcc6", polys, dict((z, (official[z]["lat"], official[z]["lon"]))
                                for z in RCC_ORDER))]
    for name, dx, dy in SHIFTS:
        p = shifted(polys, dx, dy)
        out.append((name, p, dict((z, centroid(g)) for z, g in p.items())))
    m = {"Western": polys["Western"],
         "Northern tier": unary_union([polys["High Plains"], polys["Midwest"],
                                       polys["Northeast"]]),
         "Southern": polys["Southern"], "Southeast": polys["Southeast"]}
    out.append(("merge4", m, dict((z, centroid(g)) for z, g in m.items())))
    st = gpd.read_file(codes / "us_states.json")
    n9 = {}
    for z, states in NCEI9.items():
        sub = st[st["id"].isin(states)]
        n9[z] = sub.to_crs(EA).union_all()
        n9[z] = gpd.GeoSeries([n9[z]], crs=EA).to_crs("EPSG:4326").iloc[0]
    out.append(("ncei9", n9, dict((z, centroid(g)) for z, g in n9.items())))
    return out, polys, official


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precip", default=str(
        DATA / "gridmet_pr" / "precip_0p25_1979_2025.nc"),
        help="0.25 deg file that sets the evaluation grid")
    ap.add_argument("--mslp", default=MSLP_GLOB)
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--out", default=str(SENS))
    ap.add_argument("--headline-labels", default=str(RESULTS),
                    help="folder with the headline labels_*.nc")
    ap.add_argument("--lf", type=float, default=4.0)
    args = ap.parse_args()
    out = Path(args.out)
    codes = Path(args.codes)
    with Dataset(args.precip) as nc:
        lat = np.asarray(nc["lat"][:], dtype=float)
        lon = np.asarray(nc["lon"][:], dtype=float)
        vname = [v for v in nc.variables if nc[v].ndim == 3][0]
        valid = np.isfinite(np.ma.filled(nc[vname][:31].astype(np.float32),
                                         np.nan)).any(axis=0)
    vlist, polys, official = variants(codes)

    # check: the Albers centroid reproduces Table 1
    for z in RCC_ORDER:
        la, lo = centroid(polys[z])
        assert abs(la - official[z]["lat"]) < 2e-3 and \
            abs(lo - official[z]["lon"]) < 2e-3, z

    da = jc.open_mslp(args.mslp)
    time = da.time
    lines = []
    (out / "zonemaps").mkdir(parents=True, exist_ok=True)
    for name, p, cents in vlist:
        zid, inside = assign(lat, lon, p, cents)
        names = list(p)
        zm = out / "zonemaps" / ("%s.nc" % name)
        xr.Dataset({"zone": (("lat", "lon"), zid.astype(np.int8))},
                   coords={"lat": lat, "lon": lon},
                   attrs={"zone_names": "|".join(names),
                          "zone_lat": " ".join("%.4f" % cents[z][0]
                                               for z in names),
                          "zone_lon": " ".join("%.4f" % cents[z][1]
                                               for z in names),
                          "variant": name}).to_netcdf(zm)
        if name == "rcc6":
            # the headline evaluation reads results\zonemaps\rcc6.nc
            hz = Path(args.headline_labels) / "zonemaps"
            hz.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(zm, hz / "rcc6.nc")
        B = np.empty((len(names), time.size), dtype=np.int8)
        for k, z in enumerate(names):
            if not jc.in_domain(da, cents[z][0], cents[z][1], jc.STANDARD):
                raise RuntimeError("%s %s cross leaves the MSLP domain"
                                   % (name, z))
            B[k] = jc.classify_center(da, cents[z][0], cents[z][1], args.lf,
                                      jc.STANDARD)
        jc.write_labels(out / "labels" / name, time, None, None, None, B,
                        names, [cents[z][0] for z in names],
                        [cents[z][1] for z in names], args.lf, jc.STANDARD,
                        note="Adaptation B zonation variant %s" % name)
        for f in ("labels_baseline.nc", "labels_adapt_A.nc"):
            if not (out / "labels" / name / f).exists():
                shutil.copyfile(Path(args.headline_labels) / f,
                                out / "labels" / name / f)
        lines.append("%s: %d zones; land cells outside every polygon: %d"
                     % (name, len(names), int((valid & ~inside).sum())))
        for k, z in enumerate(names):
            lines.append("  %-28s centroid %6.2fN %7.2fE  land cells %5d  "
                         "LF %4.1f%%"
                         % (z, cents[z][0], cents[z][1],
                            int((valid & (zid == k)).sum()),
                            100.0 * np.mean(B[k] == jc.LF)))
        print("\n".join(lines[-(len(names) + 1):]), flush=True)
    (out / "zones_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
