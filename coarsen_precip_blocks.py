#!/usr/bin/env python3
"""coarsen_precip_blocks.py

Coarsen gridMET daily precipitation (1/24 deg) by averaging exact blocks of
native cells, ONE 61-day slab at a time, and write a single file laid out for
fast latitude-band reads by the evaluation.

    --block 6  -> 0.25 deg (default; 97 x 231 cells)
    --block 3  -> 1/8 deg  (195 x 462 cells; resolution sensitivity check)

gridMET has 585 x 1386 cells. 1386 divides by 6, but 585 leaves 3 rows, so
with --block 6 the three northernmost native rows (49.32-49.40N, almost all
north of the Canadian border) are dropped. A 0.1 deg target would be a
non-integer ratio (2.4) with uneven blocks.

A coarse cell is kept on a day when more than half of its native cells are
valid (avoids coastal slivers); otherwise NaN.

Memory: one 61-day slab, about 0.6 GB peak. The output is written outside
OneDrive so that a 1-2 GB file is not synced while it is being written.

Usage (Anaconda Prompt, from the codes folder):
    python coarsen_precip_blocks.py --check      one year, with a validation
    python coarsen_precip_blocks.py              full record 1979-2025
    python coarsen_precip_blocks.py --resume     continue after an interruption
    python coarsen_precip_blocks.py --resume --max-years 10   stop cleanly
                                                 after 10 more years
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:
    from netCDF4 import Dataset, num2date
except ImportError:
    print("Missing netCDF4. Install with: conda install -c conda-forge netcdf4")
    sys.exit(1)

GRIDMET_DIR = Path(r"C:\Users\patan\jc_data\gridmet_pr")
OUT_NAMES = {6: "precip_0p25_1979_2025.nc", 3: "precip_0p125_1979_2025.nc"}
YEARS = list(range(1979, 2026))
VAR = "precipitation_amount"
BLOCK = 6                # set from --block in main()
MIN_VALID = 19           # more than half of BLOCK * BLOCK; set in main()
SLAB = 61                # days per read; matches the native chunking
OUT_CHUNKS = (61, 4)     # time, lat; lon is always the full row

T0 = time.time()


def log(msg):
    print("[%6.1f min] %s" % ((time.time() - T0) / 60.0, msg), flush=True)


def native_info(path):
    """Coordinates, dates, scale and fill of one native yearly file."""
    with Dataset(str(path), "r") as nc:
        v = nc.variables[VAR]
        tname = v.dimensions[0]
        lat = np.asarray(nc.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(nc.variables["lon"][:], dtype=np.float64)
        tv = nc.variables[tname]
        cal = getattr(tv, "calendar", "standard")
        dates = num2date(tv[:], tv.units, calendar=cal,
                         only_use_cftime_datetimes=False,
                         only_use_python_datetimes=True)
        attrs = dict((a, v.getncattr(a)) for a in v.ncattrs())
    scale = float(attrs.get("scale_factor", 1.0))
    offset = float(attrs.get("add_offset", 0.0))
    fills = []
    for a in ("_FillValue", "missing_value"):
        if a in attrs:
            fills.append(float(np.atleast_1d(attrs[a])[0]))
    days = np.array([np.datetime64(d.strftime("%Y-%m-%d")) for d in dates])
    return lat, lon, days, scale, offset, fills


def block_mean(raw, scale, offset, fills, flip_lat):
    """raw (t, 585, 1386) packed -> (t, ny // BLOCK, nx // BLOCK) float32
    block means, south to north; leftover northern rows are dropped."""
    x = raw.astype(np.float32)
    bad = np.zeros(raw.shape, dtype=bool)
    for f in fills:
        bad |= raw == f
    x = x * np.float32(scale) + np.float32(offset)
    x[bad] = np.nan
    x[x < 0] = np.nan
    if flip_lat:
        x = x[:, ::-1, :]
    t, ny, nx = x.shape
    ny_k, nx_k = (ny // BLOCK) * BLOCK, (nx // BLOCK) * BLOCK
    x = x[:, :ny_k, :nx_k]
    xb = x.reshape(t, ny_k // BLOCK, BLOCK, nx_k // BLOCK, BLOCK)
    good = np.isfinite(xb)
    cnt = good.sum(axis=(2, 4))
    tot = np.where(good, xb, 0.0).sum(axis=(2, 4), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt >= MIN_VALID, tot / np.maximum(cnt, 1), np.nan)
    return out.astype(np.float32)


def create_output(path, clat, clon, ndays):
    nc = Dataset(str(path), "w", format="NETCDF4")
    nc.createDimension("time", ndays)
    nc.createDimension("lat", clat.size)
    nc.createDimension("lon", clon.size)
    t = nc.createVariable("time", "i4", ("time",))
    t.units = "days since 1979-01-01"
    t.calendar = "standard"
    la = nc.createVariable("lat", "f8", ("lat",))
    la.units = "degrees_north"
    la[:] = clat
    lo = nc.createVariable("lon", "f8", ("lon",))
    lo.units = "degrees_east"
    lo[:] = clon
    chunks = (OUT_CHUNKS[0], min(OUT_CHUNKS[1], clat.size), clon.size)
    p = nc.createVariable("precip", "f4", ("time", "lat", "lon"),
                          zlib=True, complevel=4, shuffle=True,
                          chunksizes=chunks, fill_value=np.float32(np.nan))
    p.units = "mm"
    p.long_name = ("gridMET daily precipitation, %dx%d block mean (%.4f deg)"
                   % (BLOCK, BLOCK, BLOCK / 24.0))
    p.note = ("gridMET day = 07 UTC on the labelled date to 07 UTC the next "
              "day; coarse cell valid when >= %d of %d native cells are valid"
              % (MIN_VALID, BLOCK * BLOCK))
    p.set_var_chunk_cache(size=512 * 1024 * 1024, nelems=4001,
                          preemption=0.75)
    nc.years_complete = ""
    return nc


def validate(raw_path, out_block, clat, clon, flip_lat, day_index=180):
    """Recompute a few coarse cells independently with plain numpy."""
    with Dataset(str(raw_path), "r") as nc:
        v = nc.variables[VAR]
        v.set_auto_maskandscale(True)
        field = v[day_index, :, :]
        field = np.ma.filled(field.astype(np.float64), np.nan)
    if flip_lat:
        field = field[::-1, :]
    rng = np.random.default_rng(0)
    ok = np.argwhere(np.isfinite(out_block[day_index]))
    pick = ok[rng.choice(len(ok), size=min(8, len(ok)), replace=False)]
    worst = 0.0
    for i, j in pick:
        sub = field[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK]
        ref = np.nanmean(sub)
        d = abs(float(out_block[day_index, i, j]) - ref)
        worst = max(worst, d)
        print("  cell %3d,%3d (lat %.3f, lon %.3f): coarse %.3f  direct %.3f"
              % (i, j, clat[i], clon[j], out_block[day_index, i, j], ref))
    print("  largest difference: %.2e mm" % worst)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="first year only, written to a _check file")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gridmet-dir", default=str(GRIDMET_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--block", type=int, default=6, choices=(3, 6),
                    help="6 -> 0.25 deg (default), 3 -> 1/8 deg")
    ap.add_argument("--max-years", type=int, default=0,
                    help="write at most this many new years, then stop")
    ap.add_argument("--years", default="%d-%d" % (YEARS[0], YEARS[-1]),
                    help="year range, e.g. 1979-2025")
    args = ap.parse_args()

    global BLOCK, MIN_VALID
    BLOCK = args.block
    MIN_VALID = BLOCK * BLOCK // 2 + 1
    gdir = Path(args.gridmet_dir)
    out = Path(args.out) if args.out else gdir / OUT_NAMES[BLOCK]
    y0, y1 = [int(x) for x in args.years.split("-")]
    years = list(range(y0, y1 + 1))
    if args.check:
        years = years[:1]
    if args.check:
        out = out.with_name(out.stem + "_check" + out.suffix)

    files = [gdir / ("pr_%d.nc" % y) for y in years]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError("Missing gridMET files:\n" + "\n".join(missing))

    lat, lon, days0, scale, offset, fills = native_info(files[0])
    flip_lat = lat[0] > lat[-1]
    lat_asc = lat[::-1] if flip_lat else lat
    ny_k = (lat.size // BLOCK) * BLOCK
    nx_k = (lon.size // BLOCK) * BLOCK
    if ny_k < lat.size or nx_k < lon.size:
        log("dropping %d northernmost rows (%.3f-%.3fN) and %d eastern "
            "columns so that %d x %d blocks tile the grid"
            % (lat.size - ny_k, lat_asc[ny_k] if ny_k < lat.size else 0,
               lat_asc[-1], lon.size - nx_k, BLOCK, BLOCK))
    clat = lat_asc[:ny_k].reshape(-1, BLOCK).mean(axis=1)
    clon = lon[:nx_k].reshape(-1, BLOCK).mean(axis=1)

    # expected daily axis over all years
    all_days = np.arange(np.datetime64("%d-01-01" % years[0]),
                         np.datetime64("%d-01-01" % (years[-1] + 1)))
    ndays = all_days.size
    log("native %d x %d -> coarse %d x %d (%.4f deg), %d days, %d years"
        % (lat.size, lon.size, clat.size, clon.size,
           clat[1] - clat[0], ndays, len(years)))

    if args.resume and out.exists():
        nc = Dataset(str(out), "a")
        nc.variables["precip"].set_var_chunk_cache(
            size=512 * 1024 * 1024, nelems=4001, preemption=0.75)
        done = set(int(y) for y in str(nc.years_complete).split() if y)
        log("resuming: %d years already written" % len(done))
    else:
        if out.exists():
            out.unlink()
        nc = create_output(out, clat, clon, ndays)
        nc.variables["time"][:] = (all_days - all_days[0]).astype(np.int32)
        done = set()

    pvar = nc.variables["precip"]
    new = 0
    for y, f in zip(years, files):
        if y in done:
            continue
        if args.max_years and new >= args.max_years:
            break
        new += 1
        flat, flon, fdays, fscale, foff, ffills = native_info(f)
        if not (np.allclose(flat, lat) and np.allclose(flon, lon)):
            raise RuntimeError("Grid in %s differs from %s." % (f.name,
                                                                files[0].name))
        expect = np.arange(np.datetime64("%d-01-01" % y),
                           np.datetime64("%d-01-01" % (y + 1)))
        if fdays.size != expect.size or not np.all(fdays == expect):
            raise RuntimeError("%s does not hold every day of %d in order."
                               % (f.name, y))
        g0 = int(np.nonzero(all_days == expect[0])[0][0])
        with Dataset(str(f), "r") as src:
            v = src.variables[VAR]
            v.set_auto_maskandscale(False)
            for s0 in range(0, fdays.size, SLAB):
                s1 = min(s0 + SLAB, fdays.size)
                raw = np.asarray(v[s0:s1, :, :])
                pvar[g0 + s0:g0 + s1, :, :] = block_mean(raw, fscale, foff,
                                                         ffills, flip_lat)
        done.add(y)
        nc.years_complete = " ".join(str(d) for d in sorted(done))
        nc.sync()
        log("%d written (%d days)" % (y, fdays.size))

    if args.check:
        block = pvar[0:fdays.size, :, :]
        print("\nvalidation against a direct per-cell mean, day 181 of %d:" % years[0])
        worst = validate(files[0], np.asarray(block), clat, clon, flip_lat)
        vals = np.asarray(block)
        print("\nvalue range %.2f..%.2f mm; land cells %d of %d; "
              "annual mean of land cells %.2f mm/day"
              % (np.nanmin(vals), np.nanmax(vals),
                 int(np.isfinite(vals[0]).sum()), vals[0].size,
                 float(np.nanmean(vals))))
        print("CHECK %s" % ("PASSED" if worst < 1e-3 else "FAILED"))
    nc.close()
    remaining = [y for y in years if y not in done]
    if remaining:
        log("stopped with %d years still to write (%d..%d); rerun with "
            "--resume" % (len(remaining), remaining[0], remaining[-1]))
    else:
        log("all %d years written: %s (%.0f MB)"
            % (len(years), out, out.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
