#!/usr/bin/env python3
"""Compare native (0.25 deg) vs coarsened (2.5 deg) mean sea-level pressure
over CONUS, 1979-2025. Panel (a) raw ERA5, panel (b) the classification-grid
2.5 deg field. Same colour scale on both so the smoothing is directly visible.

    python map_mslp_compare.py

Writes map_mslp_raw_vs_2p5_1979_2025.png/.pdf/.svg to the figures folder.
"""

from pathlib import Path
import ssl
import numpy as np
import xarray as xr
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "Verdana", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

DATA = Path(r"C:\Users\patan\jc_data")
RAW_GLOB = str(DATA / "era5_mslp_daily" / "daily_mslp_*.nc")
C2P5_GLOB = str(DATA / "era5_mslp_2p5" / "mslp_2p5_*.nc")
FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "map_mslp_raw_vs_2p5_1979_2025"

SAVE_DPI = 300
SAVE_PNG = True

PROJ = ccrs.AlbersEqualArea(central_longitude=-96.0, central_latitude=37.5,
                            standard_parallels=(29.5, 45.5))
PC = ccrs.PlateCarree()
CONUS_EXTENT = [-125, -66.5, 23.5, 49.5]


def cn(da):
    lat = "lat" if "lat" in da.coords else "latitude"
    lon = "lon" if "lon" in da.coords else "longitude"
    return lat, lon


def load_mean_mslp(glob):
    ds = xr.open_mfdataset(glob, combine="by_coords")
    var = "mslp" if "mslp" in ds else ("msl" if "msl" in ds else list(ds.data_vars)[0])
    da = ds[var]
    tname = "time" if "time" in da.dims else [d for d in da.dims if d not in ("latitude", "longitude", "lat", "lon")][0]
    m = da.mean(dim=tname).compute()
    if float(m.mean()) > 10000:
        m = m / 100.0
    lat, lon = cn(m)
    if float(m[lon].max()) > 180:
        m = m.assign_coords({lon: (((m[lon] + 180) % 360) - 180)}).sortby(lon)
    return m


def add_conus(ax):
    ax.set_extent(CONUS_EXTENT, crs=PC)
    try:
        ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.3, edgecolor="0.4")
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, edgecolor="0.2")
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="0.2")
    except Exception as e:
        print(f"  [warn] map features unavailable ({e}); data only")
    ax.gridlines(draw_labels=False, linewidth=0.3, color="0.7", alpha=0.5, linestyle=":")


def main():
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 120})
    FIGDIR.mkdir(parents=True, exist_ok=True)

    print("loading raw MSLP ...")
    raw = load_mean_mslp(RAW_GLOB)
    rlat, rlon = cn(raw)
    print("loading 2.5deg MSLP ...")
    c25 = load_mean_mslp(C2P5_GLOB)
    clat, clon = cn(c25)

    # shared, robust, diverging scale centred on 1013 so both panels match
    center = 1013.0
    allvals = np.concatenate([raw.values.ravel(), c25.values.ravel()])
    span = np.nanpercentile(np.abs(allvals - center), 98)
    vmin, vmax = center - span, center + span

    fig = plt.figure(figsize=(7.2, 8.4))

    ax1 = fig.add_subplot(2, 1, 1, projection=PROJ)
    add_conus(ax1)
    im1 = ax1.pcolormesh(raw[rlon], raw[rlat], raw.values, transform=PC,
                         cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax1.set_title("(a) Mean sea-level pressure, native ERA5 (0.25 deg)")
    cb1 = fig.colorbar(im1, ax=ax1, orientation="vertical", shrink=0.85, pad=0.02, extend="both")
    cb1.set_label("hPa")

    ax2 = fig.add_subplot(2, 1, 2, projection=PROJ)
    add_conus(ax2)
    im2 = ax2.pcolormesh(c25[clon], c25[clat], c25.values, transform=PC,
                         cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax2.set_title("(b) Mean sea-level pressure, coarsened (2.5 deg grid)")
    cb2 = fig.colorbar(im2, ax=ax2, orientation="vertical", shrink=0.85, pad=0.02, extend="both")
    cb2.set_label("hPa")

    fig.subplots_adjust(left=0.05, right=0.92, top=0.95, bottom=0.04, hspace=0.12)
    png = FIGDIR / f"{OUT}.png"
    pdf = FIGDIR / f"{OUT}.pdf"
    svg = FIGDIR / f"{OUT}.svg"
    if SAVE_PNG:
        fig.savefig(png, dpi=SAVE_DPI, bbox_inches="tight"); print(f"wrote {png}")
    fig.savefig(pdf, bbox_inches="tight"); print(f"wrote {pdf}")
    fig.savefig(svg, bbox_inches="tight"); print(f"wrote {svg}")


if __name__ == "__main__":
    main()
