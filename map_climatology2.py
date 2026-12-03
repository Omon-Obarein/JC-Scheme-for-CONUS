#!/usr/bin/env python3
"""Publication-quality CONUS maps of mean precipitation (gridMET) and mean
sea-level pressure (ERA5), averaged over 1979-2025.

    python map_climatology.py

Saves map_precip_mslp_1979_2025.png (300 dpi) and .pdf (vector) into the
figures folder.

Design:
  - Albers Equal-Area Conic (standard parallels 29.5N, 45.5N): honest areas.
  - Precipitation: sequential YlGnBu, zero-anchored, mm/day.
  - MSLP: diverging RdBu_r centred on 1013 hPa; robust symmetric limits.
  - Robust colour limits (98th percentile) so extremes don't wash the scale.
"""

from pathlib import Path
import ssl
import numpy as np
import xarray as xr
import matplotlib
# --- FreeType 'raster overflow' fix -------------------------------------
# The bundled DejaVu font/cache on this install fails to rasterise glyphs at
# save time. Force a known-good Windows font and (if needed) rebuild the
# font cache. This must run before pyplot draws any text.
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "Verdana", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False   # avoid the wide U+2212 glyph
# ------------------------------------------------------------------------
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Windows sometimes hands cartopy a malformed cert bundle, breaking the HTTPS
# fetch of Natural Earth shapefiles (ASN1: NOT_ENOUGH_DATA). Use an unverified
# context ONLY for these public, read-only map downloads.
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

DATA = Path(r"C:\Users\patan\jc_data")
GRIDMET_GLOB = str(DATA / "gridmet_pr" / "pr_*.nc")
ERA5_GLOB = str(DATA / "era5_mslp_daily" / "daily_mslp_*.nc")

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
OUT = "map_precip_mslp_1979_2025"

# 300 dpi + gridline labels can trigger a FreeType 'raster overflow' on some
# Windows font stacks. 200 dpi is still publication-grade; set LABELS=False if
# the overflow persists (loses only the degree tick labels, not the maps).
SAVE_DPI = 200
SAVE_PNG = False  # PNG uses the broken ft2font raster path on this build;
                  # PDF+SVG (vector text) are written regardless. Set True
                  # after reinstalling matplotlib+freetype to re-enable PNG.
LABELS = True     # vector backends handle labels fine, so keep them

PROJ = ccrs.AlbersEqualArea(central_longitude=-96.0, central_latitude=37.5,
                            standard_parallels=(29.5, 45.5))
PC = ccrs.PlateCarree()
CONUS_EXTENT = [-125, -66.5, 23.5, 49.5]


def load_mean_precip():
    ds = xr.open_mfdataset(GRIDMET_GLOB, combine="by_coords")
    var = "precipitation_amount" if "precipitation_amount" in ds else list(ds.data_vars)[0]
    da = ds[var]
    tname = "day" if "day" in da.dims else [d for d in da.dims if d not in ("lat", "lon")][0]
    return da.mean(dim=tname).compute()


def load_mean_mslp():
    ds = xr.open_mfdataset(ERA5_GLOB, combine="by_coords")
    var = "mslp" if "mslp" in ds else ("msl" if "msl" in ds else list(ds.data_vars)[0])
    da = ds[var]
    tname = "time" if "time" in da.dims else [d for d in da.dims if d not in ("latitude", "longitude", "lat", "lon")][0]
    m = da.mean(dim=tname).compute()
    if float(m.mean()) > 10000:
        m = m / 100.0
    return m


def coord_names(da):
    lat = "lat" if "lat" in da.coords else "latitude"
    lon = "lon" if "lon" in da.coords else "longitude"
    return lat, lon


def add_conus(ax, labels=True):
    ax.set_extent(CONUS_EXTENT, crs=PC)
    try:
        ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.3, edgecolor="0.4")
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, edgecolor="0.2")
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="0.2")
    except Exception as e:
        print(f"  [warn] map features unavailable ({e}); drawing data only")
    if labels:
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.7", alpha=0.5, linestyle=":")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 8}
    else:
        # plain gridlines, NO labels -> no glyph rendering, no overflow
        ax.gridlines(draw_labels=False, linewidth=0.3, color="0.7", alpha=0.5, linestyle=":")


def main():
    plt.rcParams.update({"font.size": 10,
                         "axes.titlesize": 12, "figure.dpi": 120})
    FIGDIR.mkdir(parents=True, exist_ok=True)

    print("loading precipitation ...")
    precip = load_mean_precip()
    plat, plon = coord_names(precip)
    print("loading MSLP ...")
    mslp = load_mean_mslp()
    mlat, mlon = coord_names(mslp)
    if float(mslp[mlon].max()) > 180:
        mslp = mslp.assign_coords({mlon: (((mslp[mlon] + 180) % 360) - 180)}).sortby(mlon)

    fig = plt.figure(figsize=(7.2, 8.4))

    ax1 = fig.add_subplot(2, 1, 1, projection=PROJ)
    add_conus(ax1, labels=LABELS)
    pv = precip.values
    vmax = np.nanpercentile(pv, 98)
    im1 = ax1.pcolormesh(precip[plon], precip[plat], pv, transform=PC,
                         cmap="YlGnBu", vmin=0, vmax=vmax, shading="auto", rasterized=True)
    ax1.set_title("(a) Mean daily precipitation, 1979-2025")
    cb1 = fig.colorbar(im1, ax=ax1, orientation="vertical", shrink=0.85, pad=0.02, extend="max")
    cb1.set_label("mm/day")

    ax2 = fig.add_subplot(2, 1, 2, projection=PROJ)
    add_conus(ax2, labels=LABELS)
    mv = mslp.values
    center = 1013.0
    span = np.nanpercentile(np.abs(mv - center), 98)
    im2 = ax2.pcolormesh(mslp[mlon], mslp[mlat], mv, transform=PC,
                         cmap="RdBu_r", vmin=center - span, vmax=center + span,
                         shading="auto", rasterized=True)
    ax2.set_title("(b) Mean sea-level pressure, 1979-2025")
    cb2 = fig.colorbar(im2, ax=ax2, orientation="vertical", shrink=0.85, pad=0.02, extend="both")
    cb2.set_label("hPa")

    fig.subplots_adjust(left=0.05, right=0.92, top=0.95, bottom=0.04, hspace=0.12)
    png = FIGDIR / f"{OUT}.png"
    pdf = FIGDIR / f"{OUT}.pdf"
    svg = FIGDIR / f"{OUT}.svg"
    # PDF/SVG render text as vector outlines and bypass the raster glyph
    # renderer (ft2font) that raises FT_Render_Glyph 'raster overflow' on
    # this build. Always write those. PNG uses the broken raster path, so
    # only attempt it if SAVE_PNG is True.
    fig.savefig(pdf, bbox_inches="tight")
    print(f"wrote {pdf}")
    fig.savefig(svg, bbox_inches="tight")
    print(f"wrote {svg}")
    if SAVE_PNG:
        try:
            fig.savefig(png, dpi=SAVE_DPI, bbox_inches="tight")
            print(f"wrote {png}")
        except RuntimeError as e:
            print(f"  [skip PNG] raster renderer failed ({e});"
                  f" use the PDF/SVG above.")


if __name__ == "__main__":
    main()
