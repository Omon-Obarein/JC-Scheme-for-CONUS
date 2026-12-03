#!/usr/bin/env python3
r"""fig_z_diagnostic_che.py

The vorticity-term diagnostic (manuscript Figure 9) in the CHE house style.
The numbers come from the same code path as diag_z_term.py: Z = ZW + ZS from
z_series() in diag_z_term.py, which calls sample_stencil() and indices() in
classify_configurations.py, for the Baseline cross (39.5N, 98.5W), the
Baseline recomputed on the nearest grid node (40.0N, 97.5W, the
interpolation control) and the 240 Adaptation A crosses.

  (a) Seasonal cycle of Z: monthly mean Z of each local cross; median
      (navy) and interquartile range (gray band) across the 240 crosses;
      the Baseline (thick gray line) and the grid-node control (dark gray
      dotted).
  (b) Z by cross latitude: mean Z of the local crosses in each 2.5 deg
      latitude row, cold season (NDJFMA, purple) and warm season (MJJASO,
      orange), drawn identically except for colour; the gray dashed
      line marks the Baseline cross centre and the filled plus (cross) markers, in the
      season colour, the Baseline's own seasonal mean Z.
  (c) Z by cross longitude: the same for each 2.5 deg longitude column
      (10 crosses each), west on the left, with the Baseline centre and
      the Baseline's own seasonal means marked as in (b).
Panels side by side (1 x 3).

Colour roles follow the seasonal-cycle figure (Baseline gray #9A9A9A,
Adaptation A navy). Times serif, full black frame, ticks inward on all four sides,
light grid, keys under the panels, 180 mm wide; PDF, SVG, 300 dpi preview
and 1200 dpi PNG; the preview opens on screen. The plotted values are
written to figures\che_data\ and can be replotted without recomputing
(--from-csv).

Usage (Anaconda Prompt, from the codes folder):
    python fig_z_diagnostic_che.py
    python fig_z_diagnostic_che.py --from-csv --no-show
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import che_maps as cm

FIGDIR = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\figures")
NAME = "fig_z_diagnostic_che"
MON = list("JFMAMJJASOND")
MCOLS = ["local_q25", "local_median", "local_q75", "baseline",
         "baseline_node"]
BASE_GRAY, NODE_GRAY, BAND = "#9A9A9A", "#4A4A4A", "#D5DADF"
BASE_EDGE = "#6E6E6E"        # outline of the Baseline diamonds
COLD = "#6A3D9A"             # cold season, purple
WARM = cm.ORANGE             # warm season, orange
# cold and warm seasons share one style; only the colour differs
SEASON_COL = {"cold": COLD, "warm": WARM}
PROF_KW = dict(lw=1.7, marker="o", ms=4.2, mec="white", mew=0.6)
DIA_KW = dict(ls="none", marker="+", ms=8, mew=1.6)


# ------------------------------------------------------------------ data

def open_mslp(pattern):
    """All yearly 2.5 deg files, one at a time (no dask needed); values as
    stored (hPa), as in diag_z_term.py."""
    import xarray as xr
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit("no MSLP files match %s" % pattern)
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
            parts.append(ds[var].load())
    return xr.concat(parts, dim="time").sortby("time")


def compute(mslp_glob):
    import diag_z_term as dz
    from classify_configurations import BASELINE_CENTER, A_LAT, A_LON
    print("opening 2.5-deg MSLP ...")
    da = open_mslp(mslp_glob)
    month = da.time.dt.month.values
    print("computing Baseline Z, grid-node control and 240 local crosses ...")
    z_base, _ = dz.z_series(da, BASELINE_CENTER[0], BASELINE_CENTER[1])
    z_node, _ = dz.z_series(da, dz.NEAREST_NODE[0], dz.NEAREST_NODE[1])
    centers = [(float(la), float(lo)) for la in A_LAT for lo in A_LON]
    Z = np.empty((len(centers), da.sizes["time"]), dtype=np.float32)
    for k, (psi, lam) in enumerate(centers):
        Z[k], _ = dz.z_series(da, psi, lam)
    clat = np.array([c[0] for c in centers])

    monthly = dict((c, np.full(12, np.nan)) for c in MCOLS)
    for mi in range(12):
        sel = month == (mi + 1)
        loc = Z[:, sel].mean(axis=1)
        q = np.percentile(loc, [25, 50, 75])
        monthly["local_q25"][mi], monthly["local_median"][mi], \
            monthly["local_q75"][mi] = q
        monthly["baseline"][mi] = z_base[sel].mean()
        monthly["baseline_node"][mi] = z_node[sel].mean()
    cold = np.isin(month, dz.COLD)
    clon = np.array([c[1] for c in centers])
    lat = profile(Z, clat, cold, "lat")
    lon = profile(Z, clon, cold, "lon")
    base = {"baseline": (z_base[cold].mean(), z_base[~cold].mean()),
            "baseline_node": (z_node[cold].mean(), z_node[~cold].mean())}
    return monthly, lat, lon, base, len(centers), BASELINE_CENTER


def profile(Z, coord, cold, key):
    """Mean Z of the crosses in each row (key 'lat') or column ('lon'),
    cold and warm season, as in diag_z_term.py blocks 2 and 2b."""
    vals = np.array(sorted(set(coord)))
    return {key: vals,
            "cold": np.array([Z[np.ix_(coord == v, cold)].mean()
                              for v in vals]),
            "warm": np.array([Z[np.ix_(coord == v, ~cold)].mean()
                              for v in vals])}


def write_profile(path, prof, key):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([key, "cold_NDJFMA", "warm_MJJASO"])
        for k in range(prof[key].size):
            w.writerow(["%.1f" % prof[key][k], "%.4f" % prof["cold"][k],
                        "%.4f" % prof["warm"][k]])


def read_profile(path, key):
    rows = list(csv.DictReader(open(path)))
    return {key: np.array([float(r[key]) for r in rows]),
            "cold": np.array([float(r["cold_NDJFMA"]) for r in rows]),
            "warm": np.array([float(r["warm_MJJASO"]) for r in rows])}


def write_csv(figdir, monthly, lat, lon, base):
    d = Path(figdir) / "che_data"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "z_diagnostic_monthly.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["month"] + MCOLS)
        for m in range(12):
            w.writerow([m + 1] + ["%.4f" % monthly[c][m] for c in MCOLS])
    write_profile(d / "z_diagnostic_latitude.csv", lat, "lat")
    write_profile(d / "z_diagnostic_longitude.csv", lon, "lon")
    with open(d / "z_diagnostic_baseline.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "cold_NDJFMA", "warm_MJJASO"])
        for s in ("baseline", "baseline_node"):
            w.writerow([s, "%.4f" % base[s][0], "%.4f" % base[s][1]])
    print("wrote z_diagnostic_{monthly,latitude,longitude,baseline}.csv "
          "in %s" % d)


def read_csv(figdir):
    d = Path(figdir) / "che_data"
    need = ["z_diagnostic_%s.csv" % s for s in
            ("monthly", "latitude", "longitude", "baseline")]
    missing = [n for n in need if not (d / n).exists()]
    if missing:
        raise SystemExit("missing %s in %s; run once without --from-csv"
                         % (", ".join(missing), d))
    monthly = dict((c, np.full(12, np.nan)) for c in MCOLS)
    with open(d / "z_diagnostic_monthly.csv") as fh:
        for row in csv.DictReader(fh):
            for c in MCOLS:
                monthly[c][int(row["month"]) - 1] = float(row[c])
    lat = read_profile(d / "z_diagnostic_latitude.csv", "lat")
    lon = read_profile(d / "z_diagnostic_longitude.csv", "lon")
    base = dict((r["series"], (float(r["cold_NDJFMA"]),
                               float(r["warm_MJJASO"])))
                for r in csv.DictReader(open(d / "z_diagnostic_baseline.csv")))
    return monthly, lat, lon, base


# ------------------------------------------------------------------ plot

def seasonal_profile(ax, x, y, swap):
    """Cold and warm profiles drawn identically, distinguished by colour
    only. swap=True plots Z on x against latitude on y."""
    for key in ("cold", "warm"):
        xx, yy = (y[key], x) if swap else (x, y[key])
        ax.plot(xx, yy, color=SEASON_COL[key], zorder=5, **PROF_KW)


def baseline_marks(ax, where, base, swap):
    """The Baseline's own cold and warm mean Z: diamonds at the Baseline
    centre, filled with the season colour."""
    for z, key in ((base[0], "cold"), (base[1], "warm")):
        xy = (z, where) if swap else (where, z)
        ax.plot(*xy, mfc=SEASON_COL[key], mec=SEASON_COL[key], zorder=7, **DIA_KW)


def plot(monthly, lat, lon, base, ncells, centre, figdir, show, png_dpi):
    plt = cm.style(8.0)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    # 1 x 3 panels laid out in mm: equal widths, room for each y label
    W, H = 180.0, 86.0
    left, right, gap, top, axh = 12.0, 1.0, 13.5, 6.5, 48.0
    pw = (W - left - right - 2 * gap) / 3.0
    y0 = H - top - axh
    fig = plt.figure(figsize=(W * cm.MM, H * cm.MM))
    a, b, c = [fig.add_axes([(left + k * (pw + gap)) / W, y0 / H,
                             pw / W, axh / H]) for k in range(3)]
    x = np.arange(1, 13)

    # (a) seasonal cycle
    a.fill_between(x, monthly["local_q25"], monthly["local_q75"], color=BAND,
                   alpha=0.7, lw=0, zorder=1)
    a.axhline(0, color=cm.INK, lw=0.6, zorder=2)
    a.plot(x, monthly["baseline"], color=BASE_GRAY, lw=3.0,
           solid_capstyle="round", zorder=3)
    a.plot(x, monthly["baseline_node"], color=NODE_GRAY, lw=1.3,
           ls=(0, (1, 1.5)), zorder=4)
    a.plot(x, monthly["local_median"], color=cm.NAVY, lw=1.9, marker="o",
           ms=4.0, mec="white", mew=0.6, zorder=6)
    a.set_xlim(0.5, 12.5)
    a.set_xticks(x)
    a.set_xticklabels(MON)
    a.yaxis.set_major_locator(MultipleLocator(2))
    a.yaxis.set_minor_locator(MultipleLocator(1))
    a.set_ylabel("Vorticity term Z (hPa per 10° lat)")
    cm.letter(a, "a", "Seasonal cycle of Z", size=9.5, title_size=9.0)

    # (b) latitude profile
    b.axvline(0, color=cm.INK, lw=0.6, zorder=2)
    b.axhline(centre[0], color=BASE_GRAY, lw=1.5, ls=(0, (5, 2)), zorder=2)
    seasonal_profile(b, lat["lat"], lat, swap=True)
    baseline_marks(b, centre[0], base["baseline"], swap=True)
    b.set_ylim(23.5, 49.0)
    b.yaxis.set_major_locator(MultipleLocator(5))
    b.yaxis.set_minor_locator(MultipleLocator(2.5))
    b.xaxis.set_major_locator(MultipleLocator(1))
    b.xaxis.set_minor_locator(MultipleLocator(0.5))
    b.set_xlabel("Mean vorticity term Z")
    b.set_ylabel("Latitude of local cross (°N)")
    cm.letter(b, "b", "Z by cross latitude", size=9.5, title_size=9.0)

    # (c) longitude profile, west on the left
    c.axhline(0, color=cm.INK, lw=0.6, zorder=2)
    c.axvline(centre[1], color=BASE_GRAY, lw=1.5, ls=(0, (5, 2)), zorder=2)
    seasonal_profile(c, lon["lon"], lon, swap=False)
    baseline_marks(c, centre[1], base["baseline"], swap=False)
    c.set_xlim(-127.0, -65.5)
    c.xaxis.set_major_locator(MultipleLocator(10))
    c.xaxis.set_minor_locator(MultipleLocator(2.5))
    c.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%d" % abs(v)))
    c.set_ylim(-5.6, 4.4)
    c.yaxis.set_major_locator(MultipleLocator(2))
    c.yaxis.set_minor_locator(MultipleLocator(1))
    c.set_xlabel("Longitude of local cross (°W)")
    c.set_ylabel("Mean vorticity term Z")
    cm.letter(c, "c", "Z by cross longitude", size=9.5, title_size=9.0)

    for ax in (a, b, c):
        ax.grid(color="#ECECEC", lw=0.5)
        ax.set_axisbelow(True)

    # keys under the panels they explain: (a) alone, (b) and (c) shared
    ka = [Line2D([], [], color=cm.NAVY, lw=1.9, marker="o", ms=4.0,
                 mec="white", mew=0.6,
                 label="Local crosses, median (%d)" % ncells),
          Patch(facecolor=BAND, alpha=0.7, label="Interquartile range"),
          Line2D([], [], color=BASE_GRAY, lw=3.0,
                 label="Baseline (39.5°N, 98.5°W)"),
          Line2D([], [], color=NODE_GRAY, lw=1.3, ls=(0, (1, 1.5)),
                 label="Baseline on grid node")]
    kbc = [Line2D([], [], color=SEASON_COL["cold"],
                  label="Cold season (NDJFMA)", **PROF_KW),
           Line2D([], [], color=SEASON_COL["warm"],
                  label="Warm season (MJJASO)", **PROF_KW),
           Line2D([], [], color=BASE_GRAY, lw=1.5, ls=(0, (5, 2)),
                  label="Baseline cross center"),
           (Line2D([], [], mfc=SEASON_COL["cold"], mec=SEASON_COL["cold"], **DIA_KW),
            Line2D([], [], mfc=SEASON_COL["warm"], mec=SEASON_COL["warm"], **DIA_KW))]
    labels_bc = [h.get_label() for h in kbc[:3]] + \
        ["Baseline cross, cold / warm"]
    ky = (y0 - 12.0) / H
    pa, pb, pc = a.get_position(), b.get_position(), c.get_position()
    fig.legend(handles=ka, loc="upper center", ncol=1, fontsize=7.5,
               bbox_to_anchor=(pa.x0 + pa.width / 2, ky),
               handlelength=2.3, handletextpad=0.5, labelspacing=0.4,
               borderaxespad=0)
    fig.legend(kbc, labels_bc, loc="upper center", ncol=2, fontsize=7.5,
               bbox_to_anchor=((pb.x0 + pc.x1) / 2, ky),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
               handlelength=2.3, columnspacing=1.6, handletextpad=0.5,
               labelspacing=0.4, borderaxespad=0)
    cm.save(fig, figdir, NAME, show, png_dpi)


def main():
    from classify_configurations import MSLP_GLOB
    ap = argparse.ArgumentParser()
    ap.add_argument("--mslp-glob", default=MSLP_GLOB)
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--from-csv", action="store_true",
                    help="replot from figures\\che_data without recomputing")
    ap.add_argument("--png-dpi", type=int, default=1200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if args.from_csv:
        monthly, lat, lon, base = read_csv(args.figdir)
        ncells, centre = 240, (39.5, -98.5)
    else:
        monthly, lat, lon, base, ncells, centre = compute(args.mslp_glob)
        write_csv(args.figdir, monthly, lat, lon, base)
    print("month  baseline  node   local median")
    for m in range(12):
        print("%5d %9.2f %6.2f %9.2f" % (m + 1, monthly["baseline"][m],
                                         monthly["baseline_node"][m],
                                         monthly["local_median"][m]))
    for prof, key, fmt in ((lat, "lat", "%5.1fN"), (lon, "lon", "%5.1fW")):
        print("%6s    cold    warm" % key)
        for k in range(prof[key].size):
            print((fmt + " %7.2f %7.2f") % (abs(prof[key][k]),
                                            prof["cold"][k],
                                            prof["warm"][k]))
        print("  range of cold-season means %.2f"
              % np.ptp(prof["cold"]))
    for s in ("baseline", "baseline_node"):
        print("%-14s cold %+.2f  warm %+.2f" % (s, base[s][0], base[s][1]))
    plot(monthly, lat, lon, base, ncells, centre, args.figdir,
         not args.no_show, args.png_dpi)


if __name__ == "__main__":
    main()
