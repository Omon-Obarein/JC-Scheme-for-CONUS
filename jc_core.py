#!/usr/bin/env python3
"""Shared Jenkinson-Collison routines for the sensitivity analyses.

Identical to classify_configurations.py and tune_lf_threshold.py for the
standard cross (10 deg longitude x 5 deg latitude spacing). A Cross object
carries the spacing, so the same code builds the tighter 5 x 2.5 deg cross.

Units. For the standard cross the flow terms are pressure differences over
10 deg of latitude and the vorticity terms differences of those over another
10 deg (hPa per 10 deg latitude). On the tight cross the same formulas give
differences over 5 deg, so F shrinks by about 2 and Z by about 4 for a smooth
field. Two versions are built:
  TIGHT       the formulas applied unchanged (coefficients recomputed for the
              2.5 deg latitude spacing); F and Z keep their tight-stencil
              magnitudes and the LF threshold is re-tuned. This is the
              manuscript's version ("F and Z magnitudes change with the
              stencil baseline").
  TIGHT_NORM  F rescaled by 2 and Z by 4, back to hPa per 10 deg latitude,
              so the |Z| versus F rules use the standard reference length.
"""

import numpy as np
import xarray as xr

DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
TYPE_NAMES = (["LF"] + DIRECTIONS + ["A", "C"]
              + ["A" + d for d in DIRECTIONS] + ["C" + d for d in DIRECTIONS])
LF, A_TYPE, C_TYPE = 0, 9, 10

A_LAT = np.arange(25.0, 47.5 + 1e-9, 2.5)
A_LON = np.arange(-125.0, -67.5 + 1e-9, 2.5)
BASELINE_CENTER = (39.5, -98.5)

# 27 -> 10-type aggregation (Supplement S1): hybrids fold into their
# directional component; A, C and LF are kept.
AGG10 = np.arange(27, dtype=np.int8)
AGG10[11:19] = np.arange(1, 9)
AGG10[19:27] = np.arange(1, 9)

LF_CANDIDATES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
LF_PERCENTILE = 10.0
TRAIN = (1979, 2014)


class Cross(object):
    def __init__(self, dlon=10.0, dlat=5.0, normalize=True):
        self.dlon, self.dlat = float(dlon), float(dlat)
        d, e = self.dlat, self.dlon
        self.offsets = np.array([
            (+2 * d, -e / 2), (+2 * d, +e / 2),
            (+d, -1.5 * e), (+d, -e / 2), (+d, +e / 2), (+d, +1.5 * e),
            (0.0, -1.5 * e), (0.0, -e / 2), (0.0, +e / 2), (0.0, +1.5 * e),
            (-d, -1.5 * e), (-d, -e / 2), (-d, +e / 2), (-d, +1.5 * e),
            (-2 * d, -e / 2), (-2 * d, +e / 2),
        ])
        k = 5.0 / self.dlat if normalize else 1.0
        self.fscale, self.zscale = k, k * k

    def label(self):
        return "%gx%g deg spacing%s" % (
            self.dlon, self.dlat,
            ", F x%g, Z x%g" % (self.fscale, self.zscale)
            if self.fscale != 1.0 else "")


STANDARD = Cross(10.0, 5.0)
TIGHT = Cross(5.0, 2.5, normalize=False)
TIGHT_NORM = Cross(5.0, 2.5, normalize=True)


def coefficients(psi_deg, dlat):
    psi = np.deg2rad(psi_deg)
    d = np.deg2rad(dlat)
    return (1.0 / np.cos(psi), np.sin(psi) / np.sin(psi - d),
            np.sin(psi) / np.sin(psi + d), 1.0 / (2.0 * np.cos(psi) ** 2))


def indices(P, psi_deg, cross):
    c1, c2, c3, c4 = coefficients(psi_deg, cross.dlat)

    def p(i):
        return P[:, i - 1]

    WF = 0.5 * (p(12) + p(13)) - 0.5 * (p(4) + p(5))
    SF = c1 * (0.25 * (p(5) + 2 * p(9) + p(13))
               - 0.25 * (p(4) + 2 * p(8) + p(12)))
    ZW = c2 * (0.5 * (p(15) + p(16)) - 0.5 * (p(8) + p(9))) \
        - c3 * (0.5 * (p(8) + p(9)) - 0.5 * (p(1) + p(2)))
    ZS = c4 * (0.25 * (p(6) + 2 * p(10) + p(14))
               - 0.25 * (p(5) + 2 * p(9) + p(13))
               - 0.25 * (p(4) + 2 * p(8) + p(12))
               + 0.25 * (p(3) + 2 * p(7) + p(11)))
    if cross.fscale != 1.0:
        WF, SF = WF * cross.fscale, SF * cross.fscale
        ZW, ZS = ZW * cross.zscale, ZS * cross.zscale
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
    out = np.where(absZ < F, directional,
                   np.where(absZ > 2 * F, rotational, hybrid))
    out = np.where((F < thr) & (absZ < thr), LF, out)
    return out.astype(np.int8)


def sample_stencil(da, psi, lam, cross):
    pts_lat = psi + cross.offsets[:, 0]
    pts_lon = lam + cross.offsets[:, 1]
    return da.interp(lat=xr.DataArray(pts_lat, dims="pt"),
                     lon=xr.DataArray(pts_lon, dims="pt"),
                     method="linear").transpose("time", "pt").values


def flow_vorticity(da, psi, lam, cross):
    WF, SF, ZW, ZS = indices(sample_stencil(da, psi, lam, cross), psi, cross)
    return np.hypot(WF, SF), ZW + ZS


def classify_center(da, psi, lam, thr, cross):
    P = sample_stencil(da, psi, lam, cross)
    WF, SF, ZW, ZS = indices(P, psi, cross)
    return classify(WF, SF, ZW, ZS, thr)


def in_domain(da, psi, lam, cross):
    pl = psi + cross.offsets[:, 0]
    pn = lam + cross.offsets[:, 1]
    return (pl.min() >= float(da.lat.min()) and pl.max() <= float(da.lat.max())
            and pn.min() >= float(da.lon.min())
            and pn.max() <= float(da.lon.max()))


def a_centres(da, cross):
    return [(float(la), float(lo)) for la in A_LAT for lo in A_LON
            if in_domain(da, la, lo, cross)]


def tune_lf(da, cross, candidates=LF_CANDIDATES, percentile=LF_PERCENTILE):
    """tune_lf_threshold.py rule: pooled over the Adaptation A cells, training
    years only, the threshold whose pooled LF fraction is the flattest
    `percentile` % of days, snapped to the nearest candidate."""
    tr = da.sel(time=slice("%d" % TRAIN[0], "%d" % TRAIN[1]))
    F_all, Z_all, S_all = [], [], []
    season = tr.time.dt.season.values
    for psi, lam in a_centres(tr, cross):
        F, Z = flow_vorticity(tr, psi, lam, cross)
        F_all.append(F)
        Z_all.append(np.abs(Z))
        S_all.append(season)
    F = np.concatenate(F_all)
    aZ = np.concatenate(Z_all)
    S = np.concatenate(S_all)
    ok = np.isfinite(F) & np.isfinite(aZ)
    F, aZ, S = F[ok], aZ[ok], S[ok]
    rows = []
    for t in candidates:
        lf = (F < t) & (aZ < t)
        rows.append((t, float(lf.mean()),
                     dict((s, float(lf[S == s].mean()))
                          for s in ("DJF", "MAM", "JJA", "SON"))))
    th = np.array([r[0] for r in rows])
    fr = np.array([r[1] for r in rows])
    target = percentile / 100.0
    if target <= fr.min():
        t_exact = float(th[0])
    elif target >= fr.max():
        t_exact = float(th[-1])
    else:
        k = int(np.searchsorted(fr, target))
        t_exact = float(th[k - 1] + (target - fr[k - 1]) * (th[k] - th[k - 1])
                        / (fr[k] - fr[k - 1]))
    selected = float(th[int(np.argmin(np.abs(th - t_exact)))])
    return selected, t_exact, rows, (np.median(F), np.median(aZ))


def open_mslp(glob_pattern):
    ds = xr.open_mfdataset(glob_pattern, combine="by_coords")
    var = "mslp" if "mslp" in ds else list(ds.data_vars)[0]
    return ds[var].load()


def write_labels(outdir, time, base, A, A_cent, B, zones, zlat, zlon, thr,
                 cross, note=""):
    outdir.mkdir(parents=True, exist_ok=True)
    attrs = {"lf_threshold": thr, "type_names": ",".join(TYPE_NAMES),
             "cross": cross.label(), "note": note}
    if base is not None:
        xr.DataArray(base, dims=("time",), coords={"time": time},
                     name="wtype",
                     attrs=dict(attrs, center_lat=BASELINE_CENTER[0],
                                center_lon=BASELINE_CENTER[1])
                     ).to_netcdf(outdir / "labels_baseline.nc")
    if A is not None:
        xr.DataArray(A, dims=("cell", "time"),
                     coords={"time": time,
                             "cell_lat": ("cell", [c[0] for c in A_cent]),
                             "cell_lon": ("cell", [c[1] for c in A_cent])},
                     name="wtype", attrs=attrs
                     ).to_netcdf(outdir / "labels_adapt_A.nc")
    if B is not None:
        xr.DataArray(B, dims=("zone", "time"),
                     coords={"time": time, "zone": list(zones),
                             "zone_lat": ("zone", list(zlat)),
                             "zone_lon": ("zone", list(zlon))},
                     name="wtype", attrs=attrs
                     ).to_netcdf(outdir / "labels_adapt_B.nc")
