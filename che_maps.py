#!/usr/bin/env python3
r"""che_maps.py

Shared CHE house style for the JC-CONUS maps. It is imported by
map_stencils_che.py, fig_composites_che.py and fig_eval_maps_che.py and is
not run on its own.

It extends the CHE chart style (Times serif, full black frame, bold panel
letters, keys under the panels, 180 mm wide, PDF + SVG + PNG) to maps:
  colour      muted diverging and sequential scales built from the CHE navy
              #1F4E79 and orange #C8692A; the stops are spaced so that
              lightness changes evenly and both sides of a diverging scale
              reach the same darkness; blue-orange is safe for red-green
              colour blindness
  no data     white outside CONUS; non-significant cells light gray
  geography   US states (us_states.json), countries (na_countries.geojson,
              Natural Earth 1:50 m, public domain) and NOAA RCC regions
              (rcc_regions.geojson), projected to EPSG:5070 with a
              built-in formula (pyproj is used if installed), so cartopy,
              pyproj and Natural Earth downloads are not needed

All three geography files sit in the codes folder next to the scripts.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MM = 1 / 25.4
MINUS = "−"

NAVY, ORANGE, TAUPE, INK = "#1F4E79", "#C8692A", "#6E625B", "#000000"
MIDGRAY, LIGHTGRAY = "#555555", "#B5B5B5"
LAND, NODATA, NOTSIG = "#EEEEEE", "#FFFFFF", "#E4E4E2"

# stops as (position, colour); lightness falls evenly from the centre
_FRAC = [0.0, 0.085, 0.335, 0.56, 0.888, 1.0]
_CENTRE = "#F7F6F3"
_BLUES = [_CENTRE, "#DCE6EC", "#9DB3C9", "#5B8DB8", NAVY, "#163A5C"]
_ORANGES = [_CENTRE, "#F3E1D2", "#E2A57C", ORANGE, "#7A3510", "#5E270A"]


def _diverging(low, high):
    stops = [(0.5 - 0.5 * f, c) for f, c in zip(_FRAC[::-1], low[::-1])]
    stops += [(0.5 + 0.5 * f, c) for f, c in zip(_FRAC[1:], high[1:])]
    return stops


def colormaps():
    """{'skill': orange (negative) to navy (positive),
        'pressure': navy (low) to orange (high),
        'sequential': near-white to navy}"""
    from matplotlib.colors import LinearSegmentedColormap
    out = {
        "skill": LinearSegmentedColormap.from_list(
            "che_skill", _diverging(_ORANGES, _BLUES), N=256),
        "pressure": LinearSegmentedColormap.from_list(
            "che_pressure", _diverging(_BLUES, _ORANGES), N=256),
        "sequential": LinearSegmentedColormap.from_list(
            "che_seq", list(zip(_FRAC, ["#F4F3F0"] + _BLUES[1:])), N=256),
    }
    for c in out.values():
        c.set_bad((1.0, 1.0, 1.0, 0.0))     # transparent: layers below show
    return out


def style(size=8.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif",
                       "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif",
        "mathtext.it": "Liberation Serif:italic",
        "mathtext.bf": "Liberation Serif:bold",
        "font.size": size, "axes.labelsize": size + 0.5,
        "xtick.labelsize": size - 0.5, "ytick.labelsize": size - 0.5,
        "axes.linewidth": 0.9, "axes.edgecolor": INK, "text.color": INK,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.7, "ytick.minor.size": 1.7,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    })
    return plt


# ------------------------------------------------------------ geography

_TO_ALBERS = None


class _Albers5070(object):
    """EPSG:5070 (NAD83 / CONUS Albers) without pyproj: Albers conic
    equal-area on the GRS80 ellipsoid, standard parallels 29.5 and 45.5N,
    origin 23N 96W (Snyder 1987, eqs. 14-3 to 14-12). Agrees with pyproj
    to well under a metre."""

    def __init__(self):
        a, f = 6378137.0, 1.0 / 298.257222101
        self.a = a
        self.e2 = 2 * f - f * f
        self.e = np.sqrt(self.e2)
        p1, p2, p0 = np.deg2rad([29.5, 45.5, 23.0])
        self.lon0 = np.deg2rad(-96.0)
        m1, m2 = self._m(p1), self._m(p2)
        q1, q2, q0 = self._q(p1), self._q(p2), self._q(p0)
        self.n = (m1 * m1 - m2 * m2) / (q2 - q1)
        self.C = m1 * m1 + self.n * q1
        self.rho0 = a * np.sqrt(self.C - self.n * q0) / self.n

    def _m(self, p):
        s = np.sin(p)
        return np.cos(p) / np.sqrt(1 - self.e2 * s * s)

    def _q(self, p):
        s = np.sin(p)
        e = self.e
        return (1 - self.e2) * (s / (1 - self.e2 * s * s) - (0.5 / e) *
                                np.log((1 - e * s) / (1 + e * s)))

    def transform(self, lon, lat):
        lon = np.deg2rad(np.asarray(lon, dtype=float))
        lat = np.deg2rad(np.asarray(lat, dtype=float))
        rho = self.a * np.sqrt(self.C - self.n * self._q(lat)) / self.n
        theta = self.n * (lon - self.lon0)
        return rho * np.sin(theta), self.rho0 - rho * np.cos(theta)


def albers():
    """lon/lat (degrees) to Albers equal-area CONUS (EPSG:5070) metres.
    Uses pyproj when it is installed, otherwise the built-in formula."""
    global _TO_ALBERS
    if _TO_ALBERS is None:
        try:
            from pyproj import Transformer
            _TO_ALBERS = Transformer.from_crs("EPSG:4326", "EPSG:5070",
                                              always_xy=True)
        except ImportError:
            _TO_ALBERS = _Albers5070()
    return _TO_ALBERS


def _polygons(path, skip=(), name_key="name", only=None):
    """[(exterior, [holes])] in lon/lat for every polygon in a GeoJSON
    (features named in skip left out; if only is given, just those)."""
    out = []
    path = Path(path)
    if not path.exists():
        print("%s not found; those lines are not drawn" % path)
        return out
    for f in json.load(open(path))["features"]:
        props = f.get("properties") or {}
        name = props.get(name_key, "")
        if name in skip or (only is not None and name not in only):
            continue
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" \
            else g["coordinates"]
        for p in polys:
            rings = [np.asarray(r, dtype=float)[:, :2] for r in p]
            out.append((rings[0], rings[1:]))
    return out


def _densify(xy, step=0.25):
    """Insert points so no segment is longer than step degrees; long
    straight segments (such as the 49N border) then follow the curved
    parallel once projected instead of cutting a chord across it."""
    if len(xy) < 2:
        return xy
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    n = np.maximum(np.ceil(seg / step).astype(int), 1)
    if (n == 1).all():
        return xy
    parts = [np.linspace(xy[i], xy[i + 1], n[i], endpoint=False)
             for i in range(len(seg))]
    return np.vstack(parts + [xy[-1:]])


def _project(xy, project):
    if not project:
        return xy
    xy = _densify(xy)
    x, y = albers().transform(xy[:, 0], xy[:, 1])
    return np.column_stack([x, y])


def rings(path, project=True, skip=(), holes=True, only=None):
    """Every ring (outer and, if holes, inner) as an N x 2 array."""
    out = []
    for ext, inner in _polygons(path, skip, only=only):
        out.append(_project(ext, project))
        if holes:
            out += [_project(r, project) for r in inner]
    return out


def draw_lines(ax, path, project=True, skip=(), color=MIDGRAY, lw=0.4,
               zorder=5, holes=True, only=None):
    from matplotlib.collections import LineCollection
    segs = rings(path, project, skip, holes, only)
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw,
                                         zorder=zorder, capstyle="round",
                                         joinstyle="round"))


def fill_polygons(ax, path, project=True, color=LAND, zorder=0, alpha=1.0,
                  skip=(), only=None):
    """Filled polygons (holes respected) as one compound path."""
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    verts, codes = [], []
    for ext, inner in _polygons(path, skip, only=only):
        for r in [ext] + list(inner):
            r = _project(r, project)
            verts.append(r)
            c = np.full(len(r), MPath.LINETO, dtype=np.uint8)
            c[0] = MPath.MOVETO
            codes.append(c)
    if not verts:
        return
    p = MPath(np.concatenate(verts), np.concatenate(codes))
    ax.add_patch(PathPatch(p, facecolor=color, edgecolor="none",
                           alpha=alpha, zorder=zorder))


def inscribed_limits(extent, n=600):
    """Largest rectangle, centred on the middle of a lon/lat box, that lies
    wholly inside the box once projected to EPSG:5070, so a conic map of
    the box has no empty corners. Returns (x0, x1), (y0, y1) in metres."""
    W, E, S, N = [float(v) for v in extent]
    t = albers()
    lat = np.linspace(S, N, n)
    lon = np.linspace(W, E, n)
    xW, yW = t.transform(np.full(n, W), lat)        # west meridian
    xE, yE = t.transform(np.full(n, E), lat)        # east meridian
    xB, yB = t.transform(lon, np.full(n, S))        # south parallel
    xT, yT = t.transform(lon, np.full(n, N))        # north parallel
    xc = float(t.transform(0.5 * (W + E), 0.5 * (S + N))[0])
    best = None
    for yt in np.linspace(yB.min(), yT.min(), 400):
        hw = min(np.interp(yt, yE, xE) - xc, xc - np.interp(yt, yW, xW))
        if hw <= 0:
            continue
        yb = max(np.interp(xc - hw, xB, yB), np.interp(xc + hw, xB, yB))
        if (np.interp(yb, yW, xW) > xc - hw or
                np.interp(yb, yE, xE) < xc + hw or yt <= yb):
            continue
        area = 2 * hw * (yt - yb)
        if best is None or area > best[0]:
            best = (area, hw, yb, yt)
    _, hw, yb, yt = best
    return (xc - hw, xc + hw), (yb, yt)


def edge_ticks(xlim, ylim, lats=(), lons=(), n=800):
    """Where parallels cross the left frame and meridians the bottom frame
    of an EPSG:5070 map: ([(y, lat)], [(x, lon)])."""
    t = albers()
    left, bottom = [], []
    for la in lats:
        lo = np.linspace(-180.0, 0.0, n)
        x, y = t.transform(lo, np.full(n, la))
        if x.min() <= xlim[0] <= x.max():
            yy = float(np.interp(xlim[0], x, y))
            if ylim[0] < yy < ylim[1]:
                left.append((yy, la))
    for lo in lons:
        la = np.linspace(-10.0, 89.0, n)
        x, y = t.transform(np.full(n, lo), la)
        if y.min() <= ylim[0] <= y.max():
            xx = float(np.interp(ylim[0], y, x))
            if xlim[0] < xx < xlim[1]:
                bottom.append((xx, lo))
    return left, bottom


def draw_graticule(ax, lats=(), lons=(), color="#9A9A9A", lw=0.3,
                   ls=(0, (1, 1.5)), zorder=3.5, n=400):
    """Parallels and meridians as thin lines on an EPSG:5070 map."""
    from matplotlib.collections import LineCollection
    t = albers()
    segs = []
    for la in lats:
        lo = np.linspace(-180.0, 0.0, n)
        x, y = t.transform(lo, np.full(n, la))
        segs.append(np.column_stack([x, y]))
    for lo in lons:
        la = np.linspace(-10.0, 89.0, n)
        x, y = t.transform(np.full(n, lo), la)
        segs.append(np.column_stack([x, y]))
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw,
                                     linestyles=[ls], zorder=zorder))


def geo_file(name, codes=None):
    return Path(codes or HERE) / name


# ------------------------------------------------------------ annotation

def letter(ax, s, title=None, size=9.5, y=1.03, title_size=None):
    """Bold '(a)' at the top left of the frame, optional plain title."""
    t = ax.text(0.0, y, "(%s)" % s, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=size, fontweight="bold")
    if title:
        fig = ax.figure
        fig.canvas.draw_idle()
        r = fig.canvas.get_renderer()
        bb = t.get_window_extent(renderer=r).transformed(
            ax.transAxes.inverted())
        ax.text(bb.x1 + 0.012, y, title, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=title_size or size - 1.0)


def colorbar(fig, cax, mappable, ticks, label, extend, size=7.5):
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal",
                      extend=extend, extendfrac=0.035, ticks=ticks)
    cb.outline.set_linewidth(0.8)
    cb.ax.tick_params(labelsize=size, width=0.7, length=3.0, pad=2.0,
                      direction="in", top=True, bottom=True, color=INK)
    cb.ax.set_xticklabels([("%g" % t).replace("-", MINUS) for t in ticks])
    cb.set_label(label, fontsize=size + 0.5, labelpad=2.5)
    return cb


def minus(s):
    return s.replace("-", MINUS)


# ------------------------------------------------------------ output

def open_file(path):
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except Exception:
        pass


def save(fig, figdir, name, show=True, png_dpi=1200):
    """PDF and SVG (raster layers at 600 dpi), 300 dpi preview PNG and a
    high-resolution PNG; opens the preview."""
    import matplotlib.pyplot as plt
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.03, facecolor="white")
    done = []
    for fn, dpi in (("%s.pdf" % name, 600), ("%s.svg" % name, 600),
                    ("%s_preview.png" % name, 300),
                    ("%s.png" % name, png_dpi)):
        target = figdir / fn
        try:
            fig.savefig(target, dpi=dpi, **kw)
            done.append(fn)
        except PermissionError:
            print("  %s is open in another program; not overwritten" % fn)
        except Exception as exc:
            print("  %s not written (%s)" % (fn, exc))
    plt.close(fig)
    print("wrote %s in %s" % (", ".join(done), figdir))
    if show:
        open_file(figdir / ("%s_preview.png" % name))
