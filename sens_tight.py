#!/usr/bin/env python3
r"""Tight-cross sensitivity run: all three configurations reclassified with
the JC cross at half the standard spacing (5 deg longitude x 2.5 deg
latitude, a 15 x 10 deg footprint), with the LF threshold re-tuned by the
headline rule (pooled over the Adaptation A cells, training years 1979-2014
only, LF = the flattest 10% of days, snapped to the 0.5 hPa candidate grid).

Two versions (jc_core.py): "tight" applies the JC formulas unchanged, so F
and Z take their tight-stencil magnitudes; "tight_norm" rescales them to the
standard units (F x2, Z x4). The script first re-runs the tuning on the
standard cross and stops unless it returns the headline threshold (4.0).

Outputs (under --out):
  labels/tight/labels_{baseline,adapt_A,adapt_B}.nc       (+ tight_norm/)
  labels/tight/lf_tuning_tight.txt

Usage (Anaconda Prompt, from the codes folder):
  python sens_tight.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

import jc_core as jc

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
DATA = Path(r"C:\Users\patan\jc_data")
SENS = RESULTS / "sensitivity"
MSLP_GLOB = str(DATA / "era5_mslp_2p5" / "mslp_2p5_*.nc")

RCC_ORDER = ["High Plains", "Midwest", "Northeast", "Southeast", "Southern",
             "Western"]


def table(rows, selected, t_exact, med, cross):
    L = ["LF tuning, %s, pooled Adaptation A cells, training 1979-2014"
         % cross.label(),
         "median F %.2f, median |Z| %.2f (%s)"
         % (med + ("hPa per 10 deg latitude" if cross.dlat == 5.0
                   or cross.fscale != 1.0 else
                   "hPa per %g deg latitude, unscaled" % (2 * cross.dlat),)),
         "%7s %9s %7s %7s %7s %7s" % ("thresh", "LF frac", "DJF", "MAM",
                                      "JJA", "SON")]
    for t, f, s in rows:
        L.append("%7.1f %9.4f %7.4f %7.4f %7.4f %7.4f%s"
                 % (t, f, s["DJF"], s["MAM"], s["JJA"], s["SON"],
                    "  *" if t == selected else ""))
    L.append("interpolated %.3f -> selected %.1f" % (t_exact, selected))
    return "\n".join(L)


def type_mix(codes):
    c = np.asarray(codes).ravel()
    lf = np.mean(c == jc.LF)
    dr = np.mean((c >= 1) & (c <= 8))
    rot = np.mean((c == jc.A_TYPE) | (c == jc.C_TYPE))
    hyb = np.mean(c >= 11)
    return "LF %.1f%%  directional %.1f%%  A/C %.1f%%  hybrid %.1f%%" % (
        100 * lf, 100 * dr, 100 * rot, 100 * hyb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mslp", default=MSLP_GLOB)
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--out", default=str(SENS))
    args = ap.parse_args()
    out = Path(args.out) / "labels" / "tight"
    out.mkdir(parents=True, exist_ok=True)
    da = jc.open_mslp(args.mslp)
    time = da.time

    sel_std, ex_std, rows_std, med_std = jc.tune_lf(da, jc.STANDARD)
    rep = [table(rows_std, sel_std, ex_std, med_std, jc.STANDARD), ""]
    print(rep[0], flush=True)
    if sel_std != 4.0:
        raise SystemExit("standard-cross tuning gives %.1f, not 4.0" % sel_std)

    cj = json.load(open(Path(args.codes) / "rcc_centroids.json"))
    cents = jc.a_centres(da, jc.STANDARD)
    std_A = np.empty((len(cents), time.size), dtype=np.int8)
    for k, (psi, lam) in enumerate(cents):
        std_A[k] = jc.classify_center(da, psi, lam, 4.0, jc.STANDARD)
    mix = ["", "Type mix, Adaptation A cells pooled, 1979-2025:",
           "  standard cross: " + type_mix(std_A)]
    for name, cross in (("tight", jc.TIGHT), ("tight_norm", jc.TIGHT_NORM)):
        thr, ex, rows, med = jc.tune_lf(da, cross)
        rep.append(table(rows, thr, ex, med, cross))
        rep.append("")
        print(rep[-2], flush=True)
        base = jc.classify_center(da, jc.BASELINE_CENTER[0],
                                  jc.BASELINE_CENTER[1], thr, cross)
        if jc.a_centres(da, cross) != cents:
            raise RuntimeError("tight cross changes the set of A cells")
        A = np.empty((len(cents), time.size), dtype=np.int8)
        for k, (psi, lam) in enumerate(cents):
            A[k] = jc.classify_center(da, psi, lam, thr, cross)
        B = np.empty((len(RCC_ORDER), time.size), dtype=np.int8)
        for k, z in enumerate(RCC_ORDER):
            B[k] = jc.classify_center(da, cj[z]["lat"], cj[z]["lon"], thr,
                                      cross)
        od = Path(args.out) / "labels" / name
        jc.write_labels(od, time, base, A, cents, B, RCC_ORDER,
                        [cj[z]["lat"] for z in RCC_ORDER],
                        [cj[z]["lon"] for z in RCC_ORDER], thr, cross,
                        note="tight-cross sensitivity run (%s), LF re-tuned"
                        % name)
        mix.append("  %-14s  %s; same type as standard on %.1f%% of "
                   "cell-days" % (name + ":", type_mix(A),
                                  100.0 * np.mean(std_A == A)))
    txt = "\n".join(rep + mix) + "\n"
    (out / "lf_tuning_tight.txt").write_text(txt)
    print("\n".join(mix))


if __name__ == "__main__":
    main()
