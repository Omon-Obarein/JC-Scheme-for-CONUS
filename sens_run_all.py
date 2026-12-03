#!/usr/bin/env python3
r"""Run every sensitivity evaluation (section 2.7) for the four targets.

Each run is one call of evaluate_jc_fast.py; finished runs (summary.txt
present) are skipped, so the script can be restarted at any time.

  head        headline: cell-by-cell RCC zones, test 2015-2025 (fold 5)
  agg10       10-type scheme
  tight       half-spacing cross, formulas unchanged, LF re-tuned
  tight_norm  half-spacing cross, F and Z rescaled to standard units
  fold1-4     test 1979-1987, 1988-1996, 1997-2005, 2006-2014
  ncep        NCEP/NCAR Reanalysis 1 MSLP (sens_ncep.py), LF re-tuned;
              ncep_lf40 with the headline LF 4.0 when the two differ
  shift_*     RCC interior boundaries displaced 1-2 deg E, W, N, S
  merge4      northern tier merged (4 zones)
  ncei9       nine NCEI climate regions

The labels of every variant come from sens_zones.py and sens_tight.py,
written under the same sensitivity folder; the headline catalogues are the
labels_*.nc files in the results folder.

Usage (Anaconda Prompt, from the codes folder):
  python sens_run_all.py --workers 2
  python sens_run_all.py --only fold        runs whose name contains "fold"
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results")
DATA = Path(r"C:\Users\patan\jc_data")
FOLDS = [("fold1", "1979-1987"), ("fold2", "1988-1996"),
         ("fold3", "1997-2005"), ("fold4", "2006-2014")]
ZONINGS = ["shift_E1", "shift_E2", "shift_W1", "shift_W2", "shift_N1",
           "shift_N2", "shift_S1", "shift_S2", "merge4", "ncei9"]


def targets(args):
    return [("precip", ["--precip", args.precip, "--var", "precip"]),
            ("wetday", ["--precip", args.precip, "--var", "precip",
                        "--transform", "wetday"]),
            ("tmax", ["--precip", args.tmax, "--var", "tmmx",
                      "--transform", "anomaly"]),
            ("tmin", ["--precip", args.tmin, "--var", "tmmn",
                      "--transform", "anomaly"])]


def jobs(sens, args):
    lab = sens / "labels"
    zm = sens / "zonemaps"
    head = ["--labels", args.headline_labels]
    rcc = ["--zone-map", str(zm / "rcc6.nc")]
    variants = [("head", head + rcc, True),
                ("agg10", head + ["--types", "10"] + rcc, False),
                ("tight", ["--labels", str(lab / "tight")] + rcc, False),
                ("tight_norm", ["--labels", str(lab / "tight_norm")] + rcc,
                 False)]
    variants += [(f, head + ["--test-years", y] + rcc, False)
                 for f, y in FOLDS]
    # reanalysis check (sens_ncep.py), run only when its catalogues exist
    variants += [(v, ["--labels", str(lab / v)] + rcc, False)
                 for v in ("ncep", "ncep_lf40")
                 if (lab / v / "labels_adapt_B.nc").exists()]
    variants += [(z, ["--labels", str(lab / z), "--zone-map",
                      str(zm / ("%s.nc" % z))], False) for z in ZONINGS]
    out = []
    for vname, vargs, lags in variants:
        for tname, targs in targets(args):
            name = "%s_%s" % (vname, tname)
            cmd = [sys.executable, str(HERE / "evaluate_jc_fast.py"),
                   "--results", str(sens / "runs"), "--codes",
                   args.codes, "--out-name", name] + targs + vargs
            if not lags:
                cmd.append("--no-lags")
            out.append((name, cmd))
    return out


def run(sens, name, cmd):
    if (sens / "runs" / name / "summary.txt").exists():
        return name, "skipped", 0.0
    t0 = time.time()
    with open(sens / "logs" / ("%s.log" % name), "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return name, "ok" if r.returncode == 0 else "FAILED", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", default=str(RESULTS / "sensitivity"),
                    help="sensitivity folder (labels, zonemaps, runs)")
    ap.add_argument("--headline-labels", default=str(RESULTS),
                    help="folder with the headline labels_*.nc")
    ap.add_argument("--codes", default=str(HERE))
    ap.add_argument("--precip", default=str(
        DATA / "gridmet_pr" / "precip_0p25_1979_2025.nc"))
    ap.add_argument("--tmax", default=str(
        DATA / "gridmet_t" / "tmmx_0p25_1979_2025.nc"))
    ap.add_argument("--tmin", default=str(
        DATA / "gridmet_t" / "tmmn_0p25_1979_2025.nc"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="run names containing this")
    args = ap.parse_args()
    sens = Path(args.sens)
    (sens / "logs").mkdir(exist_ok=True)
    todo = [j for j in jobs(sens, args) if args.only in j[0]]
    print("%d runs" % len(todo), flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for name, status, secs in ex.map(lambda j: run(sens, *j), todo):
            print("%-24s %-8s %5.1f min" % (name, status, secs / 60.0),
                  flush=True)


if __name__ == "__main__":
    main()
