#!/usr/bin/env python3
r"""Collect the sensitivity runs (sens_run_all.py) into one robustness table
and figure (section 2.7).

For every target, check and season it reports the area-weighted CONUS mean
dSS (points) with its 95% year-block bootstrap interval for A - Baseline,
B - Baseline and A - B, the ranking implied by the three differences, and
the domain-mean SS and omega^2 of each configuration.

Verdict per target, season and comparison, over all checks:
  robust      significant in the headline and in every run, always with the
              headline sign
  weakened    never significantly reversed, but not significant (or reversed
              within its interval) in at least one run
  contingent  significantly reversed in at least one run
  n.s.        not significant in the headline itself
"Significant" means the 95% interval excludes zero; the runs behind every
verdict other than robust are listed.

Outputs (under --out):
  sensitivity_domain.csv     one row per run, season, subset and comparison
  sensitivity_skill.csv      domain-mean SS and omega^2 per configuration
  sensitivity_summary.txt    tables and verdicts
  fig_sensitivity_dSS.png/.pdf

Usage (Anaconda Prompt, from the codes folder):
  python sens_summarize.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np

SENS = Path(r"C:\Users\patan\OneDrive\Desktop\JC_scheme_CONUS\results"
            r"\sensitivity")

TARGETS = [("precip", "Precipitation"), ("wetday", "Wet-day occurrence"),
           ("tmax", "Tmax anomaly"), ("tmin", "Tmin anomaly")]
CHECKS = [
    ("Headline", [("head", "Headline (RCC, test 2015-2025)")]),
    ("Type aggregation", [("agg10", "10-type scheme")]),
    ("Cross geometry", [("tight", "5x2.5 deg cross"),
                        ("tight_norm", "5x2.5 deg cross, rescaled")]),
    ("Zonation (B)", [("shift_E1", "Boundaries 1 deg E"),
                      ("shift_E2", "Boundaries 2 deg E"),
                      ("shift_W1", "Boundaries 1 deg W"),
                      ("shift_W2", "Boundaries 2 deg W"),
                      ("shift_N1", "Boundaries 1 deg N"),
                      ("shift_N2", "Boundaries 2 deg N"),
                      ("shift_S1", "Boundaries 1 deg S"),
                      ("shift_S2", "Boundaries 2 deg S"),
                      ("merge4", "4 zones (northern tier merged)"),
                      ("ncei9", "9 NCEI climate regions")]),
    ("Reanalysis", [("ncep", "NCEP/NCAR R1 MSLP"),
                    ("ncep_lf40", "NCEP/NCAR R1 MSLP, LF 4.0")]),
    ("Train-test split", [("fold1", "Test 1979-1987"),
                          ("fold2", "Test 1988-1996"),
                          ("fold3", "Test 1997-2005"),
                          ("fold4", "Test 2006-2014")]),
]
# runs that exist only under some conditions; dropped silently when absent
OPTIONAL = {"ncep", "ncep_lf40"}
COMPS = [("adapt_A_minus_baseline", "A - Baseline"),
         ("adapt_B_minus_baseline", "B - Baseline"),
         ("adapt_A_minus_adapt_B", "A - B")]
SEASONS = ["ANN", "DJF", "MAM", "JJA", "SON"]
SUBSETS = ["all", "applicable", "midlatitude"]
CONFIGS = [("baseline", "Base"), ("adapt_A", "A"), ("adapt_B", "B")]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def variants():
    for check, vs in CHECKS:
        for key, label in vs:
            yield check, key, label


def collect(runs):
    dom, skill, missing = [], [], []
    for check, key, label in variants():
        for t, _ in TARGETS:
            d = runs / ("%s_%s" % (key, t))
            if not (d / "domain_tests.csv").exists():
                missing.append(d.name)
                continue
            for r in read_csv(d / "domain_tests.csv"):
                if r["region"] != "CONUS" or r["subset"] not in SUBSETS:
                    continue
                dom.append({"check": check, "variant": key, "label": label,
                            "target": t, "season": r["season"],
                            "subset": r["subset"],
                            "comparison": r["comparison"],
                            "mean_dSS_pts": float(r["mean_dSS_pts"]),
                            "ci_low_pts": float(r["ci_low_pts"]),
                            "ci_high_pts": float(r["ci_high_pts"]),
                            "p_value": float(r["p_value"])})
            for r in read_csv(d / "summary_by_region_season.csv"):
                if r["region"] != "CONUS" or r["subset"] not in SUBSETS:
                    continue
                row = {"check": check, "variant": key, "label": label,
                       "target": t, "season": r["season"],
                       "subset": r["subset"]}
                for c, _ in CONFIGS:
                    row["%s_SS_mean_pts" % c] = 100 * float(r["%s_SS_mean" % c])
                    row["%s_omega2_mean_pts" % c] = \
                        100 * float(r["%s_omega2_mean" % c])
                skill.append(row)
    return dom, skill, missing


def lookup(dom):
    return dict(((r["variant"], r["target"], r["season"], r["subset"],
                  r["comparison"]), r) for r in dom)


def significant(r):
    return not (r["ci_low_pts"] <= 0 <= r["ci_high_pts"])


def verdicts(L, subset="all"):
    out = {}
    for t, _ in TARGETS:
        for s in SEASONS:
            for comp, _ in COMPS:
                head = L.get(("head", t, s, subset, comp))
                if head is None:
                    continue
                sign = np.sign(head["mean_dSS_pts"])
                flips, weak, n = [], [], 0
                for check, key, label in variants():
                    r = L.get((key, t, s, subset, comp))
                    if r is None:
                        continue
                    n += 1
                    if significant(r) and np.sign(r["mean_dSS_pts"]) != sign:
                        flips.append(key)
                    elif (not significant(r) or
                          np.sign(r["mean_dSS_pts"]) != sign):
                        weak.append(key)
                if not significant(head):
                    v = "n.s."
                elif flips:
                    v = "contingent"
                elif weak:
                    v = "weakened"
                else:
                    v = "robust"
                out[(t, s, comp)] = (v, flips, weak, n, sign)
    return out


def sig_runs(L, t, s, comp, sign, same):
    out = []
    for check, key, label in variants():
        r = L.get((key, t, s, "all", comp))
        if r is not None and significant(r) and \
                (np.sign(r["mean_dSS_pts"]) == sign) == same:
            out.append(key)
    return out


def fmt(r):
    return "%+5.1f [%+5.1f,%+5.1f]" % (r["mean_dSS_pts"], r["ci_low_pts"],
                                       r["ci_high_pts"])


def text_report(L, V, missing):
    out = ["SENSITIVITY OF THE CONFIGURATION COMPARISON (section 2.7)",
           "Area-weighted CONUS mean dSS, percentage points [95% year-block "
           "bootstrap interval], all land cells",
           "Headline = RCC zones mapped cell by cell, standard cross, 27 types,"
           " test 2015-2025 (= fold 5)", "=" * 78]
    if missing:
        out.append("MISSING RUNS: " + ", ".join(missing))
    for t, tname in TARGETS:
        out += ["", "%s, annual (ANN)" % tname, "-" * 78,
                "%-34s %-21s %-21s %-21s %s" % ("run", "A - Baseline",
                                                "B - Baseline", "A - B",
                                                "ranking")]
        for check, key, label in variants():
            rr = [L.get((key, t, "ANN", "all", c)) for c, _ in COMPS]
            if any(r is None for r in rr):
                continue
            rank = " > ".join(sorted(
                ["A", "B", "Base"],
                key=lambda k: -{"A": rr[0]["mean_dSS_pts"],
                                "B": rr[1]["mean_dSS_pts"],
                                "Base": 0.0}[k]))
            out.append("%-34s %-21s %-21s %-21s %s"
                       % (label[:34], fmt(rr[0]), fmt(rr[1]), fmt(rr[2]),
                          rank))
        out += ["", "  A - B by season (all checks): mean dSS, and sign "
                "count across runs"]
        for s in SEASONS:
            vals = [L[(key, t, s, "all", COMPS[2][0])]["mean_dSS_pts"]
                    for _, key, _ in variants()
                    if (key, t, s, "all", COMPS[2][0]) in L]
            if not vals:
                continue
            vals = np.array(vals)
            out.append("  %-4s headline %+5.1f   range %+5.1f to %+5.1f   "
                       "A ahead in %d of %d runs"
                       % (s, L[("head", t, s, "all", COMPS[2][0])]
                          ["mean_dSS_pts"], vals.min(), vals.max(),
                          int((vals > 0).sum()), vals.size))
    out += ["", "VERDICTS (all cells). robust = significant with the "
            "headline sign in every run;", "weakened = not significant in "
            "some run; contingent = significantly reversed in some run;",
            "n.s. = not significant in the headline", "-" * 78]
    for t, tname in TARGETS:
        for comp, cname in COMPS:
            row = []
            for s in SEASONS:
                v = V.get((t, s, comp))
                if v is None:
                    continue
                tag = {"robust": "robust", "weakened": "weakened",
                       "contingent": "CONTINGENT", "n.s.": "n.s."}[v[0]]
                row.append("%s %s%s" % (s, "+" if v[4] > 0 else "-", tag))
            out.append("%-20s %-13s %s" % (tname, cname, "; ".join(row)))
    out += ["", "Runs behind each verdict other than robust:"]
    for (t, s, comp), v in sorted(V.items()):
        if v[0] != "robust":
            cname = dict(COMPS)[comp]
            if v[0] == "n.s.":
                out.append("  %-6s %-4s %-13s %-10s significant with the "
                           "headline sign: %s; significantly reversed: %s"
                           % (t, s, cname, v[0],
                              ", ".join(sig_runs(L, t, s, comp, v[4], True))
                              or "none",
                              ", ".join(v[1]) or "none"))
                continue
            out.append("  %-6s %-4s %-13s %-10s significantly reversed: %s; "
                       "not significant: %s"
                       % (t, s, cname, v[0], ", ".join(v[1]) or "none",
                          ", ".join(v[2]) or "none"))
    return "\n".join(out)


def figure(L, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # categorical slots 1-3 of the reference palette (all-pairs validated)
    series = [(COMPS[0][0], "A - Baseline", "#2a78d6", "o"),
              (COMPS[1][0], "B - Baseline", "#eb6834", "s"),
              (COMPS[2][0], "A - B", "#1baf7a", "D")]
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    rows = []
    y = 0.0
    seps = []
    for check, vs in CHECKS:
        seps.append((y, check))
        for key, label in vs:
            rows.append((y, key, label))
            y += 1.0
        y += 0.6
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 0.30 * y + 1.6),
                             sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (t, tname) in zip(axes, TARGETS):
        ax.set_facecolor("white")
        for yy, key, label in rows:
            for k, (comp, _, col, mk) in enumerate(series):
                r = L.get((key, t, "ANN", "all", comp))
                if r is None:
                    continue
                yo = yy + (k - 1) * 0.24
                ax.plot([r["ci_low_pts"], r["ci_high_pts"]], [yo, yo],
                        color=col, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot(r["mean_dSS_pts"], yo, marker=mk, ms=5.2,
                        color=col, mec="white", mew=0.8, zorder=3,
                        lw=0)
        head = [L.get(("head", t, "ANN", "all", c)) for c, _ in COMPS]
        ax.axvline(0, color=ink2, lw=0.9, zorder=1)
        ax.axhspan(-0.5, 0.5, color="#f1f0ec", zorder=0)
        ax.set_title(tname, fontsize=10.5, color=ink, loc="left")
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.tick_params(axis="x", labelsize=8.5, colors=ink2)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(ink2)
        ax.set_xlabel("dSS (percentage points)", fontsize=9, color=ink2)
        if all(h is not None for h in head):
            lo = min(min(L[(k, t, "ANN", "all", c)]["ci_low_pts"]
                         for _, k, _ in rows if (k, t, "ANN", "all", c) in L)
                     for c, _ in COMPS)
            hi = max(max(L[(k, t, "ANN", "all", c)]["ci_high_pts"]
                         for _, k, _ in rows if (k, t, "ANN", "all", c) in L)
                     for c, _ in COMPS)
            pad = 0.06 * (hi - lo)
            ax.set_xlim(min(lo, 0) - pad, hi + pad)
    ax0 = axes[0]
    ax0.set_yticks([r[0] for r in rows])
    ax0.set_yticklabels([r[2] for r in rows], fontsize=8.5, color=ink)
    for y0, check in seps:
        ax0.annotate(check, xy=(0.01, y0 - 0.5),
                     xycoords=("figure fraction", "data"),
                     fontsize=8.5, fontweight="bold", color=ink2,
                     ha="left", va="center", annotation_clip=False)
    ax0.set_ylim(y - 0.4, -1.0)
    handles = [Line2D([0], [0], color=c, marker=m, lw=1.6, ms=5.5,
                      mec="white", label=lab) for _, lab, c, m in series]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.6, 1.0))
    fig.text(0.6, 0.005, "Annual, all land cells: area-weighted CONUS mean "
             "dSS with 95% year-block bootstrap interval. Shaded row: "
             "headline (fold 5).", ha="center", fontsize=8.5, color=ink2)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.93, bottom=0.09,
                        wspace=0.12)
    fig.savefig(str(path) + ".png", dpi=200)
    fig.savefig(str(path) + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(SENS / "runs"))
    ap.add_argument("--out", default=str(SENS))
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    for i, (check, vs) in enumerate(CHECKS):
        CHECKS[i] = (check, [(k, lab) for k, lab in vs if k not in OPTIONAL
                             or (runs / ("%s_precip" % k)).exists()])
    CHECKS[:] = [c for c in CHECKS if c[1]]
    out.mkdir(parents=True, exist_ok=True)
    dom, skill, missing = collect(runs)
    for rows, name in ((dom, "sensitivity_domain.csv"),
                       (skill, "sensitivity_skill.csv")):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    L = lookup(dom)
    V = verdicts(L)
    txt = text_report(L, V, missing)
    (out / "sensitivity_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    figure(L, out / "fig_sensitivity_dSS")


if __name__ == "__main__":
    main()
