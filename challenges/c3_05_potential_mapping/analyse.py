"""Tables from the benchmark. python analyse.py dev | test

Comparison between policies: for every surface the errors of the noise seeds are averaged, then the ratio to space filling is taken;
the table gives the geometric mean of the ratio over the surfaces with a 95 % bootstrap interval over SURFACES (4000 draws).
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np

from surfaces import HERE, ROOT
from benchmark_time import MULT

OUT = ROOT / "outputs/c3_05"
METRICS = ("total", "contrast_total", "apex", "bulk", "df")


def load(stage):
    rows = list(csv.DictReader(open(OUT / f"{stage}.csv")))
    for r in rows:
        for k, v in r.items():
            if k not in ("family", "config", "coverage_curve"):
                r[k] = float(v)
    return rows


def table(rows, metric, T, centers=None):
    """config -> array of the metric, one value per surface, in a fixed order of surfaces."""
    d = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if abs(r["T"] - T) < 1e-9 and (centers is None or r["centers"] == centers):
            d[r["config"]][(r["family"], r["surface"])].append(r[metric])
    return {c: np.array([np.mean(v[k]) for k in sorted(v)]) for c, v in d.items()}


def ratio(a, b, seed=0):
    q = np.log(a / b)
    boot = q[np.random.default_rng(seed).integers(0, len(q), (4000, len(q)))].mean(1)
    return np.exp(q.mean()), *np.exp(np.percentile(boot, [2.5, 97.5])), float(np.mean(q < 0))


def coverage(rows, configs, T, mult=None):
    """Mean share of grid points inside the 95 % interval after the width is multiplied by `mult`."""
    out = {}
    for c in ("total", "apex", "bulk", "df"):
        sel = [json.loads(r["coverage_curve"])[c] for r in rows if r["config"] in configs and abs(r["T"] - T) < 1e-9]
        curve = np.mean(sel, 0)
        m = 1. if mult is None else mult[c]
        worst = np.percentile([np.interp(m, MULT, s) for s in sel], 10)
        out[c] = (float(np.interp(m, MULT, curve)), float(worst), curve)
    return out


def dev():
    rows = load("dev")
    for T in (8.2, 16.5):
        print(f"\nDEVELOPMENT, T = {T} s: geometric mean of the error over {len(table(rows, 'df', T, 9)['spacefill'])} surfaces")
        for c in (6, 9, 12):
            t = {m: table(rows, m, T, c) for m in METRICS}
            for q in t["df"]:
                print(f"  {c:2d} {q:26s}", "  ".join(f"{m} {np.exp(np.log(t[m][q]).mean()):7.2f}" for m in METRICS))


def test():
    rows = load("test")
    for fam in (None, "exp", "morse"):
        sub = [r for r in rows if fam in (None, r["family"])]
        for T in (8.2, 16.5):
            names = table(sub, "df", T)
            print(f"\nTEST {fam or 'all'}, T = {T} s, {len(names['spacefill'])} surfaces x 2 noise seeds; ratio to spacefill [95 %] (share of surfaces better)")
            for q in names:
                base = "spacefill +xy" if q.endswith("+xy") else "spacefill"
                line = f"  {q:20s} n={table(sub, 'targets', T)[q].mean():4.0f} "
                for m in METRICS:
                    t = table(sub, m, T)
                    g, lo, hi, share = ratio(t[q], t[base])
                    line += f"| {m} {np.exp(np.log(t[q]).mean()):6.2f}: {g:.2f} [{lo:.2f}, {hi:.2f}] {share:.0%} "
                print(line)
    s = json.loads((HERE / "settings.json").read_text())
    print("\nCoverage of the 95 % intervals on test surfaces: as given -> with the widths fixed on development surfaces (10th percentile of runs)")
    for fam in (None, "exp", "morse"):
        sub = [r for r in rows if fam in (None, r["family"])]
        for T in (8.2, 16.5):
            for q in ("spacefill", "adaptive", "ordered", "focused chosen"):
                a, b = coverage(sub, (q,), T), coverage(sub, (q,), T, s["width"][q][str(T)])
                print(f"  {fam or 'all':5s} {T:4} {q:16s}", "  ".join(f"{c} {a[c][0]:.3f} -> {b[c][0]:.3f} ({b[c][1]:.2f})" for c in a))
    print("invalid targets:", sum(r["invalid"] for r in rows))


def copc():
    rows = list(csv.DictReader(open(OUT / "copc.csv")))
    print("\nCoPc, frequency error in Hz: mean over 8 orientations (min-max); closest plane; coverage of the 95 % interval")
    for T in ("8.2", "16.5"):
        for c in sorted({r["centers"] for r in rows}):
            base = None
            for q in ("random", "spacefill", "adaptive", "ordered", "planned", "focused chosen", "focused first_version"):
                s = [r for r in rows if r["T"] == T and r["centers"] == c and r["config"] == q]
                g = lambda k: np.array([float(r[k]) for r in s])
                if q == "spacefill":
                    base = g("df")
                wins = "" if base is None else f" better than spacefill in {np.sum(g('df') < base)}/8"
                print(f"  T {T:5s} centres {c:2s} {q:15s} n={g('targets').mean():4.0f}  all {g('df').mean():.3f} ({g('df').min():.3f}-{g('df').max():.3f})"
                      f"  z0.15 {g('z0.15').mean():.3f}  z0.45 {g('z0.45').mean():.3f}  z1.4 {g('z1.4').mean():.3f}  z3.8 {g('z3.8').mean():.3f}"
                      f"  cover {g('cover_df').mean():.3f}{wins}")
    print("  flat map at every height:", rows[0]["constant"], "Hz; invalid targets", sum(int(r["invalid"]) for r in rows))


if __name__ == "__main__":
    {"dev": dev, "test": test, "copc": copc}[sys.argv[1]]()
