"""Fixes every setting on the development surfaces and writes settings.json. The test surfaces and the CoPc map are not read.

Score of a configuration: mean logarithm of four errors (total energy, its lateral contrast, apex energy, frequency shift) over both
times and all surfaces. Lateral functions: best average score of space filling and adaptive. Focused policy: best score among 12.
Widths of the intervals: smallest factor that gives 95 % mean coverage, for every policy, time and energy component.
"""
import json

import numpy as np

from surfaces import HERE
from analyse import coverage, load, table
from benchmark_time import MULT

METRICS, T = ("total", "contrast_total", "apex", "df"), (8.2, 16.5)
rows = load("dev")


def score(config, centers):
    return float(np.mean([np.log(table(rows, m, t, centers)[config]).mean() for m in METRICS for t in T]))


centers = min((6, 9), key=lambda c: score("spacefill", c) + score("adaptive", c))
focused = {q: score(q, centers) for q in {r["config"] for r in rows} if q.startswith("focused")}
best = min(focused, key=focused.get)
for q in sorted(focused, key=focused.get):
    print(f"{q:28s} {focused[q]:.4f}")
for q in ("spacefill", "ordered", "adaptive", "planned"):
    if q in table(rows, "df", 8.2, centers):
        print(f"{q:28s} {score(q, centers):.4f}")
print("lateral functions per axis:", centers, " focused:", best)

sel = [r for r in rows if r["centers"] == centers]
width = {}
for q in ("spacefill", "adaptive", "ordered", "planned", best):
    if any(r["config"] == q for r in sel):
        width["focused chosen" if q == best else q] = {
            str(t): {c: float(np.interp(.95, v[2], MULT)) for c, v in coverage(sel, (q,), t).items()} for t in T}
_, sch, f, w = best.split()
(HERE / "settings.json").write_text(json.dumps(dict(centers=centers, focused=dict(schedule=sch, focus=float(f), near_weight=float(w)),
                                                    width=width), indent=1))
