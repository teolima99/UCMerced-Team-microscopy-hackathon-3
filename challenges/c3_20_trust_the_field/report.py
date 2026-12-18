"""python report.py TEST.csv STRESS.csv -> results/test_summary.csv, results/stress_summary.csv, results/official_six.csv"""
import json, sys
import pandas as pd
from table import TOL, pairs_needed, summary

pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 4)
tuned = json.load(open("results/tuned_gate.json"))["method"]
keep = ["fixed 4 pairs", "fixed 16 pairs", "kit gate", tuned, "ours", "ours, no early stop", "ours, Poisson noise assumed"]
d = pd.read_csv(sys.argv[1], low_memory=False)
parts = [("kit's six conditions", d[d.group == "kit"]), ("random dose and contrast", d[d.group == "random"]), ("all", d)]
out = []
for name, e in parts:
    s = summary(e, keep); s.insert(0, "scenes_from", name)
    q = e[e.method == "ours"]; s["reachable"] = (pairs_needed(q.counts.values, q.visibility.values) <= 16).mean()
    out.append(s)
s = pd.concat(out); s.to_csv("results/test_summary.csv", index=False, float_format="%.5g"); print(s.to_string(index=False))
six = d[(d.seed < d.seed.min() + 6) & d.method.isin(keep)]
six = six[["condition", "counts", "visibility", "method", "pairs", "decision", "reason", "error", "half", "phase_rmse", "grad_rmse", "need"]]
six.to_csv("results/official_six.csv", index=False, float_format="%.5g"); print(six.to_string(index=False))
r = d[pairs_needed(d.counts.values, d.visibility.values) < 40]
for n in (4, 8, 16):
    for a in ("ours", "kit"):
        q = r[r.method == f"{a} at {n}"]; print(f"{a} at {n} pairs, usable fringes ({len(q)} scenes): 95 % bar holds in {q.covers.mean():.3f}, half width {q.half.median():.4f}, map rmse {q.phase_rmse.mean():.4f}, gradient rmse {q.grad_rmse.mean():.5f}")
t = pd.read_csv(sys.argv[2], low_memory=False)
t["accepted"], t["wrongly_accepted"] = t.decision == "accept", (t.decision == "accept") & (t.error > TOL)
t = t[t.method.isin(["fixed 16 pairs", "kit gate", tuned, "ours", "ours, Poisson noise assumed"])].groupby(["group", "method"], sort=False).agg(
    scenes=("pairs", "size"), accepted=("accepted", "mean"), wrongly_accepted=("wrongly_accepted", "mean"), pairs=("pairs", "mean"), mean_error=("error", "mean"))
t.to_csv("results/stress_summary.csv", float_format="%.4g"); print(t.to_string())
