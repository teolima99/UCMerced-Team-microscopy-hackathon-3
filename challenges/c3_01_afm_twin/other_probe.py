"""Does the fixed setting of task 1, or the search, still work with a probe that was never used to develop them? Controllers unchanged; samples 2, 8 and 24 of bench.py.
python other_probe.py run (needs the twin, resumable) | python other_probe.py (table from results/other_probe.json)"""
import json, sys
from bench import run, sample
from control import OUT
F = OUT / "other_probe.json"

if sys.argv[1:] == ["run"]:
    from twin import again, connect
    t = connect(); R = json.load(open(F)) if F.exists() else []
    for probe in ("AC160", "AC55"):
        for k in (2, 8, 24):
            for task in ("default", "fixed", "task1"):
                if any((r["probe"], r["sample"], r["task"]) == (probe, k, task) for r in R): continue
                print(f"== {probe} sample {k} {task}", flush=True); t.free(); s = dict(probe=probe, **sample(k)); r = again(lambda: run(task, t, s, {}), t); p = t.settings()["params"]
                R.append(dict(r or {}, probe=probe, sample=k, task=task, k=p["k"], f0=p["f0"], Q=p["Q"], found=r is not None)); json.dump(R, open(F, "w"), default=float)
                print(">>", probe, k, task, {q: round(float(R[-1][q]), 3) for q in ("k", "f0", "Q", "A0", "ratio", "gain", "force", "true_err", "trace_retrace", "attractive", "search_force") if q in R[-1]}, flush=True)
else:
    for r in json.load(open(F)): print(f"{r['probe']} ({r['k']:.1f} N/m) sample {r['sample']:2d} {r['task']:8s} setting {r['A0']:.2f} V, {100 * r['ratio']:.0f} %, gain {r['gain']:.0f}: force {max(r['force'], 0):6.2f} nN, image error {r['true_err']:.2f} nm, trace-retrace {r['trace_retrace']:.2f} nm, attractive {r['attractive']:.2f}")
    print("\nsettings tried during the search, 2 lines each (results/other_probe_search.json): force (nN) / image error (nm)")
    for q in json.load(open(OUT / "other_probe_search.json")):
        g = {(r["A0"], r["ratio"]): r for r in q["tried"]}; a, b = g[.15, .55], g[.25, .75]      # the second is the fixed setting, measured in the same run
        print(f"  {q['probe']} sample {q['sample']:2d}: lowest force of {len(g)} settings {min(r['force'] for r in g.values()):.1f} | 0.15 V, 55 %: {a['force']:.1f} / {a['true_err']:.2f}, attractive {a['attractive']:.2f} | 0.25 V, 75 %: {b['force']:.1f} / {b['true_err']:.2f} | error {100 * (a['true_err'] / b['true_err'] - 1):+.0f} %")
