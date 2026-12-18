"""The final settings of every arm scanned again, with every pixel kept, so that they can be scored with the organisers' rules (score.py).
The settings come from the saved results; nothing is chosen here.   python scan_again.py GROUP [GROUP ...] (needs the twin, resumable)
GROUP: fast (task 3 on samples 16-19 and 30-33: the fixed setting at 1 Hz, one fast fixed setting at 5 and 10 Hz, our search) | standard (default, fixed setting) | rivals (published method, our search) | task3 (the rate found, and 1 Hz with the fixed setting; 32 lines) | stiff (fixed, scaled rule 55 %)"""
import json, os, pathlib, sys
import numpy as np
from control import OUT, Probe, attractive
RAW = pathlib.Path(os.environ.get("AFM_TWIN_RAW") or OUT / "raw"); KEEP = ("A0", "ratio", "gain", "rate"); CH = ("Height", "Truth", "MaxForce", "MinForce", "NormMean", "Amplitude", "Phase")
FAST = dict(A0=.5, ratio=.65, gain=30.)      # task 3 without a search, chosen on samples 0 and 1
DEFAULT, FIXED = dict(A0=1., ratio=.8, gain=30., rate=1.), dict(A0=.25, ratio=.75, gain=30., rate=1.); STD = (*range(2, 12), *range(20, 26)); MORE = (12, 13, 14, 26, 27, 28)


def jobs(group):
    ev = lambda k, t: {q: json.load(open(OUT / f"eval_{k}.json"))[t][q] for q in KEEP}; has = lambda k, t: json.load(open(OUT / f"eval_{k}.json")).get(t)
    if group == "standard": return [("AC240", k, n, s, 10) for k in (8, 9, 10, 11, *MORE, *[k for k in STD if not 8 <= k <= 11]) for n, s in (("default", DEFAULT), ("fixed", FIXED))]
    if group == "fast": return [("AC240", k, n, s, 32) for k in (16, 17, 18, 19, 30, 31, 32, 33) for n, s in (("slow", FIXED), ("fast5", dict(FAST, rate=5.)), ("fast10", dict(FAST, rate=10.)), ("search3", None))]
    if group == "rivals": return [("AC240", k, t, ev(k, t), 10) for k in STD for t in ("published", "task1")]
    if group == "task3": return [("AC240", k, n, s, 32) for k in STD if has(k, "task3") for n, s in (("task3", ev(k, "task3")), ("slow", FIXED))]
    R = json.load(open(OUT / "new_probe.json")); return [(r["probe"], r["sample"], r["task"], {q: r[q] for q in KEEP}, 10) for r in R if r["probe"] != "AC240" and r["task"] in ("fixed", "scaled55")]


def main(groups):
    from bench import sample
    from new_probe import PROBES
    from twin import again, connect
    t = connect(); RAW.mkdir(parents=True, exist_ok=True)
    for g in groups:
        for probe, k, name, s, n in jobs(g):
            f = RAW / f"{probe}_{k}_{name}.npz"
            if f.exists(): continue
            def go():
                t.free(); t.reset_parameters(); p = Probe(t, params=dict(sample(k), **PROBES[probe]), budget=n + 5 + 250 * (s is None), blind=s is None); rows = []; now = s
                try:
                    if s is None: d = attractive(p); now = d and {q: d[q] for q in KEEP}
                    if now is None: return None, None
                    p.now.update(now)
                    for _ in range(n + 1): p.run.next(scan=p.scan()); rows.append(next(p.it))
                finally: p.close()
                return (p.full[-n:] if s is None else rows[1:]), now      # the first line after the change holds the transient
            rows, now = again(go, t)
            if rows is None: print(f.name, "no setting found", flush=True); continue
            np.savez_compressed(f, **{c: np.array([[list(r.data[c].values())[d] for d in (0, -1)] for r in rows], np.float32) for c in CH}, line=[r.line for r in rows], keys=list(rows[0].data["Height"]), settings=json.dumps(now, default=float)); print(f.name, flush=True)


if __name__ == "__main__": main(sys.argv[1:])
