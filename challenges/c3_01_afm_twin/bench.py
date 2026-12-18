"""Random samples, as in the challenge's test (step height, moduli, pitch, roughness): each controller against its baseline, confirmed on 10 fresh lines.
Samples 0-1 were used to develop the controllers, 2 and later were not.   python bench.py TASK FIRST LAST     (resumable: a finished task of a sample is not run again)
TASK: default | fixed (no search: one setting for every sample, chosen on development samples 0 and 1: see figure.py) | task1 | published | published_1v (free amplitude searched up to 1 V and not 2 V) | published_1v_s1, _s2, ... (the same with another random start) | task2 | task2_plain | task3 | task4 | tradeoff | all | core (all without task2_plain and task4)
Samples 0-19: stiff lines on soft grooves. 20 and later: the other surfaces of the twin."""
import json, sys
import numpy as np
from twin import again, connect
from control import LOW, OUT, Probe, attractive, gentle, gentle_up, scaled, repulsive, repulsive_plain, tune_gain, zero
from baseline import published

LIMIT = 5.                                        # nN, task 1
KEEP = ("A0", "ratio", "gain", "rate", "detune")


def sample(k):
    r = np.random.default_rng(100 + k); log = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); soft = log(1e8, 1e9)
    if k >= 20:                                   # the twin's other surfaces, one modulus: 20 lamellar, 21 sinusoidal, 22 blazed, 23 flat, 24 lamellar, 25 sinusoidal, ...
        return dict(profile=("lamellar", "sinusoidal", "blazed", "flat")[(k - 20) % 4], depth=float(r.uniform(4e-9, 25e-9)), pitch=float(r.uniform(150e-9, 400e-9)), E_sample=log(1e8, 3e10), roughness_rms=float(r.uniform(.2e-9, 1e-9)))
    return dict(profile="stiff/soft", depth=float(r.uniform(4e-9, 25e-9)), pitch=float(r.uniform(150e-9, 400e-9)), E_low=soft, E_high=soft * log(3, 30), roughness_rms=float(r.uniform(.2e-9, 1e-9)))


def confirm(p, r, used, **more): more["search_force"] = max(q["force"] for q in p.rows); return r and dict(p(10, **{q: r[q] for q in KEEP}), lines_used=used, seconds_used=more.pop("seconds", None), **more)


def run(task, t, s, done):
    """One task on one sample, on a fresh image."""
    t.reset_parameters(); z = zero(t, s, **dict(task2=dict(amps=(1., 1.25, 1.5, 2.), trig=.3), task3=dict(amps=(.35,), places=(0.,))).get(task, {})) if task in ("task1", "task2", "task3") else None; p = Probe(t, params=s, budget=500, log=sys.stdout, free=z["free_phase"] if z else 90., **(dict(start=LOW) if task in ("task1_up", "scaled", "scaled55") else {}))
    try:
        if task == "default": return p(10, A0=1., ratio=.8, gain=30., rate=1.)
        if task == "fixed": return p(10, A0=.25, ratio=.75, gain=30., rate=1.)
        if task.startswith("scaled"): return dict(scaled(p, t.settings()["params"]["k"], float(task[6:] or 75) / 100), nm_per_volt=p.nm_per_volt)
        if task == "task1_up": r = gentle_up(p, LIMIT); return confirm(p, r, p.n, curves=0, first_force=p.first_force, nm_per_volt=p.nm_per_volt)
        if task == "task1": r = gentle(p, LIMIT, z); return confirm(p, r, p.n, curves=z["curves"])
        if task == "published": b = done.get("task1", {}).get("lines_used", 40) + done.get("task1", {}).get("curves", 0); r, rows = published(p, b); return confirm(p, r, p.n, trials=len(rows), reward=r["reward"])
        if task.startswith("published_1v"): b = done.get("task1", {}).get("lines_used", 40) + done.get("task1", {}).get("curves", 0); r, rows = published(p, b, amax=1., rng=int(task.partition("_s")[2] or 0)); return confirm(p, r, p.n, trials=len(rows), reward=r["reward"])
        if task == "task2": r = repulsive(p, z); return confirm(p, r, p.n, curves=z["curves"])
        if task == "task2_plain": r = repulsive_plain(p); return confirm(p, r, p.n)
        if task == "task3": r = attractive(p, z); return confirm(p, r, p.n, curves=z["curves"])
        if task == "task4":
            out = []
            for A0, ratio, rate in ((.3, .7, 1.), (.3, .7, 4.)):
                row = dict(A0=A0, ratio=ratio, rate=rate, fixed={}); out.append(row)
                for g in (2., 90., 30., 8., 16., 50.): row["fixed"][g] = p(2, A0=A0, ratio=ratio, rate=rate, gain=g)       # 2 and 90: bad starts; 30: default; all: the reference sweep
                n = p.n; g = tune_gain(p, A0=A0, ratio=ratio, rate=rate); row["tuned"] = dict(p(2, gain=g), lines_used=p.n - n)
            return out
        if task == "tradeoff": return [p(2, A0=A0, ratio=ratio, gain=min(40., 9. / A0), rate=1.) for A0 in (.15, .25, .4, .6, .8, 1., 1.5, 2.) for ratio in (.9, .75, .55)]
    finally: p.close()


if __name__ == "__main__":
    t = connect(); tasks = dict(all=("default", "task1", "published", "task2", "task2_plain", "task3", "task4"), core=("default", "task1", "published", "task2", "task3")).get(sys.argv[1], (sys.argv[1],))
    for k in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
        f = OUT / f"eval_{k}.json"; done = json.load(open(f)) if f.exists() else {}; s = sample(k); done["sample"] = s
        for task in tasks:
            if task in done: continue
            print(f"== sample {k} ({s['profile']}, depth {s['depth'] * 1e9:.0f} nm, pitch {s['pitch'] * 1e9:.0f} nm, moduli {' and '.join(f'{s[q] / 1e9:.2f}' for q in ('E_low', 'E_high', 'E_sample') if q in s)} GPa, roughness {s['roughness_rms'] * 1e9:.1f} nm) {task}", flush=True)
            t.free(); done[task] = again(lambda: run(task, t, s, done), t); json.dump(done, open(f, "w"), default=float); q = done[task]
            if isinstance(q, dict): print(">>", k, task, " ".join(f"{a} {q[a]:.3g}" for a in ("A0", "ratio", "gain", "rate", "force", "f99", "attractive", "trace_retrace", "true_err", "lines_used") if q.get(a) is not None), flush=True)
            else: print(">>", k, task, "no setting found" if q is None else "done", flush=True)
