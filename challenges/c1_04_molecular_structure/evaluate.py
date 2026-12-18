"""Score every simulated measurement against the 10 side-group candidates of its core.
Height series (6 images) next to the baseline that uses the closest image only.
The confidence scale is set on the calibration cores and tested on other cores."""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar

import library as L
import match

GROUPS = list(L.GROUPS)


def one(job):
    core, i = job[:2]
    d = np.load(f"sims/{job[2] if len(job) > 2 else 'meas'}_{core}.npz")
    c = np.load(f"sims/cand_{core}.npz")
    m, dz = d["meas"][i], d["dz"][i]
    series = [match.score(m, dz, c[g])[0] for g in GROUPS]
    single = [match.score(m[:1], dz[:1], c[g])[0] for g in GROUPS]
    return dict(core=core, truth=str(d["truth"][i]), series=series, single=single, info=str(d["info"][i]))


def nll(T, S, y):
    P = np.array([match.confidence(s, T) for s in S])
    return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))


def summary(rows, T):
    out = {}
    for key in ("series", "single"):
        S = np.array([r[key] for r in rows]); y = np.array([GROUPS.index(r["truth"]) for r in rows])
        P = np.array([match.confidence(s, T[key]) for s in S])
        top = P.argmax(1); conf = P.max(1); ok = top == y
        order = (-P).argsort(1)
        boot = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
        bins = [(float(lo), int(sel.sum()), float(conf[sel].mean()), float(ok[sel].mean()))
                for lo, hi in [(0, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)] for sel in [(conf >= lo) & (conf < hi)] if sel.sum()]
        out[key] = dict(n=len(y), top1=float(ok.mean()), top1_ci=[float(v) for v in np.percentile(ok[boot].mean(1), [2.5, 97.5])],
                        top2=float(np.mean([y[i] in order[i, :2] for i in range(len(y))])),
                        nll=float(nll(T[key], S, y)), mean_conf=float(conf.mean()),
                        ece=float(sum(n * abs(c - a) for _, n, c, a in bins) / len(y)), bins=bins,
                        confusion=np.array([[np.sum((y == a) & (top == b)) for b in range(len(GROUPS))] for a in range(len(GROUPS))]).tolist(),
                        per_core={c: float(ok[[r["core"] == c for r in rows]].mean()) for c in sorted({r["core"] for r in rows})},
                        score_true=[float(v) for v in S[np.arange(len(y)), y]])
    return out


if __name__ == "__main__":
    if "--score" in sys.argv:
        jobs = [(c, i) for c in list(L.CORES_CAL) + list(L.CORES_TEST) for i in range(len(GROUPS) * 2)]
        with Pool(4) as pool:
            rows = []
            for k, r in enumerate(pool.imap(one, jobs)):
                rows.append(r)
                if k % 20 == 0:
                    print(k, len(jobs), flush=True)
        json.dump(rows, open("scores_sim.json", "w"))
    if "--hard" in sys.argv:        # stress test: tip outside the calibrated range, confidence scale unchanged
        with Pool(4) as pool:
            rows = pool.map(one, [(c, i, "hard") for c in L.CORES_TEST for i in range(len(GROUPS))])
        json.dump(rows, open("scores_hard.json", "w"))
        T = json.load(open("results_sim.json"))["temperature"]
        res = summary(rows, T)
        json.dump(res, open("results_hard.json", "w"), indent=1)
        for key in ("series", "single"):
            r = res[key]
            print(f"hard tip {key:7s} n={r['n']} top1={r['top1']:.3f} CI{np.round(r['top1_ci'], 3)} top2={r['top2']:.3f} meanconf={r['mean_conf']:.3f} ece={r['ece']:.3f}")
        sys.exit()
    rows = json.load(open("scores_sim.json"))
    cal = [r for r in rows if r["core"] in L.CORES_CAL]
    test = [r for r in rows if r["core"] in L.CORES_TEST]
    T = {}
    for key in ("series", "single"):
        S = np.array([r[key] for r in cal]); y = np.array([GROUPS.index(r["truth"]) for r in cal])
        T[key] = float(minimize_scalar(nll, bounds=(1e-4, 1.0), args=(S, y), method="bounded").x)
    res = dict(groups=GROUPS, temperature=T, calibration=summary(cal, T), test=summary(test, T))
    json.dump(res, open("results_sim.json", "w"), indent=1)
    for part in ("calibration", "test"):
        for key in ("series", "single"):
            r = res[part][key]
            print(f"{part:12s} {key:7s} n={r['n']} top1={r['top1']:.3f} CI{np.round(r['top1_ci'], 3)} top2={r['top2']:.3f} "
                  f"nll={r['nll']:.3f} meanconf={r['mean_conf']:.3f} ece={r['ece']:.3f} T={T[key]:.4f}")
    print("test bins (conf from, n, mean conf, accuracy):", res["test"]["series"]["bins"])
    print("per core:", res["test"]["series"]["per_core"])
