"""python fair_gate.py [WORKERS] -> results/fair_gate.csv
Is the saving in frames ours, or would the kit's rule save as much with a forecast of its own? The kit's error bar falls as t/sqrt(n), so after
4 or 8 pairs it can be projected to 16 pairs; stop when the projection exceeds K x tolerance. Three numbers (confidence level, least contrast, K) are
chosen on the validation scenes, on a wider grid than in tune_baseline.py, then applied to the test scenes. Selection: at most 5 % wrong among the accepted,
then most accepted scenes, then fewest frames. This comparison was added after our own test result was known; our method was not changed."""
import csv, itertools, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import t
from scenes import scene_list, simulate
from trust import LOOKS, TOL, Geometry, analyse, decide
from holo_challenge.core import measurement, reconstruct

GEO = Geometry()
ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45)
VIS = (0.0, 0.04, 0.08, 0.12, 0.15, 0.18, 0.22, 0.26)
KS = (0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, np.inf)


def one(job):
    _, _, seed, c, v = job
    o, r, truth = simulate(seed, counts=c, visibility=v)
    k = [reconstruct(a, b) for a, b in zip(o, r)]
    Do, Dr = (np.array([GEO.spectrum(x) for x in s]) for s in (o, r))
    for n in LOOKS:
        q = analyse(Do[:n], Dr[:n], GEO); d, _ = decide(q, n)
        if d != "acquire_more": break
    tv = measurement(truth)
    return [measurement(x.phase) - tv for x in k], [x.visibility for x in k], (d == "accept", abs(q["value"] - tv), q["half"], n)


def gate(val, vis, alpha, least, K):
    """Vectorised over scenes. Returns accepted, error, half width, pairs."""
    N = len(val); acc, err, half, pairs = np.zeros(N, bool), np.zeros(N), np.zeros(N), np.zeros(N, int)
    live = np.ones(N, bool)
    for n in LOOKS:
        sd = val[:, :n].std(axis=1, ddof=1)
        h = t.ppf(1 - alpha / 6, n - 1) * sd / np.sqrt(n)
        last = t.ppf(1 - alpha / 6, LOOKS[-1] - 1) * sd / np.sqrt(LOOKS[-1])
        weak = np.median(vis[:, :n], axis=1) < least
        ok = ~weak & (h <= TOL)
        stop = live & (weak | ok | (last > K * TOL) | (n == LOOKS[-1]))
        acc[stop], err[stop], half[stop], pairs[stop] = ok[stop], np.abs(val[stop, :n].mean(axis=1)), h[stop], n
        live &= ~stop
    return acc, err, half, pairs


def score(a, e, h, n):
    return dict(accepted=a.mean(), wrong=(e[a] > TOL).mean(), bar_holds=(e[a] <= h[a]).mean(), frames=2 * n.mean(), mean_error=e[a].mean())


def data(split, pool):
    x = pool.map(one, scene_list(split, 100, 600), chunksize=8)
    return np.array([i[0] for i in x]), np.array([i[1] for i in x]), [np.array(c) for c in zip(*(i[2] for i in x))]


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        V, T = data("validation", p), data("test", p)
    rows = [dict(method="ours", split="validation", **score(*V[2])), dict(method="ours", split="test", **score(*T[2]))]
    grid = [((a, v, k), score(*gate(V[0], V[1], a, v, k))) for a, v, k in itertools.product(ALPHAS, VIS, KS)]
    good = [g for g in grid if g[1]["wrong"] <= 0.05]
    nof = [g for g in good if g[0][2] == np.inf]
    picks = {"kit as given": (0.05, 0.08, np.inf),
             "kit, tuned for most accepted": max(nof, key=lambda g: (g[1]["accepted"], -g[1]["frames"]))[0],
             "kit, tuned, with forecast, most accepted": max(good, key=lambda g: (g[1]["accepted"], -g[1]["frames"]))[0]}
    asis = score(*gate(V[0], V[1], 0.05, 0.08, np.inf))["accepted"]
    picks["kit, 95 % level kept, with forecast"] = min((g for g in good if g[0][0] == 0.05 and g[1]["accepted"] >= asis - 0.005), key=lambda g: g[1]["frames"])[0]
    for name, s in picks.items():
        for split, D in (("validation", V), ("test", T)):
            rows.append(dict(method=f"{name} (level {s[0]}, contrast {s[1]}, K {s[2]})", split=split, **score(*gate(D[0], D[1], *s))))
    with open("results/fair_gate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows([{k: (f"{v:.4g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])
    print(open("results/fair_gate.csv").read())
