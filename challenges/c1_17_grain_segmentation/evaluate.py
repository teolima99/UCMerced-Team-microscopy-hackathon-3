"""Simulated images with known boundaries: tune the one free number of each method on the development set, then test.
python evaluate.py OUT_FOLDER"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from channels import height_watershed
from metrics import boundary_f1, grain_f1, mean_diameter
from net import SEEDS, SUBSETS, load, predict, to_grains
from simulate import make


def score(a):
    true, pred = a
    return grain_f1(true, pred), boundary_f1(true, pred), mean_diameter(pred), mean_diameter(true)


def seg_net(a):
    return to_grains(*a)


def seg_base(a):
    return height_watershed(*a)


def summary(r):
    r = np.array(r)
    q = np.log(r[:, 2] / r[:, 3])
    se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    return dict(grain_f1=float(r[:, 0].mean()), se=se(r[:, 0]), boundary_f1=float(r[:, 1].mean()), size_bias=float(np.exp(q.mean()) - 1),
                size_spread=float(q.std()), per_image=r[:, 0].round(4).tolist(), size=r[:, 2].round(2).tolist(), true_size=r[:, 3].round(2).tolist())


if __name__ == "__main__":
    out = sys.argv[1]
    nets = load([f"{out}/net{s}.pt" for s in SEEDS])
    sets = {k: np.load(f"{out}/{k}.npz") for k in ("dev", "testA", "testB")}
    sets = {k: (v["im"].astype(np.float32), v["lab"]) for k, v in sets.items()}
    with Pool(4) as pool:
        im, lab = sets["dev"]
        keep = np.array([mean_diameter(l) >= 12 for l in lab])   # nm: below this the real scans carry little repeatable signal (resolution.py)
        im, lab = im[keep], lab[keep]
        best = max((np.mean([s[0] for s in pool.map(score, list(zip(lab, pool.map(seg_base, [(x[0], sg, dp, wd) for x in im], 8))), 8)]), sg, dp, wd)
                   for sg in (0.7, 1.0, 1.5) for dp in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6) for wd in (3, 4, 6, 9, 14))
        par = {"baseline": best[1:]}
        print("baseline, dev", best, flush=True)
        for n, sub in SUBSETS.items():
            p = predict(nets, im, sub)
            best = max((np.mean([s[0] for s in pool.map(score, list(zip(lab, pool.map(seg_net, [(q, dp) for q in p], 8))), 8)]), dp)
                       for dp in (0.005, 0.01, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25))
            par[n] = best[1]
            print(n, "dev", best, flush=True)
        json.dump(par, open(f"{out}/params.json", "w"))
        res = {}
        extra = {f"line{s}": make(100, "A", 800000 + int(1000 * s), sdm_line=s) for s in (0.0, 0.5, 1.0)}
        for k, (im, lab) in {"testA": sets["testA"], "testB": sets["testB"], **extra}.items():
            r = {"baseline": pool.map(seg_base, [(x[0].astype(np.float32), *par["baseline"]) for x in im], 8)}
            for n, sub in SUBSETS.items():
                r[n] = pool.map(seg_net, [(q, par[n]) for q in predict(nets, im, sub)], 8)
            res[k] = {n: summary(pool.map(score, list(zip(lab, v)), 8)) for n, v in r.items()}
            for n, v in res[k].items():
                print(f"{k:6s} {n:24s} grain F1 {v['grain_f1']:.3f} +- {v['se']:.3f}  boundary F1 {v['boundary_f1']:.3f}  mean size {100 * v['size_bias']:+.0f} % (spread {100 * v['size_spread']:.0f} %)", flush=True)
    bins = (0, 12, 18, 25, 33, 60)
    for k in ("testA", "testB"):
        for n in ("baseline", "height", "height+amplitude+phase"):
            v = res[k][n]
            t, e, g = np.array(v["true_size"]), np.array(v["size"]), np.array(v["per_image"])
            print(k, n, " | ".join(f"true {a}-{b} nm (n {m.sum()}): F1 {g[m].mean():.2f}, measured {100 * (np.exp(np.log(e[m] / t[m]).mean()) - 1):+.0f} % (spread {100 * np.log(e[m] / t[m]).std():.0f} %)"
                                   for a, b in zip(bins, bins[1:]) if (m := (t >= a) & (t < b)).sum() > 2))
    json.dump(res, open(f"{out}/simulated.json", "w"), indent=1)
