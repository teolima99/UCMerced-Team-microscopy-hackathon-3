"""python evaluate.py METHOD dev|val|test COUNT WORKERS. Match to the true columns within 0.5 A, errors in pm along the layers and across them, by site."""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from data import *


def axes(L):
    """Unit vectors along the layers and across them (in the image), from the true columns."""
    Q = L[L[:, 4] == np.bincount(L[:, 4].astype(int)).argmax(), :2]; e = Q[:, None] - Q[None]; r = np.linalg.norm(e, axis=2); r[r == 0] = 1e9; v = e[r < r.min() * 1.02]; v = v * np.sign(v @ v[0])[:, None]; u = v.mean(0) / np.linalg.norm(v.mean(0)); return u, np.array([-u[1], u[0]])


def run(a):
    how, i = a; import methods; I = image(i); L = labels(i); t = time.time()
    try: p, g = methods.RUN[how](I, i)
    except Exception as ex: p, g = np.zeros((0, 2)), np.zeros(0, int); print(how, i, type(ex).__name__, ex, flush=True)
    t = time.time() - t; u, v = axes(L); rows = []; miss, false = len(L), len(p)
    if len(p):
        C = cdist(p, L[:, :2]); j, k = linear_sum_assignment(np.where(C < 50.4 / PX, C, 1e3)); o = C[j, k] < 50.4 / PX; j, k = j[o], k[o]; miss -= len(j); false -= len(j); e = (p[j] - L[k, :2]) * PX
        rows = [(i, int(L[q, 2]), int(g[b]) if g is not None else -1, float(x @ u), float(x @ v), float(min(L[q, 0], L[q, 1], 255 - L[q, 0], 255 - L[q, 1])), int(L[q, 3]), int(b)) for x, q, b in zip(e, k, j)]
    return dict(i=i, miss=miss, false=false, n=len(L), rows=rows, sec=t, p=np.asarray(p).tolist())


def summary(R, edge=12):
    E = np.array([r for q in R for r in q["rows"]]); n = sum(q["n"] for q in R); out = dict(images=len(R), missed=sum(q["miss"] for q in R) / n, false=sum(q["false"] for q in R) / n, sec=float(np.median([q["sec"] for q in R])))
    if len(E):
        out["kind right"] = float(np.mean((E[:, 2] == 1) == (E[:, 1] == 0))); z = E[:, 5] >= edge; ab = np.hypot(E[:, 3], E[:, 4]); out["rms all pm"] = float(np.sqrt(np.mean(ab ** 2) / 2)); out["rms inner pm"] = float(np.sqrt(np.mean(ab[z] ** 2) / 2)); out["median inner pm"] = float(np.median(ab[z]))
        for s, name in enumerate(SITES): q = E[z & (E[:, 1] == s)]; out[name] = dict(along="%.2f +- %.2f" % (q[:, 3].mean(), q[:, 3].std()), across="%.2f +- %.2f" % (np.abs(0) + q[:, 4].mean(), q[:, 4].std()))
    return out


if __name__ == "__main__":
    how, part, cnt, W = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); S = dict(zip(("dev", "val", "test"), split()))[part][:cnt]
    with Pool(W) as p: R = p.map(run, [(how, i) for i in S], chunksize=1)
    json.dump(R, open(ROOT / f"outputs/1.20/{how}_{part}.json", "w"), default=float); print(how, part, json.dumps(summary(R)), flush=True); M = meta()
    for key, f in (("clean", lambda m: m["group"] == "clean"), ("low jitter", lambda m: m["group"] != "clean" and float(m["jitter_sigma_px"]) < .15), ("high jitter", lambda m: m["group"] != "clean" and float(m["jitter_sigma_px"]) > .35), ("10 nm", lambda m: m["thickness_nominal_nm"] == "10"), ("50 nm", lambda m: m["thickness_nominal_nm"] == "50")):
        Q = [r for r in R if f(M[r["i"]])]
        if Q: s = summary(Q); print("   %-12s %3d images, inner rms %.2f pm, missed %.4f" % (key, len(Q), s.get("rms inner pm", -1), s["missed"]), flush=True)
