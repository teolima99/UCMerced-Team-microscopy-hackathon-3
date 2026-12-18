"""Does the tie to the crystal hide a column that really moved? Images of ours: an organisers' development image is fitted, drawn again from that fit at the
TRUE column positions with new noise and line jitter, and 4 inner columns are pushed 15, 30 or 60 pm in random directions. python planted.py COUNT WORKERS [METHODS]"""
import sys
from multiprocessing import Pool
import numpy as np
import fit as F
from data import *
from scipy.spatial import cKDTree
HOW = sys.argv[3:] or ("crystal", "three", "atomap_start")


def draw(i, push, seed):
    L = labels(i); r = F.fit(image(i), three=True, crystal=True, full=True); o = np.random.default_rng(seed); p = L[:, :2].copy(); t = np.array([1, 0, 2])[L[:, 2].astype(int)]; n = 256
    inner = np.flatnonzero(((p > 30) & (p < 225)).all(1)); far = []
    for q in o.permutation(inner):
        if all(np.linalg.norm(p[q] - p[z]) > 45 for z in far): far.append(q)
        if len(far) == 4: break
    th = o.uniform(0, 2 * np.pi, len(far)); d = push / PX * np.stack([np.cos(th), np.sin(th)], 1); p[far] += d; am = np.array([np.median(r["a"][r["t"] == h]) if (r["t"] == h).any() else np.median(r["a"][r["g"] == 0]) for h in range(3)])
    c = L[:, :2].mean(0); X, Y = np.meshgrid(np.arange(n), np.arange(n)); sh = o.normal(0, r["jitter"], n); M = np.full((n, n), r["bg"], float)
    extra = [(q, h) for q, h in zip(p, t)]
    for (x, y), h in extra: r2 = (X - x - sh[:, None]) ** 2 + (Y - y) ** 2; M += am[h] * sum(w * np.exp(-r2 / 2 / s ** 2) for w, s in zip(r["W"][h], F.S))
    v = np.maximum(np.polyval(np.polyfit(r["model"].ravel(), r["res"].ravel() ** 2, 1), M), .2 * np.mean(r["res"] ** 2)); return M + o.normal(size=M.shape) * np.sqrt(v), p, far, d * PX


def one(a):
    i, push = a; import methods as m; out = []
    try: I, p, far, d = draw(i, push, 1000 * i + int(push))
    except Exception as e: return [(i, push, type(e).__name__)]
    for how in HOW:
        try: q, _ = m.RUN[how](I, i)
        except Exception as e: out.append((i, push, how, type(e).__name__)); continue
        dd, j = cKDTree(q).query(p); e = (q[j] - p) * PX; k = (dd * PX < 80); rest = np.setdiff1d(np.flatnonzero(((p > 12) & (p < 243)).all(1)), far); u = d / push
        for z, w in zip(far, range(len(far))): out.append((i, push, how, float(((e[z] + d[w]) @ u[w]) / push) if k[z] else np.nan, float(np.linalg.norm(e[z])) if k[z] else np.nan, float(np.sqrt(np.mean(e[rest][k[rest]] ** 2)))))
    return out


if __name__ == "__main__":
    S = split()[0]; S = [i for i in S if meta()[i]["group"] != "clean"][40:40 + int(sys.argv[1])]
    with Pool(int(sys.argv[2])) as P: R = [r for q in P.map(one, [(i, p) for i in S for p in (15., 30., 60.)], chunksize=1) for r in q]
    bad = [r for r in R if len(r) < 6]; print("failed", len(bad), bad[:3])
    for p in (15., 30., 60.):
        for how in HOW: q = np.array([r[3:] for r in R if len(r) == 6 and r[1] == p and r[2] == how]); print("push %2d pm %-13s seen share of the push: median %.2f, 10-90 %% %.2f %.2f; error of pushed columns %.1f pm (median), of the others %.2f; lost %d of %d" % (p, how, *np.nanpercentile(q[:, 0], [50, 10, 90]), np.nanmedian(q[:, 1]), np.median(q[:, 2]), np.isnan(q[:, 0]).sum(), len(q)), flush=True)
    print("PLANTED DONE")
