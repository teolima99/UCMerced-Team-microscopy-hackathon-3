"""Distances between columns, measured against true ones, pm. python distances.py dev|val|test METHOD METHOD ...   (reads outputs/1.20/METHOD_PART.json)
in-plane   neighbours in the same layer            Se-In     outer Se to the nearest In (inside a layer packet)
In-Se      In to the nearest middle Se             gap       height of the van der Waals gap: outer Se to outer Se, across the layers only
Single pairs: mean and spread of the error. Image means: the same after averaging all the pairs of one kind in an image."""
import json, sys
import numpy as np
from data import *
from evaluate import axes
NAMES = ("in-plane", "Se-In", "In-Se", "gap")


def pairs(L, u, v):
    """Pairs of true columns (index, index, kind)."""
    P = L[:, :2] * PX; l = L[:, 4].astype(int); D = P[None] - P[:, None]; du, dv = np.abs(D @ u), np.abs(D @ v); r = np.linalg.norm(D, axis=2); out = []; up = np.triu(np.ones(r.shape, bool), 1); i5 = np.isin(l, (1, 5)); a = l[:, None]; b = l[None]
    for k, m in enumerate((up & (a == b) & (dv < 40) & (r > 250) & (r < 420), (r < 290) & (((a == 1) & (b == 2)) | ((a == 5) & (b == 4))), (r < 330) & np.isin(a, (2, 4)) & (b == 3), (a == 1) & (b == 5) & (dv < 340) & (du < 260))): q = np.argwhere(m); out.append(np.column_stack([q, np.full(len(q), k)]))
    return np.concatenate(out).astype(int)


def errors(r):
    """(kind, error of the distance) for all the pairs whose two columns were found, inner part of the image."""
    L = labels(r["i"]); u, v = axes(L); q = np.full((len(L), 2), np.nan); p = np.array(r["p"]).reshape(-1, 2)
    for row in r["rows"]: b = int(row[7]); t = p[b] - (row[3] * u + row[4] * v) / PX; k = np.argmin(((L[:, :2] - t) ** 2).sum(1)); q[k] = p[b]
    inner = np.minimum(L[:, :2], 255 - L[:, :2]).min(1) >= 12; z = pairs(L, u, v); z = z[inner[z[:, 0]] & inner[z[:, 1]] & ~np.isnan(q[z[:, 0], 0]) & ~np.isnan(q[z[:, 1], 0])]
    m = lambda P: np.where(z[:, 2] == 3, np.abs((P[z[:, 1]] - P[z[:, 0]]) @ v), np.linalg.norm(P[z[:, 1]] - P[z[:, 0]], axis=1)) * PX
    return z[:, 2], m(q) - m(L[:, :2]), m(L[:, :2])


if __name__ == "__main__":
    part = sys.argv[1]; R = {h: {r["i"]: r for r in json.load(open(ROOT / f"outputs/1.20/{h}_{part}.json"))} for h in sys.argv[2:]}; I = sorted(set.intersection(*[set(r) for r in R.values()])); out = {}; print(len(I), "images")
    for h in R:
        E = [errors(R[h][i]) for i in I]
        for k, name in enumerate(NAMES):
            a = np.concatenate([e[g == k] for g, e, _ in E]); m = np.array([e[g == k].mean() for g, e, _ in E if (g == k).any()]); t = np.concatenate([t[g == k] for g, _, t in E]); out[f"{h}/{name}"] = dict(true=t.mean(), mean=a.mean(), sd=a.std(), image_mean=m.mean(), image_sd=m.std(), n=len(a))
            print("%-13s %-9s true about %.0f pm, %5d pairs: single %+.2f +- %.2f, image mean %+.2f +- %.2f, 95%% of images within %.2f" % (h, name, t.mean(), len(a), a.mean(), a.std(), m.mean(), m.std(), np.percentile(np.abs(m), 95)))
    json.dump(out, open(ROOT / f"outputs/1.20/distances_{part}.json", "w"), default=float)
