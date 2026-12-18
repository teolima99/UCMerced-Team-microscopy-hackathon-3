"""Columns of the organisers' cell that are equal by symmetry are not measured equal. This script measures the fixed shift of each of its 30 columns on the
VALIDATION images, prints them, and takes them off the TEST predictions: how much of the error do they make? Nothing is fitted again.
python column_shifts.py varied_val varied_test three_test learned_test     (first: where the shifts are measured; reads outputs/1.20/NAME.json of evaluate.py)"""
import json, sys
import numpy as np
from data import *; from distances import pairs; from evaluate import axes
REF, B = (9.078920, 1.845935, 1.845935, 3.195889, 3.195889), 6.893285      # the crystal, from its labels (Angstrom): packet height; In, outer Se from the middle Se; cell along the layers
p0, DEL = B / 2, 2 * B / 3


def model(c):
    """(x, y) in Angstrom of layers 1-5 of packet 0."""
    P, ib, it, ob, ot = c; return np.array([[B / 3, -ob], [2 * B / 3, -ib], [0, 0], [B / 3, it], [2 * B / 3, ot]])


def affine(L, c=REF):
    """T (2x2), t: pixel = T @ (Angstrom) + t, found from the labels alone."""
    from evaluate import axes
    u, v = axes(L); l = L[:, 4].astype(int); p = L[:, :2]; Q = p[l == 3]; D = Q[:, None] - Q[None]; du, dv = D @ u, D @ v; a = D[(np.abs(dv) < 3) & (du > 30) & (du < 40)].mean(0); O = Q[np.argmin(((Q - 127.5) ** 2).sum(1))]; m = model(c); best = None
    for s in (1, -1):
        for q in (1, -1):
            e = a / np.linalg.norm(a) * s / (PX / 100); n = q * np.array([-a[1], a[0]]) / np.linalg.norm(a) / (PX / 100); T = np.array([e, n]).T; t = O.copy()
            for _ in range(6):
                f = np.linalg.solve(T, (p - t).T).T - m[l - 1]; k = np.round(f[:, 1] / c[0]); h = np.round((f[:, 0] - k * DEL) / p0); X = m[l - 1] + np.stack([h * p0 + k * DEL, k * c[0]], 1); G = np.c_[X, np.ones(len(X))]; cf = np.linalg.lstsq(G, p, rcond=None)[0]; T, t = cf[:2].T, cf[2]
            r = np.sqrt(np.mean((G @ cf - p) ** 2)) * PX
            if best is None or r < best[0]: best = (r, T, t, np.linalg.det(T) > 0)
    return best


def rows(f):
    for r in json.load(open(ROOT / f"outputs/1.20/{f}.json")):
        L = labels(r["i"]); _, T, t, _d = affine(L); u, v = axes(L); q = np.full((len(L), 2), np.nan)
        for w in r["rows"]: p = np.array(r["p"][int(w[7])]); c = p - (w[3] * u + w[4] * v) / PX; q[np.argmin(((L[:, :2] - c) ** 2).sum(1))] = p
        yield r["i"], L, T, q, u, v
fit, use = sys.argv[1], sys.argv[2:]; E = {}
for i, L, T, q, u, v in rows(fit):
    e = np.linalg.solve(T, (q - L[:, :2]).T).T; ok = ~np.isnan(q[:, 0]) & (np.minimum(L[:, :2], 255 - L[:, :2]).min(1) > 12)
    for k in np.flatnonzero(ok): E.setdefault((int(L[k, 4]), int(L[k, 3])), []).append(e[k])
C = {k: np.mean(v, 0) for k, v in E.items()}; lay = {l: np.mean([v for k, v in C.items() if k[0] == l], 0) for l in range(1, 6)}
for l in range(1, 6): q = np.array([v for k, v in sorted(C.items()) if k[0] == l]) * 100; print("layer %d, equal columns across the layers: %s pm | mean %+.2f, spread %.2f" % (l, " ".join("%+.1f" % y for y in q[:, 1]), q[:, 1].mean(), q[:, 1].std(ddof=1)))
M = meta()
for f in use:
    R = {a: ([], [], []) for a in ("as it is", "column shifts off", "column shifts and layer means off")}; cov = []
    for i, L, T, q, u, v in rows(f):
        inner = np.minimum(L[:, :2], 255 - L[:, :2]).min(1) >= 12; z = pairs(L, u, v); z = z[(z[:, 2] == 3) & inner[z[:, 0]] & inner[z[:, 1]] & ~np.isnan(q[z[:, 0], 0]) & ~np.isnan(q[z[:, 1], 0])]; d = np.array([C[(int(l), int(c))] - lay[int(l)] for c, l in L[:, 3:5]]); m = np.array([lay[int(l)] for l in L[:, 4]])
        for a, s in zip(R, (0 * d, d, d + m)):
            p = q - s @ T.T; e = (p - L[:, :2])[inner & ~np.isnan(q[:, 0])] * PX; R[a][0].append(e)
            if len(z): g = (np.abs((p[z[:, 1]] - p[z[:, 0]]) @ v) - np.abs((L[z[:, 1], :2] - L[z[:, 0], :2]) @ v)) * PX; R[a][1].append(g.mean()); R[a][2].append(g)
        if len(z): cov.append((float(M[i]["blur_sigma_A"]), float(M[i]["thickness_nominal_nm"]), float(M[i]["jitter_sigma_px"]), np.log10(float(M[i]["N_e"])) if M[i]["N_e"] else 4., R["column shifts off"][1][-1]))
    for a, (e, g, s) in R.items(): e = np.concatenate(e); s = np.concatenate(s); print("%-16s %-34s rms per axis %.2f pm | gap, image means %+.2f +- %.2f, single pairs +- %.2f" % (f, a, np.sqrt((e ** 2).mean()), np.mean(g), np.std(g), s.std()))
    c = np.array(cov); X = np.c_[c[:, :4] - c[:, :4].mean(0), np.ones(len(c))]; b = np.linalg.lstsq(X, c[:, 4], rcond=None)[0]; print("   gap error against blur %+.1f pm per 0.1 A, thickness %+.2f per 10 nm, jitter %+.2f per 0.1 px, log dose %+.2f; scatter left %.2f; by thickness" % (b[0] / 10, b[1] * 10, b[2] / 10, b[3], np.std(c[:, 4] - X @ b)), {int(k): round(float(c[c[:, 1] == k, 4].mean()), 1) for k in np.unique(c[:, 1])}, "by blur third", [round(float(q.mean()), 1) for q in np.array_split(c[np.argsort(c[:, 0]), 4], 3)])
