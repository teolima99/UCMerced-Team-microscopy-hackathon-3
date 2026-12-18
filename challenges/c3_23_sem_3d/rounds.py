"""3-D model of specimens made of round particles (S3-a silica spheres, S3-d pollen-like particles) from a tilt series.

    python rounds.py S3-a 3          writes outputs/c3_23/S3-a_3_model.ply

A sphere is a circle of the same size in every view, whatever the tilt, so it can be triangulated from its outline without comparing textures:
1. vote: every position and radius on a 3-D grid collects the contrast along its circle (bright inside, dark outside) in all views;
2. accept the best candidates that do not overlap; look again for spheres partly hidden by the accepted ones, using only their visible arcs;
3. refine: the edge is measured to a fraction of a pixel along the visible arcs of all views; least squares give centre and radius.
The height comes from the views, not from an assumption that the particles rest on the ground. The ground is the plane z = 0 (the stub)."""
import sys

import fast
import numpy as np
from geometry import cameras
from kit import OUT
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


# radii (um); top height (um); pixels joined for the vote; least distance of two centres in units of the sum of the radii; smoothing and distance from
# the edge (px) when brightness is compared; least contrast of the arcs in the successive passes
SETUP = {"S3-a": dict(r=(0.055, 0.155), top=0.55, bin=2, gap=0.85, smooth=1.0, side=1.5, least=(0.38, 0.32, 0.28, 0.25, 0.20, 0.16)),
         "S3-d": dict(r=(0.13, 0.52), top=1.9, bin=4, gap=0.6, smooth=2.5, side=4.0, least=(0.38, 0.30, 0.24, 0.20))}
SUNK = 0.83                                                 # the large sphere below the layer starts at this depth (radii of a small one); practice seed 3


class Views:
    def __init__(self, d, only=None):
        """only: use this one view (the simple rival)."""
        self.task, use = str(d["task"]), slice(None) if only is None else slice(only, only + 1)
        self.px, self.half = float(d["pixel_um"]), {"S3-a": 1.0, "S3-d": 1.5}[self.task]
        im = d["images"][use].astype(float)
        self.M, self.C, self.D = cameras(d["stage"][use], d["pivot_mm"], d["roi_um"], float(d["angle_deg"]), self.px, im.shape[1:])
        cfg = SETUP[self.task]
        self.side = cfg["side"]
        self.I = np.array([gaussian_filter(a, cfg["smooth"]) for a in im])
        self.I /= np.array([np.percentile(a, 90) - np.percentile(a, 10) for a in self.I])[:, None, None]
        self.n, self.H, self.W = im.shape

    def circle(self, i, S, k):
        """Image positions and 3-D positions of k points on the outline of spheres S (n, 4) in view i, and the radial unit vectors (px)."""
        t = np.arange(k) * 2 * np.pi / k
        e = np.stack([np.cos(t), np.sin(t)], -1)                                      # image directions
        E = e @ self.M[i] * self.px                                              # the same, unit vectors in the specimen frame
        c = S[:, :3] @ self.M[i].T + self.C[i]
        return c[:, None] + e * (S[:, 3] / self.px)[:, None, None], S[:, None, :3] + E * S[:, 3][:, None, None], e

    def visible(self, i, P, owner, S, grow=0.0):
        """True where nothing of S stands between the points P (n, k, 3) and the gun; owner: index in S of the sphere a row of points belongs to, or -1."""
        return fast.visible(np.ascontiguousarray(P), np.broadcast_to(np.asarray(owner, np.int64), len(P)).copy(), S, self.D[i], float(grow))

    def inside(self, uv, m=3):
        return (uv[..., 0] > m) & (uv[..., 1] > m) & (uv[..., 0] < self.W - 1 - m) & (uv[..., 1] < self.H - 1 - m)

    def at(self, i, uv):
        return fast.bilinear(self.I[i], uv)


def best_of(A, k):
    """Positions of radius k whose response is above 0.08 and not below any neighbour, the neighbouring radii included."""
    top = A[max(k - 1, 0):k + 2].max(0)
    return [q for q in fast.peaks(top, 0.08, (1, 1, 1)) if A[(k, *q)] == top[q]]


def vote(V, cfg):
    """Candidates (x, y, z, r, response), strongest first."""
    b, out = cfg["bin"], []
    small = V.I[:, :V.H // b * b, :V.W // b * b].reshape(V.n, V.H // b, b, V.W // b, b).mean((2, 4))
    step = 1.5 * b * V.px
    g = np.arange(-1.25 * V.half, 1.25 * V.half, step)
    X, Y = np.meshgrid(g, g)
    radii = np.geomspace(*cfg["r"], int(np.log(cfg["r"][1] / cfg["r"][0]) / 0.09) + 1)
    Z = np.arange(cfg["r"][0], cfg["top"], 1.5 * step)

    def response(r):
        q, n = r / V.px / b, int(r / V.px / b) + 5
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        d = np.hypot(x, y)
        k1, k2 = np.exp(-((d - q + 1) / 0.8) ** 2), np.exp(-((d - q - 1.2) / 0.8) ** 2)
        R = np.array([fftconvolve(a, k1 / k1.sum() - k2 / k2.sum(), "same") for a in small])
        res = np.zeros((len(Z), *X.shape), np.float32)
        for k, z in enumerate(Z if V.n > 1 else [r]):
            cnt = np.zeros(X.shape, np.float32)
            for i in range(V.n):
                fast.collect(R[i], V.M[i], V.C[i], g, float(z), b, res[k], cnt)
            res[k] = np.where(cnt >= min(3, V.n), res[k] / np.maximum(cnt, 1), 0)
        return res
    A = np.array(fast.each(response, radii))
    P = fast.each(lambda k: [(k, *q) for q in best_of(A, k)], range(len(radii)))
    k, z, i, j = np.array([q for part in P for q in part], int).reshape(-1, 4).T
    c = np.stack([g[j], g[i], Z[z] if V.n > 1 else radii[k], radii[k], A[k, z, i, j]], -1)
    return c[np.argsort(-c[:, 4])]


def arcs(V, C, S, owner, k=48):
    """For candidates C: mean contrast along the arcs left visible by S, and the number of views' worth of visible arc."""
    def one(i):
        uv, P, e = V.circle(i, C, k)
        ok = V.inside(uv) & V.visible(i, P, owner, S)
        q = V.at(i, uv - V.side * e) - V.at(i, uv + V.side * e)
        return (np.clip(q, -0.3, 1.0) * ok).sum(1), ok.sum(1)
    tot, cnt = (sum(v) for v in zip(*fast.each(one, range(V.n))))
    return tot / np.maximum(cnt, 1), cnt / k


def refine(V, S, rounds=3, k=72, half=5.0):
    """Centre and radius from sub-pixel edges on the visible arcs of all views. Returns the spheres, the number of edge points, their scatter (um)."""
    S = S.copy()
    q = np.arange(-half, half + 0.01, 0.5)
    for it in range(rounds):
        rows = [[] for _ in S]

        def edges(i):
            uv, P, e = V.circle(i, S, k)
            ok = V.inside(uv, 8) & V.visible(i, P, np.arange(len(S)), S, grow=2 * V.px)
            prof = V.at(i, uv[:, :, None] + e[:, None] * q[:, None])
            g = -np.gradient(gaussian_filter(prof, (0, 1.0, 1.0)), axis=2) * np.exp(-(q / half) ** 2)
            m = np.argmax(g, 2)
            ok &= (m > 0) & (m < len(q) - 1) & (g.max(2) > 0.02)
            a, b, c = (np.take_along_axis(g, np.clip(m + s, 0, len(q) - 1)[..., None], 2)[..., 0] for s in (-1, 0, 1))
            dr = (q[m] + 0.25 * np.clip((a - c) / (a - 2 * b + c - 1e-12), -1, 1)) * V.px       # edge - model, um, along the radius
            return e @ V.M[i] * V.px, ok, dr
        for E, ok, dr in fast.each(edges, range(V.n)):
            for n in range(len(S)):
                if ok[n].sum() >= 6:
                    rows[n].append(np.column_stack([E[ok[n]], np.ones(ok[n].sum()), dr[n][ok[n]]]))
        num, sd = np.zeros(len(S), int), np.full(len(S), np.inf)
        for n, R in enumerate(rows):
            if len(R) < min(2, V.n):
                continue
            R = np.concatenate(R)
            w, x = np.ones(len(R)), np.zeros(4)
            for _ in range(8):                                                          # robust: hidden or merged edges count little
                A = R[:, :4] * w[:, None]
                x = np.linalg.solve(A.T @ R[:, :4] + 1e-3 * np.eye(4), A.T @ R[:, 4])
                res = R[:, 4] - R[:, :4] @ x
                w = 1 / (1 + (res / V.px) ** 2) ** 2
            S[n] += np.clip(x, -0.3 * S[n, 3], 0.3 * S[n, 3])
            num[n], sd[n] = len(R), np.sqrt(np.sum(w * res ** 2) / w.sum())
    return S, num, sd


def overlap(c, S, gap):
    return len(S) and bool(np.any(np.linalg.norm(S[:, :3] - c[:3], axis=1) < gap * (S[:, 3] + c[3])))


def supported(S, slack=0.05):
    """Nothing floats: a particle touches the ground or another particle that is lower."""
    gap = np.linalg.norm(S[:, None, :3] - S[None, :, :3], axis=2) - S[:, None, 3] - S[None, :, 3]
    return (S[:, 2] - S[:, 3] < slack) | ((gap < slack) & (S[None, :, 2] < S[:, None, 2])).any(1)


def find(V, cfg, verbose=True):
    cand = vote(V, cfg)
    S = np.zeros((0, 4))
    for least, share in zip(cfg["least"], (3.0, 2.0, 1.5, 1.2, 1.0, 1.0)):
        share *= V.n / 9
        C = np.array([c for c in cand[:, :4] if not overlap(c, S, cfg["gap"])]).reshape(-1, 4)
        q, n = arcs(V, C, S, -1)
        new = S.copy()
        order = np.argsort(-q * np.sqrt(np.minimum(n, 5)))
        for j in order:
            if q[j] > least and n[j] > share and C[j, 2] > 0.6 * C[j, 3] and not overlap(C[j], new, cfg["gap"]):
                new = np.vstack([new, C[j]])
        S, num, sd = refine(V, new)
        q, n = arcs(V, S, S, np.arange(len(S)))
        keep = (q > least) & (num > 30 * V.n / 9) & (S[:, 3] > 0.9 * cfg["r"][0]) & (S[:, 3] < 1.1 * cfg["r"][1]) & (S[:, 2] > 0.6 * S[:, 3])
        idx = []
        for j in np.argsort(-q * np.sqrt(n)):
            if keep[j] and not overlap(S[j], S[idx], cfg["gap"]):
                idx.append(j)
        S = S[idx]
        if verbose and len(S):
            print("pass: %d candidates, %d spheres, edge scatter %.1f nm, bottoms at %s nm" % (len(C), len(S), 1e3 * np.median(sd[keep]), np.round(1e3 * np.percentile(S[:, 2] - S[:, 3], (10, 25, 50, 75)), 0)), flush=True)
    S = refine(V, S)[0]
    if V.n == 1:
        S[:, 2] = S[:, 3]                                       # one view gives no height: every sphere is put on the ground
    return S[supported(S)]


def grains(V, S, im):
    """The small spheres on each large one (S3-d): the same vote along circles, but only for centres on a shell near the outline of the large sphere.
    One size and one depth of the shell for all, chosen by the contrast on a few large spheres. Returns centres (n, 3), radius, owner, depth."""
    I = np.array([gaussian_filter(a, 0.7) for a in im])
    I = (I - np.array([gaussian_filter(a, 12.0) for a in I])) / I.std((1, 2))[:, None, None]
    inner = np.flatnonzero((np.abs(S[:, :2]) - S[:, 3:] < V.half).all(1))

    def rings(r):
        q, n = r / V.px, int(r / V.px) + 4
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        d = np.hypot(x, y)
        k1, k2 = np.exp(-((d - q + 1) / 0.8) ** 2), np.exp(-((d - q - 1) / 0.8) ** 2)
        return fast.each(lambda a: fftconvolve(a, k1 / k1.sum() - k2 / k2.sum(), "same"), I)

    def place(R, r, depth, which):
        """Centres at `depth` below the outline, no closer than 1.6 r, strongest first."""
        def one(j):
            m = int(4 * np.pi * (S[j, 3] - depth) ** 2 / 0.004 ** 2)
            t, u = np.arange(m) * np.pi * (3 - 5 ** 0.5), 1 - (2 * np.arange(m) + 1) / m
            N = np.stack([np.cos(t) * np.sqrt(1 - u * u), np.sin(t) * np.sqrt(1 - u * u), u], -1)
            N = N[N[:, 2] > -0.8]
            P = S[j, :3] + (S[j, 3] - depth) * N
            tot, cnt = np.zeros(len(P)), np.zeros(len(P))
            for i in range(V.n):
                uv = P @ V.M[i].T + V.C[i]
                ok = (N @ V.D[i] > 0.35) & V.inside(uv)
                ok[ok] = V.visible(i, (S[j, :3] + S[j, 3] * N[ok])[None], j, S)[0]
                w = (N @ V.D[i]) * ok
                tot += w * fast.bilinear(R[i], uv)
                cnt += w
            f = np.where(cnt > 0.3, tot / np.maximum(cnt, 0.3), -9)
            take = fast.strongest(P, f, np.argsort(-f), 1.6 * r)
            return np.column_stack([P[take], np.full(take.sum(), j)]), f[take]
        out, f_all = zip(*fast.each(one, which))
        return np.concatenate(out), np.concatenate(f_all).mean()

    few = inner[np.argsort(-S[inner, 2] - S[inner, 3])][:6]                              # the highest ones, seen from all sides
    res = []
    for r in np.arange(0.018, 0.036, 0.002):
        R = rings(r)
        res += [(place(R, r, r - e, few)[1], r, r - e) for e in (-0.006, 0.0, 0.006, 0.012, 0.018)]
    res.sort(reverse=True)
    print("small spheres (contrast, radius, depth):", [tuple(np.round(q, 4)) for q in res[:6]], flush=True)
    _, r, depth = res[0]
    G = place(rings(r), r, depth, inner)[0]
    return G[:, :3], r, G[:, 3].astype(int), depth


# ------------------------------------------------------------------------------------------------- the model as a mesh
DIRECTIONS = np.array([[0, 0, 1.0]] + [[np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)] for t in np.radians((30, 60)) for a in np.arange(8) * np.pi / 4])


def icosphere(n):
    p = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]) / np.hypot(1, p)
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6),
                  (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(n):
        T = v[f]
        m = [(T[:, a] + T[:, b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))]
        T = np.concatenate([np.stack(t, 1) for t in ((T[:, 0], m[0], m[2]), (T[:, 1], m[1], m[0]), (T[:, 2], m[2], m[1]), m)])
        v, f = np.unique(T.reshape(-1, 3).round(9), axis=0, return_inverse=True)
        v, f = v / np.linalg.norm(v, axis=1, keepdims=True), f.reshape(-1, 3)
    return v, f


class Seen:
    """Depth maps of a set of spheres on the ground from the 17 viewing directions: which points of the surface does a beam reach?"""

    def __init__(self, S, half, pix):
        self.pix, self.n = pix, int(2 * (1.6 * half + S[:, 2].max()) / pix)
        g = (np.arange(self.n) - self.n / 2) * pix

        def one(d):
            a = np.cross(d, [0.3, 0.9, 0.1])
            a /= np.linalg.norm(a)
            b = np.cross(d, a)
            h = -(g[None, :] * a[2] + g[:, None] * b[2]) / d[2]                         # the ground, z = 0
            fast.depth_map(h, g, np.column_stack([S[:, :3] @ np.stack([a, b, d], 1), S[:, 3]]), pix)
            return a, b, d, h
        self.maps = fast.each(one, DIRECTIONS)

    def __call__(self, P, N):
        out = np.zeros(len(P), bool)
        for a, b, d, h in self.maps:
            i, j = (np.rint(P @ q / self.pix + self.n / 2).astype(int) for q in (b, a))
            c = N @ d
            ok = (c > 0.05) & (i >= 0) & (j >= 0) & (i < self.n) & (j < self.n)
            slope = self.pix * np.sqrt(np.maximum(1 - c ** 2, 0)) / np.maximum(c, 0.05)
            ok[ok] = (P @ d)[ok] > h[i[ok], j[ok]] - slope[ok] - 0.5 * self.pix
            out |= ok
        return out


def mesh(S, half, cell, level=4, small=None):
    """Triangles of the spheres and of the ground z = 0 that can be seen from tilts up to 60 deg, inside the region.
    small = (centres, radius, owner, depth): the large spheres that own some are drawn without the layer, and the small spheres are added."""
    core = S.copy()
    if small is not None:
        G, r, o, depth = small
        core[np.unique(o), 3] -= depth - r + SUNK * r
        S = np.vstack([core, np.column_stack([G, np.full(len(G), r)])])
    look = Seen(S, half, min(cell / 2, S[:, 3].min() / 8))
    V, F, n = [], [], 0
    for part, lev in ((S[:len(core)], level), (S[len(core):], 1)):
        v0, f0 = icosphere(lev)
        c0 = v0[f0].mean(1)
        for k in range(0, len(part), 500):                                              # in groups, to spare memory
            s = part[k:k + 500]
            c = s[:, None, :3] + s[:, None, 3:] * c0
            ok = (np.abs(c[..., :2]) < 1.1 * half).all(-1) & (c[..., 2] > 0)
            ok[ok] = look(c[ok], np.broadcast_to(c0 / np.linalg.norm(c0, axis=1, keepdims=True), c.shape)[ok])
            a, b = np.nonzero(ok)
            V.append((s[:, None, :3] + s[:, None, 3:] * v0).reshape(-1, 3))
            F.append(f0[b] + (a * len(v0))[:, None] + n)
            n += len(V[-1])
    g = np.arange(-1.1 * half, 1.1 * half + cell, cell)
    X, Y = np.meshgrid(g, g)
    m = len(g)
    idx = np.arange(m * m).reshape(m, m)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.column_stack([a, b, c]), np.column_stack([b, d, c])])
    v = np.column_stack([X.ravel(), Y.ravel(), np.zeros(m * m)])
    V.append(v)
    F.append(f[look(v[f].mean(1), np.tile([0, 0, 1.0], (len(f), 1)))] + n)
    return np.concatenate(V), np.concatenate(F)


def write_mesh(path, V, F):
    used, inv = np.unique(F, return_inverse=True)
    V, F = V[used], inv.reshape(-1, 3)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\ncomment um\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nelement face %d\n"
                 "property list uchar int vertex_indices\nend_header\n" % (len(V), len(F))).encode())
        f.write(V.astype("<f4").tobytes())
        rec = np.zeros(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)])
        rec["n"], rec["v"] = 3, F
        f.write(rec.tobytes())


if __name__ == "__main__":
    name = f"{sys.argv[1]}_{sys.argv[2]}"
    d = np.load(OUT / f"{name}.npz")
    V = Views(d)
    S = find(V, SETUP[V.task])
    small = grains(V, S, d["images"].astype(float)) if V.task == "S3-d" else None
    np.savez(OUT / f"{name}_spheres.npz", large=S, small=np.zeros((0, 3)) if small is None else small[0])
    print(len(S), "spheres, radius %s nm" % np.round(1e3 * np.percentile(S[:, 3], (5, 50, 95)), 1))
    write_mesh(OUT / f"{name}_model.ply", *mesh(S, V.half, V.px * 4, small=small))
    if small is not None:
        write_mesh(OUT / f"{name}_smooth.ply", *mesh(S, V.half, V.px * 4))
    write_mesh(OUT / f"{name}_one_view.ply", *mesh(find(Views(d, only=0), SETUP[V.task]), V.half, V.px * 4))      # simple rival
    write_mesh(OUT / f"{name}_flat.ply", *mesh(np.array([[9.0, 9, 0.1, 0.1]]), V.half, V.px * 4))
