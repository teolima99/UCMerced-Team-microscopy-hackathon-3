"""The inner loops of rounds.py and balls.py, compiled when the program is loaded, and a pool of 4 threads. On option A the program's own computing
between instrument calls counts in the score, so the same arithmetic is done here without repeated work; the results are the same up to rounding."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

THREADS = min(4, os.cpu_count() or 1)
_pool = ThreadPoolExecutor(THREADS)


def each(f, items):
    """[f(x) for x in items], on the threads."""
    return list(_pool.map(f, items))


@njit(nogil=True)
def visible(P, owner, S, D, grow):
    """True where no sphere of S (x, y, z, r) stands between the points P (n, k, 3) and the gun, which lies in the direction D. owner (n): the sphere
    that the points of a row belong to, or -1. Spheres that are far from the line of sight of the whole row are left out first."""
    n, k, _ = P.shape
    out = np.ones((n, k), np.bool_)
    for i in range(n):
        cx, cy, cz, R = 0.0, 0.0, 0.0, 0.0
        for q in range(k):
            cx, cy, cz = cx + P[i, q, 0] / k, cy + P[i, q, 1] / k, cz + P[i, q, 2] / k
        for q in range(k):
            R = max(R, (P[i, q, 0] - cx) ** 2 + (P[i, q, 1] - cy) ** 2 + (P[i, q, 2] - cz) ** 2)
        R = np.sqrt(R) + 1e-9
        for j in range(len(S)):
            if j == owner[i]:
                continue
            x, y, z, r = S[j, 0], S[j, 1], S[j, 2], S[j, 3]
            a = (x - cx) * D[0] + (y - cy) * D[1] + (z - cz) * D[2]
            if a + R < 0.1 * r or (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 - a * a > (r + grow + R) ** 2:
                continue
            for q in range(k):
                if out[i, q]:
                    u, v, w = x - P[i, q, 0], y - P[i, q, 1], z - P[i, q, 2]
                    a = u * D[0] + v * D[1] + w * D[2]
                    if a > 0.1 * r and u * u + v * v + w * w - a * a < (r + grow) ** 2:
                        out[i, q] = False
    return out


@njit(nogil=True)
def _bilinear(I, c, r, out):
    H, W = I.shape
    for k in range(len(c)):
        x, y = min(max(c[k], 0.0), W - 1.0), min(max(r[k], 0.0), H - 1.0)
        j, i = min(int(x), W - 2), min(int(y), H - 2)
        x, y = x - j, y - i
        out[k] = (1 - y) * ((1 - x) * I[i, j] + x * I[i, j + 1]) + y * ((1 - x) * I[i + 1, j] + x * I[i + 1, j + 1])


def bilinear(I, uv):
    """Image I at the positions uv (..., 2: column, row); outside it, the nearest border pixel."""
    out = np.empty(uv.shape[:-1])
    _bilinear(I, np.ascontiguousarray(uv[..., 0]).ravel(), np.ascontiguousarray(uv[..., 1]).ravel(), out.reshape(-1))
    return out


@njit(nogil=True)
def collect(R, M, C, g, z, b, res, cnt):
    """Adds to res and cnt (one per position x, y of the grid g, height z) the response R of one view (reduced b times) where the position appears."""
    H, W = R.shape
    for i in range(len(g)):
        for j in range(len(g)):
            u = np.rint((M[0, 0] * g[j] + M[0, 1] * g[i] + M[0, 2] * z + C[0] + 0.5) / b - 0.5)
            v = np.rint((M[1, 0] * g[j] + M[1, 1] * g[i] + M[1, 2] * z + C[1] + 0.5) / b - 0.5)
            if 0 <= u < W and 0 <= v < H:
                res[i, j] += min(max(R[int(v), int(u)], -0.2), 1.0)
                cnt[i, j] += 1


@njit(nogil=True)
def strongest(P, f, order, dist):
    """Takes the points P in the given order (strongest first, until f < 0.05), each only if no taken one lies within dist. True for the taken."""
    n = len(P)
    lo = np.array([P[:, 0].min(), P[:, 1].min(), P[:, 2].min()])
    m = np.array([int((P[:, a].max() - lo[a]) / dist) + 3 for a in range(3)])
    head, nxt, take = np.full((m[0], m[1], m[2]), -1), np.full(n, -1), np.zeros(n, np.bool_)
    for a in order:
        if f[a] < 0.05:
            break
        i, j, k = int((P[a, 0] - lo[0]) / dist) + 1, int((P[a, 1] - lo[1]) / dist) + 1, int((P[a, 2] - lo[2]) / dist) + 1
        free = True
        for p in range(i - 1, i + 2):
            for q in range(j - 1, j + 2):
                for s in range(k - 1, k + 2):
                    b = head[p, q, s]
                    while b >= 0 and free:
                        if (P[a, 0] - P[b, 0]) ** 2 + (P[a, 1] - P[b, 1]) ** 2 + (P[a, 2] - P[b, 2]) ** 2 <= dist * dist:
                            free = False
                        b = nxt[b]
        if free:
            take[a], nxt[a], head[i, j, k] = True, head[i, j, k], a
    return take


@njit(nogil=True)
def depth_map(h, g, uvwr, pix):
    """Raises the depth map h (positions g along both axes) to the upper side of every sphere (u, v, height, radius)."""
    n = len(g)
    for s in range(len(uvwr)):
        u, v, w, r = uvwr[s]
        j0, j1 = max(int((u - r) / pix + n / 2) - 2, 0), min(int((u + r) / pix + n / 2) + 3, n)
        i0, i1 = max(int((v - r) / pix + n / 2) - 2, 0), min(int((v + r) / pix + n / 2) + 3, n)
        for i in range(i0, i1):
            for j in range(j0, j1):
                e = r * r - (g[j] - u) ** 2 - (g[i] - v) ** 2
                if e > 0:
                    h[i, j] = max(h[i, j], w + np.sqrt(e))


@njit(nogil=True)
def peaks(A, least, reach):
    """Indices (k, i, j) of the elements of A (3-D) above `least` that are the largest of their neighbourhood (reach: half size along each axis)."""
    K, H, W = A.shape
    out = []
    for k in range(K):
        for i in range(H):
            for j in range(W):
                v = A[k, i, j]
                if v > least:
                    top = True
                    for p in range(max(k - reach[0], 0), min(k + reach[0] + 1, K)):
                        for q in range(max(i - reach[1], 0), min(i + reach[1] + 1, H)):
                            for s in range(max(j - reach[2], 0), min(j + reach[2] + 1, W)):
                                if A[p, q, s] > v:
                                    top = False
                                    break
                            if not top:
                                break
                        if not top:
                            break
                    if top:
                        out.append((k, i, j))
    return out


def warm():
    """Compiles everything once, with tiny inputs of the types used later."""
    P, I = np.random.default_rng(0).random((2, 5, 3)), np.ones((8, 8))
    visible(P, np.full(2, -1), np.ones((2, 4)), np.array([0.0, 0, 1]), 0.0)
    bilinear(I, P[..., :2])
    collect(I, np.ones((2, 3)), np.ones(2), np.ones(3), 0.1, 2, np.zeros((3, 3), np.float32), np.zeros((3, 3), np.float32))
    strongest(P[0], np.ones(5), np.arange(5), 0.1)
    depth_map(np.zeros((8, 8)), np.arange(8.0), np.ones((2, 4)), 1.0)
    peaks(np.random.default_rng(0).random((3, 8, 8)).astype(np.float32), 0.1, (2, 1, 1))


warm()
