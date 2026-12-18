"""Conventional subset DIC: coarse search, then inverse-compositional Gauss-Newton (IC-GN) with an affine subset and ZNSSD.

Same algorithm twice: `dic_cpu` (compiled, several threads) and `dic_gpu` (batched).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numba import njit, prange, set_num_threads
from scipy.ndimage import spline_filter, map_coordinates

TOL = 1e-3                                                                # stop when the subset corners move less than this (px)


def points(shape, step, margin):
    return np.arange(margin, shape[0] - margin, step), np.arange(margin, shape[1] - margin, step)


def coarse(a, b, ys, xs, reach=40, half=64, step=48):
    """Start values: normalised cross-correlation of large windows on images reduced 4 times."""
    A, B = [cv2.resize(i, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) for i in (a, b)]
    h, r = half // 4, reach // 4
    gy, gx = [np.linspace(v[0], v[-1], max(2, int((v[-1] - v[0]) / step) + 1)) for v in (ys, xs)]
    f = np.zeros((len(gy), len(gx), 2), np.float32)
    Bp = cv2.copyMakeBorder(B, h + r, h + r, h + r, h + r, cv2.BORDER_REFLECT)
    Ap = cv2.copyMakeBorder(A, h, h, h, h, cv2.BORDER_REFLECT)
    for i, y in enumerate(gy):
        for j, x in enumerate(gx):
            cy, cx = int(y / 4), int(x / 4)
            R = cv2.matchTemplate(Bp[cy:cy + 2 * (h + r) + 1, cx:cx + 2 * (h + r) + 1], Ap[cy:cy + 2 * h + 1, cx:cx + 2 * h + 1], cv2.TM_CCOEFF_NORMED)
            py, px = np.unravel_index(R.argmax(), R.shape)
            f[i, j] = (px - r) * 4, (py - r) * 4
    for c in (0, 1):
        f[..., c] = cv2.medianBlur(f[..., c], 3)
    Y, X = np.meshgrid(np.interp(ys, gy, np.arange(len(gy))), np.interp(xs, gx, np.arange(len(gx))), indexing='ij')
    return np.stack([map_coordinates(f[..., c], [Y, X], order=1, mode='nearest') for c in (0, 1)], -1)


@njit(fastmath=True, cache=True)
def spline(c, y, x):
    h, w = c.shape
    iy, ix = int(np.floor(y)), int(np.floor(x))
    if iy < 1 or ix < 1 or iy > h - 3 or ix > w - 3:
        return np.nan
    t, s = y - iy, x - ix
    wy = ((1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6)
    wx = ((1 - s) ** 3 / 6, (3 * s ** 3 - 6 * s * s + 4) / 6, (-3 * s ** 3 + 3 * s * s + 3 * s + 1) / 6, s ** 3 / 6)
    v = 0.0
    for i in range(4):
        q = 0.0
        for j in range(4):
            q += wx[j] * c[iy - 1 + i, ix - 1 + j]
        v += wy[i] * q
    return v


@njit(parallel=True, cache=True)
def icgn(a, gx, gy, cb, ys, xs, init, M, iters, tol):
    ny, nx = len(ys), len(xs)
    out = np.full((ny, nx, 3), np.nan, np.float32)                        # u, v, ZNCC
    n = (2 * M + 1) ** 2
    for k in prange(ny * nx):
        i, j = k // nx, k % nx
        f, J, g = np.empty(n), np.empty((n, 6)), np.empty(n)
        m = 0
        for dy in range(-M, M + 1):
            for dx in range(-M, M + 1):
                y, x = ys[i] + dy, xs[j] + dx
                f[m] = a[y, x]
                p, q = gx[y, x], gy[y, x]
                J[m, 0], J[m, 1], J[m, 2], J[m, 3], J[m, 4], J[m, 5] = p, p * dx, p * dy, q, q * dx, q * dy
                m += 1
        f -= f.mean()
        nf = np.sqrt((f * f).sum())
        H = J.T @ J
        if np.linalg.cond(H) > 1e12:
            continue
        Hi = np.linalg.inv(H)
        W = np.array([[1, 0, init[i, j, 0]], [0, 1, init[i, j, 1]], [0, 0, 1.0]])
        for it in range(iters):
            m = 0
            for dy in range(-M, M + 1):
                for dx in range(-M, M + 1):
                    g[m] = spline(cb, ys[i] + W[1, 0] * dx + W[1, 1] * dy + W[1, 2], xs[j] + W[0, 0] * dx + W[0, 1] * dy + W[0, 2])
                    m += 1
            g -= g.mean()
            ng = np.sqrt((g * g).sum())
            if not np.isfinite(ng) or ng == 0:
                break
            d = -Hi @ (J.T @ (f - nf / ng * g))                           # update of the reference subset, then inverted
            W = W @ np.linalg.inv(np.array([[1 + d[1], d[2], d[0]], [d[4], 1 + d[5], d[3]], [0, 0, 1.0]]))
            out[i, j] = W[0, 2], W[1, 2], (f * g).sum() / (nf * ng)
            if d[0] ** 2 + d[3] ** 2 + M * M * (d[1] ** 2 + d[2] ** 2 + d[4] ** 2 + d[5] ** 2) < tol ** 2:
                break
    return out


def dic_cpu(a, b, ys, xs, M=20, sig=0.7, iters=60, threads=4):
    set_num_threads(threads)
    init = coarse(a, b, ys, xs)
    a, b = [cv2.GaussianBlur(i, (0, 0), sig) if sig else i for i in (a, b)]
    gy, gx = np.gradient(a)
    return icgn(a, gx, gy, spline_filter(b, 3, output=np.float32), ys, xs, init, M, iters, TOL)


def spline_gpu(c, x, y):
    """Cubic B-spline of the prefiltered image c at (x, y): four linear texture reads."""
    h, w = c.shape[-2:]
    def ax(p):
        i = p.floor()
        t = p - i
        w0, w1, w3 = (1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, t ** 3 / 6
        g0 = w0 + w1
        return g0, i - 1 + w1 / g0, i + 1 + w3 / (1 - g0)
    (gx, x0, x1), (gy, y0, y1) = ax(x), ax(y)
    q = lambda X, Y: F.grid_sample(c, torch.stack([(2 * X + 1) / w - 1, (2 * Y + 1) / h - 1], -1)[None], mode='bilinear', align_corners=False)[0, 0]
    return gy * (gx * q(x0, y0) + (1 - gx) * q(x1, y0)) + (1 - gy) * (gx * q(x0, y1) + (1 - gx) * q(x1, y1))


@torch.no_grad()
def dic_gpu(a, b, ys, xs, M=20, sig=0.7, iters=60, chunk=3000):
    init = torch.tensor(coarse(a, b, ys, xs), device='cuda').reshape(-1, 2)
    a, b = [torch.tensor(cv2.GaussianBlur(i, (0, 0), sig) if sig else i, device='cuda') for i in (a, b)]
    cb = torch.tensor(spline_filter(b.cpu().numpy(), 3, output=np.float32), device='cuda')[None, None]
    gy, gx = torch.gradient(a)
    h, w = a.shape
    Y, X = torch.meshgrid(torch.tensor(ys, device='cuda'), torch.tensor(xs, device='cuda'), indexing='ij')
    r = torch.arange(-M, M + 1, device='cuda')
    dy, dx = [t.reshape(-1) for t in torch.meshgrid(r, r, indexing='ij')]
    hom = torch.stack([dx, dy, torch.ones_like(dx)]).float()
    out = torch.full((Y.numel(), 3), torch.nan, device='cuda')
    for c in torch.arange(Y.numel(), device='cuda').split(chunk):
        y, x = Y.reshape(-1)[c], X.reshape(-1)[c]
        idx = (y[:, None] + dy) * w + x[:, None] + dx
        f, p, q = a.view(-1)[idx], gx.reshape(-1)[idx], gy.reshape(-1)[idx]
        f = f - f.mean(1, True)
        nf = f.norm(dim=1, keepdim=True)
        J = torch.stack([p, p * dx, p * dy, q, q * dx, q * dy], -1)
        Hi = torch.linalg.inv((J.transpose(1, 2) @ J).double()).float()
        W = torch.eye(3, device='cuda').repeat(len(c), 1, 1)
        W[:, :2, 2] = init[c]
        live = torch.arange(len(c), device='cuda')
        for _ in range(iters):
            P = W[live, :2] @ hom
            g = spline_gpu(cb, P[:, 0] + x[live, None], P[:, 1] + y[live, None])
            g = g - g.mean(1, True)
            ng = g.norm(dim=1, keepdim=True)
            res = f[live] - nf[live] / ng * g
            d = -(Hi[live] @ (J[live].transpose(1, 2) @ res[..., None]))[..., 0]
            D = torch.eye(3, device='cuda').repeat(len(live), 1, 1)
            D[:, 0] += torch.stack([d[:, 1], d[:, 2], d[:, 0]], -1)
            D[:, 1] += torch.stack([d[:, 4], d[:, 5], d[:, 3]], -1)
            W[live] = W[live] @ torch.linalg.inv(D)
            done = d[:, 0] ** 2 + d[:, 3] ** 2 + M * M * (d[:, [1, 2, 4, 5]] ** 2).sum(1) < TOL ** 2
            out[c[live]] = torch.stack([W[live, 0, 2], W[live, 1, 2], (f[live] * g).sum(1) / (nf[live] * ng)[:, 0]], -1)
            live = live[~done]
            if len(live) == 0:
                break
    return out.view(*Y.shape, 3).cpu().numpy()
